//! Incremental budgeted LoD cut.
//!
//! A full traversal re-expands every node of the cut on each camera update,
//! and each expansion reads a children block from a random place in the
//! (hundreds of MB) tree, which makes it memory-latency bound. Consecutive
//! views share almost all of their cut, so `LodCut` keeps every node it has
//! expanded and every cut node that has children in compact slot arrays
//! between updates. An update recomputes their pixel scales in one sequential
//! sweep, then splits the most important cut nodes and merges the least
//! important expanded ones until no cut node outranks an expanded node and
//! the budget holds. Only splits read the tree.
//!
//! Without a previous cut, the same loop starts from the roots and splits in
//! decreasing pixel scale order, like the full best-first traversal. Where
//! the budget runs out, the most important candidate that does not fit trades
//! the less important expanded nodes for room, or the cut keeps none of them.
//! Buckets hold their nodes in the order they arrived, so the bucket at that
//! boundary is put in exact order before the cut settles. The settled cut
//! then depends on the view, budget and resident chunks only, not on earlier
//! updates or the order chunks arrived in.
//!
//! It differs from the full traversal in two ways. A node whose own pixel
//! scale falls below the cut's stays expanded while a child of it still ranks
//! above, so a region right next to the camera stays refined where the full
//! traversal would stop at its coarse parent. And at the boundary, the full
//! traversal splits nodes of one bucket in the order they arrived in.

use std::cmp::Ordering;
use glam::Vec3A;

use crate::lod_traverse::{bucket_index, f16_bits_to_f32, ChunkMarks, LodSplat, LodTraverseInstance, LodTraverseStats, NUM_BUCKETS};

const NONE: u32 = u32::MAX;
const PAGE_SHIFT: u32 = 16;
const PAGE_MASK: u32 = (1 << PAGE_SHIFT) - 1;

/// Slot states. A slot holds a node that has children. Each expanded node
/// owns a contiguous run of slots, one per child that has children itself,
/// for as long as it stays expanded; leaf children need no slot.
const RELEASED: u8 = 0;
const CANDIDATE: u8 = 1;
const EXPANDED: u8 = 2;

/// Pixel scale parameters of one instance, with the foveation written
/// without branches so sweeps over many nodes vectorize.
#[derive(Clone, Copy)]
struct View {
    origin: Vec3A,
    forward: Vec3A,
    lod_scale: f32,
    behind_foveate: f32,
    cone_foveate: f32,
    cone_dot0: f32,
    cone_dot: f32,
    inv_inner_span: f32,
    inv_cone_dot: f32,
}

impl View {
    fn new(instance: &LodTraverseInstance) -> Self {
        let span = instance.cone_dot0 - instance.cone_dot;
        Self {
            origin: instance.origin,
            forward: instance.forward,
            lod_scale: instance.lod_scale,
            behind_foveate: instance.behind_foveate,
            cone_foveate: instance.cone_foveate,
            cone_dot0: instance.cone_dot0,
            cone_dot: instance.cone_dot,
            inv_inner_span: if span > 0.0 { 1.0 / span } else { f32::MAX },
            inv_cone_dot: if instance.cone_dot > 0.0 { 1.0 / instance.cone_dot } else { 0.0 },
        }
    }

    /// `LodTraverseInstance::pixel_scale` without branches. The selects
    /// mirror the reference's thresholds so that a zero-width inner cone, a
    /// 180 degree cone or a camera at a node's center rank nodes the same.
    #[inline(always)]
    fn pixel_scale(&self, geometry: [u16; 4]) -> f32 {
        let x = f16_bits_to_f32(geometry[0]) - self.origin.x;
        let y = f16_bits_to_f32(geometry[1]) - self.origin.y;
        let z = f16_bits_to_f32(geometry[2]) - self.origin.z;
        let inv_distance = 1.0 / (x * x + y * y + z * z).sqrt().max(1.0e-6);
        let forward_dot = x * self.forward.x + y * self.forward.y + z * self.forward.z;
        let dot = forward_dot * inv_distance;
        let inner = self.cone_foveate + (1.0 - self.cone_foveate) * ((dot - self.cone_dot) * self.inv_inner_span).clamp(0.0, 1.0);
        let outer = self.behind_foveate + (self.cone_foveate - self.behind_foveate) * (dot * self.inv_cone_dot).clamp(0.0, 1.0);
        let foveate = if dot >= self.cone_dot0 { 1.0 } else if dot >= self.cone_dot { inner } else { outer };
        let foveate = if forward_dot > 0.0 { foveate } else { self.behind_foveate };
        foveate * f16_bits_to_f32(geometry[3]) * inv_distance * self.lod_scale
    }

    fn pixel_scales(&self, geometry: &Geometry, out: &mut [f32]) {
        let count = out.len();
        let (x, y, z, size) = (&geometry.x[..count], &geometry.y[..count], &geometry.z[..count], &geometry.size[..count]);
        for index in 0..count {
            out[index] = self.pixel_scale([x[index], y[index], z[index], size[index]]);
        }
    }
}

fn geometry_of(splat: &LodSplat) -> [u16; 4] {
    [splat.center[0].to_bits(), splat.center[1].to_bits(), splat.center[2].to_bits(), splat.size.to_bits()]
}

/// f16 bits of node centers and sizes, one array per component so pixel
/// scale sweeps vectorize.
#[derive(Default)]
struct Geometry {
    x: Vec<u16>,
    y: Vec<u16>,
    z: Vec<u16>,
    size: Vec<u16>,
}

impl Geometry {
    fn get(&self, index: usize) -> [u16; 4] {
        [self.x[index], self.y[index], self.z[index], self.size[index]]
    }

    fn set(&mut self, index: usize, geometry: [u16; 4]) {
        self.x[index] = geometry[0];
        self.y[index] = geometry[1];
        self.z[index] = geometry[2];
        self.size[index] = geometry[3];
    }

    fn push(&mut self, geometry: [u16; 4]) {
        self.x.push(geometry[0]);
        self.y.push(geometry[1]);
        self.z.push(geometry[2]);
        self.size.push(geometry[3]);
    }

    fn truncate(&mut self, len: usize) {
        self.x.truncate(len);
        self.y.truncate(len);
        self.z.truncate(len);
        self.size.truncate(len);
    }
}

#[derive(Clone, Copy, Default)]
struct Node {
    paged_index: u32,
    child_start: u32,
    child_count: u16,
    index_in_parent: u16,
    /// Slot of the expanded parent, or NONE for an instance root.
    parent: u32,
}

/// What an expanded node needs beyond `Node`, in one record so splits and
/// merges touch one cache line; stale while the slot is a candidate.
#[derive(Clone, Copy, Default)]
struct Expansion {
    /// Bit per expanded child, or an offset into `wide_masks` beyond 64 children.
    mask: u64,
    run_start: u32,
    /// Bumped on every merge so queued entries of the old expansion go stale.
    generation: u32,
    /// Paged index of the first child.
    first_child: u32,
    /// Pages holding the first and last child.
    pages: [u16; 2],
    run_len: u16,
    /// Children in the first child's page: all unless they straddle two chunks.
    first_page_children: u16,
    /// Number of expanded children.
    children: u16,
    child_count: u16,
}

/// A chunk the cut uses or wants, with the table that deduplicates it.
#[derive(Clone, Copy)]
struct WantedChunk {
    priority: f32,
    lod_id: u32,
    chunk: u32,
    table: usize,
}

#[derive(Clone, Copy, PartialEq)]
enum Root {
    Leaf(u32),
    Slot(u32),
}

/// Bucket queue of (slot, generation) keyed by pixel scale bucket.
/// How many of a bucket's most important entries `BucketQueue::order_tail`
/// orders; few in tests, so they run out of them.
const ORDERED_TAIL: usize = if cfg!(test) { 4 } else { 1024 };

struct BucketQueue {
    buckets: Vec<Vec<(u32, u32)>>,
    top: usize,
    bottom: usize,
    /// The bucket whose most important entries are kept in exact order at
    /// its end (see `LodCut::sort_boundary`), or `NUM_BUCKETS`.
    sorted: usize,
    /// Where that ordered tail starts: entries before it rank below it.
    sorted_from: usize,
}

impl BucketQueue {
    fn new() -> Self {
        Self { buckets: (0..NUM_BUCKETS).map(|_| Vec::new()).collect(), top: 0, bottom: NUM_BUCKETS, sorted: NUM_BUCKETS, sorted_from: 0 }
    }

    fn clear(&mut self) {
        for bucket in self.buckets.iter_mut() {
            bucket.clear();
        }
        self.top = 0;
        self.bottom = NUM_BUCKETS;
        self.sorted = NUM_BUCKETS;
    }

    #[inline]
    fn push(&mut self, bucket: usize, slot: u32, generation: u32) {
        self.buckets[bucket].push((slot, generation));
        self.top = self.top.max(bucket);
        self.bottom = self.bottom.min(bucket);
    }

    /// Orders a bucket's most important entries, by `order` from least to
    /// most, at its end. Only a few are ever taken, so the rest stay unsorted.
    #[inline(never)]
    fn order_tail(&mut self, bucket: usize, order: impl Fn(&(u32, u32), &(u32, u32)) -> Ordering) {
        let entries = &mut self.buckets[bucket];
        let start = entries.len().saturating_sub(ORDERED_TAIL);
        if start > 0 {
            entries.select_nth_unstable_by(start, &order);
        }
        entries[start..].sort_unstable_by(&order);
        self.sorted = bucket;
        self.sorted_from = start;
    }

    /// Queues an entry into the ordered bucket, keeping its tail in order.
    #[inline(never)]
    fn insert_ordered(&mut self, bucket: usize, entry: (u32, u32), order: impl Fn(&(u32, u32), &(u32, u32)) -> Ordering) {
        let entries = &mut self.buckets[bucket];
        if entries.len() <= self.sorted_from {
            // The tail ran out; the bucket is ordered again when needed.
            self.sorted = NUM_BUCKETS;
            self.push(bucket, entry.0, entry.1);
            return;
        }
        let tail = &entries[self.sorted_from..];
        if tail.first().is_some_and(|first| order(&entry, first).is_ge()) {
            let position = self.sorted_from + tail.partition_point(|other| order(other, &entry).is_lt());
            entries.insert(position, entry);
        } else {
            entries.insert(self.sorted_from, entry);
            self.sorted_from += 1;
        }
        self.top = self.top.max(bucket);
        self.bottom = self.bottom.min(bucket);
    }
}

/// The merge queue bucket of an expanded node: one below the limit's own for
/// a node at or below the limit there (see `LodCut::separate_limit_bucket`).
#[inline(always)]
fn merge_bucket(pixel_scale: f32, limit: f32) -> usize {
    let bucket = bucket_index(pixel_scale);
    if pixel_scale <= limit { bucket.min(bucket_index(limit).saturating_sub(1)) } else { bucket }
}

/// The exact order of importance of two nodes: by pixel scale, ties by tree
/// position, so it does not depend on slots or pages.
#[inline(always)]
fn exact_order(pixel_scale: &[f32], node: &[Node], instance: &[u16], a: u32, b: u32) -> Ordering {
    let (a, b) = (a as usize, b as usize);
    pixel_scale[a].total_cmp(&pixel_scale[b]).then_with(|| (instance[a], node[a].child_start).cmp(&(instance[b], node[b].child_start)))
}

/// `a.min(b)` for a NaN `b`, in one instruction: `f32::min` also checks `a`.
#[inline(always)]
fn fast_min(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// `a.max(b)` for a NaN `b`, in one instruction.
#[inline(always)]
fn fast_max(a: f32, b: f32) -> f32 {
    if b > a { b } else { a }
}

pub struct LodCut {
    geometry: Geometry,
    pixel_scale: Vec<f32>,
    state: Vec<u8>,
    instance: Vec<u16>,
    /// Smallest pixel scale among each expanded slot's ancestors, filled in by
    /// the output loop: an expanded node with expanded children writes it
    /// into their run.
    ancestor_scales: Vec<f32>,
    /// The last update stopped before settling: the next one continues it.
    unsettled: bool,
    /// Whether this update ranks pages by path, see `begin_ranking`.
    rank_by_path: bool,
    /// Pages the pager holds, or 0 if unknown. Pages are ranked by path only
    /// once the cut wants most of them, as eviction depends on the ranks.
    pub max_pages: usize,
    node: Vec<Node>,
    expansion: Vec<Expansion>,
    released: usize,
    wide_masks: Vec<u64>,
    free_wide_masks: Vec<(u32, u32)>,
    roots: Vec<Root>,
    instance_keys: Vec<(u32, u32)>,
    /// Number of expanded nodes with children in each page.
    page_refs: Vec<u32>,
    /// (storage, page) of pages whose contents are about to change.
    invalidated_pages: Vec<(usize, u32)>,
    num_splats: usize,
    num_candidates: usize,
    expand_queue: BucketQueue,
    merge_queue: BucketQueue,
    /// Buckets where the previous update stopped splitting and merging. Nodes
    /// far from them are queued only once the update turns out to need them.
    last_split_bucket: usize,
    last_merge_bucket: usize,
    split_floor: usize,
    merge_ceiling: usize,
    skipped_splits: usize,
    skipped_merges: usize,
    /// Importance of each page, in one region per instance: instances with
    /// separate trees number their pages separately.
    page_priority: Vec<f32>,
    /// Start of each instance's region in `page_priority`, sized by the
    /// instance's own pages, and the end of the last one.
    page_offset: Vec<usize>,
    /// Candidates whose children are not resident but could fit.
    missing: Vec<u32>,
    wanted: Vec<WantedChunk>,
    /// Per table and chunk, the update that last wanted it and its position in
    /// `wanted`, so a chunk is listed once with its highest priority.
    wanted_index: Vec<Vec<(u32, u32)>>,
    wanted_epoch: u32,
    chunk_marks: ChunkMarks,
    table_of_instance: Vec<usize>,
    /// Paged splat indices selected for each instance, in instance order.
    pub outputs: Vec<Vec<u32>>,
    /// (lod id, chunk) of every chunk the cut uses or wants, most important first.
    pub touched: Vec<(u32, u32)>,
    /// Number of updates that rebuilt the cut from the roots, for diagnostics.
    pub rebuilds: u32,
}

impl Default for LodCut {
    fn default() -> Self {
        Self::new()
    }
}

impl LodCut {
    pub fn new() -> Self {
        Self {
            geometry: Geometry::default(),
            pixel_scale: Vec::new(),
            state: Vec::new(),
            instance: Vec::new(),
            ancestor_scales: Vec::new(),
            unsettled: false,
            rank_by_path: true,
            max_pages: 0,
            node: Vec::new(),
            expansion: Vec::new(),
            released: 0,
            wide_masks: Vec::new(),
            free_wide_masks: Vec::new(),
            roots: Vec::new(),
            instance_keys: Vec::new(),
            page_refs: Vec::new(),
            invalidated_pages: Vec::new(),
            num_splats: 0,
            num_candidates: 0,
            expand_queue: BucketQueue::new(),
            merge_queue: BucketQueue::new(),
            last_split_bucket: 0,
            last_merge_bucket: NUM_BUCKETS,
            split_floor: 0,
            merge_ceiling: NUM_BUCKETS,
            skipped_splits: 0,
            skipped_merges: 0,
            page_priority: Vec::new(),
            page_offset: Vec::new(),
            missing: Vec::new(),
            wanted: Vec::new(),
            wanted_index: Vec::new(),
            wanted_epoch: 0,
            chunk_marks: ChunkMarks::default(),
            table_of_instance: Vec::new(),
            outputs: Vec::new(),
            touched: Vec::new(),
            rebuilds: 0,
        }
    }

    /// Records that a page's contents are about to change. The next update
    /// first collapses every expanded node with children in the page. Pages
    /// the cut does not expand into need no collapse, which also keeps the
    /// list bounded while the cut is not being updated. `storage` is the
    /// address of the splat array holding the page (`splats.as_ptr()` of the
    /// instances using it), so trees with their own page numbering keep their
    /// cut.
    pub fn invalidate_page(&mut self, storage: usize, page: u32) {
        let referenced = self.page_refs.get(page as usize).is_some_and(|&refs| refs > 0);
        if referenced && !self.invalidated_pages.contains(&(storage, page)) {
            self.invalidated_pages.push((storage, page));
        }
    }

    /// Turns expanded nodes with children in the given pages back into
    /// candidates, releasing everything below them.
    fn collapse_pages(&mut self, pages: &[(usize, u32)], instances: &[LodTraverseInstance]) {
        let mut stack = Vec::new();
        for slot in 0..self.state.len() {
            if self.state[slot] != EXPANDED {
                continue;
            }
            let storage = instances[self.instance[slot] as usize].splats.as_ptr() as usize;
            let expansion_pages = self.expansion[slot].pages;
            if !pages.iter().any(|&(page_storage, page)| page_storage == storage && expansion_pages.contains(&(page as u16))) {
                continue;
            }
            // Collapse the deepest expanded descendants first.
            stack.push((slot as u32, false));
            while let Some((node, visited)) = stack.pop() {
                if self.state[node as usize] != EXPANDED {
                    continue;
                }
                if !visited {
                    stack.push((node, true));
                    let Expansion { run_start, run_len, .. } = self.expansion[node as usize];
                    for child in run_start..run_start + run_len as u32 {
                        if self.state[child as usize] == EXPANDED {
                            stack.push((child, false));
                        }
                    }
                } else {
                    self.merge(node, f32::INFINITY);
                }
            }
        }
    }

    fn reset(&mut self, instances: &[LodTraverseInstance]) {
        self.geometry.truncate(0);
        self.pixel_scale.clear();
        self.state.clear();
        self.instance.clear();
        self.node.clear();
        self.expansion.clear();
        self.released = 0;
        self.wide_masks.clear();
        self.free_wide_masks.clear();
        self.page_refs.fill(0);
        self.roots.clear();
        self.num_splats = instances.len();
        self.num_candidates = 0;
        self.last_split_bucket = 0;
        self.last_merge_bucket = NUM_BUCKETS;
        self.rebuilds += 1;
        for (instance_index, instance) in instances.iter().enumerate() {
            let root = instance.splats[instance.root_index as usize];
            if root.child_count == 0 {
                self.roots.push(Root::Leaf(instance.root_index));
            } else {
                let slot = self.push_slot(&root, instance.root_index, instance_index as u16, 0, NONE);
                self.roots.push(Root::Slot(slot));
            }
        }
    }

    fn push_slot(&mut self, splat: &LodSplat, paged_index: u32, instance: u16, index_in_parent: u16, parent: u32) -> u32 {
        self.geometry.push(geometry_of(splat));
        self.pixel_scale.push(0.0);
        self.state.push(CANDIDATE);
        self.instance.push(instance);
        self.node.push(Node { paged_index, child_start: splat.child_start, child_count: splat.child_count, index_in_parent, parent });
        self.expansion.push(Expansion::default());
        self.num_candidates += 1;
        self.state.len() as u32 - 1
    }

    /// Drops released slots once they make up a quarter of the arrays. Runs
    /// stay contiguous because only whole runs are ever released.
    fn compact(&mut self) {
        let total = self.state.len();
        if self.released < 1 << 16 || self.released * 4 < total {
            return;
        }
        let mut remap = vec![NONE; total];
        let mut kept = 0usize;
        for slot in 0..total {
            if self.state[slot] == RELEASED {
                continue;
            }
            remap[slot] = kept as u32;
            let geometry = self.geometry.get(slot);
            self.geometry.set(kept, geometry);
            self.pixel_scale[kept] = self.pixel_scale[slot];
            self.state[kept] = self.state[slot];
            self.instance[kept] = self.instance[slot];
            self.node[kept] = self.node[slot];
            self.expansion[kept] = self.expansion[slot];
            kept += 1;
        }
        self.geometry.truncate(kept);
        self.pixel_scale.truncate(kept);
        self.state.truncate(kept);
        self.instance.truncate(kept);
        self.node.truncate(kept);
        self.expansion.truncate(kept);
        self.released = 0;
        for slot in 0..kept {
            let node = &mut self.node[slot];
            if node.parent != NONE {
                node.parent = remap[node.parent as usize];
            }
            let expansion = &mut self.expansion[slot];
            expansion.run_start = if self.state[slot] == EXPANDED && expansion.run_len > 0 { remap[expansion.run_start as usize] } else { 0 };
        }
        for root in self.roots.iter_mut() {
            if let Root::Slot(slot) = root {
                *slot = remap[*slot as usize];
            }
        }
    }

    fn mask_words(child_count: u16) -> usize {
        (child_count as usize).div_ceil(64)
    }

    fn alloc_mask(&mut self, child_count: u16) -> u64 {
        if child_count <= 64 {
            return 0;
        }
        let words = Self::mask_words(child_count) as u32;
        if let Some(position) = self.free_wide_masks.iter().position(|&(_, size)| size == words) {
            let (offset, _) = self.free_wide_masks.swap_remove(position);
            self.wide_masks[offset as usize..(offset + words) as usize].fill(0);
            return offset as u64;
        }
        let offset = self.wide_masks.len() as u32;
        self.wide_masks.resize((offset + words) as usize, 0);
        offset as u64
    }

    fn set_child_expanded(&mut self, parent: u32, child: u16, expanded: bool) {
        let expansion = &mut self.expansion[parent as usize];
        let word = if expansion.child_count <= 64 { &mut expansion.mask } else { &mut self.wide_masks[expansion.mask as usize + child as usize / 64] };
        let bit = 1u64 << (child % 64);
        if expanded {
            *word |= bit;
            expansion.children += 1;
        } else {
            *word &= !bit;
            expansion.children -= 1;
        }
    }

    fn add_page_refs(&mut self, pages: [u16; 2], delta: i32) {
        for (index, &page) in pages.iter().enumerate() {
            if index == 1 && page == pages[0] {
                break;
            }
            let page = page as usize;
            if page >= self.page_refs.len() {
                self.page_refs.resize(page + 1, 0);
            }
            self.page_refs[page] = self.page_refs[page].wrapping_add_signed(delta);
        }
    }

    /// Pops stale entries and returns the most important candidate.
    fn peek_split(&mut self) -> Option<u32> {
        loop {
            let top = self.expand_queue.top;
            match self.expand_queue.buckets[top].last() {
                Some(&(slot, _)) => {
                    if self.state[slot as usize] == CANDIDATE {
                        return Some(slot);
                    }
                    self.expand_queue.buckets[top].pop();
                }
                None => {
                    if top == 0 {
                        return None;
                    }
                    self.expand_queue.top -= 1;
                }
            }
        }
    }

    /// Pops stale entries and returns the least important mergeable node.
    fn peek_merge(&mut self) -> Option<u32> {
        loop {
            let bottom = self.merge_queue.bottom;
            if bottom >= NUM_BUCKETS {
                return None;
            }
            match self.merge_queue.buckets[bottom].last() {
                Some(&(slot, generation)) => {
                    let index = slot as usize;
                    let expansion = &self.expansion[index];
                    if self.state[index] == EXPANDED && expansion.children == 0 && expansion.generation == generation {
                        return Some(slot);
                    }
                    self.merge_queue.buckets[bottom].pop();
                }
                None => self.merge_queue.bottom += 1,
            }
        }
    }

    /// Pages holding a node's first and last child, if both are resident.
    fn child_pages(node: &Node, instance: &LodTraverseInstance) -> Option<[u16; 2]> {
        let first_chunk = node.child_start >> PAGE_SHIFT;
        let last_chunk = (node.child_start + node.child_count as u32 - 1) >> PAGE_SHIFT;
        let page = |chunk: u32| instance.chunk_to_page.get(chunk as usize).copied().filter(|&page| page != NONE).map(|page| page as u16);
        Some([page(first_chunk)?, page(last_chunk)?])
    }

    /// Replaces a candidate whose children are resident by its children.
    fn split(&mut self, slot: u32, pages: [u16; 2], instances: &[LodTraverseInstance], views: &[View], limit: f32) {
        let index = slot as usize;
        let node = self.node[index];
        let instance_index = self.instance[index];
        let instance = &instances[instance_index as usize];
        let view = &views[instance_index as usize];

        let mask = self.alloc_mask(node.child_count);
        self.state[index] = EXPANDED;
        self.num_candidates -= 1;
        if node.parent != NONE {
            self.set_child_expanded(node.parent, node.index_in_parent, true);
        }
        self.add_page_refs(pages, 1);

        let run_start = self.state.len() as u32;
        let boundary = ((node.child_start >> PAGE_SHIFT) + 1) << PAGE_SHIFT;
        for child in 0..node.child_count {
            let tree_index = node.child_start + child as u32;
            let page = if tree_index < boundary { pages[0] } else { pages[1] } as u32;
            let paged_index = (page << PAGE_SHIFT) | (tree_index & PAGE_MASK);
            let splat = instance.splats[paged_index as usize];
            if splat.child_count == 0 {
                continue;
            }
            let child_slot = self.push_slot(&splat, paged_index, instance_index, child, slot);
            let pixel_scale = view.pixel_scale(geometry_of(&splat));
            self.pixel_scale[child_slot as usize] = pixel_scale;
            if pixel_scale > limit {
                self.queue_split(bucket_index(pixel_scale), child_slot);
            }
        }
        let expansion = &mut self.expansion[index];
        *expansion = Expansion {
            mask,
            run_start,
            generation: expansion.generation.wrapping_add(1),
            first_child: ((pages[0] as u32) << PAGE_SHIFT) | (node.child_start & PAGE_MASK),
            pages,
            run_len: (self.state.len() as u32 - run_start) as u16,
            first_page_children: (boundary - node.child_start).min(node.child_count as u32) as u16,
            children: 0,
            child_count: node.child_count,
        };
        let generation = expansion.generation;
        self.num_splats = self.num_splats + node.child_count as usize - 1;
        self.queue_merge(merge_bucket(self.pixel_scale[index], limit), slot, generation);
    }

    /// Replaces an expanded node without expanded children by itself.
    fn merge(&mut self, slot: u32, limit: f32) {
        let index = slot as usize;
        let node = self.node[index];
        let expansion = self.expansion[index];
        let run = expansion.run_start as usize..expansion.run_start as usize + expansion.run_len as usize;
        self.state[run].fill(RELEASED);
        self.released += expansion.run_len as usize;
        self.num_candidates = self.num_candidates - expansion.run_len as usize + 1;
        if node.child_count > 64 {
            self.free_wide_masks.push((expansion.mask as u32, Self::mask_words(node.child_count) as u32));
        }
        self.add_page_refs(expansion.pages, -1);
        self.num_splats -= node.child_count as usize - 1;
        self.state[index] = CANDIDATE;
        self.expansion[index].generation = expansion.generation.wrapping_add(1);

        let pixel_scale = self.pixel_scale[index];
        // A node merged for being below the limit must not split again.
        if pixel_scale > limit {
            self.queue_split(bucket_index(pixel_scale), slot);
        }
        if node.parent != NONE {
            self.set_child_expanded(node.parent, node.index_in_parent, false);
            let parent = node.parent as usize;
            if self.expansion[parent].children == 0 {
                self.queue_merge(merge_bucket(self.pixel_scale[parent], limit), node.parent, self.expansion[parent].generation);
            }
        }
    }

    /// Whether an expanded node is less important than a candidate with this
    /// pixel scale: by bucket, and by exact pixel scale within one, so a
    /// candidate can still trade with a node that shares its bucket.
    #[inline]
    fn ranks_below(&self, merge: u32, pixel_scale: f32) -> bool {
        let merge_scale = self.pixel_scale[merge as usize];
        let (merge_bucket, bucket) = (bucket_index(merge_scale), bucket_index(pixel_scale));
        merge_bucket < bucket || (merge_bucket == bucket && merge_scale < pixel_scale)
    }

    /// Lists a chunk the cut uses or wants, once per update with its highest priority.
    fn want(&mut self, priority: f32, lod_id: u32, chunk: u32, table: usize) {
        if table >= self.wanted_index.len() {
            self.wanted_index.resize_with(table + 1, Vec::new);
        }
        let index = &mut self.wanted_index[table];
        if chunk as usize >= index.len() {
            index.resize(chunk as usize + 1, (0, 0));
        }
        let (epoch, position) = index[chunk as usize];
        if epoch == self.wanted_epoch {
            let wanted = &mut self.wanted[position as usize];
            wanted.priority = wanted.priority.max(priority);
        } else {
            index[chunk as usize] = (self.wanted_epoch, self.wanted.len() as u32);
            self.wanted.push(WantedChunk { priority, lod_id, chunk, table });
        }
    }

    pub fn traverse(&mut self, instances: &[LodTraverseInstance], max_splats: usize, pixel_scale_limit: f32) -> LodTraverseStats {
        let keys: Vec<(u32, u32)> = instances.iter().map(|instance| (instance.lod_id, instance.root_index)).collect();
        let rebuild = keys != self.instance_keys || self.roots.len() != instances.len();
        let mut invalidated = std::mem::take(&mut self.invalidated_pages);
        if rebuild {
            self.instance_keys = keys;
            self.reset(instances);
        } else {
            if !invalidated.is_empty() {
                self.collapse_pages(&invalidated, instances);
            }
            self.compact();
        }
        invalidated.clear();
        self.invalidated_pages = invalidated;
        self.table_of_instance = self.chunk_marks.begin(instances);

        let views: Vec<View> = instances.iter().map(View::new).collect();
        // An update that continues an unsettled one does not trade, so it
        // cannot oscillate and needs no fallback. A rebuild trades too, so it
        // settles on the same cut as updates do: a candidate may outrank a
        // node split before it, as in the bucket where the budget runs out.
        let allow_trade = !self.unsettled;
        let mut finished = self.update(instances, &views, max_splats, pixel_scale_limit, allow_trade);
        if !finished && allow_trade && !rebuild {
            // The incremental loop did not settle; a rebuild only splits.
            self.reset(instances);
            finished = self.update(instances, &views, max_splats, pixel_scale_limit, false);
        }
        // If it stops early too, the next update continues from its cut.
        self.unsettled = !finished;
        let mut stats = self.collect(instances);
        if !self.rank_by_path && self.touched.len() * 4 >= self.max_pages * 3 {
            // The previous cut wanted few pages, as when a layer was hidden,
            // and this one wants most: ranked without their paths, eviction
            // could drop pages the cut is about to need. Rank them again.
            self.table_of_instance = self.chunk_marks.begin(instances);
            stats = self.collect(instances);
        }
        stats.finished = finished;
        stats
    }

    /// Recomputes every pixel scale and queues the nodes that may split or merge.
    fn sweep(&mut self, views: &[View], limit: f32, open: bool) {
        if let [view] = views {
            view.pixel_scales(&self.geometry, &mut self.pixel_scale);
        } else {
            for (index, pixel_scale) in self.pixel_scale.iter_mut().enumerate() {
                *pixel_scale = views[self.instance[index] as usize].pixel_scale(self.geometry.get(index));
            }
        }

        const WINDOW: usize = 4;
        self.split_floor = if open { 0 } else { self.last_split_bucket.saturating_sub(WINDOW) };
        self.merge_ceiling = if open { NUM_BUCKETS } else { (self.last_merge_bucket + WINDOW).min(NUM_BUCKETS) };
        let (split_floor, merge_ceiling) = (self.split_floor, self.merge_ceiling);
        let count = self.state.len();
        let (states, pixel_scales) = (&self.state[..count], &self.pixel_scale[..count]);
        let mut skipped_splits = 0;
        let mut skipped_merges = 0;
        for slot in 0..count {
            let pixel_scale = pixel_scales[slot];
            let bucket = bucket_index(pixel_scale);
            let splittable = states[slot] == CANDIDATE && pixel_scale > limit;
            let mergeable = states[slot] == EXPANDED && self.expansion[slot].children == 0;
            let split_near = bucket >= split_floor;
            let merge_near = bucket < merge_ceiling || pixel_scale <= limit;
            skipped_splits += (splittable && !split_near) as usize;
            skipped_merges += (mergeable && !merge_near) as usize;
            if splittable && split_near {
                self.expand_queue.push(bucket, slot as u32, 0);
            } else if mergeable && merge_near {
                self.merge_queue.push(bucket, slot as u32, self.expansion[slot].generation);
            }
        }
        self.skipped_splits = skipped_splits;
        self.skipped_merges = skipped_merges;
    }

    /// Moves the nodes at or below the limit out of the limit's own bucket,
    /// one bucket lower, when the least important mergeable node is above the
    /// limit there: it hides them, and the cut would settle with detail that
    /// is no longer wanted. True if it moved any. The sweep queues by bucket
    /// alone, keeping its loop lean; later pushes go through `merge_bucket`.
    #[inline(never)]
    fn separate_limit_bucket(&mut self, merge: Option<u32>, limit: f32) -> bool {
        let bucket = bucket_index(limit);
        let Some(merge) = merge else { return false };
        if bucket == 0 || bucket_index(self.pixel_scale[merge as usize]) != bucket {
            return false;
        }
        if self.merge_queue.sorted == bucket - 1 || self.merge_queue.sorted == bucket {
            self.merge_queue.sorted = NUM_BUCKETS;
        }
        let (lower, upper) = self.merge_queue.buckets.split_at_mut(bucket);
        let below = &mut lower[bucket - 1];
        let moved = below.len();
        let pixel_scale = &self.pixel_scale;
        upper[0].retain(|&entry| {
            let above = pixel_scale[entry.0 as usize] > limit;
            if !above {
                below.push(entry);
            }
            above
        });
        if below.len() == moved {
            return false;
        }
        self.merge_queue.bottom = self.merge_queue.bottom.min(bucket - 1);
        true
    }

    /// Queues a candidate during an update, in order if its bucket is ordered.
    #[inline]
    fn queue_split(&mut self, bucket: usize, slot: u32) {
        if bucket == self.expand_queue.sorted {
            let (pixel_scale, node, instance) = (&self.pixel_scale, &self.node, &self.instance);
            self.expand_queue.insert_ordered(bucket, (slot, 0), |a, b| exact_order(pixel_scale, node, instance, a.0, b.0));
        } else {
            self.expand_queue.push(bucket, slot, 0);
        }
    }

    /// Queues a mergeable node during an update, in order if its bucket is ordered.
    #[inline]
    fn queue_merge(&mut self, bucket: usize, slot: u32, generation: u32) {
        if bucket == self.merge_queue.sorted {
            let (pixel_scale, node, instance) = (&self.pixel_scale, &self.node, &self.instance);
            self.merge_queue.insert_ordered(bucket, (slot, generation), |a, b| exact_order(pixel_scale, node, instance, b.0, a.0));
        } else {
            self.merge_queue.push(bucket, slot, generation);
        }
    }

    /// Orders the top split bucket exactly, and the bottom merge bucket too
    /// when it is the same bucket, so the candidate tried next is the most
    /// important and the node it would trade the least important. Buckets
    /// otherwise keep the order nodes arrived in, and the cut would settle on
    /// nodes that depend on it, such as the order chunks were downloaded in.
    /// They stay ordered for the rest of the update, until their ordered
    /// tails run out: decisions before settling need not be exact, as long
    /// as the last ones are. True if the next candidate or node to trade
    /// changed.
    #[inline(never)]
    fn sort_boundary(&mut self) -> bool {
        let top = self.expand_queue.top;
        let ordered = |queue: &BucketQueue| queue.sorted == top && queue.buckets[top].len() > queue.sorted_from;
        let order_splits = !ordered(&self.expand_queue);
        let order_merges = self.merge_queue.bottom == top && !ordered(&self.merge_queue);
        if !order_splits && !order_merges {
            return false;
        }
        let (pixel_scale, node, instance) = (&self.pixel_scale, &self.node, &self.instance);
        let mut changed = false;
        if order_splits {
            let last = self.expand_queue.buckets[top].last().copied();
            self.expand_queue.order_tail(top, |a, b| exact_order(pixel_scale, node, instance, a.0, b.0));
            changed |= self.expand_queue.buckets[top].last().copied() != last;
        }
        if order_merges {
            let last = self.merge_queue.buckets[top].last().copied();
            self.merge_queue.order_tail(top, |a, b| exact_order(pixel_scale, node, instance, b.0, a.0));
            changed |= self.merge_queue.buckets[top].last().copied() != last;
        }
        changed
    }

    /// Queues the mergeable nodes the window left out. False if there were none.
    fn open_merges(&mut self, limit: f32) -> bool {
        if self.skipped_merges == 0 {
            return false;
        }
        self.merge_queue.sorted = NUM_BUCKETS;
        for slot in 0..self.state.len() {
            if self.state[slot] == EXPANDED && self.expansion[slot].children == 0 {
                let pixel_scale = self.pixel_scale[slot];
                // The sweep queued those at or below the limit already.
                if bucket_index(pixel_scale) >= self.merge_ceiling && pixel_scale > limit {
                    self.merge_queue.push(bucket_index(pixel_scale), slot as u32, self.expansion[slot].generation);
                }
            }
        }
        self.merge_ceiling = NUM_BUCKETS;
        self.skipped_merges = 0;
        true
    }

    /// Queues the candidates the window left out. False if there were none.
    fn open_splits(&mut self, limit: f32) -> bool {
        if self.skipped_splits == 0 {
            return false;
        }
        self.expand_queue.sorted = NUM_BUCKETS;
        for slot in 0..self.state.len() {
            let pixel_scale = self.pixel_scale[slot];
            if self.state[slot] == CANDIDATE && pixel_scale > limit {
                let bucket = bucket_index(pixel_scale);
                if bucket < self.split_floor {
                    self.expand_queue.push(bucket, slot as u32, 0);
                }
            }
        }
        self.split_floor = 0;
        self.skipped_splits = 0;
        true
    }

    fn update(&mut self, instances: &[LodTraverseInstance], views: &[View], max_splats: usize, limit: f32, allow_trade: bool) -> bool {
        self.expand_queue.clear();
        self.merge_queue.clear();
        self.missing.clear();
        self.sweep(views, limit, !allow_trade);

        let max_steps = 4 * max_splats + 4 * self.state.len() + 1024;
        // The top candidate's parent, taken out of the merge queue while the
        // candidate looks for a less important node to trade: merging the
        // parent would drop the candidate itself.
        let mut set_aside: Option<(u32, u32)> = None;
        for _ in 0..max_steps {
            if let Some((parent, generation)) = set_aside {
                if self.peek_split().is_none_or(|slot| self.node[slot as usize].parent != parent) {
                    self.queue_merge(merge_bucket(self.pixel_scale[parent as usize], limit), parent, generation);
                    set_aside = None;
                }
            }
            // Queued nodes past a window edge may be outranked by skipped ones.
            if self.peek_merge().is_some_and(|slot| bucket_index(self.pixel_scale[slot as usize]) >= self.merge_ceiling) && self.open_merges(limit) {
                continue;
            }
            if self.peek_split().is_some_and(|slot| bucket_index(self.pixel_scale[slot as usize]) < self.split_floor) && self.open_splits(limit) {
                continue;
            }
            let merge = self.peek_merge();
            if let Some(merge) = merge {
                if self.pixel_scale[merge as usize] <= limit || self.num_splats > max_splats {
                    self.merge_queue.buckets[self.merge_queue.bottom].pop();
                    self.merge(merge, limit);
                    continue;
                }
            } else if self.num_splats > max_splats && self.open_merges(limit) {
                continue;
            }
            let Some(slot) = self.peek_split() else {
                // Skipped candidates may outrank expanded nodes after a big move.
                if self.open_splits(limit) || self.separate_limit_bucket(merge, limit) {
                    continue;
                }
                self.last_split_bucket = 0;
                self.last_merge_bucket = merge.map_or(NUM_BUCKETS, |merge| bucket_index(self.pixel_scale[merge as usize]));
                return true;
            };
            let node = self.node[slot as usize];
            let instance_index = self.instance[slot as usize] as usize;
            let pixel_scale = self.pixel_scale[slot as usize];
            let Some(pages) = Self::child_pages(&node, &instances[instance_index]) else {
                // Stays in the cut until its children's chunks arrive.
                self.expand_queue.buckets[self.expand_queue.top].pop();
                // Request its children only if they could fit, directly or by
                // trading a less important expanded node.
                let fits = self.num_splats - 1 + node.child_count as usize <= max_splats;
                let tradable = allow_trade && merge.is_some_and(|merge| self.ranks_below(merge, pixel_scale));
                if fits || tradable {
                    self.missing.push(slot);
                }
                continue;
            };
            if self.num_splats - 1 + node.child_count as usize <= max_splats {
                self.expand_queue.buckets[self.expand_queue.top].pop();
                self.split(slot, pages, instances, views, limit);
                continue;
            }
            // Trade a less important expanded node for this candidate.
            let split_bucket = bucket_index(pixel_scale);
            match merge {
                Some(merge) if allow_trade && self.ranks_below(merge, pixel_scale) => {
                    self.merge_queue.buckets[self.merge_queue.bottom].pop();
                    if merge == node.parent {
                        set_aside.get_or_insert((merge, self.expansion[merge as usize].generation));
                    } else {
                        self.merge(merge, limit);
                        // A node merged from the candidate's bucket now sits on
                        // top of it: keep the candidate first, or the node would
                        // split right back into the room it made.
                        if let [.., candidate, merged] = self.expand_queue.buckets[split_bucket].as_mut_slice() {
                            if candidate.0 == slot && merged.0 == merge {
                                std::mem::swap(candidate, merged);
                            }
                        }
                    }
                }
                None if allow_trade && split_bucket > self.merge_ceiling && self.open_merges(limit) => {}
                _ if self.separate_limit_bucket(merge, limit) => {}
                _ if self.sort_boundary() => {}
                _ => {
                    // The most important candidate does not fit, and nothing
                    // less important is left to trade: the cut keeps every
                    // node above it and none below, whatever order it took.
                    self.last_split_bucket = split_bucket;
                    self.last_merge_bucket = merge.map_or(NUM_BUCKETS, |merge| bucket_index(self.pixel_scale[merge as usize]));
                    return true;
                }
            }
        }
        false
    }

    /// Calls `emit` with the paged index of each child of an expanded node
    /// that is not expanded itself.
    #[inline(always)]
    fn emit_children(expansion: &Expansion, wide_masks: &[u64], mut emit: impl FnMut(u32)) {
        let Expansion { mask, first_child: first, pages, children, .. } = *expansion;
        let child_count = expansion.child_count as u32;
        let first_page_children = expansion.first_page_children as u32;
        if children == 0 && first_page_children == child_count {
            for index in first..first + child_count {
                emit(index);
            }
            return;
        }
        let second = ((pages[1] as u32) << PAGE_SHIFT).wrapping_sub(first_page_children);
        let paged = |child: u32| if child < first_page_children { first + child } else { second.wrapping_add(child) };
        if child_count <= 64 {
            let mut remaining = !mask & (u64::MAX >> (64 - child_count));
            while remaining != 0 {
                emit(paged(remaining.trailing_zeros()));
                remaining &= remaining - 1;
            }
        } else {
            let words = &wide_masks[mask as usize..mask as usize + child_count.div_ceil(64) as usize];
            for child in 0..child_count {
                if words[child as usize / 64] & (1u64 << (child % 64)) == 0 {
                    emit(paged(child));
                }
            }
        }
    }

    /// Writes the only instance's output with a length kept in a register:
    /// pushing would reload and store the vector's length for every splat.
    /// Ranks the pages too, and returns the smallest pixel scale expanded.
    fn emit_single<const BY_PATH: bool>(&mut self) -> f32 {
        let output = &mut self.outputs[0];
        output.reserve(self.num_splats);
        let mut len = 0usize;
        let mut min_pixel_scale = f32::INFINITY;
        for slot in 0..self.state.len() {
            if self.state[slot] != EXPANDED {
                continue;
            }
            let expansion = &self.expansion[slot];
            let pixel_scale = self.pixel_scale[slot];
            min_pixel_scale = fast_min(min_pixel_scale, pixel_scale);
            let rank = if BY_PATH {
                let path_scale = fast_min(self.ancestor_scales[slot], pixel_scale);
                if expansion.children != 0 {
                    let run = expansion.run_start as usize..expansion.run_start as usize + expansion.run_len as usize;
                    self.ancestor_scales[run].fill(path_scale);
                }
                path_scale
            } else {
                pixel_scale
            };
            for page in expansion.pages {
                let priority = &mut self.page_priority[page as usize];
                *priority = fast_max(*priority, rank);
            }
            if len + expansion.child_count as usize > output.capacity() {
                // SAFETY: the first len elements were written below.
                unsafe { output.set_len(len) };
                output.reserve(expansion.child_count as usize);
            }
            let target = output.as_mut_ptr();
            Self::emit_children(expansion, &self.wide_masks, |index| {
                // SAFETY: at most child_count elements are emitted, and the
                // capacity covers them.
                unsafe { target.add(len).write(index) };
                len += 1;
            });
        }
        // SAFETY: the first len elements were written above.
        unsafe { output.set_len(len) };
        min_pixel_scale
    }

    /// Clears the page ranks, which the output loops fill in from the final
    /// cut. Once the cut wants most of the pager's pages, an expanded node
    /// ranks the pages of its children by the smallest pixel scale on its
    /// path from the root, which is when a best-first traversal reaches it;
    /// a missing chunk ranks the same way. A page then never outranks a page
    /// holding one of its ancestors, so a full pager never evicts a page to
    /// admit one only reachable through it. Only expanded nodes hold pages,
    /// and their ancestors are expanded too. Parents precede their children:
    /// runs are appended when a node splits, and compaction keeps the order.
    /// With pages to spare nothing is evicted, and a missing chunk's parent
    /// is resident, so pages rank by the plain pixel scale, which skips
    /// passing path scales down the tree.
    fn begin_ranking(&mut self, instances: &[LodTraverseInstance]) {
        self.wanted.clear();
        self.wanted_epoch = self.wanted_epoch.wrapping_add(1);
        if self.wanted_epoch == 0 {
            for index in self.wanted_index.iter_mut() {
                index.fill((0, 0));
            }
            self.wanted_epoch = 1;
        }
        self.page_offset.clear();
        self.page_offset.push(0);
        for instance in instances {
            let pages = instance.chunk_to_page.iter().copied().filter(|&page| page != NONE).max().map_or(0, |page| page as usize + 1);
            self.page_offset.push(self.page_offset.last().unwrap() + pages);
        }
        self.page_priority.clear();
        self.page_priority.resize(*self.page_offset.last().unwrap(), f32::NEG_INFINITY);
        // `touched` still lists the previous update's chunks.
        self.rank_by_path = self.max_pages == 0 || self.touched.len() * 4 >= self.max_pages * 3;
        if !self.rank_by_path {
            return;
        }
        self.ancestor_scales.resize(self.state.len(), 0.0);
        for root in self.roots.iter() {
            if let Root::Slot(slot) = *root {
                self.ancestor_scales[slot as usize] = f32::INFINITY;
            }
        }
    }

    /// Smallest pixel scale on an expanded node's path from the root, once
    /// the output loop has passed its parent.
    #[inline(always)]
    fn path_scale(&self, slot: u32) -> f32 {
        fast_min(self.ancestor_scales[slot as usize], self.pixel_scale[slot as usize])
    }

    /// Like `path_scale`, for a candidate: its parent is expanded.
    fn candidate_path_scale(&self, slot: u32) -> f32 {
        let pixel_scale = self.pixel_scale[slot as usize];
        match self.node[slot as usize].parent {
            NONE => pixel_scale,
            parent => fast_min(self.path_scale(parent), pixel_scale),
        }
    }

    fn collect(&mut self, instances: &[LodTraverseInstance]) -> LodTraverseStats {
        self.outputs.resize_with(instances.len(), Vec::new);
        self.outputs.truncate(instances.len());
        for output in self.outputs.iter_mut() {
            output.clear();
        }

        self.begin_ranking(instances);
        let mut min_pixel_scale = f32::INFINITY;
        if let [_] = instances {
            min_pixel_scale = if self.rank_by_path { self.emit_single::<true>() } else { self.emit_single::<false>() };
        } else {
            for slot in 0..self.state.len() {
                if self.state[slot] == EXPANDED {
                    let instance_index = self.instance[slot] as usize;
                    let base = self.page_offset[instance_index];
                    let pixel_scale = self.pixel_scale[slot];
                    min_pixel_scale = fast_min(min_pixel_scale, pixel_scale);
                    let mut rank = pixel_scale;
                    if self.rank_by_path {
                        rank = self.path_scale(slot as u32);
                        let expansion = &self.expansion[slot];
                        if expansion.children != 0 {
                            let run = expansion.run_start as usize..expansion.run_start as usize + expansion.run_len as usize;
                            self.ancestor_scales[run].fill(rank);
                        }
                    }
                    for page in self.expansion[slot].pages {
                        let priority = &mut self.page_priority[base + page as usize];
                        *priority = fast_max(*priority, rank);
                    }
                    let output = &mut self.outputs[instance_index];
                    Self::emit_children(&self.expansion[slot], &self.wide_masks, |index| output.push(index));
                }
            }
        }
        for (instance_index, root) in self.roots.iter().enumerate() {
            match *root {
                Root::Leaf(paged_index) => self.outputs[instance_index].push(paged_index),
                Root::Slot(slot) if self.state[slot as usize] == CANDIDATE => {
                    self.outputs[instance_index].push(self.node[slot as usize].paged_index);
                }
                Root::Slot(_) => {}
            }
        }

        for (instance_index, instance) in instances.iter().enumerate() {
            let lod_id = instance.lod_id;
            let table = self.table_of_instance[instance_index];
            self.want(f32::INFINITY, lod_id, 0, table);
            let (start, end) = (self.page_offset[instance_index], self.page_offset[instance_index + 1]);
            for (chunk, &page) in instance.chunk_to_page.iter().enumerate() {
                if (page as usize) < end - start {
                    let priority = self.page_priority[start + page as usize];
                    if priority > f32::NEG_INFINITY {
                        self.want(priority, lod_id, chunk as u32, table);
                    }
                }
            }
        }
        let missing = std::mem::take(&mut self.missing);
        for &slot in missing.iter() {
            // A candidate merged away after asking no longer needs its children.
            if self.state[slot as usize] != CANDIDATE {
                continue;
            }
            let node = self.node[slot as usize];
            let instance_index = self.instance[slot as usize] as usize;
            let (lod_id, table) = (instances[instance_index].lod_id, self.table_of_instance[instance_index]);
            let priority = if self.rank_by_path { self.candidate_path_scale(slot) } else { self.pixel_scale[slot as usize] };
            let first_chunk = node.child_start >> PAGE_SHIFT;
            let last_chunk = (node.child_start + node.child_count as u32 - 1) >> PAGE_SHIFT;
            self.want(priority, lod_id, first_chunk, table);
            if last_chunk != first_chunk {
                self.want(priority, lod_id, last_chunk, table);
            }
        }
        self.missing = missing;
        self.wanted.sort_by(|a, b| b.priority.total_cmp(&a.priority).then(a.lod_id.cmp(&b.lod_id)).then(a.chunk.cmp(&b.chunk)));
        self.touched.clear();
        for wanted in self.wanted.iter() {
            self.chunk_marks.touch(wanted.table, wanted.chunk, &mut self.touched);
        }

        // As in the stateless traversal, the output size leaves out the
        // frontier: the candidates, which could still split.
        let total: usize = self.outputs.iter().map(Vec::len).sum();
        let output_size = total - self.num_candidates;
        LodTraverseStats {
            min_pixel_scale,
            output_size,
            frontier_size: self.num_candidates,
            leaf_count: output_size,
            finished: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lod_traverse::LodTraverser;
    use glam::Vec3A;
    use std::collections::HashSet;

    struct Tree {
        splats: Vec<LodSplat>,
        parents: Vec<u32>,
        leaves_below: Vec<u32>,
    }

    struct Random(u32);

    impl Random {
        fn next(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            (self.0 >> 8) as f32 / (1u32 << 24) as f32
        }
    }

    /// Breadth-first tree laid out like a RAD file: children of a node are
    /// contiguous. `wide` gives every 500th node 70..130 children.
    fn build_tree(num_nodes: usize, seed: u32, wide: bool) -> Tree {
        let mut random = Random(seed);
        let mut centers = vec![Vec3A::ZERO];
        let mut sizes = vec![64.0f32];
        let mut children = vec![(0u32, 0u16)];
        let mut parents = vec![u32::MAX];
        let mut next = 0usize;
        while centers.len() < num_nodes && next < centers.len() {
            let mut count = 1 + (random.next() * 4.0) as usize;
            if wide && next % 500 == 499 {
                count = 70 + (random.next() * 60.0) as usize;
            }
            let count = count.min(num_nodes - centers.len());
            if count == 0 {
                break;
            }
            let start = centers.len();
            for _ in 0..count {
                let jitter = Vec3A::new(random.next() - 0.5, random.next() - 0.5, random.next() - 0.5) * sizes[next];
                centers.push(centers[next] + jitter);
                sizes.push(sizes[next] * (0.45 + random.next() * 0.2));
                children.push((0, 0));
                parents.push(next as u32);
            }
            children[next] = (start as u32, count as u16);
            next += 1;
        }
        tree_from_splats((0..centers.len()).map(|i| LodSplat::new(centers[i], sizes[i], children[i].0, children[i].1)).collect())
    }

    /// Children must come after their parent, as in a RAD file.
    fn tree_from_splats(splats: Vec<LodSplat>) -> Tree {
        let mut parents = vec![u32::MAX; splats.len()];
        for (index, splat) in splats.iter().enumerate() {
            for child in splat.child_start..splat.child_start + splat.child_count as u32 {
                parents[child as usize] = index as u32;
            }
        }
        let mut leaves_below = vec![0u32; splats.len()];
        for index in (0..splats.len()).rev() {
            if splats[index].child_count == 0 {
                leaves_below[index] = 1;
            }
            if parents[index] != u32::MAX {
                leaves_below[parents[index] as usize] += leaves_below[index];
            }
        }
        Tree { splats, parents, leaves_below }
    }

    fn identity_pages(tree: &Tree) -> Vec<u32> {
        (0..tree.splats.len().div_ceil(65536) as u32).collect()
    }

    fn instance<'a>(tree: &'a Tree, chunk_to_page: &'a [u32], origin: Vec3A, forward: Vec3A) -> LodTraverseInstance<'a> {
        LodTraverseInstance {
            lod_id: 7,
            splats: &tree.splats,
            chunk_to_page,
            root_index: 0,
            origin,
            forward: forward.normalize(),
            lod_scale: 1.0,
            behind_foveate: 0.2,
            cone_foveate: 0.6,
            cone_dot0: (60.0f32).to_radians().cos(),
            cone_dot: (80.0f32).to_radians().cos(),
        }
    }

    /// Every selected splat is resident, none is selected with an ancestor,
    /// and together they cover each resident leaf exactly once.
    fn assert_valid_cut(tree: &Tree, chunk_to_page: &[u32], output: &[u32]) {
        let selected: HashSet<u32> = output.iter().copied().collect();
        assert_eq!(selected.len(), output.len(), "a splat was selected twice");
        let mut covered = 0u64;
        for &index in output {
            assert_ne!(chunk_to_page[(index >> 16) as usize], u32::MAX, "selected a non-resident splat");
            covered += tree.leaves_below[index as usize] as u64;
            let mut parent = tree.parents[index as usize];
            while parent != u32::MAX {
                assert!(!selected.contains(&parent), "splat {index} selected together with its ancestor {parent}");
                parent = tree.parents[parent as usize];
            }
        }
        assert_eq!(covered, tree.leaves_below[0] as u64, "the cut does not cover the tree exactly once");
    }

    fn similarity(a: &[u32], b: &[u32]) -> f64 {
        let set: HashSet<u32> = a.iter().copied().collect();
        let shared = b.iter().filter(|index| set.contains(index)).count();
        2.0 * shared as f64 / (a.len() + b.len()).max(1) as f64
    }

    fn full(instances: &[LodTraverseInstance], budget: usize, limit: f32) -> Vec<Vec<u32>> {
        let mut traverser = LodTraverser::new();
        traverser.traverse(instances, budget, limit);
        traverser.outputs.clone()
    }

    #[test]
    fn first_update_matches_the_full_traversal() {
        for wide in [false, true] {
            let tree = build_tree(400_000, 3, wide);
            let pages = identity_pages(&tree);
            let view = instance(&tree, &pages, Vec3A::new(3.0, -2.0, 5.0), Vec3A::new(-0.4, 0.2, -0.9));
            for budget in [1_000, 30_000, 120_000] {
                let mut cut = LodCut::new();
                let stats = cut.traverse(std::slice::from_ref(&view), budget, 1.0e-4);
                let output = &cut.outputs[0];
                assert!(output.len() <= budget && output.len() >= budget * 9 / 10, "budget {budget}: {}", output.len());
                assert_eq!(stats.output_size + stats.frontier_size, output.len());
                assert!(stats.min_pixel_scale.is_finite(), "a fresh cut that split reports its pixel limit");
                assert_valid_cut(&tree, &pages, output);
                let expected = full(std::slice::from_ref(&view), budget, 1.0e-4);
                let similarity = similarity(output, &expected[0]);
                // They differ in the bucket where the budget runs out, which
                // the cut orders exactly: much of a small budget's cut.
                assert!(similarity > 0.97, "wide {wide} budget {budget}: similarity {similarity}");
            }
        }
    }

    #[test]
    fn updates_follow_a_moving_camera() {
        for wide in [false, true] {
            let tree = build_tree(400_000, 11, wide);
            let pages = identity_pages(&tree);
            let mut random = Random(99);
            let mut origin = Vec3A::new(20.0, -5.0, 10.0);
            let mut forward = Vec3A::new(-1.0, 0.2, -0.4);
            let mut cut = LodCut::new();
            for step in 0..40 {
                // Mostly small moves, sometimes quick turns and jumps.
                let scale = if step % 10 == 9 { 1.0 } else { 0.08 };
                origin += Vec3A::new(random.next() - 0.5, random.next() - 0.5, random.next() - 0.5) * 30.0 * scale;
                forward = (forward + Vec3A::new(random.next() - 0.5, random.next() - 0.5, random.next() - 0.5) * 2.0 * scale).normalize();
                let view = instance(&tree, &pages, origin, forward);
                let budget = 60_000;
                cut.traverse(std::slice::from_ref(&view), budget, 2.0e-4);
                let output = cut.outputs[0].clone();
                assert!(output.len() <= budget, "step {step}: {} over budget", output.len());
                assert_valid_cut(&tree, &pages, &output);
                let expected = full(std::slice::from_ref(&view), budget, 2.0e-4);
                assert!(output.len() >= expected[0].len() * 95 / 100, "step {step}: {} vs {}", output.len(), expected[0].len());
                let similarity = similarity(&output, &expected[0]);
                // Whatever the path, the cut settles where a fresh one does.
                let mut fresh = LodCut::new();
                fresh.traverse(std::slice::from_ref(&view), budget, 2.0e-4);
                let sorted = |output: &[u32]| {
                    let mut output = output.to_vec();
                    output.sort_unstable();
                    output
                };
                assert!(sorted(&output) == sorted(&fresh.outputs[0]), "wide {wide} step {step}: differs from a fresh cut");
                // No unsplit node may outrank what the full traversal left
                // unsplit by more than the bucket width.
                let worst_unsplit = |out: &[u32]| out.iter().map(|&index| tree.splats[index as usize]).filter(|splat| splat.child_count > 0).map(|splat| view.pixel_scale(&splat)).fold(0.0f32, f32::max);
                assert!(worst_unsplit(&output) <= worst_unsplit(&expected[0]) * 1.05, "wide {wide} step {step}: left a more important node unsplit");
                // The full traversal splits each bucket in the order nodes
                // arrived in; the cut orders the one where the budget runs out.
                assert!(similarity > 0.96, "wide {wide} step {step}: similarity {similarity}");
            }
            assert_eq!(cut.rebuilds, 1, "only the first update should build from the roots");
        }
    }

    #[test]
    fn follows_budget_and_limit_changes() {
        let tree = build_tree(300_000, 5, false);
        let pages = identity_pages(&tree);
        let view = instance(&tree, &pages, Vec3A::new(3.0, -2.0, 5.0), Vec3A::new(-0.4, 0.2, -0.9));
        let mut cut = LodCut::new();
        for (budget, limit) in [(50_000, 1.0e-4), (10_000, 1.0e-4), (80_000, 1.0e-4), (80_000, 1.0e-2), (2_000, 1.0e-5), (80_000, 1.0e-5)] {
            cut.traverse(std::slice::from_ref(&view), budget, limit);
            let output = cut.outputs[0].clone();
            assert!(output.len() <= budget);
            assert_valid_cut(&tree, &pages, &output);
            if output.len() + 64 < budget {
                let unrefined = output.iter().map(|&index| tree.splats[index as usize]).filter(|splat| splat.child_count > 0 && view.pixel_scale(splat) > limit).count();
                assert_eq!(unrefined, 0, "budget {budget} limit {limit}: nodes above the limit left unsplit");
            }
            // Nodes the full traversal never reaches below a parent under the
            // limit may stay refined after the limit rises, so allow more slack.
            let expected = full(std::slice::from_ref(&view), budget, limit);
            let similarity = similarity(&output, &expected[0]);
            assert!(similarity > 0.95, "budget {budget} limit {limit}: similarity {similarity}");
        }
    }

    #[test]
    fn expands_into_chunks_as_they_arrive_and_requests_missing_ones() {
        let tree = build_tree(300_000, 7, false);
        let mut pages = identity_pages(&tree);
        for page in pages.iter_mut().skip(1) {
            *page = u32::MAX;
        }
        let mut cut = LodCut::new();
        let origin = Vec3A::new(3.0, -2.0, 5.0);
        let forward = Vec3A::new(-0.4, 0.2, -0.9);
        for chunk in 1..pages.len() {
            let view = instance(&tree, &pages, origin, forward);
            cut.traverse(std::slice::from_ref(&view), 150_000, 1.0e-5);
            let output = cut.outputs[0].clone();
            assert_valid_cut(&tree, &pages, &output);
            let expected = full(std::slice::from_ref(&view), 150_000, 1.0e-5);
            assert!(similarity(&output, &expected[0]) > 0.98);
            let wanted: HashSet<u32> = cut.touched.iter().map(|&(_, chunk)| chunk).collect();
            assert!(wanted.contains(&(chunk as u32)), "chunk {chunk} was not requested");
            for &index in output.iter() {
                assert!(wanted.contains(&(index >> 16)), "the chunk of selected splat {index} is not kept");
            }
            assert_eq!(cut.touched.first(), Some(&(7, 0)), "the root chunk comes first");
            pages[chunk] = chunk as u32;
        }
        assert_eq!(cut.rebuilds, 1);
    }

    #[test]
    fn collapses_into_evicted_pages_and_expands_into_reloaded_ones() {
        let tree = build_tree(300_000, 13, false);
        let num_chunks = tree.splats.len().div_ceil(65536);
        // Paged storage with a spare page that chunk 1 is later reloaded into.
        let mut storage = tree.splats.clone();
        storage.resize((num_chunks + 1) * 65536, LodSplat::default());
        let spare = num_chunks as u32;
        let mut pages = identity_pages(&tree);
        let to_tree = |pages: &[u32], output: &[u32]| -> Vec<u32> {
            output
                .iter()
                .map(|&index| {
                    let chunk = pages.iter().position(|&page| page == index >> 16).expect("selected a non-resident page") as u32;
                    (chunk << 16) | (index & 0xffff)
                })
                .collect()
        };
        fn paged_view<'a>(tree: &'a Tree, storage: &'a [LodSplat], pages: &'a [u32]) -> LodTraverseInstance<'a> {
            LodTraverseInstance { splats: storage, ..instance(tree, pages, Vec3A::new(3.0, -2.0, 5.0), Vec3A::new(-0.4, 0.2, -0.9)) }
        }
        let mut cut = LodCut::new();
        cut.traverse(std::slice::from_ref(&paged_view(&tree, &storage, &pages)), 100_000, 1.0e-5);
        let before = to_tree(&pages, &cut.outputs[0]);
        assert!(before.iter().any(|&index| index >> 16 == 1), "the test needs chunk 1 in the cut");

        pages[1] = u32::MAX;
        cut.invalidate_page(storage.as_ptr() as usize, 1);
        cut.traverse(std::slice::from_ref(&paged_view(&tree, &storage, &pages)), 100_000, 1.0e-5);
        let evicted = to_tree(&pages, &cut.outputs[0]);
        assert_valid_cut(&tree, &identity_pages(&tree), &evicted);
        assert!(evicted.iter().all(|&index| index >> 16 != 1));
        assert!(cut.touched.contains(&(7, 1)), "the evicted chunk is requested again");

        storage[spare as usize * 65536..(spare as usize + 1) * 65536].copy_from_slice(&tree.splats[65536..2 * 65536]);
        pages[1] = spare;
        cut.invalidate_page(storage.as_ptr() as usize, spare);
        cut.traverse(std::slice::from_ref(&paged_view(&tree, &storage, &pages)), 100_000, 1.0e-5);
        let reloaded = to_tree(&pages, &cut.outputs[0]);
        assert_valid_cut(&tree, &identity_pages(&tree), &reloaded);
        assert!(similarity(&reloaded, &before) > 0.99, "the cut expands into the reloaded chunk again");
        assert_eq!(cut.rebuilds, 1);
    }

    #[test]
    fn shares_one_budget_between_instances() {
        let tree = build_tree(300_000, 17, true);
        let pages = identity_pages(&tree);
        let mut cut = LodCut::new();
        for step in 0..10 {
            let shift = step as f32 * 0.7;
            let near = instance(&tree, &pages, Vec3A::new(3.0 + shift, -2.0, 5.0), Vec3A::new(-0.4, 0.2, -0.9));
            let mut far = instance(&tree, &pages, Vec3A::new(40.0, 10.0 - shift, 30.0), Vec3A::new(-1.0, -0.2, -0.7));
            far.lod_id = 8;
            let views = [near, far];
            cut.traverse(&views, 80_000, 1.0e-5);
            let expected = full(&views, 80_000, 1.0e-5);
            assert!(cut.outputs[0].len() + cut.outputs[1].len() <= 80_000);
            for (output, expected) in cut.outputs.iter().zip(expected.iter()) {
                assert_valid_cut(&tree, &pages, output);
                let similarity = similarity(output, expected);
                assert!(similarity > 0.97, "step {step}: similarity {similarity}");
            }
        }
        assert_eq!(cut.rebuilds, 1);
    }

    /// The view mapping of `traverse_lod_trees`, cone angles in degrees.
    fn instance_with_cones<'a>(tree: &'a Tree, chunk_to_page: &'a [u32], origin: Vec3A, forward: Vec3A, inner_fov: f32, outer_fov: f32) -> LodTraverseInstance<'a> {
        let cone_dot = |fov: f32| if fov > 0.0 { (0.5 * fov.clamp(0.0, 180.0)).to_radians().cos() } else { 1.0 };
        let cone_dot0 = cone_dot(inner_fov);
        LodTraverseInstance { cone_dot0, cone_dot: cone_dot(outer_fov).min(cone_dot0), ..instance(tree, chunk_to_page, origin, forward) }
    }

    fn assert_within_budget(outputs: &[Vec<u32>], budget: usize) {
        let total: usize = outputs.iter().map(Vec::len).sum();
        assert!(total <= budget, "{total} splats over the budget of {budget}");
    }

    #[test]
    fn trades_past_the_parent_of_the_top_candidate() {
        let leaf = |x: f32, y: f32, z: f32, size: f32| LodSplat::new(Vec3A::new(x, y, z), size, 0, 0);
        // The camera sits inside parent 1, whose center is behind it, so its
        // in-view child 3 outranks it and outranks the expanded node 2.
        let tree = tree_from_splats(vec![
            LodSplat::new(Vec3A::new(0.0, 0.0, 5.0), 100.0, 1, 2),
            LodSplat::new(Vec3A::new(0.0, 0.0, -2.0), 4.0, 3, 2),
            LodSplat::new(Vec3A::new(0.0, 0.0, 5.0), 5.0, 5, 2),
            LodSplat::new(Vec3A::new(0.0, 0.0, 1.0), 2.0, 7, 4),
            leaf(0.0, 0.0, -3.0, 1.0),
            leaf(0.5, 0.0, 5.0, 2.0),
            leaf(-0.5, 0.0, 5.0, 2.0),
            leaf(0.3, 0.3, 1.0, 0.5),
            leaf(-0.3, 0.3, 1.0, 0.5),
            leaf(0.3, -0.3, 1.0, 0.5),
            leaf(-0.3, -0.3, 1.0, 0.5),
        ]);
        let pages = identity_pages(&tree);
        let view = instance(&tree, &pages, Vec3A::ZERO, Vec3A::Z);
        let pixel_scales: Vec<f32> = [1, 2, 3].iter().map(|&index| view.pixel_scale(&tree.splats[index])).collect();
        assert!(pixel_scales[0] < pixel_scales[1] && pixel_scales[1] < pixel_scales[2], "{pixel_scales:?}");
        let budget = 6;
        let sorted = |output: &[u32]| {
            let mut output = output.to_vec();
            output.sort_unstable();
            output
        };

        let mut cut = LodCut::new();
        for _ in 0..3 {
            cut.traverse(std::slice::from_ref(&view), budget, 1.0e-3);
            assert_within_budget(&cut.outputs, budget);
            assert_valid_cut(&tree, &pages, &cut.outputs[0]);
            assert_eq!(sorted(&cut.outputs[0]), [2, 4, 7, 8, 9, 10], "node 2 is traded for node 3");
        }
        assert_eq!(cut.rebuilds, 1);
    }

    fn trade_tree() -> Tree {
        let leaf = |x: f32, y: f32, z: f32, size: f32| LodSplat::new(Vec3A::new(x, y, z), size, 0, 0);
        tree_from_splats(vec![
            LodSplat::new(Vec3A::new(0.0, 0.0, 5.0), 100.0, 1, 2),
            LodSplat::new(Vec3A::new(0.0, 0.0, -2.0), 4.0, 3, 2),
            LodSplat::new(Vec3A::new(0.0, 0.0, 5.0), 5.0, 5, 2),
            LodSplat::new(Vec3A::new(0.0, 0.0, 1.0), 2.0, 7, 4),
            leaf(0.0, 0.0, -3.0, 1.0),
            leaf(0.5, 0.0, 5.0, 2.0),
            leaf(-0.5, 0.0, 5.0, 2.0),
            leaf(0.3, 0.3, 1.0, 0.5),
            leaf(-0.3, 0.3, 1.0, 0.5),
            leaf(0.3, -0.3, 1.0, 0.5),
            leaf(-0.3, -0.3, 1.0, 0.5),
        ])
    }

    #[test]
    fn keeps_nothing_below_a_candidate_that_cannot_fit() {
        // As in the trade test, but merging node 2 frees one splat where
        // node 3 needs three. Node 2 ranks below node 3, so it stays merged:
        // keeping it would depend on whether it was split before node 3
        // became a candidate.
        let tree = trade_tree();
        let pages = identity_pages(&tree);
        let view = instance(&tree, &pages, Vec3A::ZERO, Vec3A::Z);
        let mut cut = LodCut::new();
        for _ in 0..3 {
            cut.traverse(std::slice::from_ref(&view), 5, 1.0e-3);
            assert_valid_cut(&tree, &pages, &cut.outputs[0]);
            let mut output = cut.outputs[0].clone();
            output.sort_unstable();
            assert_eq!(output, [2, 3, 4]);
        }
        assert_eq!(cut.rebuilds, 1);
    }

    #[test]
    fn keeps_a_node_merged_when_its_parent_falls_below_the_limit_during_a_failed_trade() {
        // Instance A refines node 3 inside node 1, which is behind the camera
        // and ranks below 3. Then the limit rises between them and instance
        // B's root, which never fits, outranks node 3: trading merges 3,
        // which lets 1 merge for being below the limit. The failed trade
        // leaves both merged; 3 must not split again under the merged 1.
        let tree = trade_tree();
        let pages = identity_pages(&tree);
        let leaf = |x: f32| LodSplat::new(Vec3A::new(x, 0.0, 5.0), 0.1, 0, 0);
        let mut wide = vec![LodSplat::new(Vec3A::new(0.0, 0.0, 5.0), 1.0, 1, 20)];
        wide.extend((0..20).map(|index| leaf(index as f32 * 0.01)));
        let wide = tree_from_splats(wide);
        let wide_pages = identity_pages(&wide);
        let near = instance(&tree, &pages, Vec3A::ZERO, Vec3A::Z);
        let mut far = LodTraverseInstance { lod_id: 8, lod_scale: 1.0e-3, ..instance(&wide, &wide_pages, Vec3A::ZERO, Vec3A::Z) };
        let scale = |index: usize| near.pixel_scale(&tree.splats[index]);
        assert!(scale(1) < scale(3));
        let mut cut = LodCut::new();
        cut.traverse(&[near.clone(), far.clone()], 10, 1.0e-3);
        let mut first = cut.outputs[0].clone();
        first.sort_unstable();
        assert_eq!(first, [4, 5, 6, 7, 8, 9, 10], "the test needs instance A fully refined");

        // B's root ranks between node 3 and the root, so the root is not traded.
        far.lod_scale = 50.0;
        let far_scale = far.pixel_scale(&wide.splats[0]);
        assert!(bucket_index(scale(3)) < bucket_index(far_scale) && bucket_index(far_scale) < bucket_index(scale(0)));
        let limit = (scale(1) + scale(3)) / 2.0;
        assert!(scale(2) <= limit);
        for _ in 0..2 {
            cut.traverse(&[near.clone(), far.clone()], 10, limit);
            assert_valid_cut(&tree, &pages, &cut.outputs[0]);
            assert_valid_cut(&wide, &wide_pages, &cut.outputs[1]);
            assert_within_budget(&cut.outputs, 10);
        }
    }

    #[test]
    fn requests_missing_children_only_if_they_could_fit() {
        let leaf = LodSplat::new(Vec3A::new(0.0, 0.0, 5.0), 0.1, 0, 0);
        let mut splats = vec![leaf; 2 << PAGE_SHIFT];
        splats[0] = LodSplat::new(Vec3A::new(0.0, 0.0, 5.0), 10.0, 1 << PAGE_SHIFT, 2);
        let tree = tree_from_splats(splats);
        let pages = [0, NONE];
        let view = instance(&tree, &pages, Vec3A::ZERO, Vec3A::Z);
        let mut cut = LodCut::new();
        cut.traverse(std::slice::from_ref(&view), 1, 1.0e-3);
        assert_eq!(cut.touched, [(7, 0)], "two children never fit a budget of one");
        cut.traverse(std::slice::from_ref(&view), 2, 1.0e-3);
        assert_eq!(cut.touched, [(7, 0), (7, 1)]);
    }

    #[test]
    fn requests_and_trades_for_a_more_important_branch_in_the_same_bucket() {
        // A and B are in one bucket, A slightly more important, and the
        // budget fits the children of only one. B's are resident, A's are not.
        let leaf = LodSplat::new(Vec3A::new(0.0, 0.0, -100.0), 0.1, 0, 0);
        let mut splats = vec![leaf; 2 << PAGE_SHIFT];
        let chunk1 = 1 << PAGE_SHIFT;
        splats[0] = LodSplat::new(Vec3A::new(0.0, 0.0, 10.0), 100.0, 1, 2);
        splats[1] = LodSplat::new(Vec3A::new(0.0, 0.0, 10.0), 1.01, chunk1, 3);
        splats[2] = LodSplat::new(Vec3A::new(0.0, 0.0, 10.0), 1.0, 3, 3);
        let tree = tree_from_splats(splats);
        let mut cut = LodCut::new();
        let missing = [0, NONE];
        let view = instance(&tree, &missing, Vec3A::ZERO, Vec3A::Z);
        assert_eq!(bucket_index(view.pixel_scale(&tree.splats[1])), bucket_index(view.pixel_scale(&tree.splats[2])), "the test needs one bucket");
        for _ in 0..3 {
            cut.traverse(std::slice::from_ref(&view), 4, 1.0e-3);
        }
        assert!(cut.touched.contains(&(7, 1)), "A's chunk is never requested: {:?}", cut.touched);

        let resident = [0, 1];
        let view = instance(&tree, &resident, Vec3A::ZERO, Vec3A::Z);
        let stats = cut.traverse(std::slice::from_ref(&view), 4, 1.0e-3);
        assert!(stats.finished);
        assert_valid_cut(&tree, &resident, &cut.outputs[0]);
        let mut output = cut.outputs[0].clone();
        output.sort();
        assert_eq!(output, vec![2, chunk1, chunk1 + 1, chunk1 + 2], "A's children replace B's");
    }

    #[test]
    fn settles_on_the_same_cut_whatever_order_chunks_arrive_in() {
        for wide in [false, true] {
            let tree = build_tree(400_000, 23, wide);
            let chunks = tree.splats.len().div_ceil(1 << PAGE_SHIFT) as u32;
            let (origin, forward) = (Vec3A::new(3.0, -2.0, 5.0), Vec3A::new(-0.4, 0.2, -0.9));
            let (budget, limit) = (60_000, 2.0e-4);
            let mut random = Random(5);
            let mut settled: Vec<Vec<u32>> = Vec::new();
            for _ in 0..6 {
                // The root's chunk first, then the others in a random order,
                // one per update, as a stationary camera streams them in.
                let mut order: Vec<u32> = (1..chunks).collect();
                for index in (1..order.len()).rev() {
                    order.swap(index, (random.next() * (index + 1) as f32) as usize % (index + 1));
                }
                let mut pages = vec![NONE; chunks as usize];
                pages[0] = 0;
                let mut cut = LodCut::new();
                for step in 0..order.len() + 3 {
                    cut.traverse(std::slice::from_ref(&instance(&tree, &pages, origin, forward)), budget, limit);
                    if let Some(&chunk) = order.get(step) {
                        pages[chunk as usize] = chunk;
                    }
                }
                assert_valid_cut(&tree, &pages, &cut.outputs[0]);
                let mut output = cut.outputs[0].clone();
                output.sort_unstable();
                settled.push(output);
            }
            let fresh = {
                let mut cut = LodCut::new();
                let pages = identity_pages(&tree);
                cut.traverse(std::slice::from_ref(&instance(&tree, &pages, origin, forward)), budget, limit);
                let mut output = cut.outputs[0].clone();
                output.sort_unstable();
                output
            };
            for (index, output) in settled.iter().enumerate() {
                let differing = output.iter().filter(|index| fresh.binary_search(index).is_err()).count();
                assert!(differing == 0 && output.len() == fresh.len(), "wide {wide} order {index}: {differing} of {} splats differ from a fresh cut of {}", output.len(), fresh.len());
            }
        }
    }

    #[test]
    fn merges_a_node_below_the_limit_that_shares_its_bucket_with_one_above() {
        // A and B are in one bucket, B queued after A, and the limit falls
        // between them once it rises: A must merge although B stays.
        let leaf = LodSplat::new(Vec3A::new(0.0, 0.0, 10.0), 0.1, 0, 0);
        let mut splats = vec![leaf; 7];
        splats[0] = LodSplat::new(Vec3A::new(0.0, 0.0, 10.0), 100.0, 1, 2);
        splats[1] = LodSplat::new(Vec3A::new(0.0, 0.0, 10.0), 1.0, 3, 2);
        splats[2] = LodSplat::new(Vec3A::new(0.0, 0.0, 10.0), 1.01, 5, 2);
        let tree = tree_from_splats(splats);
        let pages = [0];
        let view = instance(&tree, &pages, Vec3A::ZERO, Vec3A::Z);
        let (a, b) = (view.pixel_scale(&tree.splats[1]), view.pixel_scale(&tree.splats[2]));
        let limit = 0.5 * (a + b);
        assert!(a < limit && limit < b);
        assert_eq!(bucket_index(a), bucket_index(b), "the test needs one bucket");
        let mut cut = LodCut::new();
        cut.traverse(std::slice::from_ref(&view), 100, a * 0.5);
        assert_eq!(cut.outputs[0].len(), 4, "both A and B start expanded");
        let stats = cut.traverse(std::slice::from_ref(&view), 100, limit);
        assert!(stats.finished);
        assert_valid_cut(&tree, &pages, &cut.outputs[0]);
        let mut output = cut.outputs[0].clone();
        output.sort();
        assert_eq!(output, vec![1, 5, 6], "A merges, B stays expanded");
    }

    #[test]
    fn keeps_the_cut_of_a_tree_with_its_own_pages_when_another_storage_changes() {
        let tree = build_tree(300_000, 41, false);
        let pages = identity_pages(&tree);
        let view = instance(&tree, &pages, Vec3A::new(3.0, -2.0, 5.0), Vec3A::new(-0.4, 0.2, -0.9));
        let mut cut = LodCut::new();
        cut.traverse(std::slice::from_ref(&view), 100_000, 1.0e-5);
        // The root's children are in page 0; a merge or split bumps its generation.
        let root_generation = |cut: &LodCut| match cut.roots[0] {
            Root::Slot(slot) => cut.expansion[slot as usize].generation,
            Root::Leaf(_) => unreachable!(),
        };
        let generation = root_generation(&cut);
        let other_storage = vec![LodSplat::default(); 1];
        cut.invalidate_page(other_storage.as_ptr() as usize, 0);
        cut.traverse(std::slice::from_ref(&view), 100_000, 1.0e-5);
        assert_eq!(root_generation(&cut), generation, "another storage's page 0 changed nothing here");
        cut.invalidate_page(tree.splats.as_ptr() as usize, 0);
        cut.traverse(std::slice::from_ref(&view), 100_000, 1.0e-5);
        assert!(root_generation(&cut) > generation, "its own page 0 collapses the root");
        assert_valid_cut(&tree, &pages, &cut.outputs[0]);
    }

    /// Root in chunk 0 with two children in chunk 1; child A is in view near
    /// the camera, so it outranks the root, and its children are in chunk 2.
    fn chunked_tree() -> Tree {
        let leaf = |z: f32| LodSplat::new(Vec3A::new(0.0, 0.0, z), 0.1, 0, 0);
        let mut splats: Vec<LodSplat> = (0..3 << PAGE_SHIFT).map(|_| leaf(-100.0)).collect();
        let chunk1 = 1 << PAGE_SHIFT;
        let chunk2 = 2 << PAGE_SHIFT;
        splats[0] = LodSplat::new(Vec3A::new(0.0, 0.0, 50.0), 100.0, chunk1, 2);
        splats[chunk1 as usize] = LodSplat::new(Vec3A::new(0.0, 0.0, 1.0), 5.0, chunk2, 2);
        splats[chunk1 as usize + 1] = LodSplat::new(Vec3A::new(0.0, 0.0, 90.0), 1.0, chunk2 + 2, 2);
        tree_from_splats(splats)
    }

    #[test]
    fn ranks_a_page_above_the_pages_below_it() {
        let tree = chunked_tree();
        let pages = [0, 1, NONE];
        let view = instance(&tree, &pages, Vec3A::ZERO, Vec3A::Z);
        let chunk1 = 1 << PAGE_SHIFT;
        assert!(view.pixel_scale(&tree.splats[chunk1 as usize]) > view.pixel_scale(&tree.splats[0]));
        let mut cut = LodCut::new();
        cut.traverse(std::slice::from_ref(&view), 100, 1.0e-3);
        let position = |cut: &LodCut, chunk: u32| cut.touched.iter().position(|&entry| entry == (7, chunk)).unwrap();
        assert!(position(&cut, 1) < position(&cut, 2), "chunk 1 leads to chunk 2: {:?}", cut.touched);

        // Once chunk 2 is resident, a full pager must still keep chunk 1 first.
        let pages = [0, 1, 2];
        let view = instance(&tree, &pages, Vec3A::ZERO, Vec3A::Z);
        cut.traverse(std::slice::from_ref(&view), 100, 1.0e-3);
        assert!(cut.outputs[0].iter().any(|&index| index >> PAGE_SHIFT == 2), "the test needs chunk 2 in the cut");
        assert!(position(&cut, 1) < position(&cut, 2), "resident chunk 2 outranks chunk 1: {:?}", cut.touched);
    }

    #[test]
    fn ranks_a_page_by_its_own_path_when_another_branch_shares_its_parent_page() {
        // The root's first child reaches chunk 2 directly and ranks it high.
        // Its second child, far away, reaches chunk 3 only via 1 and 2.
        let leaf = LodSplat::new(Vec3A::new(0.0, 0.0, -100.0), 0.1, 0, 0);
        let mut splats = vec![leaf; 4 << PAGE_SHIFT];
        let (chunk1, chunk2, chunk3) = (1 << PAGE_SHIFT, 2 << PAGE_SHIFT, 3 << PAGE_SHIFT);
        splats[0] = LodSplat::new(Vec3A::new(0.0, 0.0, 50.0), 1000.0, 1, 2);
        splats[1] = LodSplat::new(Vec3A::new(0.0, 0.0, 10.0), 10.0, chunk2, 2);
        splats[2] = LodSplat::new(Vec3A::new(0.0, 0.0, 100.0), 1.0, chunk1, 2);
        splats[chunk1 as usize] = LodSplat::new(Vec3A::new(0.0, 0.0, 2.0), 10.0, chunk2 + 2, 2);
        splats[chunk2 as usize + 2] = LodSplat::new(Vec3A::new(0.0, 0.0, 2.0), 10.0, chunk3, 2);
        let tree = tree_from_splats(splats);
        let position = |cut: &LodCut, chunk: u32| cut.touched.iter().position(|&entry| entry == (7, chunk)).unwrap();
        let mut cut = LodCut::new();
        for pages in [[0, 1, 2, NONE], [0, 1, 2, 3]] {
            let view = instance(&tree, &pages, Vec3A::ZERO, Vec3A::Z);
            cut.traverse(std::slice::from_ref(&view), 100, 1.0e-3);
            assert!(position(&cut, 1) < position(&cut, 3), "chunk 3 outranks chunk 1, which leads to it: {:?}", cut.touched);
        }
    }

    #[test]
    fn ranks_by_path_when_a_hidden_layer_returns_to_its_resident_pages() {
        // The layout of the test above, in a pager of four pages. While
        // hidden, the layer wants no pages but keeps them.
        let leaf = LodSplat::new(Vec3A::new(0.0, 0.0, -100.0), 0.1, 0, 0);
        let mut splats = vec![leaf; 4 << PAGE_SHIFT];
        let (chunk1, chunk2, chunk3) = (1 << PAGE_SHIFT, 2 << PAGE_SHIFT, 3 << PAGE_SHIFT);
        splats[0] = LodSplat::new(Vec3A::new(0.0, 0.0, 50.0), 1000.0, 1, 2);
        splats[1] = LodSplat::new(Vec3A::new(0.0, 0.0, 10.0), 10.0, chunk2, 2);
        splats[2] = LodSplat::new(Vec3A::new(0.0, 0.0, 100.0), 1.0, chunk1, 2);
        splats[chunk1 as usize] = LodSplat::new(Vec3A::new(0.0, 0.0, 2.0), 10.0, chunk2 + 2, 2);
        splats[chunk2 as usize + 2] = LodSplat::new(Vec3A::new(0.0, 0.0, 2.0), 10.0, chunk3, 2);
        let tree = tree_from_splats(splats);
        let position = |cut: &LodCut, chunk: u32| cut.touched.iter().position(|&entry| entry == (7, chunk)).unwrap();
        let pages = [0, 1, 2, 3];
        let view = instance(&tree, &pages, Vec3A::ZERO, Vec3A::Z);
        let mut cut = LodCut::new();
        cut.max_pages = 4;
        cut.traverse(std::slice::from_ref(&view), 100, 1.0e-3);
        assert!(position(&cut, 1) < position(&cut, 3), "a new cut wanting most pages ranks by path: {:?}", cut.touched);
        cut.traverse(&[], 100, 1.0e-3);
        assert!(cut.touched.is_empty());
        cut.traverse(std::slice::from_ref(&view), 100, 1.0e-3);
        assert!(position(&cut, 1) < position(&cut, 3), "chunk 3 outranks chunk 1 after showing the layer again: {:?}", cut.touched);
    }

    #[test]
    fn stops_wanting_the_pages_of_a_cut_that_collapsed() {
        let tree = chunked_tree();
        let pages = [0, 1, 2];
        let view = instance(&tree, &pages, Vec3A::ZERO, Vec3A::Z);
        let mut cut = LodCut::new();
        cut.traverse(std::slice::from_ref(&view), 100, 1.0e-3);
        assert!(cut.touched.len() == 3, "the test needs all chunks in use: {:?}", cut.touched);
        cut.traverse(std::slice::from_ref(&view), 1, 1.0e-3);
        assert_eq!(cut.outputs[0], vec![0]);
        assert_eq!(cut.touched, vec![(7, 0)]);
    }

    #[test]
    fn ranks_pages_of_each_instance_separately() {
        // The packed tree expands into its own page 1. The paged tree has an
        // unused chunk in pager page 1, which must not inherit that rank.
        let packed_tree = chunked_tree();
        let packed_pages = [0, 1, 2];
        let paged_tree = trade_tree();
        let mut paged_splats = paged_tree.splats.clone();
        paged_splats.resize(2 << PAGE_SHIFT, LodSplat::new(Vec3A::ZERO, 0.1, 0, 0));
        let paged_pages = [0, NONE, NONE, NONE, NONE, 1];
        let mut paged = instance(&paged_tree, &paged_pages, Vec3A::ZERO, Vec3A::Z);
        paged.splats = &paged_splats;
        let mut packed = instance(&packed_tree, &packed_pages, Vec3A::ZERO, Vec3A::Z);
        packed.lod_id = 8;
        let mut cut = LodCut::new();
        cut.traverse(&[paged, packed], 100, 1.0e-3);
        assert!(cut.touched.contains(&(8, 1)));
        assert!(!cut.touched.contains(&(7, 5)), "{:?}", cut.touched);
    }

    #[test]
    fn compacts_released_slots_and_stays_valid() {
        let tree = build_tree(400_000, 19, true);
        let pages = identity_pages(&tree);
        let mut cut = LodCut::new();
        let view = instance(&tree, &pages, Vec3A::new(3.0, -2.0, 5.0), Vec3A::new(-0.4, 0.2, -0.9));
        cut.traverse(std::slice::from_ref(&view), 400_000, 1.0e-7);
        cut.traverse(std::slice::from_ref(&view), 2_000, 1.0e-7);
        let slots = cut.state.len();
        assert!(cut.released >= 1 << 16 && cut.released * 4 >= slots, "the test needs enough released slots: {} of {slots}", cut.released);

        let mut origin = Vec3A::new(3.0, -2.0, 5.0);
        for (step, budget) in [50_000, 50_000, 120_000, 5_000, 80_000].into_iter().enumerate() {
            origin += Vec3A::new(0.6, -0.3, 0.4);
            let view = instance(&tree, &pages, origin, Vec3A::new(-0.4, 0.2, -0.9));
            cut.traverse(std::slice::from_ref(&view), budget, 1.0e-5);
            if step == 0 {
                assert!(cut.state.len() < slots / 2, "released slots were not compacted: {} of {slots}", cut.state.len());
            }
            assert_within_budget(&cut.outputs, budget);
            assert_valid_cut(&tree, &pages, &cut.outputs[0]);
            let expected = full(std::slice::from_ref(&view), budget, 1.0e-5);
            let similarity = similarity(&cut.outputs[0], &expected[0]);
            assert!(similarity > 0.97, "step {step}: similarity {similarity}");
        }
        assert_eq!(cut.rebuilds, 1);
    }

    #[test]
    fn continues_an_update_that_does_not_settle() {
        // Splitting a single-child node keeps the splat count, so a long chain
        // needs more steps than a budget of one allows.
        let length = 3_000u32;
        let tree = tree_from_splats((0..length).map(|index| LodSplat::new(Vec3A::new(0.0, 0.0, 5.0), 1.0, index + 1, (index + 1 < length) as u16)).collect());
        let pages = identity_pages(&tree);
        let view = instance(&tree, &pages, Vec3A::ZERO, Vec3A::Z);
        let mut cut = LodCut::new();

        let stats = cut.traverse(std::slice::from_ref(&view), 1, 1.0e-3);
        assert!(!stats.finished, "the caller learns that the cut needs another update");
        assert_eq!(cut.rebuilds, 1, "a fresh cut only splits, so it needs no fallback");
        assert_within_budget(&cut.outputs, 1);
        assert_valid_cut(&tree, &pages, &cut.outputs[0]);
        assert!(cut.outputs[0][0] < length - 1, "the test needs the rebuild to stop early");

        cut.traverse(std::slice::from_ref(&view), 1, 1.0e-3);
        assert_eq!(cut.rebuilds, 1, "the next update continues from the partial cut");
        assert_valid_cut(&tree, &pages, &cut.outputs[0]);
        assert_eq!(cut.outputs[0], full(std::slice::from_ref(&view), 1, 1.0e-3)[0]);
    }

    #[test]
    fn keeps_the_progress_of_updates_that_do_not_settle() {
        let length = 10_000u32;
        let tree = tree_from_splats((0..length).map(|index| LodSplat::new(Vec3A::new(0.0, 0.0, 5.0), 1.0, index + 1, (index + 1 < length) as u16)).collect());
        let pages = identity_pages(&tree);
        let view = instance(&tree, &pages, Vec3A::ZERO, Vec3A::Z);
        let mut cut = LodCut::new();
        let mut reached = Vec::new();
        for _ in 0..10 {
            let stats = cut.traverse(std::slice::from_ref(&view), 1, 1.0e-3);
            reached.push(cut.outputs[0][0]);
            if stats.finished {
                break;
            }
        }
        assert_eq!(*reached.last().unwrap(), length - 1, "each update should continue from the last: {reached:?}");
    }

    #[test]
    fn follows_changes_to_the_instance_set() {
        let first = build_tree(150_000, 21, false);
        let second = build_tree(100_000, 23, true);
        let single_leaf = tree_from_splats(vec![LodSplat::new(Vec3A::new(1.0, 0.0, 0.0), 2.0, 0, 0)]);
        let (first_pages, second_pages, leaf_pages) = (identity_pages(&first), identity_pages(&second), identity_pages(&single_leaf));
        let origin = Vec3A::new(3.0, -2.0, 5.0);
        let forward = Vec3A::new(-0.4, 0.2, -0.9);
        let trees = [&first, &second, &single_leaf];
        let views = [
            instance(&first, &first_pages, origin, forward),
            LodTraverseInstance { lod_id: 8, ..instance(&second, &second_pages, origin, forward) },
            LodTraverseInstance { lod_id: 9, ..instance(&single_leaf, &leaf_pages, origin, forward) },
        ];
        let budget = 60_000;
        let mut cut = LodCut::new();
        for (set, members) in [&[0usize][..], &[0, 1], &[1, 0], &[0, 2], &[2], &[1, 2, 0], &[0]].into_iter().enumerate() {
            let instances: Vec<LodTraverseInstance> = members.iter().map(|&member| views[member].clone()).collect();
            for _ in 0..2 {
                cut.traverse(&instances, budget, 1.0e-5);
                assert_eq!(cut.outputs.len(), members.len());
                assert_within_budget(&cut.outputs, budget);
                let expected = full(&instances, budget, 1.0e-5);
                for (index, &member) in members.iter().enumerate() {
                    let pages = [&first_pages, &second_pages, &leaf_pages][member];
                    assert_valid_cut(trees[member], pages, &cut.outputs[index]);
                    let similarity = similarity(&cut.outputs[index], &expected[index]);
                    assert!(similarity > 0.97, "set {set} instance {member}: similarity {similarity}");
                }
            }
            assert_eq!(cut.rebuilds, set as u32 + 1, "set {set}: a changed instance set rebuilds once");
            let lod_ids: HashSet<u32> = cut.touched.iter().map(|&(lod_id, _)| lod_id).collect();
            let expected_lod_ids: HashSet<u32> = members.iter().map(|&member| views[member].lod_id).collect();
            assert_eq!(lod_ids, expected_lod_ids, "set {set}: chunks are requested for the current instances only");
        }
    }

    #[test]
    fn vectorized_pixel_scale_matches_the_reference() {
        let tree = build_tree(20_000, 29, false);
        let pages = identity_pages(&tree);
        let node_center = tree.splats[123].center();
        let mut nodes: Vec<LodSplat> = tree.splats.clone();
        nodes.push(LodSplat::new(Vec3A::new(0.5, 0.25, -1.0), 0.0, 0, 0));
        let cones = [(120.0, 160.0), (0.0, 0.0), (0.0, 120.0), (60.0, 180.0), (180.0, 180.0), (180.0, 0.0)];
        let poses = [
            (Vec3A::new(3.0, -2.0, 5.0), Vec3A::new(-0.4, 0.2, -0.9)),
            (Vec3A::ZERO, Vec3A::Z),
            (node_center, Vec3A::new(0.3, -1.0, 0.2)),
        ];
        let mut boundary_differences = 0usize;
        for (inner_fov, outer_fov) in cones {
            for (origin, forward) in poses {
                let reference = instance_with_cones(&tree, &pages, origin, forward, inner_fov, outer_fov);
                let view = View::new(&reference);
                // On the axis and at the camera, f32 arithmetic is exact, so the
                // reference's thresholds must hold exactly.
                let on_axis = LodSplat::new(origin + reference.forward * 4.0, 2.0, 0, 0);
                let at_camera = LodSplat::new(origin, 2.0, 0, 0);
                for splat in nodes.iter().chain([&on_axis, &at_camera]) {
                    let expected = reference.pixel_scale(splat);
                    let actual = view.pixel_scale(geometry_of(splat));
                    if (actual - expected).abs() <= 1.0e-5 * expected.abs() {
                        continue;
                    }
                    let exact = splat.center() == origin || (splat.center() - origin).normalize() == reference.forward;
                    let delta = splat.center() - origin;
                    let dot = delta.dot(reference.forward) / delta.length();
                    let near_threshold = [0.0, reference.cone_dot, reference.cone_dot0].iter().any(|threshold| (dot - threshold).abs() < 1.0e-5);
                    assert!(near_threshold && !exact, "cones {inner_fov}/{outer_fov} origin {origin}: {actual} != {expected} at dot {dot}");
                    boundary_differences += 1;
                }
            }
        }
        assert!(boundary_differences <= 10, "{boundary_differences} differences at cone boundaries");
    }

    #[test]
    fn degenerate_views_give_valid_cuts() {
        let tree = build_tree(200_000, 31, true);
        let pages = identity_pages(&tree);
        let root_center = tree.splats[0].center();
        let budget = 40_000;
        for (inner_fov, outer_fov) in [(0.0, 0.0), (180.0, 180.0), (180.0, 0.0)] {
            for origin in [root_center, root_center + Vec3A::new(2.0, 1.0, -3.0)] {
                let mut cut = LodCut::new();
                for _ in 0..2 {
                    let view = instance_with_cones(&tree, &pages, origin, Vec3A::new(-0.4, 0.2, -0.9), inner_fov, outer_fov);
                    cut.traverse(std::slice::from_ref(&view), budget, 1.0e-5);
                    assert_within_budget(&cut.outputs, budget);
                    assert_valid_cut(&tree, &pages, &cut.outputs[0]);
                    let expected = full(std::slice::from_ref(&view), budget, 1.0e-5);
                    let similarity = similarity(&cut.outputs[0], &expected[0]);
                    assert!(similarity > 0.97, "cones {inner_fov}/{outer_fov} origin {origin}: similarity {similarity}");
                }
            }
        }
    }

    #[test]
    fn keeps_only_invalidations_of_pages_the_cut_expands_into() {
        let tree = build_tree(300_000, 37, false);
        let pages = identity_pages(&tree);
        let view = instance(&tree, &pages, Vec3A::new(3.0, -2.0, 5.0), Vec3A::new(-0.4, 0.2, -0.9));
        let mut cut = LodCut::new();
        for page in 0..8 {
            cut.invalidate_page(tree.splats.as_ptr() as usize, page);
        }
        assert!(cut.invalidated_pages.is_empty(), "nothing to collapse before the first update");
        cut.traverse(std::slice::from_ref(&view), 100_000, 1.0e-5);
        let used_pages = cut.page_refs.iter().filter(|&&refs| refs > 0).count();
        assert!(used_pages > 1, "the test needs a cut that spans pages");
        for _ in 0..1_000 {
            for page in 0..(pages.len() as u32 + 8) {
                cut.invalidate_page(tree.splats.as_ptr() as usize, page);
            }
        }
        assert_eq!(cut.invalidated_pages.len(), used_pages);
        cut.traverse(std::slice::from_ref(&view), 100_000, 1.0e-5);
        assert_within_budget(&cut.outputs, 100_000);
        assert_valid_cut(&tree, &pages, &cut.outputs[0]);
        assert!(cut.invalidated_pages.is_empty());
    }
}
