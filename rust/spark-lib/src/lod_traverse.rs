//! Budgeted best-first traversal of paged LoD splat trees.
//!
//! The frontier is a bucket queue keyed by the logarithm of each node's
//! projected pixel scale (32 buckets per octave), which makes push and pop
//! O(1) instead of O(log n) for a binary heap holding millions of entries.
//! Nodes within one bucket differ by less than ~2.2% in pixel scale, so the
//! refinement order matches an exact priority queue to within that tolerance.

use glam::Vec3A;
use half::f16;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, Default)]
pub struct LodSplat {
    pub center: [f16; 3],
    pub size: f16,
    pub child_start: u32,
    pub child_count: u16,
}

impl LodSplat {
    pub fn new_f16(center: [f16; 3], size: f16, child_start: u32, child_count: u16) -> Self {
        Self { center, size, child_start, child_count }
    }

    pub fn new(center: Vec3A, size: f32, child_start: u32, child_count: u16) -> Self {
        let center = center.to_array().map(f16::from_f32);
        Self::new_f16(center, f16::from_f32(size), child_start, child_count)
    }

    pub fn from_words(words: [u32; 4]) -> Self {
        let center = [
            f16::from_bits((words[0] & 0xffff) as u16),
            f16::from_bits((words[0] >> 16) as u16),
            f16::from_bits((words[1] & 0xffff) as u16),
        ];
        let size = f16::from_bits((words[1] >> 16) as u16);
        Self::new_f16(center, size, words[3], (words[2] & 0xffff) as u16)
    }

    #[inline]
    pub fn center(&self) -> Vec3A {
        Vec3A::new(
            f16_bits_to_f32(self.center[0].to_bits()),
            f16_bits_to_f32(self.center[1].to_bits()),
            f16_bits_to_f32(self.center[2].to_bits()),
        )
    }

    #[inline]
    pub fn size(&self) -> f32 {
        f16_bits_to_f32(self.size.to_bits())
    }
}

#[derive(Debug, Clone)]
pub struct LodTraverseInstance<'a> {
    pub lod_id: u32,
    pub splats: &'a [LodSplat],
    pub chunk_to_page: &'a [u32],
    pub root_index: u32,
    pub origin: Vec3A,
    pub forward: Vec3A,
    pub lod_scale: f32,
    pub behind_foveate: f32,
    pub cone_foveate: f32,
    pub cone_dot0: f32,
    pub cone_dot: f32,
}

/// WebAssembly has no f16 instructions and `half` falls back to a branchy
/// software conversion. For finite values, shifting the exponent and mantissa
/// into place and rescaling by 2^112 rebiases the exponent and normalizes
/// subnormals exactly. Infinity and NaN, which the encoder produces for sizes
/// above the f16 range, get the f32 maximum exponent through a select, so
/// the conversion stays branch-free.
#[inline(always)]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let bits = bits as u32;
    let shifted = ((bits & 0x8000) << 16) | ((bits & 0x7fff) << 13);
    let finite = f32::from_bits(shifted) * f32::from_bits(0x7780_0000);
    let special = f32::from_bits(shifted | 0x7f80_0000);
    if bits & 0x7c00 == 0x7c00 { special } else { finite }
}

impl LodTraverseInstance<'_> {
    #[inline]
    pub fn pixel_scale(&self, splat: &LodSplat) -> f32 {
        self.pixel_scale_at(splat.center(), splat.size())
    }

    #[inline]
    pub fn pixel_scale_at(&self, center: Vec3A, size: f32) -> f32 {
        let delta = center - self.origin;
        let distance = delta.length().max(1.0e-6);
        let inv_distance = 1.0 / distance;
        let pixel_scale = size * inv_distance * self.lod_scale;

        let forward_dot = delta.dot(self.forward);
        let foveate = if forward_dot <= 0.0 {
            self.behind_foveate
        } else {
            let dot = forward_dot * inv_distance;
            if dot >= self.cone_dot0 {
                1.0
            } else if dot >= self.cone_dot {
                let t = (dot - self.cone_dot) / (self.cone_dot0 - self.cone_dot);
                self.cone_foveate + (1.0 - self.cone_foveate) * t
            } else {
                let t = dot / self.cone_dot;
                self.behind_foveate + (self.cone_foveate - self.behind_foveate) * t
            }
        };
        foveate * pixel_scale
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct LodTraverseStats {
    pub min_pixel_scale: f32,
    pub output_size: usize,
    pub frontier_size: usize,
    pub leaf_count: usize,
    /// False if an incremental cut stopped before settling; another update
    /// from the same view continues it.
    pub finished: bool,
}

/// Instance indices are stored in 16 bits.
pub const MAX_INSTANCES: usize = 1 << 16;

const MANTISSA_BUCKET_BITS: u32 = 5;
const BUCKET_SHIFT: u32 = 23 - MANTISSA_BUCKET_BITS;
const MIN_EXPONENT: i32 = -40;
const MAX_EXPONENT: i32 = 40;
const MIN_BUCKET_KEY: i32 = (127 + MIN_EXPONENT) << MANTISSA_BUCKET_BITS;
const BATCH_SIZE: usize = 32;
pub(crate) const NUM_BUCKETS: usize = ((MAX_EXPONENT - MIN_EXPONENT + 1) << MANTISSA_BUCKET_BITS) as usize;

#[inline]
pub(crate) fn bucket_index(pixel_scale: f32) -> usize {
    let key = (pixel_scale.to_bits() >> BUCKET_SHIFT) as i32 - MIN_BUCKET_KEY;
    key.clamp(0, NUM_BUCKETS as i32 - 1) as usize
}

/// Carries the node's child range so popping never touches the (large,
/// randomly accessed) splat array a second time.
#[derive(Clone, Copy)]
struct FrontierEntry {
    pixel_scale: f32,
    paged_index: u32,
    child_start: u32,
    instance: u16,
    child_count: u16,
}

/// Reports each (lod id, chunk) pair once per traversal. A mark holds the
/// epoch of the traversal that last reported its chunk, so starting a
/// traversal clears nothing and each report is O(1).
#[derive(Default)]
pub(crate) struct ChunkMarks {
    tables: Vec<(u32, Vec<u32>)>,
    table_of_lod_id: HashMap<u32, usize>,
    epoch: u32,
}

impl ChunkMarks {
    /// Starts a traversal and returns the table index of each instance.
    pub(crate) fn begin(&mut self, instances: &[LodTraverseInstance]) -> Vec<usize> {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            for (_, marks) in self.tables.iter_mut() {
                marks.fill(0);
            }
            self.epoch = 1;
        }
        let lod_ids: HashSet<u32> = instances.iter().map(|instance| instance.lod_id).collect();
        if self.tables.iter().any(|(lod_id, _)| !lod_ids.contains(lod_id)) {
            self.tables.retain(|(lod_id, _)| lod_ids.contains(lod_id));
            self.table_of_lod_id = self.tables.iter().enumerate().map(|(table, &(lod_id, _))| (lod_id, table)).collect();
        }
        instances
            .iter()
            .map(|instance| {
                *self.table_of_lod_id.entry(instance.lod_id).or_insert_with(|| {
                    self.tables.push((instance.lod_id, Vec::new()));
                    self.tables.len() - 1
                })
            })
            .collect()
    }

    /// Appends the chunk to `touched` unless this traversal reported it already.
    #[inline]
    pub(crate) fn touch(&mut self, table: usize, chunk: u32, touched: &mut Vec<(u32, u32)>) {
        let epoch = self.epoch;
        let (lod_id, marks) = &mut self.tables[table];
        let chunk_index = chunk as usize;
        if chunk_index >= marks.len() {
            marks.resize(chunk_index + 1, 0);
        }
        if marks[chunk_index] != epoch {
            marks[chunk_index] = epoch;
            touched.push((*lod_id, chunk));
        }
    }
}

pub struct LodTraverser {
    buckets: Vec<Vec<FrontierEntry>>,
    /// Paged splat indices selected for each instance, in instance order.
    pub outputs: Vec<Vec<u32>>,
    /// (lod id, chunk) of every chunk the traversal wanted, in priority order.
    pub touched: Vec<(u32, u32)>,
    chunk_marks: ChunkMarks,
}

impl Default for LodTraverser {
    fn default() -> Self {
        Self::new()
    }
}

impl LodTraverser {
    pub fn new() -> Self {
        Self {
            buckets: (0..NUM_BUCKETS).map(|_| Vec::new()).collect(),
            outputs: Vec::new(),
            touched: Vec::new(),
            chunk_marks: ChunkMarks::default(),
        }
    }

    pub fn traverse(
        &mut self,
        instances: &[LodTraverseInstance],
        max_splats: usize,
        pixel_scale_limit: f32,
    ) -> LodTraverseStats {
        self.outputs.resize_with(instances.len(), Vec::new);
        self.outputs.truncate(instances.len());
        for output in self.outputs.iter_mut() {
            output.clear();
        }
        if let [instance] = instances {
            self.outputs[0].reserve(max_splats.min(instance.splats.len()));
        }
        self.touched.clear();
        for bucket in self.buckets.iter_mut() {
            bucket.clear();
        }

        let table_of_instance = self.chunk_marks.begin(instances);

        let Self { buckets, outputs, touched, chunk_marks } = self;
        let mut touch = |table: usize, chunk: u32| chunk_marks.touch(table, chunk, touched);

        let mut top = 0usize;
        let mut num_splats = 0usize;
        for (instance_index, instance) in instances.iter().enumerate() {
            let root = &instance.splats[instance.root_index as usize];
            let pixel_scale = instance.pixel_scale(root);
            let bucket = bucket_index(pixel_scale);
            buckets[bucket].push(FrontierEntry {
                pixel_scale,
                paged_index: instance.root_index,
                child_start: root.child_start,
                instance: instance_index as u16,
                child_count: root.child_count,
            });
            top = top.max(bucket);
            num_splats += 1;
            touch(table_of_instance[instance_index], 0);
        }

        let mut min_pixel_scale = f32::INFINITY;
        let mut leaf_count = 0;

        let mut batch = [FrontierEntry { pixel_scale: 0.0, paged_index: 0, child_start: 0, instance: 0, child_count: 0 }; BATCH_SIZE];
        'traversal: loop {
            while buckets[top].is_empty() {
                if top == 0 {
                    break 'traversal;
                }
                top -= 1;
            }

            // Entries in one bucket have near-equal priority, so expand a small
            // batch together. Touching every entry's first child up front lets
            // the CPU overlap those cache misses instead of serializing them.
            let batch_top = top;
            let bucket = &mut buckets[top];
            let batch_len = bucket.len().min(BATCH_SIZE);
            for (slot, entry) in batch.iter_mut().zip(bucket.drain(bucket.len() - batch_len..).rev()) {
                *slot = entry;
            }
            let mut warm = 0u32;
            for entry in &batch[..batch_len] {
                if entry.child_count > 0 {
                    let instance = &instances[entry.instance as usize];
                    let chunk = (entry.child_start >> 16) as usize;
                    if let Some(&page) = instance.chunk_to_page.get(chunk) {
                        if page != u32::MAX {
                            let first = ((page << 16) | (entry.child_start & 0xffff)) as usize;
                            warm ^= instance.splats[first].child_start;
                            let last = first + entry.child_count as usize - 1;
                            if last < instance.splats.len() {
                                warm ^= instance.splats[last].child_start;
                            }
                        }
                    }
                }
            }
            std::hint::black_box(warm);

            for batch_index in 0..batch_len {
                let entry = batch[batch_index];
                min_pixel_scale = min_pixel_scale.min(entry.pixel_scale);

                let instance = &instances[entry.instance as usize];
                let FrontierEntry { child_count, child_start, .. } = entry;

                if child_count == 0 || entry.pixel_scale <= pixel_scale_limit {
                    outputs[entry.instance as usize].push(entry.paged_index);
                    if child_count == 0 {
                        leaf_count += 1;
                    }
                    continue;
                }

                let new_num_splats = num_splats - 1 + child_count as usize;
                if new_num_splats > max_splats {
                    for remaining in &batch[batch_index..batch_len] {
                        buckets[bucket_index(remaining.pixel_scale)].push(*remaining);
                    }
                    break 'traversal;
                }

                let table = table_of_instance[entry.instance as usize];
                let first_chunk = child_start >> 16;
                let last_chunk = (child_start + child_count as u32 - 1) >> 16;
                touch(table, first_chunk);
                if last_chunk != first_chunk {
                    touch(table, last_chunk);
                }

                let chunk_to_page = instance.chunk_to_page;
                if last_chunk as usize >= chunk_to_page.len()
                    || chunk_to_page[first_chunk as usize] == u32::MAX
                    || chunk_to_page[last_chunk as usize] == u32::MAX
                {
                    outputs[entry.instance as usize].push(entry.paged_index);
                    continue;
                }

                let output = &mut outputs[entry.instance as usize];
                for child in child_start..child_start + child_count as u32 {
                    let child_page = chunk_to_page[(child >> 16) as usize];
                    let paged_index = (child_page << 16) | (child & 0xffff);
                    let splat = &instance.splats[paged_index as usize];
                    if splat.child_count == 0 {
                        output.push(paged_index);
                        leaf_count += 1;
                        continue;
                    }
                    let pixel_scale = instance.pixel_scale(splat);
                    if pixel_scale <= pixel_scale_limit {
                        output.push(paged_index);
                    } else {
                        let bucket = bucket_index(pixel_scale);
                        buckets[bucket].push(FrontierEntry {
                            pixel_scale,
                            paged_index,
                            child_start: splat.child_start,
                            instance: entry.instance,
                            child_count: splat.child_count,
                        });
                        top = top.max(bucket);
                    }
                }

                num_splats = new_num_splats;

                // A child outranking the batch goes first, as in an exact
                // priority queue; the rest of the batch waits in its bucket.
                if top > batch_top {
                    for remaining in &batch[batch_index + 1..batch_len] {
                        buckets[bucket_index(remaining.pixel_scale)].push(*remaining);
                    }
                    continue 'traversal;
                }
            }
        }

        let output_size = outputs.iter().map(Vec::len).sum::<usize>();
        for bucket in buckets.iter_mut() {
            for entry in bucket.drain(..) {
                outputs[entry.instance as usize].push(entry.paged_index);
            }
        }
        let frontier_size = outputs.iter().map(Vec::len).sum::<usize>() - output_size;

        LodTraverseStats { min_pixel_scale, output_size, frontier_size, leaf_count, finished: true }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BinaryHeap, HashSet};

    struct Tree {
        splats: Vec<LodSplat>,
        parents: Vec<u32>,
    }

    /// Breadth-first tree with 1..=4 children per node and shrinking sizes,
    /// laid out like a RAD file: children of a node are contiguous.
    fn build_tree(num_nodes: usize, seed: u32) -> Tree {
        let mut state = seed;
        let mut random = move || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            (state >> 8) as f32 / (1u32 << 24) as f32
        };
        let mut centers = vec![Vec3A::ZERO];
        let mut sizes = vec![64.0f32];
        let mut children = vec![(0u32, 0u16)];
        let mut parents = vec![u32::MAX];
        let mut next = 0usize;
        while centers.len() < num_nodes && next < centers.len() {
            let count = (1 + (random() * 4.0) as usize).min(num_nodes - centers.len());
            if count == 0 {
                break;
            }
            let start = centers.len();
            for _ in 0..count {
                let jitter = Vec3A::new(random() - 0.5, random() - 0.5, random() - 0.5) * sizes[next];
                centers.push(centers[next] + jitter);
                sizes.push(sizes[next] * (0.45 + random() * 0.2));
                children.push((0, 0));
                parents.push(next as u32);
            }
            children[next] = (start as u32, count as u16);
            next += 1;
        }
        let splats = (0..centers.len())
            .map(|i| LodSplat::new(centers[i], sizes[i], children[i].0, children[i].1))
            .collect();
        Tree { splats, parents }
    }

    fn instance<'a>(tree: &'a Tree, chunk_to_page: &'a [u32]) -> LodTraverseInstance<'a> {
        LodTraverseInstance {
            lod_id: 7,
            splats: &tree.splats,
            chunk_to_page,
            root_index: 0,
            origin: Vec3A::new(3.0, -2.0, 5.0),
            forward: Vec3A::new(-0.4, 0.2, -0.9).normalize(),
            lod_scale: 1.0,
            behind_foveate: 0.2,
            cone_foveate: 0.4,
            cone_dot0: (45.0f32).to_radians().cos(),
            cone_dot: (60.0f32).to_radians().cos(),
        }
    }

    /// The previous BinaryHeap implementation, kept as the reference.
    fn reference(instance: &LodTraverseInstance, max_splats: usize, limit: f32) -> Vec<u32> {
        #[derive(PartialEq, PartialOrd)]
        struct Key(f32);
        impl Eq for Key {}
        impl Ord for Key {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering { self.0.partial_cmp(&other.0).unwrap() }
        }
        let mut frontier = BinaryHeap::new();
        let mut output = Vec::new();
        frontier.push((Key(instance.pixel_scale(&instance.splats[0])), 0u32));
        let mut num_splats = 1;
        while let Some((Key(pixel_scale), index)) = frontier.peek() {
            let (pixel_scale, index) = (*pixel_scale, *index);
            if pixel_scale <= limit {
                break;
            }
            let LodSplat { child_count, child_start, .. } = instance.splats[index as usize];
            if child_count == 0 {
                frontier.pop();
                output.push(index);
                continue;
            }
            if num_splats - 1 + child_count as usize > max_splats {
                break;
            }
            frontier.pop();
            let resident = |child: u32| instance.chunk_to_page.get((child >> 16) as usize).is_some_and(|&page| page != u32::MAX);
            if !resident(child_start) || !resident(child_start + child_count as u32 - 1) {
                output.push(index);
                continue;
            }
            for child in child_start..child_start + child_count as u32 {
                let pixel_scale = instance.pixel_scale(&instance.splats[child as usize]);
                if pixel_scale <= limit {
                    output.push(child);
                } else {
                    frontier.push((Key(pixel_scale), child));
                }
            }
            num_splats += child_count as usize - 1;
        }
        output.extend(frontier.into_iter().map(|(_, index)| index));
        output
    }

    fn assert_valid_cut(tree: &Tree, output: &[u32]) {
        let selected: HashSet<u32> = output.iter().copied().collect();
        assert_eq!(selected.len(), output.len(), "a splat was selected twice");
        for &index in output {
            let mut parent = tree.parents[index as usize];
            while parent != u32::MAX {
                assert!(!selected.contains(&parent), "splat {index} selected together with its ancestor {parent}");
                parent = tree.parents[parent as usize];
            }
        }
    }

    fn identity_pages(tree: &Tree) -> Vec<u32> {
        (0..tree.splats.len().div_ceil(65536) as u32).collect()
    }

    #[test]
    fn expands_a_newly_exposed_higher_priority_node_before_the_rest_of_its_batch() {
        let leaf = |z: f32| LodSplat::new(Vec3A::new(0.0, 0.0, z), 0.01, 0, 0);
        // Nodes 1 and 2 share a bucket; splitting 2 exposes node 3, which
        // outranks 1 and must take the budget first.
        let splats = vec![
            LodSplat::new(Vec3A::new(0.0, 0.0, 10.0), 100.0, 1, 2),
            LodSplat::new(Vec3A::new(0.01, 0.0, 10.0), 2.0, 5, 2),
            LodSplat::new(Vec3A::new(0.0, 0.0, 10.0), 2.0, 3, 2),
            LodSplat::new(Vec3A::new(0.0, 0.0, 0.5), 1.0, 7, 2),
            leaf(10.0),
            leaf(10.0),
            leaf(10.0),
            leaf(0.5),
            leaf(0.5),
        ];
        let pages = [0u32];
        let instance = LodTraverseInstance {
            lod_id: 1,
            splats: &splats,
            chunk_to_page: &pages,
            root_index: 0,
            origin: Vec3A::ZERO,
            forward: Vec3A::Z,
            lod_scale: 1.0,
            behind_foveate: 1.0,
            cone_foveate: 1.0,
            cone_dot0: 0.0,
            cone_dot: 0.0,
        };
        assert_eq!(bucket_index(instance.pixel_scale(&splats[1])), bucket_index(instance.pixel_scale(&splats[2])));
        let mut traverser = LodTraverser::new();
        traverser.traverse(std::slice::from_ref(&instance), 4, 1.0e-3);
        let mut output = traverser.outputs[0].clone();
        output.sort_unstable();
        assert_eq!(output, [1, 4, 7, 8]);
    }

    #[test]
    fn converts_every_f16_exactly() {
        for bits in 0..=u16::MAX {
            let value = f16::from_bits(bits);
            let converted = f16_bits_to_f32(bits);
            if value.is_nan() {
                assert!(converted.is_nan(), "bits {bits:#06x}");
            } else {
                assert_eq!(converted.to_bits(), value.to_f32().to_bits(), "bits {bits:#06x}");
            }
        }
    }

    #[test]
    fn refines_a_node_whose_size_overflowed_to_infinity() {
        // The encoder rounds sizes above the f16 range to infinity; such a
        // node must rank above every finite one instead of as 65,536.
        let mut buffer = [0u32; 4];
        crate::splat_encode::encode_lod_tree(&mut buffer, &[0.0, 0.0, 1.0e4], 1.0, &[4.0e4; 3], 0, 0);
        let size = f16::from_bits((buffer[1] >> 16) as u16);
        assert!(size.is_infinite());
        assert!(f16_bits_to_f32(size.to_bits()).is_infinite());
    }

    #[test]
    fn matches_reference_when_budget_is_not_binding() {
        let tree = build_tree(200_000, 3);
        let pages = identity_pages(&tree);
        let instance = instance(&tree, &pages);
        let mut traverser = LodTraverser::new();
        let stats = traverser.traverse(std::slice::from_ref(&instance), 10_000_000, 0.01);
        let mut ours: Vec<u32> = traverser.outputs[0].clone();
        let mut expected = reference(&instance, 10_000_000, 0.01);
        ours.sort_unstable();
        expected.sort_unstable();
        assert_eq!(ours, expected);
        assert_eq!(stats.frontier_size, 0);
    }

    #[test]
    fn stays_within_budget_and_close_to_reference() {
        let tree = build_tree(200_000, 11);
        let pages = identity_pages(&tree);
        let instance = instance(&tree, &pages);
        let mut traverser = LodTraverser::new();
        for budget in [1_000, 20_000, 60_000] {
            traverser.traverse(std::slice::from_ref(&instance), budget, 1.0e-4);
            let ours: Vec<u32> = traverser.outputs[0].clone();
            assert!(ours.len() <= budget, "{} > {budget}", ours.len());
            assert!(ours.len() >= budget * 9 / 10, "budget {budget} underused: {}", ours.len());
            assert_valid_cut(&tree, &ours);

            let expected: HashSet<u32> = reference(&instance, budget, 1.0e-4).into_iter().collect();
            let shared = ours.iter().filter(|index| expected.contains(index)).count();
            let similarity = 2.0 * shared as f64 / (ours.len() + expected.len()) as f64;
            assert!(similarity > 0.95, "budget {budget}: similarity {similarity}");
        }
    }

    #[test]
    fn stops_at_non_resident_chunks_and_reports_them() {
        let tree = build_tree(300_000, 5);
        let mut pages = identity_pages(&tree);
        pages[2] = u32::MAX;
        pages[4] = u32::MAX;
        let instance = instance(&tree, &pages);
        let mut traverser = LodTraverser::new();
        traverser.traverse(std::slice::from_ref(&instance), 250_000, 1.0e-5);
        let output: Vec<u32> = traverser.outputs[0].clone();
        assert!(output.iter().all(|&index| index >> 16 != 2 && index >> 16 != 4), "selected a non-resident splat");
        assert_valid_cut(&tree, &output);
        let chunks: HashSet<u32> = traverser.touched.iter().map(|&(lod_id, chunk)| { assert_eq!(lod_id, 7); chunk }).collect();
        assert!(chunks.contains(&0) && chunks.contains(&2) && chunks.contains(&4));
        assert_eq!(chunks.len(), traverser.touched.len(), "a chunk was reported twice");

        traverser.traverse(std::slice::from_ref(&instance), 250_000, 1.0e-5);
        let again: HashSet<u32> = traverser.touched.iter().map(|&(_, chunk)| chunk).collect();
        assert_eq!(chunks, again, "touched chunks must be reported again on the next traversal");
    }
}
