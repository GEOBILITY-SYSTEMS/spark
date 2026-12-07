const DEPTH_INFINITY_F16: u32 = 0x7c00;
const DEPTH_SIZE_F16: usize = DEPTH_INFINITY_F16 as usize + 1;

#[derive(Default)]
pub struct SortBuffers {
    pub readback: Vec<u16>,
    pub ordering: Vec<u32>,
    pub buckets: Vec<u32>,
}

impl SortBuffers {
    pub fn ensure_size(&mut self, max_splats: usize) {
        if self.readback.len() < max_splats {
            self.readback.resize(max_splats, 0);
        }
        if self.ordering.len() < max_splats {
            self.ordering.resize(max_splats, 0);
        }
        if self.buckets.len() < DEPTH_SIZE_F16 {
            self.buckets.resize(DEPTH_SIZE_F16, 0);
        }
    }
}

pub fn sort_internal(buffers: &mut SortBuffers, num_splats: usize) -> Result<u32, String> {
    let SortBuffers { readback, ordering, buckets } = buffers;
    let readback = &readback[..num_splats];

    // Set the bucket counts to zero
    buckets.clear();
    buckets.resize(DEPTH_SIZE_F16, 0);

    // Count the number of splats in each bucket
    for &metric in readback.iter() {
        if (metric as u32) < DEPTH_INFINITY_F16 {
            buckets[metric as usize] += 1;
        }
    }

    // Compute bucket starting offset
    let mut active_splats = 0;
    for count in buckets.iter_mut().rev().skip(1) {
        let new_total = active_splats + *count;
        *count = active_splats;
        active_splats = new_total;
    }

    // Write out splat indices at the right location using bucket offsets
    for (index, &metric) in readback.iter().enumerate() {
        if (metric as u32) < DEPTH_INFINITY_F16 {
            ordering[buckets[metric as usize] as usize] = index as u32;
            buckets[metric as usize] += 1;
        }
    }

    // Sanity check
    if buckets[0] != active_splats {
        return Err(format!(
            "Expected {} active splats but got {}",
            active_splats,
            buckets[0]
        ));
    }
    Ok(active_splats)
}

const DEPTH_INFINITY_F32: u32 = 0x7f800000;
const RADIX_BITS: u32 = 11;
const RADIX_BASE: usize = 1 << RADIX_BITS;
const RADIX_MASK: u32 = RADIX_BASE as u32 - 1;
/// Two 11-bit digits. Positive f32 bit patterns order like their values, so
/// keys are rebased onto the frame's depth range and the lowest bits dropped
/// until the span fits. A depth range of 1:1000 still keeps ~19 bits of
/// relative precision, far beyond what visible splat ordering needs, while
/// the 2048-entry histograms stay in L1 cache.
const KEY_BITS: u32 = 2 * RADIX_BITS;

#[derive(Default)]
pub struct Sort32Buffers {
    /// raw f32 bit-patterns (one per splat)
    pub readback: Vec<u32>,
    /// output indices
    pub ordering: Vec<u32>,
    /// scratch space for (reduced key << 32 | index) after the first pass
    pub scratch: Vec<u64>,
    pub buckets_low: Vec<u32>,
    pub buckets_high: Vec<u32>,
}

impl Sort32Buffers {
    pub fn ensure_size(&mut self, max_splats: usize) {
        if self.readback.len() < max_splats {
            self.readback.resize(max_splats, 0);
        }
        if self.ordering.len() < max_splats {
            self.ordering.resize(max_splats, 0);
        }
        if self.scratch.len() < max_splats {
            self.scratch.resize(max_splats, 0);
        }
        self.buckets_low.resize(RADIX_BASE, 0);
        self.buckets_high.resize(RADIX_BASE, 0);
    }
}

fn prefix_sum_exclusive(buckets: &mut [u32]) -> u32 {
    let mut sum = 0u32;
    for bucket in buckets.iter_mut() {
        let count = *bucket;
        *bucket = sum;
        sum = sum.wrapping_add(count);
    }
    sum
}

/// Sorts splat indices by f32 depth bit-pattern, largest (farthest) first.
/// Keys >= +Infinity mark culled splats and are dropped.
pub fn sort32_internal(
    buffers: &mut Sort32Buffers,
    max_splats: usize,
    num_splats: usize,
) -> Result<u32, String> {
    buffers.ensure_size(max_splats);
    let Sort32Buffers { readback, ordering, scratch, buckets_low, buckets_high } = buffers;
    let keys = &readback[..num_splats];

    let mut min_key = u32::MAX;
    let mut max_key = 0u32;
    for &key in keys {
        if key < DEPTH_INFINITY_F32 {
            min_key = min_key.min(key);
            max_key = max_key.max(key);
        }
    }
    if min_key > max_key {
        return Ok(0);
    }
    let span_bits = 32 - (max_key - min_key).leading_zeros();
    let shift = span_bits.saturating_sub(KEY_BITS);
    let reduce = |key: u32| (max_key - key) >> shift;

    buckets_low.fill(0);
    buckets_high.fill(0);
    for &key in keys {
        if key < DEPTH_INFINITY_F32 {
            let reduced = reduce(key);
            buckets_low[(reduced & RADIX_MASK) as usize] += 1;
            buckets_high[(reduced >> RADIX_BITS) as usize] += 1;
        }
    }
    let active_splats = prefix_sum_exclusive(buckets_low);
    prefix_sum_exclusive(buckets_high);

    for (index, &key) in keys.iter().enumerate() {
        if key < DEPTH_INFINITY_F32 {
            let reduced = reduce(key);
            let slot = &mut buckets_low[(reduced & RADIX_MASK) as usize];
            scratch[*slot as usize] = ((reduced as u64) << 32) | index as u64;
            *slot += 1;
        }
    }

    for &entry in &scratch[..active_splats as usize] {
        let slot = &mut buckets_high[(entry >> (32 + RADIX_BITS)) as usize];
        ordering[*slot as usize] = entry as u32;
        *slot += 1;
    }

    Ok(active_splats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(keys: Vec<u32>) {
        let mut buffers = Sort32Buffers::default();
        buffers.ensure_size(keys.len());
        buffers.readback[..keys.len()].copy_from_slice(&keys);
        let active = sort32_internal(&mut buffers, keys.len(), keys.len()).unwrap() as usize;

        let mut expected: Vec<u32> = (0..keys.len() as u32).filter(|&i| keys[i as usize] < DEPTH_INFINITY_F32).collect();
        expected.sort_by(|&a, &b| keys[b as usize].cmp(&keys[a as usize]));
        assert_eq!(active, expected.len());

        let order = &buffers.ordering[..active];
        let mut seen = order.to_vec();
        seen.sort_unstable();
        let mut reference = expected.clone();
        reference.sort_unstable();
        assert_eq!(seen, reference, "ordering is not a permutation of active splats");

        let depths: Vec<f32> = order.iter().map(|&i| f32::from_bits(keys[i as usize])).collect();
        let max_depth = depths.iter().cloned().fold(0.0f32, f32::max);
        for pair in depths.windows(2) {
            let tolerance = pair[0].max(pair[1]) * 1.0e-4 + max_depth * 1.0e-7;
            assert!(pair[0] + tolerance >= pair[1], "out of order: {} then {}", pair[0], pair[1]);
        }
    }

    #[test]
    fn sorts_descending_and_drops_culled() {
        let mut state = 12345u32;
        let mut next = || { state = state.wrapping_mul(1664525).wrapping_add(1013904223); state };
        let keys: Vec<u32> = (0..200_000).map(|_| {
            let value = next();
            if value % 17 == 0 { DEPTH_INFINITY_F32 } else if value % 23 == 0 { 0xffffffff } else {
                (0.05 + (value as f32 / u32::MAX as f32) * 2000.0).to_bits()
            }
        }).collect();
        check(keys);
    }

    #[test]
    fn handles_narrow_and_degenerate_ranges() {
        check((0..1000).map(|i| (10.0 + i as f32 * 1.0e-5).to_bits()).collect());
        check(vec![5.0f32.to_bits(); 100]);
        check(vec![DEPTH_INFINITY_F32; 10]);
        check(vec![]);
    }
}
