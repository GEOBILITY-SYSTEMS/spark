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
/// Positive f32 bit patterns order like their values, so depths are clamped
/// to [2^-16, 2^24] and that span of bit patterns is scaled into two 11-bit
/// digits. Every octave keeps 2^16 steps (~1.5e-5 relative depth precision),
/// and a fixed range saves the pass that would find the frame's depth range.
const DEPTH_MIN_BITS: u32 = 0x3780_0000;
const DEPTH_MAX_BITS: u32 = 0x4b80_0000;
const KEY_SHIFT: u32 = (32 - (DEPTH_MAX_BITS - DEPTH_MIN_BITS).leading_zeros()) - 2 * RADIX_BITS;

/// Farthest first: larger depths map to smaller keys.
#[inline(always)]
fn depth_key(depth_bits: u32) -> u32 {
    (DEPTH_MAX_BITS - depth_bits.clamp(DEPTH_MIN_BITS, DEPTH_MAX_BITS)) >> KEY_SHIFT
}

#[derive(Default)]
pub struct Sort32Buffers {
    /// raw f32 bit-patterns (one per splat)
    pub readback: Vec<u32>,
    /// output indices
    pub ordering: Vec<u32>,
    /// scratch space for (key << 32 | index) after the first pass
    pub scratch: Vec<u64>,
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
    let Sort32Buffers { readback, ordering, scratch } = buffers;
    let depths = &readback[..num_splats];

    // Consecutive splats often share a bucket; counting even and odd splats
    // separately halves the chains of dependent increments.
    let mut counts = vec![0u32; 4 * RADIX_BASE];
    let (even, odd) = counts.split_at_mut(2 * RADIX_BASE);
    let (low_even, high_even) = even.split_at_mut(RADIX_BASE);
    let (low_odd, high_odd) = odd.split_at_mut(RADIX_BASE);
    let pairs = depths.chunks_exact(2);
    let last = pairs.remainder();
    for pair in pairs {
        if pair[0] < DEPTH_INFINITY_F32 {
            let key = depth_key(pair[0]);
            low_even[(key & RADIX_MASK) as usize] += 1;
            high_even[(key >> RADIX_BITS) as usize] += 1;
        }
        if pair[1] < DEPTH_INFINITY_F32 {
            let key = depth_key(pair[1]);
            low_odd[(key & RADIX_MASK) as usize] += 1;
            high_odd[(key >> RADIX_BITS) as usize] += 1;
        }
    }
    for &depth in last {
        if depth < DEPTH_INFINITY_F32 {
            let key = depth_key(depth);
            low_even[(key & RADIX_MASK) as usize] += 1;
            high_even[(key >> RADIX_BITS) as usize] += 1;
        }
    }
    for (total, odd) in low_even.iter_mut().zip(low_odd.iter()) {
        *total += odd;
    }
    for (total, odd) in high_even.iter_mut().zip(high_odd.iter()) {
        *total += odd;
    }
    let low = low_even;
    let high = high_even;
    let active_splats = prefix_sum_exclusive(low);
    prefix_sum_exclusive(high);

    let scratch = &mut scratch[..active_splats as usize];
    for (index, &depth) in depths.iter().enumerate() {
        if depth < DEPTH_INFINITY_F32 {
            let key = depth_key(depth);
            let slot = &mut low[(key & RADIX_MASK) as usize];
            // SAFETY: the prefix sums hand out each slot below active_splats once.
            unsafe { *scratch.get_unchecked_mut(*slot as usize) = ((key as u64) << 32) | index as u64 };
            *slot += 1;
        }
    }

    let ordering = &mut ordering[..active_splats as usize];
    for &entry in scratch.iter() {
        let slot = &mut high[((entry >> (32 + RADIX_BITS)) as u32 & RADIX_MASK) as usize];
        // SAFETY: as above, for the high digit's prefix sums.
        unsafe { *ordering.get_unchecked_mut(*slot as usize) = entry as u32 };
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

    #[test]
    fn clamps_depths_outside_the_key_range_to_the_ends() {
        let depths = [1.0e-9f32, 3.0, 1.0e30, 0.0, 2.0e7, 5.0e-6, 3.0e7];
        let mut buffers = Sort32Buffers::default();
        buffers.ensure_size(depths.len());
        for (slot, depth) in buffers.readback.iter_mut().zip(depths) {
            *slot = depth.to_bits();
        }
        let active = sort32_internal(&mut buffers, depths.len(), depths.len()).unwrap() as usize;
        assert_eq!(active, depths.len());
        let order: Vec<f32> = buffers.ordering[..active].iter().map(|&i| depths[i as usize]).collect();
        assert!(order[..3].iter().all(|&depth| depth >= 2.0e7), "far splats first: {order:?}");
        assert_eq!(order[3], 3.0);
        assert!(order[4..].iter().all(|&depth| depth < 1.0e-4), "near splats last: {order:?}");
    }
}
