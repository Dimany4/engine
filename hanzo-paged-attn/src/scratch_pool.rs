//! Grow-only per-`(device, stream)` scratch buffer pool for partitioned
//! PagedAttention v2 / packed Q4 / Q3 decode kernels.
//!
//! Eliminates per-layer `hipMalloc`/`hipFree` (or equivalent allocator pool
//! barriers) once `max_num_partitions = ceil(seq_len / 512) > 1` (notably
//! ROCm Q4/Q3 decode above `seq_len > 2048` and ROCm v2 above ~16K).

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Minimum grow-only scratch capacity in `f32` elements (512 KiB = 131,072 floats).
/// Covers `num_seqs = 1, num_heads = 16, head_size = 256, max_num_partitions = 31`
/// (up to ~16K tokens) on the very first allocation without resizing on every
/// 512-token partition boundary.
pub const MIN_SCRATCH_FLOATS: usize = 131_072;

/// Round `value` up to a multiple of `alignment` (power of two or non-zero).
#[inline]
pub const fn align_up(value: usize, alignment: usize) -> usize {
    value.div_ceil(alignment) * alignment
}

/// Packed `f32` element offsets for the three partitioned-attention scratch
/// arrays (`tmp_out`, `exp_sums`, `max_logits`) inside a single contiguous
/// device allocation, each 16-byte (`4 × f32`) aligned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartitionScratchLayout {
    pub tmp_out_off: usize,
    pub exp_sums_off: usize,
    pub max_logits_off: usize,
    pub total_floats: usize,
}

impl PartitionScratchLayout {
    /// Compute aligned `f32` offsets for `stats = num_seqs * num_heads * max_num_partitions`.
    pub const fn new(
        num_seqs: usize,
        num_heads: usize,
        head_size: usize,
        max_num_partitions: usize,
    ) -> Self {
        let stats = num_seqs * num_heads * max_num_partitions;
        let tmp_out_elems = stats * head_size;
        let tmp_out_off = 0;
        let exp_sums_off = align_up(tmp_out_off + tmp_out_elems, 4);
        let max_logits_off = align_up(exp_sums_off + stats, 4);
        let total_floats = max_logits_off + stats;
        Self {
            tmp_out_off,
            exp_sums_off,
            max_logits_off,
            total_floats,
        }
    }
}

/// Geometric grow-only capacity policy so a growing sequence allocates `O(log T)`
/// times across the server lifetime and zero times in steady-state decode.
#[inline]
pub fn grow_capacity(prev_cap: usize, needed: usize) -> usize {
    let target = needed.max(MIN_SCRATCH_FLOATS);
    if prev_cap == 0 {
        target.next_power_of_two()
    } else {
        prev_cap.saturating_mul(2).max(target).next_power_of_two()
    }
}

/// Per-`(device, stream)` grow-only scratch buffer pool.
///
/// Holding the pool mutex across the kernel launch guarantees that no other
/// thread on the same `(device, stream)` can resize or reuse the backing buffer
/// concurrently, while consecutive launches on the same stream execute FIFO on
/// the GPU and safely share the exact same device memory with zero per-layer
/// allocations.
pub struct ScratchPool<K, B> {
    slots: Mutex<HashMap<K, B>>,
    alloc_count: AtomicUsize,
    sync_count: AtomicUsize,
}

impl<K: Eq + Hash, B> Default for ScratchPool<K, B> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash, B> ScratchPool<K, B> {
    pub fn new() -> Self {
        Self {
            slots: Mutex::new(HashMap::new()),
            alloc_count: AtomicUsize::new(0),
            sync_count: AtomicUsize::new(0),
        }
    }

    /// Total number of backing buffer allocations performed by this pool.
    #[allow(dead_code)]
    pub fn alloc_count(&self) -> usize {
        self.alloc_count.load(Ordering::Relaxed)
    }

    /// Total number of pre-replace stream synchronizations performed by this pool.
    #[allow(dead_code)]
    pub fn sync_count(&self) -> usize {
        self.sync_count.load(Ordering::Relaxed)
    }

    /// Ensure the slot for `key` holds at least `needed` elements (growing
    /// geometrically if undersized, synchronizing before dropping an old buffer)
    /// and invoke `f` with a shared reference to the live buffer.
    pub fn with_buffer<E, C, S, A, F, R>(
        &self,
        key: K,
        needed: usize,
        capacity_of: C,
        on_replace: S,
        alloc: A,
        f: F,
    ) -> std::result::Result<R, E>
    where
        K: Clone,
        C: Fn(&B) -> usize,
        S: FnOnce() -> std::result::Result<(), E>,
        A: FnOnce(usize) -> std::result::Result<B, E>,
        F: FnOnce(&B) -> std::result::Result<R, E>,
    {
        let mut guard = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        let prev_cap = guard.get(&key).map(&capacity_of).unwrap_or(0);
        if prev_cap < needed {
            if prev_cap > 0 {
                on_replace()?;
                self.sync_count.fetch_add(1, Ordering::Relaxed);
            }
            let new_cap = grow_capacity(prev_cap, needed);
            let buf = alloc(new_cap)?;
            self.alloc_count.fetch_add(1, Ordering::Relaxed);
            guard.insert(key.clone(), buf);
        }
        let buf = guard.get(&key).expect("scratch slot present");
        f(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partition_scratch_layout_is_aligned_and_disjoint_past_2048() {
        const PARTITION_SIZE: usize = 512;
        for &seq_len in &[513usize, 2049, 4096, 8192, 16_384, 65_536, 131_072] {
            for &(num_seqs, num_heads, head_size) in &[(1, 16, 256), (4, 16, 256), (8, 32, 128)] {
                let max_num_partitions = seq_len.div_ceil(PARTITION_SIZE);
                let stats = num_seqs * num_heads * max_num_partitions;
                let layout = PartitionScratchLayout::new(
                    num_seqs,
                    num_heads,
                    head_size,
                    max_num_partitions,
                );
                // All 3 regions must be 16-byte (4-float) aligned and strictly disjoint.
                assert_eq!(layout.tmp_out_off % 4, 0);
                assert_eq!(layout.exp_sums_off % 4, 0);
                assert_eq!(layout.max_logits_off % 4, 0);
                assert!(layout.tmp_out_off + stats * head_size <= layout.exp_sums_off);
                assert!(layout.exp_sums_off + stats <= layout.max_logits_off);
                assert!(layout.max_logits_off + stats <= layout.total_floats);
            }
        }
    }

    #[test]
    fn scratch_pool_zero_realloc_across_40_layers_and_steps_above_2048() {
        const PARTITION_SIZE: usize = 512;
        let pool: ScratchPool<(usize, usize), Vec<f32>> = ScratchPool::new();
        let key = (0usize, 0x1000usize);
        let (num_seqs, num_heads, head_size) = (1usize, 16usize, 256usize);

        // Simulate 40 attention layers decoding across seq_len = 2049..=8192
        // (max_num_partitions = 5..=16, crossing the exact 2048-token ROCm Q4 cliff).
        let mut first_ptr: Option<*const f32> = None;
        for step in 0..64usize {
            let seq_len = 2049 + step * 96; // 2049 .. 8097 -> 5 .. 16 partitions
            let max_num_partitions = seq_len.div_ceil(PARTITION_SIZE);
            let layout =
                PartitionScratchLayout::new(num_seqs, num_heads, head_size, max_num_partitions);
            for _layer in 0..40 {
                let ptr = pool
                    .with_buffer(
                        key,
                        layout.total_floats,
                        Vec::len,
                        || Ok::<(), ()>(()),
                        |cap| Ok(vec![0.0f32; cap]),
                        |buf| {
                            assert!(buf.len() >= layout.total_floats);
                            Ok(buf.as_ptr())
                        },
                    )
                    .unwrap();
                match first_ptr {
                    None => first_ptr = Some(ptr),
                    Some(p) => assert_eq!(
                        ptr, p,
                        "steady-state decode at seq_len={seq_len} must reuse exact same scratch buffer"
                    ),
                }
            }
        }
        // 40 layers × 64 steps = 2,560 kernel launches -> EXACTLY 1 allocation and 0 syncs!
        assert_eq!(pool.alloc_count(), 1);
        assert_eq!(pool.sync_count(), 0);

        // Grow well past 8K to 32K (64 partitions): triggers 1 sync + 1 grow.
        let layout_32k = PartitionScratchLayout::new(num_seqs, num_heads, head_size, 64);
        let ptr_32k = pool
            .with_buffer(
                key,
                layout_32k.total_floats,
                Vec::len,
                || Ok::<(), ()>(()),
                |cap| Ok(vec![0.0f32; cap]),
                |buf| {
                    assert!(buf.len() >= layout_32k.total_floats);
                    Ok(buf.as_ptr())
                },
            )
            .unwrap();
        assert_eq!(pool.alloc_count(), 2);
        assert_eq!(pool.sync_count(), 1);

        // Subsequent 40 layers at 32K and then shrinking back to 2560 tokens: 0 reallocs, 0 syncs!
        for &seq_len in &[32_768usize, 16_384, 4096, 2560] {
            let layout = PartitionScratchLayout::new(
                num_seqs,
                num_heads,
                head_size,
                seq_len.div_ceil(PARTITION_SIZE),
            );
            for _layer in 0..40 {
                let ptr = pool
                    .with_buffer(
                        key,
                        layout.total_floats,
                        Vec::len,
                        || panic!("must not sync when reusing sufficient scratch buffer"),
                        |_| panic!("must not reallocate when reusing sufficient scratch buffer"),
                        |buf| Ok::<_, ()>(buf.as_ptr()),
                    )
                    .unwrap();
                assert_eq!(ptr, ptr_32k);
            }
        }
        assert_eq!(pool.alloc_count(), 2);
        assert_eq!(pool.sync_count(), 1);
    }

    #[test]
    fn scratch_pool_isolates_distinct_streams_and_devices() {
        let pool: ScratchPool<(usize, usize), Vec<f32>> = ScratchPool::new();
        let layout = PartitionScratchLayout::new(1, 16, 256, 8);
        let p_a = pool
            .with_buffer(
                (0, 1),
                layout.total_floats,
                Vec::len,
                || Ok::<(), ()>(()),
                |cap| Ok(vec![0.0f32; cap]),
                |buf| Ok(buf.as_ptr()),
            )
            .unwrap();
        let p_b = pool
            .with_buffer(
                (0, 2),
                layout.total_floats,
                Vec::len,
                || Ok::<(), ()>(()),
                |cap| Ok(vec![0.0f32; cap]),
                |buf| Ok(buf.as_ptr()),
            )
            .unwrap();
        assert_ne!(p_a, p_b, "distinct streams must have disjoint scratch buffers");
        assert_eq!(pool.alloc_count(), 2);
        assert_eq!(pool.sync_count(), 0);
    }
}
