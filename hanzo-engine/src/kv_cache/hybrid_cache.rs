//! Hybrid cache for models that mix attention and recurrent layers (e.g., GraniteMoeHybrid, Qwen3 Next)
//!
//! This implements continuous batching for hybrid models:
//! - Attention layers use standard KV cache batching
//! - Recurrent layers (Mamba SSM or GDN) use a pool-based state with indexed access
//!
//! The key insight is that recurrent state is accessed via `state_indices` which map
//! each sequence in the current batch to its slot in the pool.

use hanzo_ml::{DType, Device, IndexOp, Result, Tensor};

use super::qsa_sliding::{QsaSlidingLayerState, QsaSlidingWindowConfig};
use super::zen8_ttt::Zen8TttLayerState;
use super::KvCache;
use crate::layers_masker::PastKvLenCache;

/// Compact forward-replay tape for GDN speculative rollback (`DeltaTape`).
///
/// Instead of writing `seq_len` full `[batch, num_v_heads, head_k_dim, head_v_dim]` F32 state
/// snapshots during speculative verification (`S=16` × `2.1 MB` = `33.55 MB/layer`, `1.01 GiB`
/// across 30 Zen 7 layers), we snapshot `base_state` (`S_0`, `2.1 MB/layer`) ONCE before verify
/// and retain zero-copy tensor references to `(k, v, g, beta)` (`< 0.5 MB/layer`).
///
/// - Full acceptance (`rejected == 0`): O(1) no-op keeping the final state already in the pool.
/// - Partial acceptance (`0 < keep < seq_len`): restore `base_state[row]` and replay `0..keep`
///   in one fused GPU recurrence call (`< 0.05 ms/layer`).
#[derive(Debug, Clone)]
pub struct GdnDeltaTape {
    /// Pre-verify recurrent state `S_0`: `[batch, num_v_heads, head_k_dim, head_v_dim]`.
    pub base_state: Tensor,
    /// Step keys: `[batch, seq_len, num_v_heads, head_k_dim]`.
    pub k: Tensor,
    /// Step values: `[batch, seq_len, num_v_heads, head_v_dim]`.
    pub v: Tensor,
    /// Step log-decays: `[batch, seq_len, num_v_heads]`.
    pub g: Tensor,
    /// Step learning rates: `[batch, seq_len, num_v_heads]`.
    pub beta: Tensor,
    /// Number of verified positions covered by this tape.
    pub seq_len: usize,
}

impl GdnDeltaTape {
    /// Replay steps `0..keep` from `base_state` for batch row `row`, returning `[1, H, K, V]`
    /// in `base_state.dtype()`. When `keep == 0`, returns `base_state[row]` directly.
    pub fn replay_row(&self, row: usize, keep: usize) -> Result<Tensor> {
        if keep > self.seq_len {
            hanzo_ml::bail!(
                "GdnDeltaTape::replay_row: keep ({keep}) exceeds tape seq_len ({})",
                self.seq_len
            );
        }
        let mut state = self.base_state.narrow(0, row, 1)?.copy()?;
        if keep == 0 {
            return Ok(state);
        }
        let k_sub = self.k.narrow(0, row, 1)?.narrow(1, 0, keep)?.contiguous()?;
        let v_sub = self.v.narrow(0, row, 1)?.narrow(1, 0, keep)?.contiguous()?;
        let g_sub = self.g.narrow(0, row, 1)?.narrow(1, 0, keep)?.contiguous()?;
        let beta_sub = self
            .beta
            .narrow(0, row, 1)?
            .narrow(1, 0, keep)?
            .contiguous()?;
        // The GDN state update `S_t = exp(g_t) S_{t-1} + beta_t k_t (v_t - exp(g_t) S_{t-1}^T k_t)^T`
        // is completely independent of `q`, so passing `&k_sub` as dummy `q` is bit-exact and avoids
        // retaining or cloning `q`.
        let _ = crate::models::gdn::gated_delta_rule_recurrence(
            &k_sub, &k_sub, &v_sub, &g_sub, &beta_sub, &mut state,
        )?;
        Ok(state)
    }

    /// Replay steps `0..keep` from `base_state` across all batch rows, returning `[B, H, K, V]`
    /// in `base_state.dtype()`.
    pub fn replay_all(&self, keep: usize) -> Result<Tensor> {
        if keep > self.seq_len {
            hanzo_ml::bail!(
                "GdnDeltaTape::replay_all: keep ({keep}) exceeds tape seq_len ({})",
                self.seq_len
            );
        }
        let mut state = self.base_state.copy()?;
        if keep == 0 {
            return Ok(state);
        }
        let k_sub = self.k.narrow(1, 0, keep)?.contiguous()?;
        let v_sub = self.v.narrow(1, 0, keep)?.contiguous()?;
        let g_sub = self.g.narrow(1, 0, keep)?.contiguous()?;
        let beta_sub = self.beta.narrow(1, 0, keep)?.contiguous()?;
        let _ = crate::models::gdn::gated_delta_rule_recurrence(
            &k_sub, &k_sub, &v_sub, &g_sub, &beta_sub, &mut state,
        )?;
        Ok(state)
    }
}

/// The state a pool held after each position of one forward. A speculative verify runs the anchor
/// and every draft through the recurrent layers in that forward; when only some drafts are
/// accepted, the state after the last accepted one is the entry to restore.
#[derive(Debug, Clone)]
pub struct RecurrentTrail {
    /// Pool slots in batch order.
    pub slots: Vec<u32>,
    /// Offset of each slot before the forward, in batch order.
    pub start_offsets: Vec<usize>,
    /// `conv[t]`, `recurrent[t]`: batch-major state after position `t`. `recurrent` is empty
    /// for a conv-only pool, or when `delta_tape` is populated for compact GDN forward-replay.
    pub conv: Vec<Tensor>,
    pub recurrent: Vec<Tensor>,
    /// Optional compact GDN forward-replay tape (`S_0` + `(k, v, g, beta)`), replacing
    /// `S` full state snapshots with 1 `base_state` snapshot and O(1) full-accept.
    pub delta_tape: Option<GdnDeltaTape>,
}

/// Pool-based recurrent state cache for continuous batching.
///
/// Works for both Mamba SSM and GDN (Gated Delta Net) recurrent layers.
/// Instead of dynamically sized state tensors, we maintain a pool of
/// state slots that grows dynamically. Each sequence is assigned a slot index,
/// and the forward pass uses `index_select` (gather) and index assignment (scatter)
/// to access the correct states.
#[derive(Clone, Debug)]
pub struct RecurrentStatePool {
    /// Convolution state pool: (capacity, conv_dim, conv_width), in `conv_dtype`
    pub conv_state: Tensor,
    /// Recurrent state pool: (capacity, ...state_dims), in `state_dtype`
    /// For Mamba: (capacity, n_heads, head_dim, d_state)
    /// For GDN: (capacity, n_v_heads, key_dim, value_dim)
    pub recurrent_state: Tensor,
    /// Per-slot sequence length offsets (for tracking generation position)
    seqlen_offsets: Vec<usize>,
    /// Present only while it describes the forward that produced the current state.
    trail: Option<RecurrentTrail>,
    /// Stack of free slot indices (for allocation)
    free_slots: Vec<usize>,
    /// Current capacity (grows dynamically up to `max_capacity`)
    capacity: usize,
    /// Optional hard upper bound on active/allocated slots so excess concurrent requests queue
    /// cleanly in the scheduler instead of triggering CUDA OOM during pool growth.
    max_capacity: Option<usize>,
    /// Monotonic generation counter incremented whenever `conv_state` / `recurrent_state`
    /// storage is reallocated (`grow` or `reset`), so captured CUDA/ROCm decode graphs
    /// holding raw pointers to the previous pool tensors are invalidated before replay.
    generation: u64,
    /// Shapes and dtypes for growing and resetting
    config: RecurrentLayerConfig,
    device: Device,
    /// Whether `conv_state` and `recurrent_state` have allocated backing GPU storage.
    /// Higher recurrence passes (`passes > 1`) start unmaterialized (`0` device bytes)
    /// and allocate on first actual forward/restore for that pass.
    materialized: bool,
}

/// Initial pool capacity before dynamic growth.
/// Mobile (iOS) starts at 1 slot (`61.9 MiB` instead of `247.5 MiB` for Zen 7's 30 GDN layers).
#[cfg(target_os = "ios")]
const INITIAL_POOL_CAPACITY: usize = 1;
#[cfg(not(target_os = "ios"))]
const INITIAL_POOL_CAPACITY: usize = 4;

static INITIAL_POOL_CAPACITY_HINT: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

/// Hint the initial recurrent state pool capacity from the server's configured `max_seqs`.
/// Clamped to `1..=INITIAL_POOL_CAPACITY` so `--max-seqs 1` allocates a single slot up front
/// (saving 75% of initial GDN pool memory on single-user / mobile runs) while still doubling
/// dynamically via [`RecurrentStatePool::grow`] if more sequences ever arrive.
pub fn set_hybrid_initial_pool_capacity_hint(max_seqs: usize) {
    INITIAL_POOL_CAPACITY_HINT.store(
        max_seqs.clamp(1, INITIAL_POOL_CAPACITY),
        std::sync::atomic::Ordering::Relaxed,
    );
}

#[inline]
fn resolve_initial_pool_capacity(max_seqs_hint: usize, is_ios: bool) -> usize {
    let default_cap = if is_ios { 1 } else { 4 };
    if max_seqs_hint == 0 {
        default_cap
    } else {
        max_seqs_hint.clamp(1, default_cap)
    }
}

#[inline]
fn initial_pool_capacity() -> usize {
    resolve_initial_pool_capacity(
        INITIAL_POOL_CAPACITY_HINT.load(std::sync::atomic::Ordering::Relaxed),
        cfg!(target_os = "ios"),
    )
}

impl RecurrentStatePool {
    /// Create a new recurrent state pool of `config`'s shapes and dtypes.
    pub fn new(config: RecurrentLayerConfig, device: &Device) -> Result<Self> {
        Self::new_with_capacity(config, device, initial_pool_capacity())
    }

    /// Create a new recurrent state pool with an explicit initial slot capacity (`>= 1`).
    pub fn new_with_capacity(
        config: RecurrentLayerConfig,
        device: &Device,
        capacity: usize,
    ) -> Result<Self> {
        let capacity = capacity.max(1);
        let (conv_state, recurrent_state) = config.zeros(capacity, device)?;

        let free_slots: Vec<usize> = (0..capacity).rev().collect();
        let seqlen_offsets = vec![0; capacity];

        Ok(Self {
            conv_state,
            recurrent_state,
            seqlen_offsets,
            trail: None,
            free_slots,
            capacity,
            max_capacity: None,
            generation: 0,
            config,
            device: device.clone(),
            materialized: true,
        })
    }

    /// Create an unmaterialized recurrent state pool holding `0` device bytes until
    /// [`ensure_materialized`](Self::ensure_materialized) is called on first real use.
    pub fn new_lazy(config: RecurrentLayerConfig, device: &Device) -> Result<Self> {
        let capacity = initial_pool_capacity();
        let conv_state = Tensor::zeros((0,), config.conv_dtype, &Device::Cpu)?;
        let recurrent_state = Tensor::zeros((0,), config.state_dtype, &Device::Cpu)?;

        let free_slots: Vec<usize> = (0..capacity).rev().collect();
        let seqlen_offsets = vec![0; capacity];

        Ok(Self {
            conv_state,
            recurrent_state,
            seqlen_offsets,
            trail: None,
            free_slots,
            capacity,
            max_capacity: None,
            generation: 0,
            config,
            device: device.clone(),
            materialized: false,
        })
    }

    /// Whether backing device tensors have been allocated for this pool.
    pub fn is_materialized(&self) -> bool {
        self.materialized
    }

    /// Allocate zero-initialized backing tensors on `self.device` if this pool is lazy.
    pub fn ensure_materialized(&mut self) -> Result<()> {
        if self.materialized {
            return Ok(());
        }
        let (conv_state, recurrent_state) = self.config.zeros(self.capacity, &self.device)?;
        self.conv_state = conv_state;
        self.recurrent_state = recurrent_state;
        self.materialized = true;
        self.generation = self.generation.wrapping_add(1);
        Ok(())
    }

    /// Device bytes currently allocated by this pool (`0` while unmaterialized).
    pub fn allocated_bytes(&self) -> usize {
        if !self.materialized {
            return 0;
        }
        self.conv_state.elem_count() * self.conv_state.dtype().size_in_bytes()
            + self.recurrent_state.elem_count() * self.recurrent_state.dtype().size_in_bytes()
    }

    /// Device bytes required per slot in this pool.
    pub fn per_slot_bytes(&self) -> usize {
        self.config.per_slot_bytes()
    }

    /// Configured maximum active/allocated slots (`None` means unbounded).
    pub fn max_capacity(&self) -> Option<usize> {
        self.max_capacity
    }

    /// Set (or clear) the maximum active/allocated slot bound (`>= 1` when `Some`).
    pub fn set_max_capacity(&mut self, max_capacity: Option<usize>) {
        self.max_capacity = max_capacity.map(|cap| cap.max(1));
    }

    /// Number of slots currently checked out by active sequences.
    pub fn in_use_slots(&self) -> usize {
        self.capacity.saturating_sub(self.free_slots.len())
    }

    /// Grow the pool up to `max_capacity` (doubling when headroom permits, stepping down to `+1`
    /// on tight-VRAM allocation failure, and clamping `max_capacity` cleanly on OOM so excess
    /// requests queue in the scheduler instead of failing with HTTP 500).
    fn grow(&mut self) -> Result<()> {
        let mut target = self.capacity.saturating_mul(2);
        if let Some(max_cap) = self.max_capacity {
            if self.capacity >= max_cap {
                hanzo_ml::bail!(
                    "Recurrent state pool reached max_capacity ({max_cap}); deferring new sequence"
                );
            }
            target = target.min(max_cap);
        }

        if !self.materialized {
            self.free_slots.extend((self.capacity..target).rev());
            self.seqlen_offsets.resize(target, 0);
            self.capacity = target;
            return Ok(());
        }

        // Allocate larger pools; if doubling OOMs under tight VRAM, step down to +1 slot
        // before clamping max_capacity to the current live capacity.
        let (new_capacity, new_conv, new_recurrent) = match self.config.zeros(target, &self.device)
        {
            Ok((c, r)) => (target, c, r),
            Err(first_err) => {
                let step_target = self.capacity + 1;
                if step_target < target {
                    match self.config.zeros(step_target, &self.device) {
                        Ok((c, r)) => (step_target, c, r),
                        Err(step_err) => {
                            self.max_capacity = Some(self.capacity);
                            tracing::warn!(
                                capacity = self.capacity,
                                "Recurrent state pool hit VRAM ceiling ({step_err}); capping active slots at {}",
                                self.capacity
                            );
                            return Err(step_err);
                        }
                    }
                } else {
                    self.max_capacity = Some(self.capacity);
                    tracing::warn!(
                        capacity = self.capacity,
                        "Recurrent state pool hit VRAM ceiling ({first_err}); capping active slots at {}",
                        self.capacity
                    );
                    return Err(first_err);
                }
            }
        };
        new_conv.slice_set(&self.conv_state, 0, 0)?;
        new_recurrent.slice_set(&self.recurrent_state, 0, 0)?;
        // Drain any in-flight GPU work referencing the old pool buffers (including
        // the slice_set copies above) before dropping the previous tensors.
        self.device.synchronize()?;

        // Add new slots to free list
        self.free_slots.extend((self.capacity..new_capacity).rev());
        self.seqlen_offsets.resize(new_capacity, 0);

        self.conv_state = new_conv;
        self.recurrent_state = new_recurrent;
        self.capacity = new_capacity;
        self.generation = self.generation.wrapping_add(1);

        tracing::info!(
            "Recurrent state pool grew to capacity {new_capacity} (generation {})",
            self.generation
        );
        Ok(())
    }

    /// Allocate a state slot for a new sequence. Returns the slot index.
    /// The pool grows dynamically up to `max_capacity` if no free slots are available.
    /// Returns `None` without attempting GPU allocation once `max_capacity` is reached.
    /// The slot's state is reset to zeros to prevent state bleeding.
    pub fn allocate(&mut self) -> Option<usize> {
        if let Some(max_cap) = self.max_capacity {
            if self.in_use_slots() >= max_cap {
                return None;
            }
        }
        if self.free_slots.is_empty() {
            if let Err(e) = self.grow() {
                tracing::warn!("Recurrent state pool could not grow (deferring to queue): {e}");
                return None;
            }
        }
        let slot_idx = self.free_slots.pop()?;
        if self.reset_slot(slot_idx).is_err() {
            tracing::warn!("Failed to reset recurrent state slot {slot_idx}, state may be stale");
        }
        Some(slot_idx)
    }

    /// Free a state slot when a sequence completes.
    pub fn free(&mut self, slot_idx: usize) {
        debug_assert!(slot_idx < self.capacity);
        self.trail = None;
        self.seqlen_offsets[slot_idx] = 0;
        if !self.free_slots.contains(&slot_idx) {
            self.free_slots.push(slot_idx);
        }
    }

    /// Get the seqlen offset for a slot
    pub fn get_seqlen_offset(&self, slot_idx: usize) -> usize {
        self.seqlen_offsets[slot_idx]
    }

    /// Set the seqlen offset for a slot
    pub fn set_seqlen_offset(&mut self, slot_idx: usize, offset: usize) {
        self.seqlen_offsets[slot_idx] = offset;
    }

    /// Increment seqlen offset for a slot
    pub fn increment_seqlen_offset(&mut self, slot_idx: usize, delta: usize) {
        self.seqlen_offsets[slot_idx] += delta;
    }

    /// Gather conv states for the given slot indices
    pub fn gather_conv_state(&self, state_indices: &Tensor) -> Result<Tensor> {
        self.conv_state.index_select(state_indices, 0)
    }

    /// Gather recurrent states for the given slot indices
    pub fn gather_recurrent_state(&self, state_indices: &Tensor) -> Result<Tensor> {
        self.recurrent_state.index_select(state_indices, 0)
    }

    /// Scatter conv states back to the pool: row `b` of `values` into slot `slots[b]`.
    pub fn scatter_conv_state(&mut self, slots: &[u32], values: &Tensor) -> Result<()> {
        let dt = self.conv_state.dtype();
        for (batch_idx, &slot_idx) in slots.iter().enumerate() {
            let value = values
                .i(batch_idx)?
                .unsqueeze(0)?
                .contiguous()?
                .to_dtype(dt)?;
            self.conv_state.slice_set(&value, 0, slot_idx as usize)?;
        }
        Ok(())
    }

    /// Scatter recurrent states back to the pool: row `b` of `values` into slot `slots[b]`.
    pub fn scatter_recurrent_state(&mut self, slots: &[u32], values: &Tensor) -> Result<()> {
        let dt = self.recurrent_state.dtype();
        for (batch_idx, &slot_idx) in slots.iter().enumerate() {
            let value = values
                .i(batch_idx)?
                .unsqueeze(0)?
                .contiguous()?
                .to_dtype(dt)?;
            self.recurrent_state
                .slice_set(&value, 0, slot_idx as usize)?;
        }
        Ok(())
    }

    /// Single-launch GPU-indexed conv-state scatter on CUDA (`dst[device_slots[b]] = values[b]`),
    /// avoiding `B` per-slot host `slice_set` calls and keeping scatter CUDA-graph-capturable across
    /// arbitrary slot permutations. Falls back to [`Self::scatter_conv_state`] on other backends.
    pub fn scatter_conv_state_indexed(
        &mut self,
        device_slots: &Tensor,
        host_slots: &[u32],
        values: &Tensor,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        if self.conv_state.device().is_cuda()
            && matches!(
                self.conv_state.dtype(),
                DType::F16 | DType::BF16 | DType::F32
            )
            && self.conv_state.is_contiguous()
        {
            return crate::cuda::gdn::scatter_rows_indexed_cuda(
                &mut self.conv_state,
                device_slots,
                values,
            );
        }
        #[cfg(feature = "rocm")]
        if self.conv_state.device().is_rocm()
            && matches!(
                self.conv_state.dtype(),
                DType::F16 | DType::BF16 | DType::F32
            )
            && self.conv_state.is_contiguous()
        {
            return crate::rocm::gdn::scatter_rows_indexed_rocm(
                &mut self.conv_state,
                device_slots,
                values,
            );
        }
        let _ = device_slots;
        self.scatter_conv_state(host_slots, values)
    }

    /// Single-launch GPU-indexed recurrent-state scatter on CUDA (`dst[device_slots[b]] = values[b]`),
    /// avoiding `B` per-slot host `slice_set` calls and keeping scatter CUDA-graph-capturable across
    /// arbitrary slot permutations. Falls back to [`Self::scatter_recurrent_state`] on other backends.
    pub fn scatter_recurrent_state_indexed(
        &mut self,
        device_slots: &Tensor,
        host_slots: &[u32],
        values: &Tensor,
    ) -> Result<()> {
        #[cfg(feature = "cuda")]
        if self.recurrent_state.device().is_cuda()
            && matches!(
                self.recurrent_state.dtype(),
                DType::F16 | DType::BF16 | DType::F32
            )
            && self.recurrent_state.is_contiguous()
        {
            return crate::cuda::gdn::scatter_rows_indexed_cuda(
                &mut self.recurrent_state,
                device_slots,
                values,
            );
        }
        #[cfg(feature = "rocm")]
        if self.recurrent_state.device().is_rocm()
            && matches!(
                self.recurrent_state.dtype(),
                DType::F16 | DType::BF16 | DType::F32
            )
            && self.recurrent_state.is_contiguous()
        {
            return crate::rocm::gdn::scatter_rows_indexed_rocm(
                &mut self.recurrent_state,
                device_slots,
                values,
            );
        }
        let _ = device_slots;
        self.scatter_recurrent_state(host_slots, values)
    }

    /// Replace the trail. Every forward through the pool calls this, with `None` when it kept no
    /// trail, so a trail never outlives the state it describes.
    pub fn set_trail(&mut self, trail: Option<RecurrentTrail>) {
        self.trail = trail;
    }

    /// Undo the last `rejected` positions of the forward that produced `slot_idx`'s state.
    /// Fails, leaving the pool untouched, unless the trail covers exactly that forward. The conv
    /// trail sets the length, since every forward through a pool advances its conv state; a
    /// conv-only pool runs no recurrence and so trails none.
    pub fn rewind(&mut self, slot_idx: usize, rejected: usize) -> Result<()> {
        if rejected == 0 {
            return Ok(());
        }
        let Some(trail) = self.trail.as_ref() else {
            hanzo_ml::bail!(
                "recurrent rewind of {rejected} for slot {slot_idx}: the last forward kept no trail"
            );
        };
        let len = trail.conv.len();
        let Some(row) = trail.slots.iter().position(|&s| s as usize == slot_idx) else {
            hanzo_ml::bail!("recurrent rewind: slot {slot_idx} was not in the last forward");
        };
        let moved = if self.conv_only() { 0 } else { len };
        let has_delta_tape = moved > 0
            && trail
                .delta_tape
                .as_ref()
                .is_some_and(|tape| tape.seq_len == moved);
        let recurrent_ok = trail.recurrent.len() == moved || has_delta_tape;
        if !recurrent_ok || trail.start_offsets.len() != trail.slots.len() {
            hanzo_ml::bail!(
                "recurrent rewind: the trail has {len} conv and {} recurrent positions (delta_tape={})",
                trail.recurrent.len(),
                trail.delta_tape.as_ref().map_or(0, |t| t.seq_len),
            );
        }
        if rejected >= len {
            hanzo_ml::bail!("recurrent rewind of {rejected} exceeds a trail of {len} positions");
        }
        let start = trail.start_offsets[row];
        if self.seqlen_offsets[slot_idx] != start + len {
            hanzo_ml::bail!(
                "recurrent rewind: slot {slot_idx} is at {}, the trail ends at {}",
                self.seqlen_offsets[slot_idx],
                start + len
            );
        }
        let keep = len - rejected;
        let conv = trail.conv[keep - 1]
            .narrow(0, row, 1)?
            .to_dtype(self.conv_state.dtype())?
            .contiguous()?;
        // A conv-only pool's recurrent state never moved, so it already is the kept one.
        let recurrent = if has_delta_tape {
            let tape = trail.delta_tape.as_ref().expect("checked has_delta_tape");
            let replayed = tape.replay_row(row, keep)?;
            Some(
                replayed
                    .to_dtype(self.recurrent_state.dtype())?
                    .contiguous()?,
            )
        } else {
            trail
                .recurrent
                .get(keep - 1)
                .map(|state| {
                    state
                        .narrow(0, row, 1)?
                        .to_dtype(self.recurrent_state.dtype())?
                        .contiguous()
                })
                .transpose()?
        };
        let offset = start + keep;
        self.conv_state.slice_set(&conv, 0, slot_idx)?;
        if let Some(recurrent) = recurrent {
            self.recurrent_state.slice_set(&recurrent, 0, slot_idx)?;
        }
        self.seqlen_offsets[slot_idx] = offset;
        Ok(())
    }

    /// Reset a specific slot's state to zeros
    pub fn reset_slot(&mut self, slot_idx: usize) -> Result<()> {
        if self.materialized {
            let (zero_conv, zero_recurrent) = self.config.zeros(1, &self.device)?;
            self.conv_state.slice_set(&zero_conv, 0, slot_idx)?;
            self.recurrent_state
                .slice_set(&zero_recurrent, 0, slot_idx)?;
        }
        self.seqlen_offsets[slot_idx] = 0;
        self.trail = None;
        Ok(())
    }

    /// Reset all slots
    pub fn reset(&mut self) -> Result<()> {
        if self.materialized {
            let new_conv = self.conv_state.zeros_like()?;
            let new_recurrent = self.recurrent_state.zeros_like()?;
            self.device.synchronize()?;
            self.conv_state = new_conv;
            self.recurrent_state = new_recurrent;
            self.generation = self.generation.wrapping_add(1);
        }
        self.seqlen_offsets.fill(0);
        self.trail = None;
        self.free_slots = (0..self.capacity).rev().collect();
        Ok(())
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Generation counter incremented on every backing-storage reallocation (`grow`/`reset`).
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Whether the pool holds a conv state alone; its one scalar per slot never moves.
    pub fn conv_only(&self) -> bool {
        self.config.state_dims.is_empty()
    }

    pub fn num_free_slots(&self) -> usize {
        self.free_slots.len()
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn config(&self) -> &RecurrentLayerConfig {
        &self.config
    }
}

/// Per-layer cache that can be either attention (KV) or recurrent (state pool)
#[derive(Clone, Debug)]
pub enum HybridLayerCache {
    Attention(KvCache),
    Recurrent(RecurrentStatePool),
}

impl HybridLayerCache {
    pub fn reset(&mut self) {
        match self {
            Self::Attention(kv) => kv.reset(),
            Self::Recurrent(pool) => {
                let _ = pool.reset();
            }
        }
    }

    pub fn as_kv_cache(&self) -> Option<&KvCache> {
        match self {
            Self::Attention(kv) => Some(kv),
            Self::Recurrent(_) => None,
        }
    }

    pub fn as_kv_cache_mut(&mut self) -> Option<&mut KvCache> {
        match self {
            Self::Attention(kv) => Some(kv),
            Self::Recurrent(_) => None,
        }
    }

    pub fn as_recurrent_pool(&self) -> Option<&RecurrentStatePool> {
        match self {
            Self::Attention(_) => None,
            Self::Recurrent(pool) => Some(pool),
        }
    }

    pub fn as_recurrent_pool_mut(&mut self) -> Option<&mut RecurrentStatePool> {
        match self {
            Self::Attention(_) => None,
            Self::Recurrent(pool) => Some(pool),
        }
    }
}

/// Layer type indicator for hybrid models
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HybridLayerType {
    Attention,
    Recurrent,
}

/// Configuration of one recurrent state pool
#[derive(Clone, Debug)]
pub struct RecurrentLayerConfig {
    /// Dimension of the convolution state
    pub conv_dim: usize,
    /// Kernel size for causal conv1d
    pub conv_width: usize,
    /// Shape of the recurrent state per slot.
    /// For Mamba: [n_heads, head_dim, d_state]
    /// For GDN: [n_v_heads, key_dim, value_dim]
    /// Empty for a conv-only pool, whose one scalar per slot no forward moves.
    pub state_dims: Vec<usize>,
    pub conv_dtype: DType,
    pub state_dtype: DType,
}

impl RecurrentLayerConfig {
    /// Device bytes occupied by a single slot of this layer's conv + recurrent state.
    pub fn per_slot_bytes(&self) -> usize {
        let conv_elems = self.conv_dim.saturating_mul(self.conv_width);
        let conv_bytes = conv_elems.saturating_mul(self.conv_dtype.size_in_bytes());
        let state_elems: usize = if self.state_dims.is_empty() {
            1
        } else {
            self.state_dims
                .iter()
                .copied()
                .fold(1usize, usize::saturating_mul)
        };
        let state_bytes = state_elems.saturating_mul(self.state_dtype.size_in_bytes());
        conv_bytes.saturating_add(state_bytes)
    }

    /// Zeroed conv and recurrent state for `slots` slots.
    fn zeros(&self, slots: usize, device: &Device) -> Result<(Tensor, Tensor)> {
        let conv = Tensor::zeros(
            (slots, self.conv_dim, self.conv_width),
            self.conv_dtype,
            device,
        )?;
        let mut shape = vec![slots];
        shape.extend_from_slice(&self.state_dims);
        let recurrent = Tensor::zeros(shape, self.state_dtype, device)?;
        Ok((conv, recurrent))
    }
}

/// Compute a safe maximum recurrent-state slot cap given free device memory, per-slot bytes,
/// currently allocated slots, configured `max_num_seqs`, and an optional explicit override
/// (`ENGINE_RECURRENT_POOL_MAX_SLOTS` / `HANZO_RECURRENT_POOL_MAX_SLOTS`).
///
/// Accounts for activation headroom (up to 1.5 GiB or 25% of free memory) and peak copy-on-grow
/// memory (`~1.5x` target slots while copying old -> new pool tensors) so concurrent bursts queue
/// cleanly in the scheduler rather than OOMing mid-growth.
pub fn compute_safe_recurrent_pool_cap(
    available_vram_bytes: usize,
    per_slot_bytes: usize,
    current_slots: usize,
    max_num_seqs: usize,
    env_override: Option<usize>,
) -> usize {
    let seq_cap = max_num_seqs.max(1);
    if let Some(explicit) = env_override.filter(|&n| n >= 1) {
        return explicit.min(seq_cap);
    }
    if per_slot_bytes == 0 {
        return seq_cap;
    }
    const MAX_RESERVE_BYTES: usize = 1_536 * 1024 * 1024;
    let reserve = (available_vram_bytes / 4).min(MAX_RESERVE_BYTES);
    let usable = available_vram_bytes.saturating_sub(reserve);
    let extra_slots = usable / per_slot_bytes;
    let max_from_vram = extra_slots.saturating_add(current_slots).saturating_mul(2) / 3;
    max_from_vram.max(current_slots.max(1)).min(seq_cap)
}

/// Configuration for creating a hybrid cache
#[derive(Clone, Debug)]
pub struct HybridCacheConfig {
    pub layer_types: Vec<HybridLayerType>,
    pub max_seq_len: usize,
    /// One per recurrent pool, in cache order: one for each `Recurrent` layer, then side pools,
    /// which sit after the layers, from index `layer_types.len()` on.
    pub pools: Vec<RecurrentLayerConfig>,
    /// Per-token K/V caches after the side pools, each a second row set some attention layer
    /// keeps beside its own K/V (zen6's sparse-attention index). They batch, split, trim and
    /// reset with the attention layers' caches.
    pub side_kv: usize,
    /// Optional recurrent-layer index from which layer pools are allocated lazily (`0` device
    /// bytes until first actual forward/restore). Side pools (e.g. n-gram) remain eager.
    pub lazy_recurrent_from: Option<usize>,
}

impl HybridCacheConfig {
    /// `layer_types` with `pool` for every recurrent layer and no side pools.
    pub fn uniform(
        layer_types: Vec<HybridLayerType>,
        max_seq_len: usize,
        pool: RecurrentLayerConfig,
    ) -> Self {
        let recurrent = layer_types
            .iter()
            .filter(|&&t| t == HybridLayerType::Recurrent)
            .count();
        Self {
            pools: vec![pool; recurrent],
            layer_types,
            max_seq_len,
            side_kv: 0,
            lazy_recurrent_from: None,
        }
    }
}

/// Hybrid cache that stores per-layer caches for mixed attention/recurrent models
///
/// For continuous batching:
/// - Attention layers use standard KV cache with batching support
/// - Recurrent layers use RecurrentStatePool with indexed access via state_indices
#[derive(Clone, Debug)]
pub struct HybridCache {
    pub caches: Vec<HybridLayerCache>,
    config: HybridCacheConfig,
    /// Current batch's state indices for recurrent pool access.
    /// Set by clone_in_cache before forward, used by model during forward.
    /// Shape: (batch_size,) containing pool slot indices.
    state_indices: Option<Tensor>,
    /// Host mirror of `state_indices`. The decode forward reads slots from here to
    /// gather/scatter recurrent state via constant-offset `narrow`/`slice_set` with NO
    /// device->host sync, so the GDN decode path stays capturable by a CUDA/HIP graph
    /// (a `state_indices.to_vec1()` would abort stream capture).
    state_indices_host: Option<Vec<u32>>,
    /// Tokens per sequence in the next forward when it verifies staged drafts, anchor included.
    verify_len: Option<usize>,
    /// Optional per-attention-layer Unlimited QSA Sliding Window state (lazily populated only
    /// when [`QsaSlidingWindowConfig::global`] is active; empty when disabled).
    pub qsa_sliding: Vec<Option<QsaSlidingLayerState>>,
    /// Optional per-attention-layer Zen 8 Eviction-to-TTT-MLP transactional fast-weight state
    /// (lazily populated only when [`super::zen8_ttt::Zen8TttConfig::global`] is active; empty
    /// when disabled).
    pub zen8_ttt: Vec<Option<Zen8TttLayerState>>,
}

impl HybridCache {
    pub const CACHE_GROW_SIZE: usize = 512;

    pub fn new(config: HybridCacheConfig, device: &Device) -> Result<Self> {
        let mut pools = config.pools.iter();
        let mut caches = Vec::with_capacity(config.layer_types.len() + config.pools.len());
        let mut recurrent_idx = 0usize;

        let (attn_max_seq, attn_init_cap) = match QsaSlidingWindowConfig::global() {
            Some(sw_cfg) => {
                let est_cap = sw_cfg
                    .sink_tokens
                    .saturating_add(sw_cfg.landmark_tokens)
                    .saturating_add(sw_cfg.window_tokens)
                    .max(1);
                let padded_max = est_cap.next_multiple_of(Self::CACHE_GROW_SIZE);
                (config.max_seq_len.max(padded_max), est_cap)
            }
            None => (config.max_seq_len, Self::CACHE_GROW_SIZE),
        };

        for layer_type in &config.layer_types {
            let cache = match layer_type {
                HybridLayerType::Attention => HybridLayerCache::Attention(KvCache::new_normal(
                    2,
                    attn_max_seq,
                    attn_init_cap,
                )),
                HybridLayerType::Recurrent => {
                    let Some(pool) = pools.next() else {
                        hanzo_ml::bail!("hybrid cache: more recurrent layers than pools");
                    };
                    let lazy = config
                        .lazy_recurrent_from
                        .is_some_and(|from| recurrent_idx >= from);
                    recurrent_idx += 1;
                    let state_pool = if lazy {
                        RecurrentStatePool::new_lazy(pool.clone(), device)?
                    } else {
                        RecurrentStatePool::new(pool.clone(), device)?
                    };
                    HybridLayerCache::Recurrent(state_pool)
                }
            };
            caches.push(cache);
        }
        // The pools left over are side pools, after the layers; the side K/V caches follow them.
        for pool in pools {
            caches.push(HybridLayerCache::Recurrent(RecurrentStatePool::new(
                pool.clone(),
                device,
            )?));
        }
        for _ in 0..config.side_kv {
            caches.push(HybridLayerCache::Attention(KvCache::new_normal(
                2,
                attn_max_seq,
                attn_init_cap,
            )));
        }

        Ok(Self {
            caches,
            config,
            state_indices: None,
            state_indices_host: None,
            verify_len: None,
            qsa_sliding: Vec::new(),
            zen8_ttt: Vec::new(),
        })
    }

    /// Announce the next forward: `Some(n)` when it verifies staged drafts, `n` tokens per
    /// sequence with the anchor. Set before every forward, so it never describes an older one.
    pub fn expect_verify(&mut self, verify_len: Option<usize>) {
        self.verify_len = verify_len;
    }

    /// Whether a forward of `seq_len` tokens is the announced verify, and so must keep a trail.
    pub fn records_trail(&self, seq_len: usize) -> bool {
        self.verify_len == Some(seq_len)
    }

    /// Tokens the recurrent pools have consumed for `slot_idx`. `None` without a recurrent
    /// pool, or when active pools disagree. Untouched higher-pass pools (at offset `0`) are
    /// allowed so looped models running fewer than `max_passes` still report their active offset.
    pub fn recurrent_offset(&self, slot_idx: usize) -> Option<usize> {
        let mut offsets = self.caches.iter().filter_map(|cache| match cache {
            HybridLayerCache::Recurrent(pool) => Some(pool.get_seqlen_offset(slot_idx)),
            HybridLayerCache::Attention(_) => None,
        });
        let first = offsets.next()?;
        offsets
            .all(|offset| offset == first || offset == 0)
            .then_some(first)
    }

    /// Total device bytes currently allocated across all materialized recurrent pools.
    pub fn allocated_recurrent_bytes(&self) -> usize {
        self.caches
            .iter()
            .filter_map(HybridLayerCache::as_recurrent_pool)
            .map(RecurrentStatePool::allocated_bytes)
            .sum()
    }

    /// Total device bytes required per sequence slot across all materialized recurrent pools.
    pub fn per_slot_recurrent_bytes(&self) -> usize {
        self.caches
            .iter()
            .filter_map(HybridLayerCache::as_recurrent_pool)
            .filter(|pool| pool.is_materialized())
            .map(RecurrentStatePool::per_slot_bytes)
            .sum()
    }

    /// Minimum current slot capacity across all recurrent pools (`0` if none exist).
    pub fn min_recurrent_capacity(&self) -> usize {
        self.caches
            .iter()
            .filter_map(HybridLayerCache::as_recurrent_pool)
            .map(RecurrentStatePool::capacity)
            .min()
            .unwrap_or(0)
    }

    /// Effective upper bound on concurrent recurrent slots across all pools.
    pub fn max_recurrent_slots(&self) -> Option<usize> {
        self.caches
            .iter()
            .filter_map(HybridLayerCache::as_recurrent_pool)
            .filter_map(RecurrentStatePool::max_capacity)
            .min()
    }

    /// Effective concurrent slot limit across all recurrent pools: the tighter of
    /// each pool's current allocated `capacity` and configured `max_capacity`.
    pub fn effective_recurrent_capacity(&self) -> usize {
        let min_cap = self.min_recurrent_capacity();
        match self.max_recurrent_slots() {
            Some(max_cap) => min_cap.min(max_cap),
            None => min_cap,
        }
    }

    /// Apply a maximum concurrent recurrent slot cap across all recurrent pools.
    pub fn set_max_recurrent_slots(&mut self, max_slots: Option<usize>) {
        for cache in &mut self.caches {
            if let HybridLayerCache::Recurrent(pool) = cache {
                pool.set_max_capacity(max_slots);
            }
        }
    }

    /// Undo the last `rejected` positions of the latest forward, in every active recurrent pool.
    pub fn rewind_recurrent(&mut self, slot_idx: usize, rejected: usize) -> Result<()> {
        for cache in &mut self.caches {
            if let HybridLayerCache::Recurrent(pool) = cache {
                if !pool.is_materialized() || pool.get_seqlen_offset(slot_idx) == 0 {
                    continue;
                }
                pool.rewind(slot_idx, rejected)?;
            }
        }
        Ok(())
    }

    /// Allocate state slots for a new sequence across all recurrent pools.
    /// Returns the slot index (same for all pools).
    pub fn allocate_seq(&mut self) -> Option<usize> {
        // Collect recurrent layer indices once so rollback can target only recurrent pools.
        let recurrent_layers: Vec<usize> = self
            .caches
            .iter()
            .enumerate()
            .filter_map(|(idx, cache)| match cache {
                HybridLayerCache::Recurrent(_) => Some(idx),
                HybridLayerCache::Attention(_) => None,
            })
            .collect();

        let mut expected_slot = None;
        let mut allocated_slots = Vec::new();

        for &layer_idx in &recurrent_layers {
            let slot_idx = {
                let HybridLayerCache::Recurrent(pool) = &mut self.caches[layer_idx] else {
                    unreachable!("recurrent_layers only contains recurrent entries");
                };
                match pool.allocate() {
                    Some(idx) => idx,
                    None => {
                        for (&rollback_layer_idx, &rollback_slot_idx) in
                            recurrent_layers.iter().zip(allocated_slots.iter())
                        {
                            if let HybridLayerCache::Recurrent(pool) =
                                &mut self.caches[rollback_layer_idx]
                            {
                                pool.free(rollback_slot_idx);
                            }
                        }
                        // Propagate the tightest pool ceiling to all layers so subsequent
                        // attempts fail fast instead of growing earlier layers and OOMing late.
                        let cap = self.min_recurrent_capacity().max(1);
                        let tighter = self
                            .max_recurrent_slots()
                            .map_or(cap, |existing| existing.min(cap));
                        self.set_max_recurrent_slots(Some(tighter));
                        return None;
                    }
                }
            };

            if let Some(expected) = expected_slot {
                if slot_idx != expected {
                    static SLOT_MISMATCH_WARN_LIMITER: crate::engine::WarnRateLimiter =
                        crate::engine::WarnRateLimiter::from_secs(5);
                    if let Some(suppressed) = SLOT_MISMATCH_WARN_LIMITER.check() {
                        tracing::warn!(
                            expected,
                            got = slot_idx,
                            suppressed,
                            "Hybrid recurrent pool slot mismatch: expected {expected}, got {slot_idx}. Rolling back allocation."
                        );
                    } else {
                        tracing::debug!(
                            expected,
                            got = slot_idx,
                            "Hybrid recurrent pool slot mismatch: expected {expected}, got {slot_idx}. Rolling back allocation."
                        );
                    }
                    if let HybridLayerCache::Recurrent(pool) = &mut self.caches[layer_idx] {
                        pool.free(slot_idx);
                    }
                    for (&rollback_layer_idx, &rollback_slot_idx) in
                        recurrent_layers.iter().zip(allocated_slots.iter())
                    {
                        if let HybridLayerCache::Recurrent(pool) =
                            &mut self.caches[rollback_layer_idx]
                        {
                            pool.free(rollback_slot_idx);
                        }
                    }
                    return None;
                }
            } else {
                expected_slot = Some(slot_idx);
            }

            allocated_slots.push(slot_idx);
        }

        expected_slot
    }

    /// Free state slots for a sequence across all recurrent pools.
    pub fn free_seq(&mut self, slot_idx: usize) {
        for cache in &mut self.caches {
            if let HybridLayerCache::Recurrent(pool) = cache {
                pool.free(slot_idx);
            }
        }
    }

    /// Reset a specific sequence's state in all recurrent pools.
    pub fn reset_seq(&mut self, slot_idx: usize) -> Result<()> {
        for cache in &mut self.caches {
            if let HybridLayerCache::Recurrent(pool) = cache {
                pool.reset_slot(slot_idx)?;
            }
        }
        Ok(())
    }

    /// Reset a specific sequence's recurrent state in abandoned higher-pass layer pools
    /// (`keep_from_layer..self.num_layers()`), leaving stock pass-0 layers, retained passes, and
    /// side pools (e.g. n-gram at `>= self.num_layers()`) untouched.
    ///
    /// Called when adaptive / auto recurrence halts early and monotonically narrows a sequence's
    /// active pass depth, ensuring abandoned higher-pass banks drop back to `seqlen_offset == 0`
    /// instead of remaining stale at an older token offset.
    pub fn reset_seq_higher_passes(
        &mut self,
        slot_idx: usize,
        keep_from_layer: usize,
    ) -> Result<()> {
        let end = self.config.layer_types.len();
        if keep_from_layer >= end {
            return Ok(());
        }
        let single_seq = self
            .state_indices_host
            .as_ref()
            .is_some_and(|s| s.len() == 1);
        for cache in &mut self.caches[keep_from_layer..end] {
            match cache {
                HybridLayerCache::Recurrent(pool) => {
                    pool.reset_slot(slot_idx)?;
                }
                HybridLayerCache::Attention(kv) if single_seq => {
                    kv.reset();
                }
                HybridLayerCache::Attention(_) => {}
            }
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        for cache in &mut self.caches {
            cache.reset();
        }
        self.reset_qsa_sliding();
        self.reset_zen8_ttt();
    }

    /// Reset all per-layer Unlimited QSA Sliding Window metadata without touching recurrent pools.
    pub fn reset_qsa_sliding(&mut self) {
        for state in self.qsa_sliding.iter_mut().flatten() {
            state.reset();
        }
    }

    /// Reset all per-layer Zen 8 TTT-MLP fast weights to their initial anchors without touching
    /// recurrent pools.
    pub fn reset_zen8_ttt(&mut self) {
        for state in self.zen8_ttt.iter_mut().flatten() {
            let _ = state.reset();
        }
    }

    /// Ensure and return the mutable [`QsaSlidingLayerState`] for attention layer `ordinal`.
    pub fn qsa_sliding_state_mut(
        &mut self,
        ordinal: usize,
        cfg: QsaSlidingWindowConfig,
        ratio: usize,
    ) -> Result<&mut QsaSlidingLayerState> {
        if self.qsa_sliding.len() <= ordinal {
            self.qsa_sliding.resize_with(ordinal + 1, || None);
        }
        let slot = &mut self.qsa_sliding[ordinal];
        let needs_init = match slot {
            None => true,
            Some(existing) => existing.zones != cfg.aligned_zones(ratio)?,
        };
        if needs_init {
            *slot = Some(QsaSlidingLayerState::new(cfg, ratio)?);
        }
        Ok(slot.as_mut().unwrap())
    }

    /// Model layers. Side pools follow them in `caches`, so this is not `caches.len()`.
    pub fn num_layers(&self) -> usize {
        self.config.layer_types.len()
    }

    pub fn layer_types(&self) -> &[HybridLayerType] {
        &self.config.layer_types
    }

    pub fn config(&self) -> &HybridCacheConfig {
        &self.config
    }

    /// Get a mutable reference to a specific layer's cache; side pools follow from `num_layers()`
    pub fn get_mut(&mut self, layer: usize) -> Option<&mut HybridLayerCache> {
        self.caches.get_mut(layer)
    }

    /// Get a reference to a specific layer's cache; side pools follow from `num_layers()`
    pub fn get(&self, layer: usize) -> Option<&HybridLayerCache> {
        self.caches.get(layer)
    }

    /// Set the state indices for the current batch.
    /// Called by HybridCacheManager::clone_in_cache before forward.
    pub fn set_state_indices(&mut self, indices: Option<Tensor>) {
        self.state_indices = indices;
    }

    /// Set the host mirror of the state indices for the current batch. Kept in lockstep
    /// with `set_state_indices` so the model can read slots without a device sync.
    pub fn set_state_indices_host(&mut self, indices: Option<Vec<u32>>) {
        self.state_indices_host = indices;
    }

    /// Get the state indices for the current batch.
    /// Used by the model during forward to access recurrent state pool.
    pub fn state_indices(&self) -> Option<&Tensor> {
        self.state_indices.as_ref()
    }

    /// Get the host slot indices for the current batch (sync-free path).
    pub fn state_indices_host(&self) -> Option<&[u32]> {
        self.state_indices_host.as_deref()
    }

    /// Monotonic generation across all recurrent state pools. Advances whenever any
    /// pool reallocates its backing tensors (`grow` or `reset`), so captured CUDA/ROCm
    /// decode graphs referencing previous device pointers are invalidated before replay.
    pub fn recurrent_pool_generation(&self) -> u64 {
        self.caches
            .iter()
            .filter_map(|cache| match cache {
                HybridLayerCache::Recurrent(pool) => Some(pool.generation()),
                HybridLayerCache::Attention(_) => None,
            })
            .fold(0u64, u64::wrapping_add)
    }
}

impl PastKvLenCache for HybridCache {
    fn get_past_kv_len(&self) -> Result<usize> {
        for cache in &self.caches {
            if let HybridLayerCache::Attention(kv) = cache {
                return Ok(kv.current_seq_len());
            }
        }
        Ok(0)
    }
}

impl HybridCache {
    /// Truncate all attention layer KV caches to the given sequence length.
    /// Recurrent layers are unchanged: `rewind_recurrent` undoes a verify, snapshot/restore
    /// anything older. Untouched higher-pass attention caches (`current_seq_len <= len`) are
    /// left untouched so `set_len` never inflates an empty pass bank.
    pub fn truncate_attention_to(&mut self, len: usize) -> Result<()> {
        for cache in &mut self.caches {
            if let HybridLayerCache::Attention(kv) = cache {
                if kv.current_seq_len() > len {
                    kv.set_len(len)?;
                }
            }
        }
        Ok(())
    }
}

/// Snapshot of a single recurrent pool's state for prefix caching. Recurrent state cannot be
/// rewound, so a snapshot serves exactly one prefix: the first `seqlen_offset` tokens.
#[derive(Clone, Debug)]
pub struct RecurrentStateSnapshot {
    pub conv_state: Tensor,
    pub recurrent_state: Tensor,
    pub seqlen_offset: usize,
}

impl RecurrentStateSnapshot {
    /// Zero-byte placeholder snapshot for an untouched or unmaterialized recurrent pool slot
    /// (`seqlen_offset == 0`). Preserves configured dtypes without allocating device memory.
    pub fn empty(conv_dtype: DType, state_dtype: DType) -> Result<Self> {
        Ok(Self {
            conv_state: Tensor::zeros((0,), conv_dtype, &Device::Cpu)?,
            recurrent_state: Tensor::zeros((0,), state_dtype, &Device::Cpu)?,
            seqlen_offset: 0,
        })
    }

    /// Whether this snapshot represents an untouched zero state holding `0` device bytes.
    pub fn is_empty(&self) -> bool {
        self.seqlen_offset == 0 && self.conv_state.elem_count() == 0
    }

    /// Deep-copy the snapshot tensors (zero-allocation clone when `is_empty()`).
    pub fn deep_copy(&self) -> Result<Self> {
        if self.is_empty() {
            Ok(self.clone())
        } else {
            Ok(Self {
                conv_state: self.conv_state.copy()?,
                recurrent_state: self.recurrent_state.copy()?,
                seqlen_offset: self.seqlen_offset,
            })
        }
    }

    /// Device bytes this snapshot holds.
    pub fn bytes(&self) -> usize {
        if self.is_empty() {
            return 0;
        }
        [&self.conv_state, &self.recurrent_state]
            .into_iter()
            .map(|t| t.elem_count() * t.dtype().size_in_bytes())
            .sum()
    }

    /// Transfer this snapshot's conv and recurrent tensors onto `device` (no-op clone when empty
    /// or already resident on `device`). Used for Host RAM ↔ GPU idle-session flexing and
    /// host-tiered cross-user prefix sharing.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        if self.is_empty() {
            return Ok(self.clone());
        }
        let conv_state = if self.conv_state.device().same_device(device) {
            self.conv_state.contiguous()?
        } else {
            self.conv_state.to_device(device)?.contiguous()?
        };
        let recurrent_state = if self.recurrent_state.device().same_device(device) {
            self.recurrent_state.contiguous()?
        } else {
            self.recurrent_state.to_device(device)?.contiguous()?
        };
        Ok(Self {
            conv_state,
            recurrent_state,
            seqlen_offset: self.seqlen_offset,
        })
    }

    /// Whether this snapshot's tensors reside on host CPU RAM (or hold 0 bytes).
    pub fn is_on_cpu(&self) -> bool {
        self.is_empty()
            || (self.conv_state.device().is_cpu() && self.recurrent_state.device().is_cpu())
    }

    /// GPU accelerator VRAM bytes held by this snapshot (`0` when empty or host-resident).
    pub fn gpu_bytes(&self) -> usize {
        if self.is_empty() {
            return 0;
        }
        let mut total = 0usize;
        if !self.conv_state.device().is_cpu() {
            total += self.conv_state.elem_count() * self.conv_state.dtype().size_in_bytes();
        }
        if !self.recurrent_state.device().is_cpu() {
            total +=
                self.recurrent_state.elem_count() * self.recurrent_state.dtype().size_in_bytes();
        }
        total
    }

    /// Host CPU RAM bytes held by this snapshot (`0` when empty or GPU-resident).
    pub fn host_bytes(&self) -> usize {
        self.bytes().saturating_sub(self.gpu_bytes())
    }
}

impl HybridCache {
    /// Check whether a cached prefix `snapshots` vector has every recurrent pool required for a
    /// sequence running up to `required_layer_pools` layer pools populated at `expected_len`
    /// (including all trailing side pools such as n-gram at `>= total_layer_pools`), while
    /// allowing unused higher-pass pools (`required_layer_pools..total_layer_pools`) to be either
    /// `expected_len` or `0`.
    pub fn recurrent_prefix_snapshots_valid(
        &self,
        snapshots: &[RecurrentStateSnapshot],
        expected_len: usize,
        required_layer_pools: Option<usize>,
    ) -> bool {
        let total_layer_pools = self
            .config
            .layer_types
            .iter()
            .filter(|&&t| t == HybridLayerType::Recurrent)
            .count();
        let expected_pools = self
            .caches
            .iter()
            .filter(|c| matches!(c, HybridLayerCache::Recurrent(_)))
            .count();
        if snapshots.len() != expected_pools || snapshots.is_empty() {
            return false;
        }
        let req = required_layer_pools
            .unwrap_or(total_layer_pools)
            .min(total_layer_pools);
        snapshots.iter().enumerate().all(|(idx, snap)| {
            if idx < req || idx >= total_layer_pools {
                snap.seqlen_offset == expected_len
            } else {
                snap.seqlen_offset == expected_len || snap.seqlen_offset == 0
            }
        })
    }

    /// Snapshot the recurrent state for a sequence at the given slot index.
    /// Returns one snapshot per recurrent pool, in cache order. Untouched / unmaterialized
    /// pools (e.g. unused higher recurrence passes) emit a zero-byte empty snapshot.
    #[allow(clippy::cast_possible_truncation)]
    pub fn snapshot_recurrent_state(&self, slot_idx: usize) -> Result<Vec<RecurrentStateSnapshot>> {
        let mut snapshots = Vec::new();
        for cache in &self.caches {
            if let HybridLayerCache::Recurrent(pool) = cache {
                if !pool.is_materialized() || pool.get_seqlen_offset(slot_idx) == 0 {
                    snapshots.push(RecurrentStateSnapshot::empty(
                        pool.config().conv_dtype,
                        pool.config().state_dtype,
                    )?);
                } else {
                    let idx_tensor = Tensor::from_vec(vec![slot_idx as u32], (1,), pool.device())?;
                    let conv = pool.gather_conv_state(&idx_tensor)?;
                    let recurrent = pool.gather_recurrent_state(&idx_tensor)?;
                    snapshots.push(RecurrentStateSnapshot {
                        conv_state: conv,
                        recurrent_state: recurrent,
                        seqlen_offset: pool.get_seqlen_offset(slot_idx),
                    });
                }
            }
        }
        Ok(snapshots)
    }

    /// Snapshot the recurrent state for `slot_idx` directly into Host CPU RAM (`0` GPU bytes
    /// retained by the returned snapshots).
    pub fn snapshot_recurrent_state_to_host(
        &self,
        slot_idx: usize,
    ) -> Result<Vec<RecurrentStateSnapshot>> {
        let snaps = self.snapshot_recurrent_state(slot_idx)?;
        let mut host_snaps = Vec::with_capacity(snaps.len());
        for snap in &snaps {
            host_snaps.push(snap.to_device(&Device::Cpu)?);
        }
        Ok(host_snaps)
    }

    /// Atomically flex an idle session's recurrent + Conv1D slot out of GPU VRAM into Host RAM
    /// and release `slot_idx` back to the recurrent pool for actively decoding users.
    pub fn flex_slot_to_host(&mut self, slot_idx: usize) -> Result<Vec<RecurrentStateSnapshot>> {
        let host_snaps = self.snapshot_recurrent_state_to_host(slot_idx)?;
        self.free_seq(slot_idx);
        Ok(host_snaps)
    }

    /// Restore a previously flexed host-RAM recurrent snapshot back into a freshly allocated GPU
    /// slot in this [`HybridCache`], rolling back the slot allocation if restoration fails.
    pub fn restore_slot_from_host(
        &mut self,
        snapshots: &[RecurrentStateSnapshot],
    ) -> Result<usize> {
        let Some(slot_idx) = self.allocate_seq() else {
            hanzo_ml::bail!(
                "HybridCache::restore_slot_from_host: failed to allocate GPU pool slot"
            );
        };
        if let Err(e) = self.restore_recurrent_state(slot_idx, snapshots) {
            self.free_seq(slot_idx);
            return Err(e);
        }
        Ok(slot_idx)
    }

    /// Restore recurrent state snapshots into the pool at the given slot index.
    /// Snapshots must be in the same order as returned by `snapshot_recurrent_state`.
    #[allow(clippy::cast_possible_truncation)]
    pub fn restore_recurrent_state(
        &mut self,
        slot_idx: usize,
        snapshots: &[RecurrentStateSnapshot],
    ) -> Result<()> {
        let expected_pools = self
            .caches
            .iter()
            .filter(|cache| matches!(cache, HybridLayerCache::Recurrent(_)))
            .count();
        if snapshots.len() != expected_pools {
            hanzo_ml::bail!(
                "Recurrent snapshot pool count mismatch: got {}, expected {}",
                snapshots.len(),
                expected_pools
            );
        }
        let mut snap_iter = snapshots.iter();
        for cache in &mut self.caches {
            if let HybridLayerCache::Recurrent(pool) = cache {
                if let Some(snap) = snap_iter.next() {
                    if snap.is_empty() {
                        if pool.is_materialized() {
                            pool.reset_slot(slot_idx)?;
                        } else {
                            pool.set_seqlen_offset(slot_idx, 0);
                            pool.set_trail(None);
                        }
                    } else {
                        pool.ensure_materialized()?;
                        let conv = snap.conv_state.to_device(pool.device())?;
                        let recurrent = snap.recurrent_state.to_device(pool.device())?;
                        pool.scatter_conv_state(&[slot_idx as u32], &conv)?;
                        pool.scatter_recurrent_state(&[slot_idx as u32], &recurrent)?;
                        pool.set_seqlen_offset(slot_idx, snap.seqlen_offset);
                        pool.set_trail(None);
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::gdn::{forward_pooled, GdnLayerCache, PoolSlots};

    const CONV: (usize, usize) = (2, 3);
    const STATE: [usize; 3] = [1, 2, 2];
    const LEN: usize = 3;

    fn config(state_dims: &[usize], conv_dtype: DType, state_dtype: DType) -> RecurrentLayerConfig {
        RecurrentLayerConfig {
            conv_dim: CONV.0,
            conv_width: CONV.1,
            state_dims: state_dims.to_vec(),
            conv_dtype,
            state_dtype,
        }
    }

    fn pool() -> Result<RecurrentStatePool> {
        let mut pool =
            RecurrentStatePool::new(config(&STATE, DType::F32, DType::F32), &Device::Cpu)?;
        assert_eq!((pool.allocate(), pool.allocate()), (Some(0), Some(1)));
        Ok(pool)
    }

    /// Deterministic values in [-1, 1).
    fn seeded(shape: &[usize], seed: usize) -> Result<Tensor> {
        let n = shape.iter().product::<usize>();
        let v = (0..n)
            .map(|i| ((i * 2654435761 + seed * 40503) % 1009) as f32 / 504.5 - 1.0)
            .collect::<Vec<_>>();
        Tensor::from_vec(v, shape, &Device::Cpu)
    }

    /// Entry `t`, batch row `row` holds the constant `10 t + row`, so a restored slot names the
    /// position and the row it came from.
    fn trail(slots: &[u32], start_offsets: &[usize]) -> Result<RecurrentTrail> {
        let at = |t: usize, tail: &[usize]| -> Result<Tensor> {
            let rows = (0..slots.len())
                .map(|row| {
                    let mut shape = vec![1];
                    shape.extend_from_slice(tail);
                    Tensor::full((10 * t + row) as f32, shape, &Device::Cpu)
                })
                .collect::<Result<Vec<_>>>()?;
            Tensor::cat(&rows, 0)
        };
        Ok(RecurrentTrail {
            slots: slots.to_vec(),
            start_offsets: start_offsets.to_vec(),
            conv: (0..LEN)
                .map(|t| at(t, &[CONV.0, CONV.1]))
                .collect::<Result<_>>()?,
            recurrent: (0..LEN).map(|t| at(t, &STATE)).collect::<Result<_>>()?,
            delta_tape: None,
        })
    }

    /// Every value of `slot`, conv then recurrent, as f32.
    fn slot_values(pool: &RecurrentStatePool, slot: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let flat = |t: &Tensor| t.i(slot)?.flatten_all()?.to_dtype(DType::F32)?.to_vec1();
        Ok((flat(&pool.conv_state)?, flat(&pool.recurrent_state)?))
    }

    /// Slots 1 and 0 ran a three-position forward as batch rows 0 and 1, from offsets 4 and 7.
    fn after_forward() -> Result<RecurrentStatePool> {
        let mut pool = pool()?;
        pool.set_seqlen_offset(1, 4 + LEN);
        pool.set_seqlen_offset(0, 7 + LEN);
        pool.set_trail(Some(trail(&[1, 0], &[4, 7])?));
        Ok(pool)
    }

    #[test]
    fn rewind_restores_the_kept_position_of_that_row_only() -> Result<()> {
        let mut pool = after_forward()?;
        let untouched = slot_values(&pool, 1)?;

        pool.rewind(0, 2)?;

        // Slot 0 is batch row 1, and keeping one of three positions is trail entry 0.
        let (conv, recurrent) = slot_values(&pool, 0)?;
        assert!(conv.iter().chain(&recurrent).all(|&v| v == 1.0));
        assert_eq!(pool.get_seqlen_offset(0), 7 + 1);
        assert_eq!(slot_values(&pool, 1)?, untouched);
        assert_eq!(pool.get_seqlen_offset(1), 4 + LEN);

        pool.rewind(1, 1)?;
        let (conv, recurrent) = slot_values(&pool, 1)?;
        assert!(conv.iter().chain(&recurrent).all(|&v| v == 10.0));
        assert_eq!(pool.get_seqlen_offset(1), 4 + 2);
        Ok(())
    }

    #[test]
    fn rewind_of_nothing_needs_no_trail() -> Result<()> {
        let mut pool = pool()?;
        pool.rewind(0, 0)
    }

    #[test]
    fn rewind_refuses_what_the_trail_does_not_cover() -> Result<()> {
        let mut bare = pool()?;
        assert!(bare.rewind(0, 1).is_err(), "no trail");

        let mut pool = after_forward()?;
        let before = (slot_values(&pool, 0)?, slot_values(&pool, 1)?);
        assert!(pool.rewind(0, LEN).is_err(), "every position rejected");
        assert!(pool.rewind(3, 1).is_err(), "slot outside the forward");

        pool.rewind(0, 1)?;
        let rewound = slot_values(&pool, 0)?;
        assert!(
            pool.rewind(0, 1).is_err(),
            "the trail no longer ends at the slot"
        );
        assert_eq!(slot_values(&pool, 0)?, rewound);
        assert_eq!(slot_values(&pool, 1)?, before.1);

        // A pool with recurrent state trails it at every position its conv trail covers.
        for cut in [1, LEN] {
            let mut pool = after_forward()?;
            let mut short = trail(&[1, 0], &[4, 7])?;
            short.recurrent.truncate(LEN - cut);
            pool.set_trail(Some(short));
            assert!(pool.rewind(0, 1).is_err(), "a recurrent trail {cut} short");
            assert_eq!(slot_values(&pool, 0)?, before.0);
        }
        Ok(())
    }

    #[test]
    fn state_replaced_outside_a_forward_drops_the_trail() -> Result<()> {
        let mut pool = after_forward()?;
        pool.reset_slot(1)?;
        assert!(pool.rewind(0, 1).is_err());

        let mut pool = after_forward()?;
        pool.free(1);
        assert!(pool.rewind(0, 1).is_err());
        Ok(())
    }

    #[test]
    fn only_the_announced_verify_keeps_a_trail() -> Result<()> {
        let mut cache = HybridCache::new(
            HybridCacheConfig::uniform(
                vec![HybridLayerType::Recurrent, HybridLayerType::Attention],
                16,
                config(&STATE, DType::F32, DType::F32),
            ),
            &Device::Cpu,
        )?;
        assert!(!cache.records_trail(4));
        cache.expect_verify(Some(4));
        assert!(cache.records_trail(4));
        assert!(!cache.records_trail(1) && !cache.records_trail(5));
        cache.expect_verify(None);
        assert!(!cache.records_trail(4));
        Ok(())
    }

    /// A conv-only layer: it notes its trail, keeps the last `CONV.1` raw inputs as its state
    /// (`GdnLayerCache::trail_conv`), and runs no recurrence.
    fn conv_only(cache: &mut GdnLayerCache, x: &Tensor) -> Result<Tensor> {
        cache.trail_conv(x)?;
        let seq_len = x.dim(1)?;
        let window = Tensor::cat(&[&cache.conv_state, &x.transpose(1, 2)?], 2)?;
        cache.conv_state = window.narrow(2, seq_len, CONV.1)?.contiguous()?;
        cache.seqlen_offset += seq_len;
        Ok(x.clone())
    }

    /// A conv-only pool keeps no recurrent trail. A verify through it, rejecting the tail, rewinds
    /// to the conv state that decoding the accepted tokens one at a time reaches, and the next true
    /// token lands where plain decoding put it.
    #[test]
    fn conv_only_pool_rewinds_on_its_conv_trail() -> Result<()> {
        const VERIFY: usize = 4;
        let (slot, prompt, kept) = (1usize, 2usize, 2usize);
        let stream = seeded(&[1, prompt + VERIFY, CONV.0], 1)?;
        let wrong = seeded(&[1, VERIFY - kept, CONV.0], 2)?;
        let indices = Tensor::from_vec(vec![slot as u32], 1, &Device::Cpu)?;
        let host = [slot as u32];
        let run = |pool: &mut RecurrentStatePool, x: &Tensor, trail: bool| {
            let slots = PoolSlots::Many {
                device: &indices,
                host: &host,
            };
            forward_pooled(pool, slots, 0, trail, |cache| conv_only(cache, x))
        };
        let prefilled = || -> Result<RecurrentStatePool> {
            let mut pool =
                RecurrentStatePool::new(config(&[], DType::F32, DType::F32), &Device::Cpu)?;
            assert_eq!((pool.allocate(), pool.allocate()), (Some(0), Some(1)));
            run(&mut pool, &stream.narrow(1, 0, prompt)?, false)?;
            Ok(pool)
        };

        let mut plain = prefilled()?;
        let mut states = Vec::with_capacity(VERIFY);
        for t in 0..VERIFY {
            run(&mut plain, &stream.narrow(1, prompt + t, 1)?, false)?;
            states.push(slot_values(&plain, slot)?);
        }

        let mut spec = prefilled()?;
        let verify = Tensor::cat(&[stream.narrow(1, prompt, kept)?, wrong], 1)?;
        run(&mut spec, &verify, true)?;
        spec.rewind(slot, VERIFY - kept)?;
        assert_eq!(spec.get_seqlen_offset(slot), prompt + kept);
        assert_eq!(slot_values(&spec, slot)?, states[kept - 1]);
        assert_eq!(slot_values(&spec, slot)?.1, vec![0.0]);

        run(&mut spec, &stream.narrow(1, prompt + kept, 1)?, false)?;
        assert_eq!(slot_values(&spec, slot)?, states[kept]);
        Ok(())
    }

    /// A GDN layer, an attention layer, and a conv-only side pool after them. Both pools keep a
    /// bf16 conv state beside an f32 recurrent state.
    fn side_cache() -> Result<HybridCache> {
        let mut cfg = HybridCacheConfig::uniform(
            vec![HybridLayerType::Recurrent, HybridLayerType::Attention],
            16,
            config(&STATE, DType::BF16, DType::F32),
        );
        cfg.pools.push(config(&[], DType::BF16, DType::F32));
        HybridCache::new(cfg, &Device::Cpu)
    }

    fn pool_at(cache: &HybridCache, idx: usize) -> &RecurrentStatePool {
        cache
            .get(idx)
            .and_then(HybridLayerCache::as_recurrent_pool)
            .expect("a recurrent pool")
    }

    #[test]
    fn side_pools_follow_the_layers_in_their_own_dtypes() -> Result<()> {
        let mut cache = side_cache()?;
        assert_eq!((cache.num_layers(), cache.caches.len()), (2, 3));
        assert!(cache
            .get(1)
            .and_then(HybridLayerCache::as_kv_cache)
            .is_some());

        // Five sequences outgrow the first four slots; every pool hands out the same ones.
        for want in 0..5 {
            assert_eq!(cache.allocate_seq(), Some(want));
        }
        for idx in [0, 2] {
            let pool = pool_at(&cache, idx);
            assert_eq!(pool.capacity(), 8);
            assert_eq!(
                (pool.conv_state.dtype(), pool.recurrent_state.dtype()),
                (DType::BF16, DType::F32)
            );
        }
        assert_eq!(pool_at(&cache, 2).recurrent_state.dims(), &[8]);

        // Fill slot 3 from f32 values: the conv state keeps them rounded to bf16, the recurrent
        // state keeps them exactly. Then snapshot it, wipe it, and restore it there and into slot 1.
        let slot = [3u32];
        let mut filled = Vec::new();
        for (seed, idx) in [(3, 0), (5, 2)] {
            let pool = cache
                .get_mut(idx)
                .and_then(HybridLayerCache::as_recurrent_pool_mut)
                .expect("a recurrent pool");
            let conv = seeded(&[1, CONV.0, CONV.1], seed)?;
            let mut shape = vec![1];
            shape.extend_from_slice(&pool.recurrent_state.dims()[1..]);
            let recurrent = seeded(&shape, seed + 1)?;
            pool.scatter_conv_state(&slot, &conv)?;
            pool.scatter_recurrent_state(&slot, &recurrent)?;
            pool.set_seqlen_offset(3, 9);

            let flat = |t: &Tensor| t.flatten_all()?.to_vec1::<f32>();
            let rounded = conv.to_dtype(DType::BF16)?.to_dtype(DType::F32)?;
            assert_ne!(flat(&rounded)?, flat(&conv)?);
            let want = (flat(&rounded)?, flat(&recurrent)?);
            assert_eq!(slot_values(pool, 3)?, want);
            filled.push(want);
        }

        let snaps = cache.snapshot_recurrent_state(3)?;
        assert_eq!(snaps.len(), 2);
        for snap in &snaps {
            assert_eq!(
                (snap.conv_state.dtype(), snap.recurrent_state.dtype()),
                (DType::BF16, DType::F32)
            );
            assert_eq!(snap.seqlen_offset, 9);
        }
        cache.reset_seq(3)?;
        assert_eq!(
            slot_values(pool_at(&cache, 2), 3)?.0,
            vec![0.0; CONV.0 * CONV.1]
        );

        for target in [3, 1] {
            cache.restore_recurrent_state(target, &snaps)?;
            for (idx, want) in [0, 2].into_iter().zip(&filled) {
                assert_eq!(&slot_values(pool_at(&cache, idx), target)?, want);
            }
            assert_eq!(cache.recurrent_offset(target), Some(9));
        }

        let short = HybridCacheConfig {
            layer_types: vec![HybridLayerType::Recurrent; 2],
            max_seq_len: 16,
            pools: vec![config(&STATE, DType::BF16, DType::F32)],
            side_kv: 0,
            lazy_recurrent_from: None,
        };
        assert!(HybridCache::new(short, &Device::Cpu).is_err());
        Ok(())
    }

    /// A verify rewinds every pool. The side pool's trail is conv alone, and its rewind must not
    /// fail the layers' rewind.
    #[test]
    fn rewind_reaches_a_conv_only_side_pool() -> Result<()> {
        let mut cache = side_cache()?;
        assert_eq!(
            (cache.allocate_seq(), cache.allocate_seq()),
            (Some(0), Some(1))
        );
        let mut conv_only = trail(&[1, 0], &[4, 7])?;
        conv_only.recurrent.clear();
        for (idx, trail) in [(0, trail(&[1, 0], &[4, 7])?), (2, conv_only)] {
            let pool = cache
                .get_mut(idx)
                .and_then(HybridLayerCache::as_recurrent_pool_mut)
                .expect("a recurrent pool");
            pool.set_seqlen_offset(1, 4 + LEN);
            pool.set_seqlen_offset(0, 7 + LEN);
            pool.set_trail(Some(trail));
        }

        cache.rewind_recurrent(0, 2)?;

        // Slot 0 is batch row 1, and keeping one of three positions is trail entry 0. The side
        // pool's scalar state was never moved, so it stays zero.
        assert_eq!(cache.recurrent_offset(0), Some(7 + 1));
        assert_eq!(cache.recurrent_offset(1), Some(4 + LEN));
        let (conv, recurrent) = slot_values(pool_at(&cache, 0), 0)?;
        assert!(conv.iter().chain(&recurrent).all(|&v| v == 1.0));
        let (conv, recurrent) = slot_values(pool_at(&cache, 2), 0)?;
        assert!(conv.iter().all(|&v| v == 1.0));
        assert_eq!(recurrent, vec![0.0]);
        Ok(())
    }

    #[test]
    fn reset_seq_and_double_free_preserve_concurrent_slots() -> Result<()> {
        let mut cache = side_cache()?;
        let s0 = cache.allocate_seq().expect("slot 0");
        let s1 = cache.allocate_seq().expect("slot 1");
        assert_ne!(s0, s1);

        {
            let pool = cache
                .get_mut(0)
                .and_then(HybridLayerCache::as_recurrent_pool_mut)
                .unwrap();
            let mut c_shape = pool.conv_state.dims().to_vec();
            c_shape[0] = 1;
            let mut r_shape = pool.recurrent_state.dims().to_vec();
            r_shape[0] = 1;
            let c0 =
                Tensor::full(7.0f32, c_shape, &Device::Cpu)?.to_dtype(pool.conv_state.dtype())?;
            let r0 = Tensor::full(9.0f32, r_shape, &Device::Cpu)?
                .to_dtype(pool.recurrent_state.dtype())?;
            pool.conv_state.slice_set(&c0, 0, s0)?;
            pool.recurrent_state.slice_set(&r0, 0, s0)?;
            pool.set_seqlen_offset(s0, 42);
        }

        cache.reset_seq(s1)?;
        assert_eq!(pool_at(&cache, 0).get_seqlen_offset(s0), 42);
        let (conv0, rec0) = slot_values(pool_at(&cache, 0), s0)?;
        assert!(conv0.iter().all(|&v| v == 7.0));
        assert!(rec0.iter().all(|&v| v == 9.0));

        cache.free_seq(s1);
        cache.free_seq(s1);
        let s2 = cache.allocate_seq().expect("slot 2");
        let s3 = cache.allocate_seq().expect("slot 3");
        assert_ne!(s2, s0);
        assert_ne!(s3, s0);
        assert_ne!(s2, s3);
        Ok(())
    }

    #[test]
    fn restore_recurrent_state_rejects_pool_count_mismatch() -> Result<()> {
        let mut cache = HybridCache::new(
            HybridCacheConfig {
                layer_types: vec![HybridLayerType::Recurrent, HybridLayerType::Attention],
                max_seq_len: 16,
                pools: vec![
                    config(&STATE, DType::F32, DType::F32),
                    config(&[], DType::F32, DType::F32),
                ],
                side_kv: 0,
                lazy_recurrent_from: None,
            },
            &Device::Cpu,
        )?;
        let slot = cache.allocate_seq().expect("slot");
        let snaps = cache.snapshot_recurrent_state(slot)?;
        assert_eq!(snaps.len(), 2);
        // Dropping a pool snapshot must fail rather than partially restoring only pool 0.
        assert!(cache.restore_recurrent_state(slot, &snaps[..1]).is_err());
        assert!(cache.restore_recurrent_state(slot, &[]).is_err());
        assert!(cache.restore_recurrent_state(slot, &snaps).is_ok());
        Ok(())
    }

    #[test]
    fn recurrent_pool_generation_advances_on_grow_and_reset_and_preserves_state() -> Result<()> {
        let mut cache = HybridCache::new(
            HybridCacheConfig::uniform(
                vec![
                    HybridLayerType::Recurrent,
                    HybridLayerType::Attention,
                    HybridLayerType::Recurrent,
                ],
                16,
                config(&STATE, DType::F32, DType::F32),
            ),
            &Device::Cpu,
        )?;
        assert_eq!(cache.recurrent_pool_generation(), 0);

        // Allocating within INITIAL_POOL_CAPACITY (4) does not reallocate storage.
        let mut slots = Vec::new();
        for _ in 0..INITIAL_POOL_CAPACITY {
            slots.push(cache.allocate_seq().expect("initial slot"));
        }
        assert_eq!(cache.recurrent_pool_generation(), 0);

        // Seed slot 0 so we can confirm grow() preserves existing state across reallocation.
        if let Some(HybridLayerCache::Recurrent(pool)) = cache.get_mut(0) {
            let conv = Tensor::full(3.5f32, (1, CONV.0, CONV.1), &Device::Cpu)?;
            let mut r_shape = vec![1];
            r_shape.extend_from_slice(&STATE);
            let rec = Tensor::full(-2.25f32, r_shape, &Device::Cpu)?;
            pool.conv_state.slice_set(&conv, 0, slots[0])?;
            pool.recurrent_state.slice_set(&rec, 0, slots[0])?;
        }

        // The 5th concurrent allocation triggers grow() on both recurrent pools (4 -> 8).
        let grown_slot = cache.allocate_seq().expect("grown slot");
        assert_eq!(grown_slot, INITIAL_POOL_CAPACITY);
        let gen_after_grow = cache.recurrent_pool_generation();
        assert_eq!(gen_after_grow, 2, "two recurrent pools each grew once");

        if let Some(HybridLayerCache::Recurrent(pool)) = cache.get(0) {
            let (conv, rec) = slot_values(pool, slots[0])?;
            assert!(conv.iter().all(|&v| v == 3.5));
            assert!(rec.iter().all(|&v| v == -2.25));
        }

        // Freeing and reallocating within the grown capacity keeps the generation steady.
        cache.free_seq(grown_slot);
        let reused = cache.allocate_seq().expect("reused slot");
        assert_eq!(reused, grown_slot);
        assert_eq!(cache.recurrent_pool_generation(), gen_after_grow);

        // Resetting reallocates zero tensors and must also bump generation.
        cache.reset();
        assert!(cache.recurrent_pool_generation() > gen_after_grow);
        Ok(())
    }

    #[test]
    fn lazy_higher_pass_pools_hold_zero_bytes_until_used_and_snapshot_zero_bytes() -> Result<()> {
        let base_pool_cfg = config(&STATE, DType::BF16, DType::F32);
        let side_pool_cfg = config(&[], DType::BF16, DType::F32);

        // Model with 1 base recurrent layer + 2 higher-pass recurrent layers + 1 eager side pool.
        let mut cache = HybridCache::new(
            HybridCacheConfig {
                layer_types: vec![
                    HybridLayerType::Recurrent, // pass 0 (eager)
                    HybridLayerType::Recurrent, // pass 1 (lazy)
                    HybridLayerType::Recurrent, // pass 2 (lazy)
                ],
                max_seq_len: 32,
                pools: vec![
                    base_pool_cfg.clone(),
                    base_pool_cfg.clone(),
                    base_pool_cfg.clone(),
                    side_pool_cfg.clone(),
                ],
                side_kv: 0,
                lazy_recurrent_from: Some(1),
            },
            &Device::Cpu,
        )?;
        let baseline = HybridCache::new(
            HybridCacheConfig {
                layer_types: vec![HybridLayerType::Recurrent],
                max_seq_len: 32,
                pools: vec![base_pool_cfg, side_pool_cfg],
                side_kv: 0,
                lazy_recurrent_from: None,
            },
            &Device::Cpu,
        )?;

        // Startup: 0 bytes allocated for pass 1 & pass 2 -> byte-exact match with 1-pass baseline.
        assert_eq!(
            cache.allocated_recurrent_bytes(),
            baseline.allocated_recurrent_bytes()
        );
        assert!(pool_at(&cache, 0).is_materialized());
        assert!(!pool_at(&cache, 1).is_materialized());
        assert!(!pool_at(&cache, 2).is_materialized());
        assert!(pool_at(&cache, 3).is_materialized()); // side pool remains eager

        // Growing past INITIAL_POOL_CAPACITY keeps lazy pools at 0 bytes and aligned slot ids.
        let mut slots = Vec::new();
        for _ in 0..=INITIAL_POOL_CAPACITY {
            slots.push(cache.allocate_seq().expect("slot"));
        }
        assert_eq!(pool_at(&cache, 1).capacity(), INITIAL_POOL_CAPACITY * 2);
        assert!(!pool_at(&cache, 1).is_materialized());
        assert_eq!(pool_at(&cache, 1).allocated_bytes(), 0);
        assert_eq!(pool_at(&cache, 2).allocated_bytes(), 0);

        // Advance pass 0 and side pool on slot 0 (passes=1 forward).
        for idx in [0, 3] {
            let pool = cache
                .get_mut(idx)
                .and_then(HybridLayerCache::as_recurrent_pool_mut)
                .unwrap();
            let conv = seeded(&[1, CONV.0, CONV.1], 11)?;
            pool.scatter_conv_state(&[0], &conv)?;
            pool.set_seqlen_offset(0, 7);
        }
        // Untouched lazy pools at offset 0 do not break recurrent_offset().
        assert_eq!(cache.recurrent_offset(0), Some(7));

        // Snapshotting slot 0 produces 0-byte empty snapshots for untouched lazy pools.
        let snaps = cache.snapshot_recurrent_state(0)?;
        assert_eq!(snaps.len(), 4);
        assert!(!snaps[0].is_empty());
        assert!(snaps[1].is_empty());
        assert_eq!(snaps[1].bytes(), 0);
        assert!(snaps[2].is_empty());
        assert_eq!(snaps[2].bytes(), 0);
        assert!(!snaps[3].is_empty());

        // Restoring into slot 1 keeps lazy pools unmaterialized (0 bytes).
        cache.restore_recurrent_state(1, &snaps)?;
        assert!(!pool_at(&cache, 1).is_materialized());
        assert!(!pool_at(&cache, 2).is_materialized());
        assert_eq!(cache.recurrent_offset(1), Some(7));

        // Materializing ONLY pass 1 via ensure_materialized allocates pass 1 at grown capacity
        // while pass 2 remains at 0 bytes.
        {
            let pool1 = cache
                .get_mut(1)
                .and_then(HybridLayerCache::as_recurrent_pool_mut)
                .unwrap();
            pool1.ensure_materialized()?;
            assert!(pool1.is_materialized());
            assert_eq!(pool1.conv_state.dim(0)?, INITIAL_POOL_CAPACITY * 2);
            pool1.set_seqlen_offset(0, 7);
        }
        assert!(!pool_at(&cache, 2).is_materialized());
        assert_eq!(pool_at(&cache, 2).allocated_bytes(), 0);
        Ok(())
    }

    #[test]
    fn rewind_via_delta_tape_matches_step_by_step() -> Result<()> {
        let dev = Device::Cpu;
        let (nh, kd, vd) = (2usize, 4usize, 4usize);
        let s = 5usize;
        let cfg = RecurrentLayerConfig {
            conv_dim: CONV.0,
            conv_width: CONV.1,
            state_dims: vec![nh, kd, vd],
            conv_dtype: DType::F32,
            state_dtype: DType::F32,
        };
        let mut pool = RecurrentStatePool::new(cfg, &dev)?;
        let slot = pool.allocate().expect("slot");

        let s0 = seeded(&[1, nh, kd, vd], 11)?;
        pool.recurrent_state.slice_set(&s0, 0, slot)?;
        pool.set_seqlen_offset(slot, 3);

        let q = seeded(&[1, s, nh, kd], 21)?;
        let k = seeded(&[1, s, nh, kd], 22)?;
        let v = seeded(&[1, s, nh, vd], 23)?;
        let g = Tensor::full(-0.2f32, (1, s, nh), &dev)?;
        let beta = Tensor::full(0.4f32, (1, s, nh), &dev)?;

        // Ground truth after keeping 2 of 5 verified positions (rejected = 3).
        let mut ref_state = s0.copy()?;
        for t in 0..2 {
            let _ = crate::models::gdn::gated_delta_rule_recurrence(
                &q.narrow(1, t, 1)?.contiguous()?,
                &k.narrow(1, t, 1)?.contiguous()?,
                &v.narrow(1, t, 1)?.contiguous()?,
                &g.narrow(1, t, 1)?.contiguous()?,
                &beta.narrow(1, t, 1)?.contiguous()?,
                &mut ref_state,
            )?;
        }

        // Run verify forward and install a DeltaTape-backed RecurrentTrail.
        let mut final_state = s0.copy()?;
        let _ = crate::models::gdn::gated_delta_rule_recurrence(
            &q,
            &k,
            &v,
            &g,
            &beta,
            &mut final_state,
        )?;
        pool.recurrent_state.slice_set(&final_state, 0, slot)?;
        pool.set_seqlen_offset(slot, 3 + s);

        let conv_trail: Vec<Tensor> = (0..s)
            .map(|t| Tensor::full((t + 1) as f32, (1, CONV.0, CONV.1), &dev))
            .collect::<Result<_>>()?;
        pool.set_trail(Some(RecurrentTrail {
            slots: vec![slot as u32],
            start_offsets: vec![3],
            conv: conv_trail,
            recurrent: Vec::new(),
            delta_tape: Some(GdnDeltaTape {
                base_state: s0,
                k,
                v,
                g,
                beta,
                seq_len: s,
            }),
        }));

        // Full accept (`rejected = 0`) is an O(1) no-op leaving final_state untouched.
        pool.rewind(slot, 0)?;
        assert_eq!(pool.get_seqlen_offset(slot), 3 + s);

        // Partial accept (`rejected = 3`, keeping 2 steps) replays steps 0..2 from base_state.
        pool.rewind(slot, 3)?;
        assert_eq!(pool.get_seqlen_offset(slot), 5);
        let (conv_vals, rec_vals) = slot_values(&pool, slot)?;
        assert!(conv_vals.iter().all(|&x| (x - 2.0).abs() < 1e-6));
        let want_rec = ref_state.flatten_all()?.to_vec1::<f32>()?;
        let max_err = rec_vals
            .iter()
            .zip(&want_rec)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            max_err < 1e-5,
            "DeltaTape rewind mismatch: max_err={max_err}"
        );
        Ok(())
    }

    #[test]
    fn mobile_and_single_seq_initial_pool_capacity_cuts_footprint_4x_and_grows() -> Result<()> {
        // Pure sizing logic: iOS always starts at 1; desktop defaults to 4, or 1 when max_seqs=1.
        assert_eq!(resolve_initial_pool_capacity(0, true), 1);
        assert_eq!(resolve_initial_pool_capacity(16, true), 1);
        assert_eq!(resolve_initial_pool_capacity(0, false), 4);
        assert_eq!(resolve_initial_pool_capacity(1, false), 1);
        assert_eq!(resolve_initial_pool_capacity(2, false), 2);
        assert_eq!(resolve_initial_pool_capacity(16, false), 4);

        // Pool with capacity=1 holds 1/4 the bytes of capacity=4 and doubles cleanly to 2 on demand.
        let cfg = config(&STATE, DType::BF16, DType::F32);
        let pool4 = RecurrentStatePool::new_with_capacity(cfg.clone(), &Device::Cpu, 4)?;
        let mut pool1 = RecurrentStatePool::new_with_capacity(cfg, &Device::Cpu, 1)?;
        assert_eq!(pool1.capacity(), 1);
        assert_eq!(pool1.allocated_bytes() * 4, pool4.allocated_bytes());

        let s0 = pool1.allocate().expect("initial slot 0");
        assert_eq!(s0, 0);
        assert_eq!(pool1.capacity(), 1);
        let s1 = pool1.allocate().expect("grown slot 1");
        assert_eq!(s1, 1);
        assert_eq!(pool1.capacity(), 2);
        Ok(())
    }

    #[test]
    fn bounded_recurrent_pool_caps_growth_and_recycles_freed_slots() -> Result<()> {
        let cfg = config(&STATE, DType::BF16, DType::F32);
        let hcfg = HybridCacheConfig::uniform(
            vec![
                HybridLayerType::Recurrent,
                HybridLayerType::Attention,
                HybridLayerType::Recurrent,
            ],
            256,
            cfg,
        );
        let mut cache = HybridCache::new(hcfg, &Device::Cpu)?;
        // Cap at 6 slots: initial 4 -> grows to 6 (never 8), then returns None for 7th.
        cache.set_max_recurrent_slots(Some(6));
        let mut slots = Vec::new();
        for _ in 0..6 {
            slots.push(cache.allocate_seq().expect("within bounded capacity"));
        }
        assert_eq!(cache.min_recurrent_capacity(), 6);
        assert_eq!(
            cache.allocate_seq(),
            None,
            "7th concurrent allocation must return None cleanly instead of OOM-growing"
        );
        // Freeing a slot makes it immediately available for a queued sequence.
        cache.free_seq(slots[2]);
        assert_eq!(cache.allocate_seq(), Some(slots[2]));
        assert_eq!(cache.allocate_seq(), None);

        // Safe cap computation under tight VRAM (e.g. 1.5 GiB free, 62 MiB/slot Zen 7).
        let zen7_slot = 62 * 1024 * 1024;
        let cap_tight = compute_safe_recurrent_pool_cap(1536 * 1024 * 1024, zen7_slot, 4, 32, None);
        assert!(
            (4..=16).contains(&cap_tight),
            "tight VRAM cap should stay bounded without doubling to 32, got {cap_tight}"
        );
        // Explicit override takes precedence (clamped to max_num_seqs).
        assert_eq!(
            compute_safe_recurrent_pool_cap(1536 * 1024 * 1024, zen7_slot, 4, 32, Some(10)),
            10
        );
        assert_eq!(
            compute_safe_recurrent_pool_cap(1536 * 1024 * 1024, zen7_slot, 4, 8, Some(16)),
            8
        );

        // Tighter max_recurrent_slots below allocated capacity must be respected by
        // `effective_recurrent_capacity()` so the scheduler never widens past the cap.
        let mut tighter_cache = HybridCache::new(
            HybridCacheConfig::uniform(
                vec![HybridLayerType::Recurrent, HybridLayerType::Attention],
                256,
                config(&STATE, DType::BF16, DType::F32),
            ),
            &Device::Cpu,
        )?;
        assert!(tighter_cache.min_recurrent_capacity() >= 1);
        tighter_cache.set_max_recurrent_slots(Some(2));
        assert_eq!(
            tighter_cache.effective_recurrent_capacity(),
            tighter_cache.min_recurrent_capacity().min(2)
        );
        Ok(())
    }

    #[test]
    fn higher_pass_reset_and_prefix_snapshot_validation_rejects_partial_pass_snapshots(
    ) -> Result<()> {
        let dev = Device::Cpu;
        let gdn_cfg = config(&STATE, DType::F32, DType::F32);
        let side_cfg = config(&[0], DType::F32, DType::F32);
        // Layout: pass 0 = [Rec(0), Attn(1), Rec(2)], pass 1 = [Rec(3), Attn(4)],
        // pass 2 = [Rec(5), Attn(6)], plus 1 side pool at cache index 7.
        let mut cache = HybridCache::new(
            HybridCacheConfig {
                layer_types: vec![
                    HybridLayerType::Recurrent,
                    HybridLayerType::Attention,
                    HybridLayerType::Recurrent,
                    HybridLayerType::Recurrent,
                    HybridLayerType::Attention,
                    HybridLayerType::Recurrent,
                    HybridLayerType::Attention,
                ],
                max_seq_len: 64,
                pools: vec![
                    gdn_cfg.clone(),
                    gdn_cfg.clone(),
                    gdn_cfg.clone(),
                    gdn_cfg,
                    side_cfg,
                ],
                side_kv: 0,
                lazy_recurrent_from: Some(2),
            },
            &dev,
        )?;
        let slot = cache.allocate_seq().expect("slot 0");

        // Populate ONLY pass 0 (layers 0, 2) + side pool (layer 7) at offset 32 (as if adaptive
        // halted early at 1 pass).
        for idx in [0usize, 2, 7] {
            if let HybridLayerCache::Recurrent(pool) = &mut cache.caches[idx] {
                pool.ensure_materialized()?;
                pool.set_seqlen_offset(slot, 32);
            }
        }
        let partial_snaps = cache.snapshot_recurrent_state(slot)?;
        assert_eq!(partial_snaps.len(), 5);
        // Valid for a 1-pass request (requires 2 leading layer pools + side pool),
        // REJECTED for a 2-pass (3 layer pools) or 3-pass (4 layer pools) request!
        assert!(cache.recurrent_prefix_snapshots_valid(&partial_snaps, 32, Some(2)));
        assert!(!cache.recurrent_prefix_snapshots_valid(&partial_snaps, 32, Some(3)));
        assert!(!cache.recurrent_prefix_snapshots_valid(&partial_snaps, 32, Some(4)));

        // Populate pass 1 and pass 2 as well, then narrow 3 -> 1 via reset_seq_higher_passes.
        for idx in [3usize, 5] {
            if let HybridLayerCache::Recurrent(pool) = &mut cache.caches[idx] {
                pool.ensure_materialized()?;
                pool.set_seqlen_offset(slot, 32);
                let ones = Tensor::ones(
                    pool.recurrent_state.narrow(0, slot, 1)?.shape(),
                    DType::F32,
                    &dev,
                )?;
                pool.recurrent_state.slice_set(&ones, 0, slot)?;
            }
        }
        let full_snaps = cache.snapshot_recurrent_state(slot)?;
        assert!(cache.recurrent_prefix_snapshots_valid(&full_snaps, 32, Some(4)));

        // Narrow to pass 0 (abandon layer 3..7): pass 0 + side pool stay at 32; pass 1/2 reset to 0.
        cache.reset_seq_higher_passes(slot, 3)?;
        assert_eq!(cache.recurrent_offset(slot), Some(32));
        assert_eq!(
            cache.caches[0]
                .as_recurrent_pool()
                .unwrap()
                .get_seqlen_offset(slot),
            32
        );
        assert_eq!(
            cache.caches[2]
                .as_recurrent_pool()
                .unwrap()
                .get_seqlen_offset(slot),
            32
        );
        assert_eq!(
            cache.caches[3]
                .as_recurrent_pool()
                .unwrap()
                .get_seqlen_offset(slot),
            0
        );
        assert_eq!(
            cache.caches[5]
                .as_recurrent_pool()
                .unwrap()
                .get_seqlen_offset(slot),
            0
        );
        assert_eq!(
            cache.caches[7]
                .as_recurrent_pool()
                .unwrap()
                .get_seqlen_offset(slot),
            32
        );

        // Truncating attention to 10 must never inflate untouched pass-1/2 attention caches (len 0).
        cache.truncate_attention_to(10)?;
        for idx in [1usize, 4, 6] {
            if let HybridLayerCache::Attention(kv) = &cache.caches[idx] {
                assert_eq!(kv.current_seq_len(), 0);
            }
        }
        Ok(())
    }
}
