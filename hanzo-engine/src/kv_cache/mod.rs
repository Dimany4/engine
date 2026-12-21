use crate::attention::AttentionMask;
use std::sync::{Arc, Mutex, MutexGuard};

use hanzo_ml::{Device, Result, Tensor, D};

use crate::{
    get_mut_arcmutex,
    pipeline::{CacheManagerMixin, MetadataMixin},
    sequence::Sequence,
};

mod full_cache;
mod hybrid_cache;
mod hybrid_contract;
pub mod latent_mvcc;
pub mod nullspace_consolidator;
pub mod phase_policy;
pub mod qsa_sliding;
mod rotating_cache;
mod single_cache;
pub mod sparse_tier;
pub mod ttt_absorber;
pub mod unlimited_qsa;
pub mod zen8_ttt;

pub use full_cache::{EitherCache, LayerCaches};
pub use hybrid_cache::{
    compute_safe_recurrent_pool_cap, set_hybrid_initial_pool_capacity_hint, GdnDeltaTape,
    HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType, RecurrentLayerConfig,
    RecurrentStatePool, RecurrentStateSnapshot, RecurrentTrail,
};
pub use hybrid_contract::{
    CacheProvenance, HybridPrefixCheckpoint, HybridReplayStep, HybridRequestBinding,
    HybridStateCheckpoint, HybridStateContract,
};
pub use latent_mvcc::{
    compute_effective_rank, ExternalVerificationReceipt, GdnRecurrentSummary, JinLatentHealth,
    LatentCommitEntry, LatentMvccError, LatentWorkspaceMvcc, LatentWorkspaceRegistry,
    LatentWorkspaceState, ManifestGuard, ManifestGuardViolation, PromotionTier,
    QsaCacheSnapshotMeta, QuantFormatTag, TenantWorkspaceId, WriteTargetSpec,
    PROTECTED_DENSE_WRITE_PREFIXES,
};
pub use nullspace_consolidator::{
    is_routed_expert_tensor_name, ConsolidationConfig, ConsolidationOutcome, ConsolidatorStats,
    NullSpaceError, NullSpaceProjector, NullSpaceProjectorConfig, NullSpaceProjectorDiagnostics,
    ProjectionSide, RoutedExpertTarget, RoutedExpertWeights, SparseExpertNullSpaceConsolidator,
    StagedConsolidation, TttConsolidationExtractionMode,
};
pub use phase_policy::{
    active_hybrid_residency_policy, active_kv_phase_policy, evaluate_multiturn_hybrid_prefix_reuse,
    evaluate_phase_aware_kv_precision, hybrid_prefix_cache_enabled,
    set_hybrid_prefix_cache_override, set_kv_phase_policy_override,
    verify_hybrid_prefix_provenance_isolation, HybridBudgetDims, HybridEvalConfig,
    HybridMultiturnEvalReport, HybridPrefixRadixCache, HybridPrefixStats, HybridResidencyBudget,
    HybridResidencyPolicy, KvPhaseEvalReport, KvPhasePointMetrics, KvPhasePolicy,
    PleResidencyController, PleResidencyStats, PleResidencyTier, ProvenanceIsolationReport,
    RecurrentPrecisionFloor, SummaryStats, TurnReuseMetrics, DEFAULT_MIN_FP8_DECODE_CTX,
    DEFAULT_PLE_GPU_BUDGET_BYTES, ENV_ENGINE_HYBRID_PREFIX_CACHE,
    ENV_ENGINE_HYBRID_RESIDENCY_POLICY, ENV_ENGINE_KV_PHASE_POLICY,
};
pub use qsa_sliding::{
    bounded_logical_positions, map_global_pos_to_logical, rerotate_partial_rope,
    rerotate_partial_rope_neg_delta, AlignedQsaZones, QsaEvictionReport, QsaSlidingLayerState,
    QsaSlidingWindowConfig,
};
pub use rotating_cache::{RotatingCache, RotatingCacheSnapshot};
pub use single_cache::{SingleCache, SingleCacheSnapshot};
pub use sparse_tier::{
    compute_page_landmark, compute_sparse_page_hashes, estimate_zen7_multitenant_vram,
    hash_sparse_page, qsa_attend_gathered, score_query_against_landmarks,
    select_top_k_indices_deterministic, FlexOutcome, MultiUserVramReport, PageId, PageTier,
    RestoreOutcome, SessionResidencyState, SharedPrefixAttachment, SparseKvTierConfig,
    SparseKvTierStats, TieredQsaSelection, TieredSparseKvManager, Zen7ArchDims,
    DEFAULT_GPU_HOT_BUDGET_BYTES, DEFAULT_HOST_WARM_BUDGET_BYTES, DEFAULT_IDLE_FLEX_THRESHOLD_MS,
    DEFAULT_NVME_COLD_BUDGET_BYTES, DEFAULT_SPARSE_KV_HOT_PAGES_PER_SESSION,
    DEFAULT_SPARSE_KV_MIN_OFFLOAD_CONTEXT, DEFAULT_SPARSE_KV_PAGE_SIZE, ENV_ENGINE_IDLE_FLEX_MS,
    ENV_ENGINE_SPARSE_KV_HOT_PAGES, ENV_ENGINE_SPARSE_KV_NVME_DIR, ENV_ENGINE_SPARSE_KV_TIER,
};
pub use ttt_absorber::{
    fuse_qsa_and_ttt, fuse_qsa_and_ttt_detailed, kai_fusion_weight, kai_fusion_weight_with_config,
    CausalStepReport, EvictedE2eChunk, FrozenLmHead, KaiFusionConfig, KaiFusionOutput,
    TttAbsorberConfig, TttAnalyticalGradients, TttE2eCeConfig, TttE2eCeGradients, TttE2eCeReport,
    TttEvictionAbsorber, TttFastWeights, TttRuntimeState, TttWeightsSnapshot,
};
pub use unlimited_qsa::{
    apply_rope_in_place, estimate_zen7_kv_bytes, unlimited_qsa_sdpa, unrotate_rope_in_place,
    ActiveKvView, EvictedKvBlock, EvictedLandmark, EvictionAbsorber, LandmarkEvictionPolicy,
    NoopEvictionAbsorber, TttFusedAttentionOutput, UnlimitedQsaAttentionOutput, UnlimitedQsaCache,
    UnlimitedQsaConfig, UnlimitedQsaMemoryEstimate,
};
pub use zen8_ttt::{
    KaiConsolidationDecision, Zen8TttConfig, Zen8TttLayerState, Zen8TttLayerWeights,
    Zen8TttOverlay, Zen8TttSnapshot,
};

pub trait CacheManager<T: CacheManagerMixin + MetadataMixin + ?Sized> {
    fn clone_in_cache(
        &self,
        pipeline: &T,
        seqs: &mut [&mut crate::sequence::Sequence],
        modify_draft_cache: bool,
    );
    fn clone_out_cache(&self, pipeline: &T, seqs: &mut [&mut Sequence], modify_draft_cache: bool);
    fn set_none_cache(
        &self,
        pipeline: &T,
        seqs: &mut [&mut Sequence],
        modify_draft_cache: bool,
        load_preallocated_cache: bool,
    );
}

#[derive(Debug, Clone)]
pub enum KvCache {
    Normal { k: SingleCache, v: SingleCache },
    Rotating { k: RotatingCache, v: RotatingCache },
    Shared { owner: usize },
}

#[derive(Debug, Clone)]
pub enum KvCacheSnapshot {
    Normal {
        k: SingleCacheSnapshot,
        v: SingleCacheSnapshot,
    },
    Rotating {
        k: RotatingCacheSnapshot,
        v: RotatingCacheSnapshot,
    },
    Shared {
        owner: usize,
    },
}

impl KvCache {
    pub fn new_normal(dim: usize, max_seq_len: usize, capacity_seq_len: usize) -> Self {
        let k = SingleCache::new(dim, max_seq_len, capacity_seq_len);
        let v = SingleCache::new(dim, max_seq_len, capacity_seq_len);
        Self::Normal { k, v }
    }

    pub fn new_rotating(dim: usize, sliding_window: usize, capacity_seq_len: usize) -> Self {
        let k = RotatingCache::new(dim, sliding_window, capacity_seq_len);
        let v = RotatingCache::new(dim, sliding_window, capacity_seq_len);
        Self::Rotating { k, v }
    }

    pub fn new_shared(owner: usize) -> Self {
        Self::Shared { owner }
    }

    pub fn k(&self) -> Result<Option<Tensor>> {
        match self {
            Self::Normal { k, .. } => k.current_data(),
            Self::Rotating { k, .. } => k.current_data(),
            Self::Shared { .. } => Ok(None),
        }
    }

    pub fn v(&self) -> Result<Option<Tensor>> {
        match self {
            Self::Normal { v, .. } => v.current_data(),
            Self::Rotating { v, .. } => v.current_data(),
            Self::Shared { .. } => Ok(None),
        }
    }

    /// Return the K tensor from the last `append()` call.
    ///
    /// For Normal caches this is identical to `k()`. For Rotating caches it
    /// returns the full (retained + new) tensor that `append()` produced,
    /// which during prefill may be larger than the internal sliding-window
    /// buffer returned by `k()`.  Shared KV layers must use this instead of
    /// `k()` so they see the same K/V the donor used for its own attention.
    pub fn appended_k(&self) -> Result<Option<Tensor>> {
        match self {
            Self::Normal { k, .. } => k.current_data(),
            Self::Rotating { k, .. } => Ok(k.last_append_result().cloned()),
            Self::Shared { .. } => Ok(None),
        }
    }

    /// Same as [`appended_k`](Self::appended_k) but for the V tensor.
    pub fn appended_v(&self) -> Result<Option<Tensor>> {
        match self {
            Self::Normal { v, .. } => v.current_data(),
            Self::Rotating { v, .. } => Ok(v.last_append_result().cloned()),
            Self::Shared { .. } => Ok(None),
        }
    }

    pub fn append(&mut self, k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
        // Metal fast-path: fuse the K and V slice_set calls into one kernel.
        // Skip if inputs aren't already contiguous; the slow path will fix that.
        #[cfg(feature = "metal")]
        if k.device().is_metal() && k.is_contiguous() && v.is_contiguous() {
            #[allow(clippy::collapsible_match)]
            match self {
                Self::Normal { k: kc, v: vc } => {
                    if try_kv_append_dual_metal(kc, vc, k, v)? {
                        let out_k = kc.current_data()?;
                        let out_v = vc.current_data()?;
                        return Ok((out_k.unwrap(), out_v.unwrap()));
                    }
                }
                Self::Rotating { k: kc, v: vc } => {
                    if let Some((rk, rv)) = try_kv_append_rotating_metal(kc, vc, k, v)? {
                        return Ok((rk, rv));
                    }
                }
                _ => {}
            }
        }
        let k = k.contiguous()?;
        let v = v.contiguous()?;
        let (out_k, out_v) = match self {
            Self::Normal { k: kc, v: vc } => {
                kc.append(&k)?;
                vc.append(&v)?;
                (kc.current_data()?, vc.current_data()?)
            }
            Self::Rotating { k: kc, v: vc } => {
                let out_k = kc.append(&k)?;
                let out_v = vc.append(&v)?;
                (Some(out_k), Some(out_v))
            }
            Self::Shared { owner } => {
                hanzo_ml::bail!(
                    "attempted to append KV data to shared cache owned by layer {owner}"
                );
            }
        };
        let k = match out_k {
            None => {
                let mut shape = k.dims().to_vec();
                match self {
                    Self::Normal { k, .. } => shape[k.dim] = 0,
                    Self::Rotating { k, .. } => shape[k.dim] = 0,
                    Self::Shared { .. } => unreachable!(),
                }
                Tensor::zeros(shape, k.dtype(), k.device())?
            }
            Some(k) => k,
        };
        let v = match out_v {
            None => {
                let mut shape = v.dims().to_vec();
                match self {
                    Self::Normal { v, .. } => shape[v.dim] = 0,
                    Self::Rotating { v, .. } => shape[v.dim] = 0,
                    Self::Shared { .. } => unreachable!(),
                }
                Tensor::zeros(shape, v.dtype(), v.device())?
            }
            Some(v) => v,
        };
        Ok((k, v))
    }

    /// Command-graph KV append (Vulkan): write the new token's K/V into the pre-allocated cache at a
    /// DEVICE offset read from `off` (the decode position buffer) via `copy2d_off`, instead of the
    /// host-offset `slice_set` of [`Self::append`]. A captured decode graph records this write once;
    /// each replay targets the ADVANCING cache slot by refreshing `off[0]` in place — a host offset
    /// would freeze every replay's write to the warmup slot (the fluent-but-stale bug). Returns the
    /// FULL fixed-shape cache K/V (`all_data`), which the graph SDPA attends over `[0, seq_k)` via its
    /// shared meta. Requires a Normal cache already allocated by an eager warmup step; the caller
    /// advances `current_seq_len` (this method performs only the device write).
    #[cfg(feature = "vulkan")]
    pub fn append_graph(
        &mut self,
        k: &Tensor,
        v: &Tensor,
        off: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let (kc, vc) = match self {
            Self::Normal { k, v } => (k, v),
            _ => hanzo_ml::bail!("vulkan decode graph: append_graph requires a Normal KV cache"),
        };
        let (Some(k_dst), Some(v_dst)) = (kc.all_data.as_ref(), vc.all_data.as_ref()) else {
            hanzo_ml::bail!(
                "vulkan decode graph: KV cache not pre-allocated (eager warmup must run first)"
            );
        };
        vulkan_kv_append_off(k, k_dst, off)?;
        vulkan_kv_append_off(v, v_dst, off)?;
        Ok((k_dst.clone(), v_dst.clone()))
    }

    pub fn current_seq_len(&self) -> usize {
        match self {
            Self::Normal { k, .. } => k.current_seq_len(),
            Self::Rotating { k, .. } => k.current_seq_len(),
            Self::Shared { .. } => 0,
        }
    }

    pub fn snapshot(&self) -> Result<KvCacheSnapshot> {
        match self {
            Self::Normal { k, v } => Ok(KvCacheSnapshot::Normal {
                k: k.snapshot(),
                v: v.snapshot(),
            }),
            Self::Rotating { k, v } => Ok(KvCacheSnapshot::Rotating {
                k: k.snapshot()?,
                v: v.snapshot()?,
            }),
            Self::Shared { owner } => Ok(KvCacheSnapshot::Shared { owner: *owner }),
        }
    }

    pub fn can_append_from_snapshot(
        &self,
        snapshot: &KvCacheSnapshot,
        base_len: usize,
        append_len: usize,
        max_context_len: usize,
    ) -> bool {
        if base_len + append_len > max_context_len {
            return false;
        }
        match (self, snapshot) {
            (
                Self::Normal { k, v },
                KvCacheSnapshot::Normal {
                    k: k_snapshot,
                    v: v_snapshot,
                },
            ) => {
                k.current_seq_len() == base_len
                    && v.current_seq_len() == base_len
                    && k_snapshot.current_seq_len == base_len
                    && v_snapshot.current_seq_len == base_len
                    && k.can_append_from_snapshot(k_snapshot, append_len)
                    && v.can_append_from_snapshot(v_snapshot, append_len)
            }
            (
                Self::Rotating { k, v },
                KvCacheSnapshot::Rotating {
                    k: k_snapshot,
                    v: v_snapshot,
                },
            ) => {
                k.current_seq_len() == base_len
                    && v.current_seq_len() == base_len
                    && k_snapshot.current_seq_len == base_len
                    && v_snapshot.current_seq_len == base_len
                    && k.can_append_from_snapshot(k_snapshot, append_len)
                    && v.can_append_from_snapshot(v_snapshot, append_len)
            }
            (
                Self::Shared { owner },
                KvCacheSnapshot::Shared {
                    owner: snapshot_owner,
                },
            ) => owner == snapshot_owner,
            _ => false,
        }
    }

    pub fn restore_after_speculative_append(
        &mut self,
        snapshot: &KvCacheSnapshot,
        post_forward_layer: Option<&KvCache>,
        keep_len: usize,
        row_idx: usize,
        batch_len: usize,
    ) -> Result<()> {
        match (self, snapshot) {
            (Self::Normal { k, v }, KvCacheSnapshot::Normal { .. }) => {
                k.rollback_to(keep_len)?;
                v.rollback_to(keep_len)?;
            }
            (
                Self::Rotating { k, v },
                KvCacheSnapshot::Rotating {
                    k: k_snapshot,
                    v: v_snapshot,
                },
            ) => {
                let Some(KvCache::Rotating {
                    k: post_k,
                    v: post_v,
                }) = post_forward_layer
                else {
                    hanzo_ml::bail!(
                        "rotating cache speculative rollback requires post-forward rotating layer"
                    );
                };
                let accepted_k = post_k.accepted_append_from_batched_append(
                    k_snapshot, keep_len, row_idx, batch_len,
                )?;
                let accepted_v = post_v.accepted_append_from_batched_append(
                    v_snapshot, keep_len, row_idx, batch_len,
                )?;
                *k = RotatingCache::restore_from_snapshot(k_snapshot, accepted_k, keep_len)?;
                *v = RotatingCache::restore_from_snapshot(v_snapshot, accepted_v, keep_len)?;
            }
            (
                Self::Shared { owner },
                KvCacheSnapshot::Shared {
                    owner: snapshot_owner,
                },
            ) => {
                *owner = *snapshot_owner;
            }
            (layer, KvCacheSnapshot::Shared { owner }) => {
                *layer = KvCache::Shared { owner: *owner };
            }
            _ => {
                hanzo_ml::bail!("kv-cache speculative rollback snapshot kind mismatch");
            }
        }
        Ok(())
    }

    pub fn reset(&mut self) {
        match self {
            Self::Normal { k, v } => {
                k.reset();
                v.reset();
            }
            Self::Rotating { k, v } => {
                k.reset();
                v.reset();
            }
            Self::Shared { .. } => {}
        }
    }

    /// Returns Ok if the length reassignment was successful, otherwise returns Err.
    pub fn set_len(&mut self, len: usize) -> hanzo_ml::Result<()> {
        match self {
            Self::Normal { k, v } => {
                k.set_len(len)?;
                v.set_len(len)?;
                Ok(())
            }
            Self::Rotating { k, v } => {
                k.set_len(len)?;
                v.set_len(len)?;
                Ok(())
            }
            Self::Shared { .. } => Ok(()),
        }
    }

    pub fn try_set_len(&self, len: usize) -> hanzo_ml::Result<()> {
        match self {
            Self::Normal { k, v } => {
                k.try_set_len(len)?;
                v.try_set_len(len)?;
                Ok(())
            }
            Self::Rotating { k, v } => {
                k.try_set_len(len)?;
                v.try_set_len(len)?;
                Ok(())
            }
            Self::Shared { .. } => Ok(()),
        }
    }

    pub fn is_rotating(&self) -> bool {
        matches!(self, Self::Rotating { .. })
    }

    pub fn is_shared(&self) -> bool {
        matches!(self, Self::Shared { .. })
    }
}

#[derive(Debug, Clone)]
pub struct NormalCache(pub Vec<KvCache>);

#[derive(Debug)]
pub enum NormalCacheType {
    Normal { max_seq_len: usize },
    SlidingWindow { window: usize },
    Shared { owner: usize },
}

impl NormalCache {
    /// The number of tokens to grow the cache by
    pub const CACHE_GROW_SIZE: usize = 512;

    pub fn new(len: usize, max_seq_len: usize) -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self(vec![
            KvCache::new_normal(
                2,
                max_seq_len,
                Self::CACHE_GROW_SIZE
            );
            len
        ])))
    }

    pub fn new_sliding(
        len: usize,
        max_seq_len: usize,
        sliding_window: Option<usize>,
    ) -> Arc<Mutex<Self>> {
        match sliding_window {
            Some(sliding_window) => Arc::new(Mutex::new(Self(vec![
                KvCache::new_rotating(
                    2,
                    sliding_window,
                    Self::CACHE_GROW_SIZE
                );
                len
            ]))),
            None => Arc::new(Mutex::new(Self(vec![
                KvCache::new_normal(
                    2,
                    max_seq_len,
                    Self::CACHE_GROW_SIZE
                );
                len
            ]))),
        }
    }

    pub fn from_types(types: Vec<NormalCacheType>) -> Arc<Mutex<Self>> {
        let mut caches = Vec::new();
        for ty in types {
            match ty {
                NormalCacheType::Normal { max_seq_len } => {
                    caches.push(KvCache::new_normal(2, max_seq_len, Self::CACHE_GROW_SIZE));
                }
                NormalCacheType::SlidingWindow { window } => {
                    caches.push(KvCache::new_rotating(2, window, Self::CACHE_GROW_SIZE));
                }
                NormalCacheType::Shared { owner } => {
                    caches.push(KvCache::new_shared(owner));
                }
            }
        }
        Arc::new(Mutex::new(Self(caches)))
    }
}

static HYBRID_KV_ZERO_COPY_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0); // 0 = unset, 1 = disabled, 2 = enabled

/// Runtime rollback/ablation switch for single-sequence zero-copy KV transfers
/// (`ENGINE_HYBRID_KV_ZERO_COPY=0|false|off|legacy` forces the legacy copy+clamp path; defaults enabled).
#[inline]
pub fn hybrid_kv_zero_copy_enabled() -> bool {
    use std::sync::atomic::Ordering;
    match HYBRID_KV_ZERO_COPY_STATE.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => {
            let on = crate::engine_env_bool(
                "ENGINE_HYBRID_KV_ZERO_COPY",
                "HANZO_HYBRID_KV_ZERO_COPY",
                true,
            );
            HYBRID_KV_ZERO_COPY_STATE.store(if on { 2 } else { 1 }, Ordering::Relaxed);
            on
        }
    }
}

/// Checks whether a single-sequence [`KvCache`] satisfies all layout invariants for zero-copy
/// handoff (`dim(0) == 1`, contiguous backing tensor, `capacity_seq_len` matching backing tensor
/// extent, and `current_seq_len <= capacity_seq_len`).
fn single_seq_zero_copy_eligible(kv: &KvCache) -> bool {
    match kv {
        KvCache::Normal { k, v } => {
            let ok = |c: &SingleCache| {
                c.all_data.as_ref().is_some_and(|t| {
                    t.is_contiguous()
                        && t.dims().first() == Some(&1)
                        && t.dim(c.dim).ok() == Some(c.capacity_seq_len)
                        && c.current_seq_len <= c.capacity_seq_len
                })
            };
            ok(k) && ok(v) && k.current_seq_len == v.current_seq_len
        }
        KvCache::Rotating { k, v } => {
            let ok = |c: &RotatingCache| {
                c.all_data.as_ref().is_some_and(|t| {
                    t.is_contiguous()
                        && t.dims().first() == Some(&1)
                        && t.dim(c.dim).ok() == Some(c.capacity_seq_len)
                })
            };
            ok(k) && ok(v) && k.current_seq_len == v.current_seq_len
        }
        KvCache::Shared { .. } => true,
    }
}

/// Clones a [`KvCache`] for zero-copy transfer while clearing any transient `last_append_result`
/// tensor on [`RotatingCache`] so stale views are never retained across steps.
fn clone_kv_for_transfer(kv: &KvCache) -> KvCache {
    match kv {
        KvCache::Rotating { k, v } => KvCache::Rotating {
            k: RotatingCache {
                all_data: k.all_data.clone(),
                dim: k.dim,
                current_seq_len: k.current_seq_len,
                max_seq_len: k.max_seq_len,
                capacity_seq_len: k.capacity_seq_len,
                last_append_result: None,
            },
            v: RotatingCache {
                all_data: v.all_data.clone(),
                dim: v.dim,
                current_seq_len: v.current_seq_len,
                max_seq_len: v.max_seq_len,
                capacity_seq_len: v.capacity_seq_len,
                last_append_result: None,
            },
        },
        other => other.clone(),
    }
}

pub struct NormalCacheManager;

impl<T: CacheManagerMixin + MetadataMixin + ?Sized> CacheManager<T> for NormalCacheManager {
    fn clone_in_cache(
        &self,
        pipeline: &T,
        seqs: &mut [&mut crate::sequence::Sequence],
        modify_draft_cache: bool,
    ) {
        let mut new_k_cache = Vec::new();
        let mut new_v_cache = Vec::new();

        for layer in 0..pipeline.get_metadata().num_hidden_layers {
            // Preallocate combined k and v caches across all sequences, avoiding Tensor::cat copies
            let batch_len = seqs.len();
            // Use the first sequence as template
            let (first_k, first_v) = {
                let src_cache = if modify_draft_cache {
                    seqs[0].normal_draft_cache()
                } else {
                    seqs[0].normal_cache()
                };
                let Some(cache) = src_cache.get(layer).unwrap().as_ref() else {
                    new_k_cache.push(None);
                    new_v_cache.push(None);
                    continue;
                };
                match cache {
                    KvCache::Normal { k, v } => {
                        (k.all_data.clone().unwrap(), v.all_data.clone().unwrap())
                    }
                    KvCache::Rotating { k, v } => {
                        (k.all_data.clone().unwrap(), v.all_data.clone().unwrap())
                    }
                    KvCache::Shared { .. } => {
                        new_k_cache.push(None);
                        new_v_cache.push(None);
                        continue;
                    }
                }
            };
            if batch_len == 1
                && hybrid_kv_zero_copy_enabled()
                && first_k.is_contiguous()
                && first_v.is_contiguous()
            {
                new_k_cache.push(Some(first_k));
                new_v_cache.push(Some(first_v));
                continue;
            }
            // Build dims for batched cache
            let mut dims_k = first_k.dims().to_vec();
            let mut dims_v = first_v.dims().to_vec();
            dims_k[0] *= batch_len;
            dims_v[0] *= batch_len;
            let batch_k = Tensor::zeros(dims_k.clone(), first_k.dtype(), first_k.device()).unwrap();
            let batch_v = Tensor::zeros(dims_v.clone(), first_v.dtype(), first_v.device()).unwrap();
            // Fill each sequence's cache slice
            for (i, seq) in seqs.iter_mut().enumerate() {
                let src_cache = if modify_draft_cache {
                    seq.normal_draft_cache()
                } else {
                    seq.normal_cache()
                };
                let Some(cache) = src_cache.get(layer).unwrap().as_ref() else {
                    continue;
                };
                let (src_k, src_v) = match cache {
                    KvCache::Normal { k, v } => {
                        (k.all_data.clone().unwrap(), v.all_data.clone().unwrap())
                    }
                    KvCache::Rotating { k, v } => {
                        (k.all_data.clone().unwrap(), v.all_data.clone().unwrap())
                    }
                    KvCache::Shared { .. } => continue,
                };
                let offset = i * first_k.dims()[0];
                batch_k.slice_set(&src_k, 0, offset).unwrap();
                batch_v.slice_set(&src_v, 0, offset).unwrap();
            }
            new_k_cache.push(Some(batch_k));
            new_v_cache.push(Some(batch_v));
        }

        let seq0_cache = if modify_draft_cache {
            &*seqs[0].normal_draft_cache()
        } else {
            &*seqs[0].normal_cache()
        };

        let mut caches = Vec::new();
        for (layer_idx, (k_cache, v_cache)) in new_k_cache.into_iter().zip(new_v_cache).enumerate()
        {
            // Use this for the various parameters. Assumes all seqs are from one model.
            let Some(cache_ref) = seq0_cache[layer_idx].as_ref() else {
                let mut cache = pipeline.cache().normal().0[layer_idx].clone();
                cache.reset();
                caches.push(cache);
                continue;
            };
            match cache_ref {
                KvCache::Normal { k: old_k, .. } => {
                    let template_cache_dim = old_k.dim;
                    let template_cache_csl = old_k.current_seq_len;
                    let template_cache_msl = old_k.max_seq_len;
                    let template_cache_capsl = old_k.capacity_seq_len;

                    caches.push(KvCache::Normal {
                        k: SingleCache {
                            all_data: k_cache.map(|x| x.contiguous().unwrap()),
                            dim: template_cache_dim,
                            current_seq_len: template_cache_csl,
                            max_seq_len: template_cache_msl,
                            capacity_seq_len: template_cache_capsl,
                        },
                        v: SingleCache {
                            all_data: v_cache.map(|x| x.contiguous().unwrap()),
                            dim: template_cache_dim,
                            current_seq_len: template_cache_csl,
                            max_seq_len: template_cache_msl,
                            capacity_seq_len: template_cache_capsl,
                        },
                    });
                }
                KvCache::Rotating { k: old_k, .. } => {
                    let template_cache_dim = old_k.dim;
                    let template_cache_csl = old_k.current_seq_len;
                    let template_cache_msl = old_k.max_seq_len;
                    let template_cache_capsl = old_k.capacity_seq_len;

                    caches.push(KvCache::Rotating {
                        k: RotatingCache {
                            all_data: k_cache.map(|x| x.contiguous().unwrap()),
                            dim: template_cache_dim,
                            current_seq_len: template_cache_csl,
                            max_seq_len: template_cache_msl,
                            capacity_seq_len: template_cache_capsl,
                            last_append_result: None,
                        },
                        v: RotatingCache {
                            all_data: v_cache.map(|x| x.contiguous().unwrap()),
                            dim: template_cache_dim,
                            current_seq_len: template_cache_csl,
                            max_seq_len: template_cache_msl,
                            capacity_seq_len: template_cache_capsl,
                            last_append_result: None,
                        },
                    });
                }
                KvCache::Shared { owner } => {
                    caches.push(KvCache::Shared { owner: *owner });
                }
            }
        }
        *pipeline.cache().normal() = NormalCache(caches);
    }
    fn clone_out_cache(&self, pipeline: &T, seqs: &mut [&mut Sequence], modify_draft_cache: bool) {
        let all_cache = pipeline.cache().normal();
        for layer in 0..pipeline.get_metadata().num_hidden_layers {
            let cache = all_cache.0.get(layer).unwrap();
            if let KvCache::Shared { owner } = cache {
                for seq in seqs.iter_mut() {
                    let output_cache = if modify_draft_cache {
                        seq.normal_draft_cache()
                    } else {
                        seq.normal_cache()
                    };
                    output_cache[layer] = Some(KvCache::Shared { owner: *owner });
                }
                continue;
            }
            // This case for llama 3.2 vision cross attn
            if cache.k().unwrap().is_none() {
                continue;
            }

            let (k_cache, v_cache) = match cache {
                KvCache::Normal { k, v } => {
                    (k.all_data.clone().unwrap(), v.all_data.clone().unwrap())
                }
                KvCache::Rotating { k, v } => {
                    (k.all_data.clone().unwrap(), v.all_data.clone().unwrap())
                }
                KvCache::Shared { .. } => unreachable!(),
            };

            let k_caches = k_cache.chunk(seqs.len(), 0).unwrap();
            debug_assert_eq!(k_caches.len(), seqs.len());
            let v_caches = v_cache.chunk(seqs.len(), 0).unwrap();
            debug_assert_eq!(v_caches.len(), seqs.len());

            for (seq_i, seq) in seqs.iter_mut().enumerate() {
                let output_cache = if modify_draft_cache {
                    seq.normal_draft_cache()
                } else {
                    seq.normal_cache()
                };
                let seq_cache = &mut output_cache[layer];
                let k = k_caches.get(seq_i).unwrap().clone();
                let v = v_caches.get(seq_i).unwrap().clone();

                match cache {
                    KvCache::Normal {
                        k: cache_k,
                        v: cache_v,
                    } => {
                        *seq_cache = Some(KvCache::Normal {
                            k: SingleCache {
                                all_data: Some(k),
                                dim: cache_k.dim,
                                current_seq_len: cache_k.current_seq_len,
                                max_seq_len: cache_k.max_seq_len,
                                capacity_seq_len: cache_k.capacity_seq_len,
                            },
                            v: SingleCache {
                                all_data: Some(v),
                                dim: cache_v.dim,
                                current_seq_len: cache_v.current_seq_len,
                                max_seq_len: cache_v.max_seq_len,
                                capacity_seq_len: cache_v.capacity_seq_len,
                            },
                        });
                    }
                    KvCache::Rotating {
                        k: cache_k,
                        v: cache_v,
                    } => {
                        *seq_cache = Some(KvCache::Rotating {
                            k: RotatingCache {
                                all_data: Some(k),
                                dim: cache_k.dim,
                                current_seq_len: cache_k.current_seq_len,
                                max_seq_len: cache_k.max_seq_len,
                                capacity_seq_len: cache_k.capacity_seq_len,
                                last_append_result: None,
                            },
                            v: RotatingCache {
                                all_data: Some(v),
                                dim: cache_v.dim,
                                current_seq_len: cache_v.current_seq_len,
                                max_seq_len: cache_v.max_seq_len,
                                capacity_seq_len: cache_v.capacity_seq_len,
                                last_append_result: None,
                            },
                        });
                    }
                    KvCache::Shared { .. } => unreachable!(),
                }
            }
        }
    }
    fn set_none_cache(
        &self,
        pipeline: &T,
        seqs: &mut [&mut Sequence],
        _modify_draft_cache: bool,
        load_preallocated_cache: bool,
    ) {
        if seqs.iter().any(|seq| seq.preallocated_cache().is_none()) {
            for layer in pipeline.cache().normal().0.iter_mut() {
                layer.reset();
            }
            return;
        }

        let layer_devices = pipeline.device_mapper().map(|device_mapper| {
            let total_layers = pipeline.cache().normal().0.len();
            let mut layer_devices = Vec::with_capacity(total_layers);
            for layer in 0..total_layers {
                let device = device_mapper
                    .device_for(layer, false)
                    .cloned()
                    .expect("Internal bug, layer out of range!");
                layer_devices.push(device);
            }
            layer_devices
        });

        let old_caches = pipeline.cache().normal().0.clone();

        for (layer_idx, layer) in pipeline.cache().normal().0.iter_mut().enumerate() {
            if !load_preallocated_cache {
                layer.reset();
                continue;
            }

            match &old_caches[layer_idx] {
                KvCache::Rotating { k, .. } => {
                    *layer = KvCache::Rotating {
                        k: RotatingCache {
                            all_data: None,
                            dim: k.dim,
                            current_seq_len: 0,
                            max_seq_len: k.max_seq_len,
                            capacity_seq_len: k.capacity_seq_len,
                            last_append_result: None,
                        },
                        v: RotatingCache {
                            all_data: None,
                            dim: k.dim,
                            current_seq_len: 0,
                            max_seq_len: k.max_seq_len,
                            capacity_seq_len: k.capacity_seq_len,
                            last_append_result: None,
                        },
                    };
                    continue;
                }
                KvCache::Shared { owner } => {
                    *layer = KvCache::Shared { owner: *owner };
                    continue;
                }
                KvCache::Normal { .. } => {}
            }

            let mut k_caches = Vec::new();
            let mut v_caches = Vec::new();
            let mut missing_preallocated = false;
            for seq in seqs.iter_mut() {
                let Some((mut k_preallocated_cache, mut v_preallocated_cache)) = seq
                    .preallocated_cache()
                    .and_then(|cache| cache.get(layer_idx))
                    .cloned()
                    .flatten()
                else {
                    missing_preallocated = true;
                    break;
                };
                if let Some(layer_devices) = &layer_devices {
                    let layer_dev = &layer_devices[layer_idx];
                    k_preallocated_cache = k_preallocated_cache
                        .to_device(layer_dev)
                        .expect("Could not prepare cache");
                    v_preallocated_cache = v_preallocated_cache
                        .to_device(layer_dev)
                        .expect("Could not prepare cache");
                }
                k_caches.push(k_preallocated_cache);
                v_caches.push(v_preallocated_cache);
            }
            if missing_preallocated {
                layer.reset();
                continue;
            }
            let k_cache = if k_caches.len() > 1 {
                Tensor::cat(&k_caches, 0).unwrap()
            } else {
                k_caches[0].clone()
            };
            let v_cache = if v_caches.len() > 1 {
                Tensor::cat(&v_caches, 0).unwrap()
            } else {
                v_caches[0].clone()
            };

            // Use this for the various parameters. Assumes all seqs are from one model.
            match &old_caches[layer_idx] {
                KvCache::Normal { k, .. } => {
                    let template_cache_dim = k.dim;
                    let template_cache_msl = k.max_seq_len;

                    let cache = KvCache::Normal {
                        k: SingleCache {
                            all_data: Some(k_cache.zeros_like().unwrap()),
                            dim: template_cache_dim,
                            current_seq_len: 0,
                            max_seq_len: template_cache_msl,
                            capacity_seq_len: k_cache.dims()[template_cache_dim],
                        },
                        v: SingleCache {
                            all_data: Some(v_cache.zeros_like().unwrap()),
                            dim: template_cache_dim,
                            current_seq_len: 0,
                            max_seq_len: template_cache_msl,
                            capacity_seq_len: k_cache.dims()[template_cache_dim],
                        },
                    };
                    *layer = cache;
                }
                KvCache::Rotating { .. } | KvCache::Shared { .. } => unreachable!(),
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct Cache {
    cache: Arc<Mutex<LayerCaches>>,
    xlora_cache: Option<Arc<Mutex<LayerCaches>>>,
    draft_cache: Arc<Mutex<LayerCaches>>,
    scalings_cache: Option<Arc<Mutex<Option<Tensor>>>>,
}

impl Cache {
    pub(crate) fn new(len: usize, is_xlora: bool) -> Self {
        Self {
            cache: Arc::new(Mutex::new(vec![None; len])),
            xlora_cache: if is_xlora {
                Some(Arc::new(Mutex::new(vec![None; len])))
            } else {
                None
            },
            draft_cache: Arc::new(Mutex::new(vec![None; len])),
            scalings_cache: if is_xlora {
                Some(Arc::new(Mutex::new(None)))
            } else {
                None
            },
        }
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, LayerCaches> {
        get_mut_arcmutex!(self.cache)
    }

    pub(crate) fn draft_lock(&self) -> MutexGuard<'_, LayerCaches> {
        get_mut_arcmutex!(self.draft_cache)
    }

    /// # Panics
    /// If there is no xlora cache
    pub(crate) fn xlora_lock(&self) -> MutexGuard<'_, LayerCaches> {
        get_mut_arcmutex!(self.xlora_cache.as_ref().expect("No X-LoRA cache."))
    }

    /// # Panics
    /// If there is no xlora cache
    pub(crate) fn get_scalings_cache(&self) -> MutexGuard<'_, Option<Tensor>> {
        get_mut_arcmutex!(self
            .scalings_cache
            .as_ref()
            .expect("No X-LoRA scalings cache."))
    }

    pub(crate) fn is_xlora(&self) -> bool {
        self.xlora_cache.is_some()
    }

    /// Update the KV cache and return (k,v)
    pub(crate) fn update_kv_cache(
        cache: &mut Option<(Tensor, Tensor)>,
        k: Tensor,
        v: Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let (k, v) = match &*cache {
            None => (k, v),
            Some((k_cache, v_cache)) => {
                let k = Tensor::cat(&[k_cache, &k], 2)?.contiguous()?;
                let v = Tensor::cat(&[v_cache, &v], 2)?.contiguous()?;
                (k, v)
            }
        };
        *cache = Some((k.clone(), v.clone()));
        Ok((k.contiguous()?, v.contiguous()?))
    }

    /// Update the KV cache and return (k,v,attn_mask)
    pub(crate) fn update_kv_cache_sliding_window(
        cache: &mut Option<(Tensor, Tensor)>,
        k: Tensor,
        v: Tensor,
        attention_mask: &AttentionMask,
        sliding_window: Option<usize>,
    ) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        let mask_tensor = match attention_mask {
            AttentionMask::Custom(t) => Some(t.clone()),
            _ => None,
        };
        let (k, v, attention_mask) = match cache.clone() {
            None => (k, v, mask_tensor),
            Some((mut prev_k, mut prev_v)) => {
                let mut mask = mask_tensor;
                if let Some(sliding_window) = sliding_window {
                    let kv_seq_len = prev_k.dim(2)?;
                    if kv_seq_len > sliding_window {
                        prev_k = prev_k.narrow(
                            2,
                            kv_seq_len - (sliding_window - 1),
                            sliding_window - 1,
                        )?;
                        prev_v = prev_v.narrow(
                            2,
                            kv_seq_len - (sliding_window - 1),
                            sliding_window - 1,
                        )?;
                        if let Some(ref mut mask) = mask {
                            let mask_len = mask.dim(1)?;
                            *mask = mask.narrow(
                                1,
                                mask_len - (sliding_window - 1),
                                sliding_window - 1,
                            )?;
                            *mask = Tensor::cat(
                                &[&*mask, &mask.narrow(1, mask_len - 1, 1)?.ones_like()?],
                                D::Minus1,
                            )?;
                        }
                    }
                }
                let (k, v) = {
                    let k = Tensor::cat(&[prev_k, k], 2)?.contiguous()?;
                    let v = Tensor::cat(&[prev_v, v], 2)?.contiguous()?;
                    (k, v)
                };
                (k, v, mask)
            }
        };
        *cache = Some((k.clone(), v.clone()));
        Ok((k.contiguous()?, v.contiguous()?, attention_mask))
    }
}

pub struct FullCacheManager;

enum SeqCache {
    Normal,
    XLora,
    Draft,
}

fn clone_in_cache(
    num_hidden_layers: usize,
    cache: &mut LayerCaches,
    seqs: &mut [&mut crate::sequence::Sequence],
    src: SeqCache,
) {
    let mut new_cache = Vec::new();
    'outer: for layer in 0..num_hidden_layers {
        let mut k_vec = Vec::new();
        let mut v_vec = Vec::new();
        for seq in &mut *seqs {
            let src_cache = match src {
                SeqCache::Normal => seq.cache(),
                SeqCache::XLora => seq.xlora_cache(),
                SeqCache::Draft => seq.draft_cache(),
            };
            let cache = src_cache.get(layer).unwrap();
            // This case for llama 3.2 vision cross attn
            if cache.is_none() {
                new_cache.push(None);
                continue 'outer;
            }
            let cache = cache
                .as_ref()
                .expect("Not handling completions in `clone_in_cache`.");
            k_vec.push(cache.0.clone());
            v_vec.push(cache.1.clone());
        }
        new_cache.push(Some((
            if k_vec.len() > 1 {
                Tensor::cat(&k_vec, 0).unwrap()
            } else {
                k_vec[0].clone()
            },
            if v_vec.len() > 1 {
                Tensor::cat(&v_vec, 0).unwrap()
            } else {
                v_vec[0].clone()
            },
        )));
    }
    *cache = new_cache;
}

fn clone_out_cache(
    num_hidden_layers: usize,
    cache: &mut LayerCaches,
    seqs: &mut [&mut crate::sequence::Sequence],
    target: SeqCache,
) {
    for layer in 0..num_hidden_layers {
        let cache = cache.get(layer).unwrap();
        // This case for llama 3.2 vision cross attn
        if cache.is_none() {
            continue;
        }

        let k_cache = cache.as_ref().unwrap().0.clone();
        let v_cache = cache.as_ref().unwrap().1.clone();

        let k_caches = k_cache.chunk(seqs.len(), 0).unwrap();
        debug_assert_eq!(k_caches.len(), seqs.len());
        let v_caches = v_cache.chunk(seqs.len(), 0).unwrap();
        debug_assert_eq!(v_caches.len(), seqs.len());

        for (seq_i, seq) in seqs.iter_mut().enumerate() {
            let output_cache = match target {
                SeqCache::Normal => seq.cache(),
                SeqCache::XLora => seq.xlora_cache(),
                SeqCache::Draft => seq.draft_cache(),
            };
            let seq_cache = &mut output_cache[layer];
            let k = k_caches.get(seq_i).unwrap().clone();
            let v = v_caches.get(seq_i).unwrap().clone();
            *seq_cache = Some((k, v));
        }
    }
}

impl<T: CacheManagerMixin + MetadataMixin + ?Sized> CacheManager<T> for FullCacheManager {
    fn clone_in_cache(
        &self,
        pipeline: &T,
        seqs: &mut [&mut crate::sequence::Sequence],
        modify_draft_cache: bool,
    ) {
        if modify_draft_cache {
            clone_in_cache(
                pipeline.get_metadata().num_hidden_layers,
                &mut pipeline.cache().full().lock(),
                seqs,
                SeqCache::Draft,
            );
            return;
        }
        clone_in_cache(
            pipeline.get_metadata().num_hidden_layers,
            &mut pipeline.cache().full().lock(),
            seqs,
            SeqCache::Normal,
        );
        if pipeline.get_metadata().is_xlora && !pipeline.get_metadata().no_kv_cache {
            clone_in_cache(
                pipeline.get_metadata().num_hidden_layers,
                &mut pipeline.cache().full().xlora_lock(),
                seqs,
                SeqCache::XLora,
            );
        }
        if pipeline.get_metadata().is_xlora {
            pipeline
                .cache()
                .full()
                .get_scalings_cache()
                .clone_from(seqs[0].scaling_cache());
        }
    }

    fn clone_out_cache(
        &self,
        pipeline: &T,
        seqs: &mut [&mut crate::sequence::Sequence],
        modify_draft_cache: bool,
    ) {
        if modify_draft_cache {
            clone_out_cache(
                pipeline.get_metadata().num_hidden_layers,
                &mut pipeline.cache().full().lock(),
                seqs,
                SeqCache::Draft,
            );
            return;
        }
        clone_out_cache(
            pipeline.get_metadata().num_hidden_layers,
            &mut pipeline.cache().full().lock(),
            seqs,
            SeqCache::Normal,
        );
        if pipeline.get_metadata().is_xlora && !pipeline.get_metadata().no_kv_cache {
            clone_out_cache(
                pipeline.get_metadata().num_hidden_layers,
                &mut pipeline.cache().full().xlora_lock(),
                seqs,
                SeqCache::XLora,
            );
        }
        if pipeline.get_metadata().is_xlora {
            seqs[0]
                .scaling_cache()
                .clone_from(&pipeline.cache().full().get_scalings_cache());
        }
    }

    fn set_none_cache(
        &self,
        pipeline: &T,
        _seqs: &mut [&mut Sequence],
        modify_draft_cache: bool,
        _load_preallocated_cache: bool,
    ) {
        let mut new_cache = Vec::new();
        for _ in 0..pipeline.get_metadata().num_hidden_layers {
            new_cache.push(None);
        }
        pipeline.cache().full().lock().clone_from(&new_cache);
        if modify_draft_cache {
            pipeline.cache().full().draft_lock().clone_from(&new_cache);
        }
        if pipeline.cache().full().is_xlora() {
            *pipeline.cache().full().xlora_lock() = new_cache;
        }
    }
}

/// Cache manager for hybrid models (attention + recurrent layers).
///
/// This implements continuous batching:
/// - Attention layers: Standard KV cache batching (cat on clone_in, chunk on clone_out)
/// - Recurrent layers: Pool-based state management with indexed access
///
/// Each sequence has a `recurrent_state_idx` pointing to its slot in the
/// state pool. The forward pass builds a `state_indices` tensor from these
/// indices and uses gather/scatter operations.
pub struct HybridCacheManager;

impl<T: CacheManagerMixin + MetadataMixin + ?Sized> CacheManager<T> for HybridCacheManager {
    fn clone_in_cache(
        &self,
        pipeline: &T,
        seqs: &mut [&mut crate::sequence::Sequence],
        modify_draft_cache: bool,
    ) {
        let mut hybrid_cache = pipeline.cache().hybrid();

        // Build state_indices for recurrent layers from sequences' recurrent_state_idx
        // Find the device from the first recurrent layer's pool
        let recurrent_device = hybrid_cache.caches.iter().find_map(|c| {
            if let HybridLayerCache::Recurrent(pool) = c {
                Some(pool.device().clone())
            } else {
                None
            }
        });

        // Ensure every sequence has a recurrent slot when using hybrid cache.
        let mut state_index_allocation_failed = false;
        let mut newly_allocated = Vec::new();
        for (seq_idx, seq) in seqs.iter_mut().enumerate() {
            if seq.recurrent_state_idx().is_none() {
                if let Some(slot_idx) = hybrid_cache.allocate_seq() {
                    seq.set_recurrent_state_idx(Some(slot_idx));
                    newly_allocated.push((seq_idx, slot_idx));
                } else {
                    tracing::warn!(
                        "Failed to allocate recurrent state slot for sequence {}, hybrid forward will fail for this batch.",
                        seq.id()
                    );
                    state_index_allocation_failed = true;
                    break;
                }
            }
        }
        if state_index_allocation_failed {
            for (seq_idx, slot_idx) in newly_allocated {
                seqs[seq_idx].set_recurrent_state_idx(None);
                hybrid_cache.free_seq(slot_idx);
            }
        }

        if let Some(device) = recurrent_device {
            if state_index_allocation_failed {
                hybrid_cache.set_state_indices(None);
                hybrid_cache.set_state_indices_host(None);
            } else {
                // Build state_indices tensor from sequences
                let mut indices = Vec::with_capacity(seqs.len());
                for seq in seqs.iter() {
                    if let Some(idx) = seq.recurrent_state_idx() {
                        #[allow(clippy::cast_possible_truncation)]
                        indices.push(idx as u32);
                    } else {
                        tracing::warn!(
                            "Sequence {} missing recurrent_state_idx during hybrid clone_in_cache.",
                            seq.id()
                        );
                        hybrid_cache.set_state_indices(None);
                        hybrid_cache.set_state_indices_host(None);
                        return;
                    }
                }
                if let Ok(state_indices) = Tensor::from_vec(indices.clone(), (seqs.len(),), &device)
                {
                    hybrid_cache.set_state_indices(Some(state_indices));
                    hybrid_cache.set_state_indices_host(Some(indices));
                } else {
                    hybrid_cache.set_state_indices(None);
                    hybrid_cache.set_state_indices_host(None);
                }
            }
        }

        let zero_copy = hybrid_kv_zero_copy_enabled();

        // Attention layers' and side K/V caches still need batching.
        for layer_idx in 0..hybrid_cache.caches.len() {
            let layer_cache = hybrid_cache.caches.get_mut(layer_idx).unwrap();

            if let HybridLayerCache::Attention(kv_cache) = layer_cache {
                // Single-sequence fast path: move/share the existing KV storage + capacity_seq_len
                // directly (O(1) Arc clone). Avoids 3x full-KV `copy3d` copies per layer per token
                // (clone_in contiguous + zero-headroom SingleCache::append realloc + clone_out contiguous).
                if seqs.len() == 1 && zero_copy {
                    let seq_cache = if modify_draft_cache {
                        seqs[0].normal_draft_cache()
                    } else {
                        seqs[0].normal_cache()
                    };
                    match seq_cache.get(layer_idx) {
                        Some(Some(seq_kv)) if single_seq_zero_copy_eligible(seq_kv) => {
                            *kv_cache = clone_kv_for_transfer(seq_kv);
                            continue;
                        }
                        Some(Some(KvCache::Normal { k, v }))
                            if k.all_data.is_none() || v.all_data.is_none() =>
                        {
                            kv_cache.reset();
                            continue;
                        }
                        Some(Some(KvCache::Rotating { k, v }))
                            if k.all_data.is_none() || v.all_data.is_none() =>
                        {
                            kv_cache.reset();
                            continue;
                        }
                        Some(None) | None => {
                            kv_cache.reset();
                            continue;
                        }
                        Some(Some(_)) => {}
                    }
                }

                // Multi-sequence batching: concatenate active KV slices across sequences.
                let mut k_tensors = Vec::new();
                let mut v_tensors = Vec::new();
                let mut template_cache: Option<KvCache> = None;

                for seq in seqs.iter_mut() {
                    let seq_cache = if modify_draft_cache {
                        seq.normal_draft_cache()
                    } else {
                        seq.normal_cache()
                    };
                    if let Some(Some(ref kv)) = seq_cache.get(layer_idx) {
                        if template_cache.is_none() {
                            template_cache = Some(kv.clone());
                        }
                        if let (Ok(Some(k)), Ok(Some(v))) = (kv.k(), kv.v()) {
                            k_tensors.push(k);
                            v_tensors.push(v);
                        }
                    }
                }

                if !k_tensors.is_empty() {
                    // cat/clone of narrow'd views may be non-contiguous;
                    // all_data must be contiguous for slice_set in SingleCache::append.
                    let batched_k = if k_tensors.len() > 1 {
                        Tensor::cat(&k_tensors, 0).unwrap()
                    } else {
                        k_tensors[0].contiguous().unwrap()
                    };
                    let batched_v = if v_tensors.len() > 1 {
                        Tensor::cat(&v_tensors, 0).unwrap()
                    } else {
                        v_tensors[0].contiguous().unwrap()
                    };

                    if let Some(ref template) = template_cache {
                        match (template, kv_cache) {
                            (KvCache::Normal { k: tk, .. }, KvCache::Normal { k, v }) => {
                                k.all_data = Some(batched_k);
                                k.current_seq_len = tk.current_seq_len;
                                k.capacity_seq_len = tk.current_seq_len;
                                v.all_data = Some(batched_v);
                                v.current_seq_len = tk.current_seq_len;
                                v.capacity_seq_len = tk.current_seq_len;
                            }
                            (KvCache::Rotating { k: tk, .. }, KvCache::Rotating { k, v }) => {
                                k.all_data = Some(batched_k);
                                k.current_seq_len = tk.current_seq_len;
                                k.capacity_seq_len = tk.current_seq_len;
                                k.last_append_result = None;
                                v.all_data = Some(batched_v);
                                v.current_seq_len = tk.current_seq_len;
                                v.capacity_seq_len = tk.current_seq_len;
                                v.last_append_result = None;
                            }
                            _ => {}
                        }
                    }
                } else {
                    kv_cache.reset();
                }
            }
            // For recurrent layers: No copying needed!
            // The pool is accessed directly via state_indices during forward.
        }

        // Restore per-sequence Unlimited QSA Sliding Window & Zen 8 TTT fast-weight state (if any)
        // so sequential or interleaved requests never inherit stale eviction/fast-weight state.
        if !modify_draft_cache {
            if let Some(first) = seqs.first() {
                let saved = first.qsa_sliding();
                if saved.is_empty() {
                    hybrid_cache.reset_qsa_sliding();
                } else {
                    hybrid_cache.qsa_sliding = saved.to_vec();
                }
                let saved_ttt = first.zen8_ttt();
                if saved_ttt.is_empty() {
                    hybrid_cache.reset_zen8_ttt();
                } else {
                    hybrid_cache.zen8_ttt = saved_ttt.to_vec();
                }
            }
        }
    }

    fn clone_out_cache(&self, pipeline: &T, seqs: &mut [&mut Sequence], modify_draft_cache: bool) {
        let hybrid_cache = pipeline.cache().hybrid();
        let num_seqs = seqs.len();
        let zero_copy = hybrid_kv_zero_copy_enabled();

        // Split attention layers' and side K/V caches back to sequences.
        for layer_idx in 0..hybrid_cache.caches.len() {
            let layer_cache = hybrid_cache.caches.get(layer_idx).unwrap();

            if let HybridLayerCache::Attention(kv_cache) = layer_cache {
                if num_seqs == 1 && zero_copy && single_seq_zero_copy_eligible(kv_cache) {
                    let seq_cache = if modify_draft_cache {
                        seqs[0].normal_draft_cache()
                    } else {
                        seqs[0].normal_cache()
                    };
                    while seq_cache.len() <= layer_idx {
                        seq_cache.push(None);
                    }
                    seq_cache[layer_idx] = Some(clone_kv_for_transfer(kv_cache));
                    continue;
                }
                if let (Ok(Some(k)), Ok(Some(v))) = (kv_cache.k(), kv_cache.v()) {
                    let k_chunks = k.chunk(num_seqs, 0).unwrap();
                    let v_chunks = v.chunk(num_seqs, 0).unwrap();

                    for (seq_idx, seq) in seqs.iter_mut().enumerate() {
                        // chunk() returns non-contiguous views; all_data must be contiguous.
                        let seq_k = k_chunks.get(seq_idx).unwrap().contiguous().unwrap();
                        let seq_v = v_chunks.get(seq_idx).unwrap().contiguous().unwrap();

                        let seq_cache = if modify_draft_cache {
                            seq.normal_draft_cache()
                        } else {
                            seq.normal_cache()
                        };

                        // Initialize cache if needed
                        if seq_cache.get(layer_idx).is_none() || seq_cache[layer_idx].is_none() {
                            while seq_cache.len() <= layer_idx {
                                seq_cache.push(None);
                            }
                            seq_cache[layer_idx] = Some(kv_cache.clone());
                        }

                        if let Some(ref mut seq_kv) = seq_cache[layer_idx] {
                            match (kv_cache, seq_kv) {
                                (KvCache::Normal { k: src_k, .. }, KvCache::Normal { k, v }) => {
                                    k.all_data = Some(seq_k);
                                    k.current_seq_len = src_k.current_seq_len;
                                    k.capacity_seq_len = src_k.current_seq_len;
                                    v.all_data = Some(seq_v);
                                    v.current_seq_len = src_k.current_seq_len;
                                    v.capacity_seq_len = src_k.current_seq_len;
                                }
                                (
                                    KvCache::Rotating { k: src_k, .. },
                                    KvCache::Rotating { k, v },
                                ) => {
                                    k.all_data = Some(seq_k);
                                    k.current_seq_len = src_k.current_seq_len;
                                    k.capacity_seq_len = src_k.current_seq_len;
                                    k.last_append_result = None;
                                    v.all_data = Some(seq_v);
                                    v.current_seq_len = src_k.current_seq_len;
                                    v.capacity_seq_len = src_k.current_seq_len;
                                    v.last_append_result = None;
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            // For recurrent layers: No splitting needed!
            // The pool was updated in-place during forward via scatter operations.
        }

        // Persist per-layer Unlimited QSA Sliding Window & Zen 8 TTT fast-weight state back onto
        // the sequence(s).
        if !modify_draft_cache && !hybrid_cache.qsa_sliding.is_empty() {
            for seq in seqs.iter_mut() {
                *seq.qsa_sliding_mut() = hybrid_cache.qsa_sliding.clone();
            }
        }
        if !modify_draft_cache && !hybrid_cache.zen8_ttt.is_empty() {
            for seq in seqs.iter_mut() {
                *seq.zen8_ttt_mut() = hybrid_cache.zen8_ttt.clone();
            }
        }
    }

    fn set_none_cache(
        &self,
        pipeline: &T,
        seqs: &mut [&mut Sequence],
        modify_draft_cache: bool,
        _load_preallocated_cache: bool,
    ) {
        // Reset attention KV caches and Unlimited QSA Sliding Window state in sequences
        for seq in seqs.iter_mut() {
            let seq_cache = if modify_draft_cache {
                seq.normal_draft_cache()
            } else {
                seq.normal_cache()
            };
            for kv in seq_cache.iter_mut().flatten() {
                kv.reset();
            }
            if !modify_draft_cache {
                seq.qsa_sliding_mut().clear();
                seq.zen8_ttt_mut().clear();
            }
        }
        // Reset ONLY attention KV caches, Unlimited QSA Sliding Window state, and the recurrent
        // slots owned by `seqs`. Never call `hybrid_cache.reset()` here: `RecurrentStatePool::reset()`
        // zeroes every slot in the pool and refills `free_slots = 0..capacity`, which clobbers
        // live/waiting concurrent sequences' recurrent states and causes slot aliasing under `--max-seqs > 1`.
        let mut hybrid_cache = pipeline.cache().hybrid();
        for layer in &mut hybrid_cache.caches {
            if let HybridLayerCache::Attention(kv) = layer {
                kv.reset();
            }
        }
        if !modify_draft_cache {
            hybrid_cache.reset_qsa_sliding();
            hybrid_cache.reset_zen8_ttt();
        }

        // Ensure every sequence in this prompt batch has a dedicated recurrent slot, and zero
        // ONLY those slots so other in-flight/waiting sequences are untouched.
        for seq in seqs.iter_mut() {
            if seq.recurrent_state_idx().is_none() {
                if let Some(slot_idx) = hybrid_cache.allocate_seq() {
                    seq.set_recurrent_state_idx(Some(slot_idx));
                }
            }
            if let Some(slot_idx) = seq.recurrent_state_idx() {
                if let Err(e) = hybrid_cache.reset_seq(slot_idx) {
                    tracing::warn!(
                        "Failed to reset recurrent state slot {slot_idx} for seq {}: {e}",
                        seq.id()
                    );
                }
            }
        }

        // Build state_indices so the forward pass can access recurrent pool states.
        let recurrent_device = hybrid_cache.caches.iter().find_map(|c| {
            if let HybridLayerCache::Recurrent(pool) = c {
                Some(pool.device().clone())
            } else {
                None
            }
        });
        if let Some(device) = recurrent_device {
            #[allow(clippy::cast_possible_truncation)]
            let indices: Vec<u32> = seqs
                .iter()
                .filter_map(|seq| seq.recurrent_state_idx().map(|idx| idx as u32))
                .collect();
            if indices.len() == seqs.len() {
                if let Ok(state_indices) = Tensor::from_vec(indices.clone(), (seqs.len(),), &device)
                {
                    hybrid_cache.set_state_indices(Some(state_indices));
                    hybrid_cache.set_state_indices_host(Some(indices));
                }
            }
        }
    }
}

// Device-offset K or V write into the contiguous Normal cache for the Vulkan decode command-graph.
// `src` is the new token's [b=1, n_kv, q=1, head_dim]; `dst` is the cache [1, n_kv, capacity, head_dim];
// `off` is the u32 position buffer (off[0] = cache slot). One row per kv-head, each head_dim contiguous
// elements, written at `off[0]*head_dim + head*capacity*head_dim`. `copy2d_off` writes device memory
// through the bound dst handle (no mutable borrow of the cache storage needed), mirroring the Metal seam.
#[cfg(feature = "vulkan")]
fn vulkan_kv_append_off(src: &Tensor, dst: &Tensor, off: &Tensor) -> Result<()> {
    use hanzo_ml::Storage;
    let (b, n_kv, q, head_dim) = src.dims4()?;
    if b != 1 || q != 1 {
        hanzo_ml::bail!("vulkan kv append: decode-only (b=1, q=1), got b={b} q={q}");
    }
    if !src.is_contiguous() {
        hanzo_ml::bail!("vulkan kv append: src must be contiguous");
    }
    let capacity = dst.dim(2)?;
    let (src_s, src_l) = src.storage_and_layout();
    let (dst_s, _dst_l) = dst.storage_and_layout();
    let (off_s, _off_l) = off.storage_and_layout();
    let (Storage::Vulkan(src_vk), Storage::Vulkan(dst_vk), Storage::Vulkan(off_vk)) =
        (&*src_s, &*dst_s, &*off_s)
    else {
        hanzo_ml::bail!("vulkan kv append: expected vulkan storage for src/dst/off");
    };
    src_vk.copy2d_off(
        dst_vk,
        off_vk,
        n_kv,                // rows: one per kv-head
        head_dim,            // cols: contiguous elements per head
        head_dim,            // src_stride1: consecutive src heads (q=1)
        capacity * head_dim, // dst_stride1: cache head slab
        src_l.start_offset(),
        head_dim, // off_mult: position -> element offset (cache row width)
    )
}

#[cfg(feature = "metal")]
fn try_kv_append_dual_metal(
    kc: &mut single_cache::SingleCache,
    vc: &mut single_cache::SingleCache,
    k_src: &Tensor,
    v_src: &Tensor,
) -> Result<bool> {
    use hanzo_ml::{backend::BackendStorage, Storage};

    // Layout requirements: dim=2, rank=4, source [b=1, n_kv, src_seq, head_dim],
    // dst (cache) [b=1, n_kv, max_seq, head_dim], both BF16/F16/F32.
    if kc.dim != 2 || vc.dim != 2 {
        return Ok(false);
    }
    if k_src.rank() != 4 || v_src.rank() != 4 {
        return Ok(false);
    }
    if !matches!(
        k_src.dtype(),
        hanzo_ml::DType::BF16 | hanzo_ml::DType::F16 | hanzo_ml::DType::F32
    ) {
        return Ok(false);
    }
    if k_src.dtype() != v_src.dtype() {
        return Ok(false);
    }
    if k_src.shape() != v_src.shape() {
        return Ok(false);
    }
    let (b, n_kv, src_seq, head_dim) = k_src.dims4()?;
    if b != 1 {
        return Ok(false);
    }
    if kc.current_seq_len + src_seq > kc.capacity_seq_len {
        return Ok(false);
    }
    if vc.current_seq_len + src_seq > vc.capacity_seq_len {
        return Ok(false);
    }
    if kc.current_seq_len != vc.current_seq_len {
        return Ok(false);
    }
    if kc.all_data.is_none() || vc.all_data.is_none() {
        // First call: let the slow path allocate the cache buffers.
        return Ok(false);
    }
    let k_dst = kc.all_data.as_ref().unwrap();
    let v_dst = vc.all_data.as_ref().unwrap();
    if k_dst.shape() != v_dst.shape() {
        return Ok(false);
    }
    let max_seq = k_dst.dim(2)?;
    if k_dst.dims4()? != (b, n_kv, max_seq, head_dim) {
        return Ok(false);
    }
    if !k_dst.is_contiguous() || !v_dst.is_contiguous() {
        return Ok(false);
    }

    let (k_src_s, k_src_l) = k_src.storage_and_layout();
    let (v_src_s, v_src_l) = v_src.storage_and_layout();
    let (k_dst_s, _) = k_dst.storage_and_layout();
    let (v_dst_s, _) = v_dst.storage_and_layout();
    let (
        Storage::Metal(k_src_m),
        Storage::Metal(v_src_m),
        Storage::Metal(k_dst_m),
        Storage::Metal(v_dst_m),
    ) = (&*k_src_s, &*v_src_s, &*k_dst_s, &*v_dst_s)
    else {
        return Ok(false);
    };

    let device = k_src_m.device().clone();
    let encoder = device.command_encoder()?;
    encoder.set_label("kv-append-dual");

    hanzo_quant::metal_kernels::call_kv_append_dual(
        device.device(),
        &encoder,
        &hanzo_quant::metal_kernels::Kernels::new(),
        k_src.dtype(),
        k_src_m.buffer(),
        k_src_l.start_offset() * k_src.dtype().size_in_bytes(),
        v_src_m.buffer(),
        v_src_l.start_offset() * v_src.dtype().size_in_bytes(),
        k_dst_m.buffer(),
        v_dst_m.buffer(),
        head_dim,
        n_kv,
        src_seq,
        max_seq,
        kc.current_seq_len,
    )
    .map_err(hanzo_ml::Error::wrap)?;

    kc.current_seq_len += src_seq;
    vc.current_seq_len += src_seq;
    Ok(true)
}

#[cfg(feature = "metal")]
fn try_kv_append_rotating_metal(
    kc: &mut rotating_cache::RotatingCache,
    vc: &mut rotating_cache::RotatingCache,
    k_src: &Tensor,
    v_src: &Tensor,
) -> Result<Option<(Tensor, Tensor)>> {
    use hanzo_ml::{backend::BackendStorage, Storage};

    // Decode steady-state only: window is already full, one new token at a time.
    // Anything else falls back so the existing shift-based code handles it.
    if kc.dim != 2 || vc.dim != 2 {
        return Ok(None);
    }
    if k_src.rank() != 4 || v_src.rank() != 4 {
        return Ok(None);
    }
    if !matches!(
        k_src.dtype(),
        hanzo_ml::DType::BF16 | hanzo_ml::DType::F16 | hanzo_ml::DType::F32
    ) || k_src.dtype() != v_src.dtype()
    {
        return Ok(None);
    }
    if k_src.shape() != v_src.shape() {
        return Ok(None);
    }
    let (b, n_kv, src_seq, head_dim) = k_src.dims4()?;
    if b != 1 || src_seq != 1 {
        return Ok(None);
    }
    // Window must be allocated and already full so we can use the buffer as a
    // circular window without breaking shared-KV / prefill paths.
    if kc.all_data.is_none() || vc.all_data.is_none() {
        return Ok(None);
    }
    if kc.current_seq_len < kc.max_seq_len || vc.current_seq_len < vc.max_seq_len {
        return Ok(None);
    }
    if kc.current_seq_len != vc.current_seq_len {
        return Ok(None);
    }
    let k_dst = kc.all_data.as_ref().unwrap().clone();
    let v_dst = vc.all_data.as_ref().unwrap().clone();
    if !k_dst.is_contiguous() || !v_dst.is_contiguous() {
        return Ok(None);
    }
    let max_seq = kc.max_seq_len;
    if k_dst.dims4()? != (b, n_kv, max_seq, head_dim) {
        return Ok(None);
    }

    // Write the new token to slot (current_seq_len) % max_seq, overwriting the
    // oldest entry. The attention math is order-invariant (RoPE is in K), and
    // the returned buffer is just the full window.
    let slot = kc.current_seq_len % max_seq;

    {
        let (k_src_s, k_src_l) = k_src.storage_and_layout();
        let (v_src_s, v_src_l) = v_src.storage_and_layout();
        let (k_dst_s, _) = k_dst.storage_and_layout();
        let (v_dst_s, _) = v_dst.storage_and_layout();
        let (
            Storage::Metal(k_src_m),
            Storage::Metal(v_src_m),
            Storage::Metal(k_dst_m),
            Storage::Metal(v_dst_m),
        ) = (&*k_src_s, &*v_src_s, &*k_dst_s, &*v_dst_s)
        else {
            return Ok(None);
        };

        let device = k_src_m.device().clone();
        let encoder = device.command_encoder()?;
        encoder.set_label("kv-append-rotating");

        hanzo_quant::metal_kernels::call_kv_append_dual(
            device.device(),
            &encoder,
            &hanzo_quant::metal_kernels::Kernels::new(),
            k_src.dtype(),
            k_src_m.buffer(),
            k_src_l.start_offset() * k_src.dtype().size_in_bytes(),
            v_src_m.buffer(),
            v_src_l.start_offset() * v_src.dtype().size_in_bytes(),
            k_dst_m.buffer(),
            v_dst_m.buffer(),
            head_dim,
            n_kv,
            src_seq,
            max_seq,
            slot,
        )
        .map_err(hanzo_ml::Error::wrap)?;
    }

    kc.current_seq_len += src_seq;
    vc.current_seq_len += src_seq;
    kc.last_append_result = Some(k_dst.clone());
    vc.last_append_result = Some(v_dst.clone());
    Ok(Some((k_dst, v_dst)))
}

// ===========================================================================
// Disk-spill serialization: KvCache <-> bytes
//
// A layer's live KV (`current_data`) is the only thing attention reads, so that
// is what we persist. The seq dimension beyond `current_seq_len` is allocation
// slack and is rebuilt as zeros on load (never read). Tensor bytes use the
// safetensors format — the same encoding the model loader already uses — so any
// dtype/shape round-trips exactly, including GPU tensors (encoding copies to
// host). Scalar shape metadata is framed in a tiny self-describing header.
//
// Layout (little-endian):
//   [u8 variant]            0 = Normal, 1 = Rotating, 2 = Shared
//   Normal | Rotating:
//     [u64 dim][u64 current_seq_len][u64 max_seq_len][u64 capacity_seq_len]
//     [u8 has_data]
//     has_data == 1: [u64 blob_len][safetensors blob with tensors "k" and "v"]
//   Shared:
//     [u64 owner]
// ===========================================================================

const KV_PAYLOAD_NORMAL: u8 = 0;
const KV_PAYLOAD_ROTATING: u8 = 1;
const KV_PAYLOAD_SHARED: u8 = 2;

/// A KV tensor never has more axes than this; a larger `dim` index in a payload
/// is corrupt or hostile and is rejected before it can index a tensor.
const MAX_KV_RANK: usize = 8;

/// Bounds and identity used to validate an untrusted disk-spill payload *before*
/// any allocation. `.kv` files are an untrusted-input trust boundary (read at
/// cold start), so every deserialized count/dimension is checked against the live
/// model and the on-disk budget — out-of-range input is rejected, never allocated.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RestoreLimits {
    /// Live-model fingerprint; a prefix tagged with any other value is rejected.
    pub fingerprint: u64,
    /// Upper bound on the number of layers in a prefix (model hidden layers).
    pub max_layers: usize,
    /// Upper bound on any per-layer sequence dimension (model max context).
    pub max_seq_len: usize,
    /// Upper bound on a single reconstructed tensor's byte size (disk budget).
    pub max_payload_bytes: u64,
}

/// Total byte size of a tensor with `shape` and `dtype`, or `None` on overflow.
/// Used to reject a payload whose declared dimensions would allocate beyond the
/// disk budget before [`Tensor::zeros`] is ever called.
fn checked_tensor_bytes(shape: &[usize], dtype: hanzo_ml::DType) -> Option<u64> {
    let mut elems: u64 = 1;
    for &d in shape {
        elems = elems.checked_mul(u64::try_from(d).ok()?)?;
    }
    elems.checked_mul(u64::try_from(dtype.size_in_bytes()).ok()?)
}

impl KvCache {
    /// Serialize this layer's live KV plus shape metadata into a self-describing
    /// byte buffer for the disk cache. GPU tensors are copied to host as part of
    /// the safetensors encode. `Shared` layers carry only their owner index.
    pub(crate) fn to_payload(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        match self {
            Self::Normal { k, v } => {
                out.push(KV_PAYLOAD_NORMAL);
                write_kv_tensor_payload(
                    &mut out,
                    k.dim,
                    k.current_seq_len,
                    k.max_seq_len,
                    k.capacity_seq_len,
                    k.current_data()?,
                    v.current_data()?,
                )?;
            }
            Self::Rotating { k, v } => {
                out.push(KV_PAYLOAD_ROTATING);
                write_kv_tensor_payload(
                    &mut out,
                    k.dim,
                    k.current_seq_len,
                    k.max_seq_len,
                    k.capacity_seq_len,
                    k.current_data()?,
                    v.current_data()?,
                )?;
            }
            Self::Shared { owner } => {
                out.push(KV_PAYLOAD_SHARED);
                out.extend_from_slice(&(*owner as u64).to_le_bytes());
            }
        }
        Ok(out)
    }

    /// Reconstruct a layer from [`Self::to_payload`] bytes, materializing tensors
    /// on `device`. This is a trust boundary: every declared dimension is bounded
    /// by `limits` (model max context + disk budget) before any allocation, and
    /// malformed/truncated input returns an error rather than panicking or
    /// over-allocating.
    pub(crate) fn from_payload(
        bytes: &[u8],
        device: &Device,
        limits: &RestoreLimits,
    ) -> Result<Self> {
        let mut r = ByteReader::new(bytes);
        match r.read_u8()? {
            KV_PAYLOAD_NORMAL => {
                let (dim, csl, msl, cap, data) = read_kv_tensor_payload(&mut r, device, limits)?;
                let (k, v) = match data {
                    Some((kt, vt)) => (
                        rebuild_single(kt, dim, csl, msl, cap, limits)?,
                        rebuild_single(vt, dim, csl, msl, cap, limits)?,
                    ),
                    None => (
                        SingleCache::new(dim, msl, cap.max(1)),
                        SingleCache::new(dim, msl, cap.max(1)),
                    ),
                };
                Ok(Self::Normal { k, v })
            }
            KV_PAYLOAD_ROTATING => {
                let (dim, csl, msl, cap, data) = read_kv_tensor_payload(&mut r, device, limits)?;
                let (k, v) = match data {
                    Some((kt, vt)) => (
                        rebuild_rotating(kt, dim, csl, msl, cap, limits)?,
                        rebuild_rotating(vt, dim, csl, msl, cap, limits)?,
                    ),
                    None => (
                        RotatingCache::new(dim, msl, cap.max(1)),
                        RotatingCache::new(dim, msl, cap.max(1)),
                    ),
                };
                Ok(Self::Rotating { k, v })
            }
            KV_PAYLOAD_SHARED => {
                let owner = usize_from_u64(r.read_u64()?, "owner")?;
                Ok(Self::Shared { owner })
            }
            other => hanzo_ml::bail!("kv payload: unknown variant tag {other}"),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_kv_tensor_payload(
    out: &mut Vec<u8>,
    dim: usize,
    current_seq_len: usize,
    max_seq_len: usize,
    capacity_seq_len: usize,
    k: Option<Tensor>,
    v: Option<Tensor>,
) -> Result<()> {
    out.extend_from_slice(&(dim as u64).to_le_bytes());
    out.extend_from_slice(&(current_seq_len as u64).to_le_bytes());
    out.extend_from_slice(&(max_seq_len as u64).to_le_bytes());
    out.extend_from_slice(&(capacity_seq_len as u64).to_le_bytes());

    match (current_seq_len > 0).then_some(()).and(k).zip(v) {
        Some((k, v)) => {
            out.push(1u8);
            // narrow() views can be non-contiguous; safetensors needs a flat copy.
            let k = k.contiguous()?;
            let v = v.contiguous()?;
            let blob = safetensors::serialize([("k".to_string(), &k), ("v".to_string(), &v)], None)
                .map_err(|e| {
                    hanzo_ml::Error::Msg(format!("kv payload: safetensors encode failed: {e}"))
                })?;
            out.extend_from_slice(&(blob.len() as u64).to_le_bytes());
            out.extend_from_slice(&blob);
        }
        None => out.push(0u8),
    }
    Ok(())
}

type KvScalars = (usize, usize, usize, usize, Option<(Tensor, Tensor)>);

fn read_kv_tensor_payload(
    r: &mut ByteReader<'_>,
    device: &Device,
    limits: &RestoreLimits,
) -> Result<KvScalars> {
    let dim = usize_from_u64(r.read_u64()?, "dim")?;
    if dim >= MAX_KV_RANK {
        hanzo_ml::bail!("kv payload: dim {dim} out of range (max {MAX_KV_RANK})");
    }
    let current_seq_len = usize_from_u64(r.read_u64()?, "current_seq_len")?;
    let max_seq_len = usize_from_u64(r.read_u64()?, "max_seq_len")?;
    let capacity_seq_len = usize_from_u64(r.read_u64()?, "capacity_seq_len")?;
    // Bound every sequence dimension by the live model's max context before any
    // allocation downstream. An attacker-set huge cap/msl is rejected here.
    for (what, v) in [
        ("current_seq_len", current_seq_len),
        ("max_seq_len", max_seq_len),
        ("capacity_seq_len", capacity_seq_len),
    ] {
        if v > limits.max_seq_len {
            hanzo_ml::bail!(
                "kv payload: {what} {v} exceeds model max context {}",
                limits.max_seq_len
            );
        }
    }
    let data = match r.read_u8()? {
        0 => None,
        1 => {
            let blob_len = usize_from_u64(r.read_u64()?, "blob_len")?;
            if blob_len as u64 > limits.max_payload_bytes {
                hanzo_ml::bail!(
                    "kv payload: blob_len {blob_len} exceeds budget {}",
                    limits.max_payload_bytes
                );
            }
            let blob = r.read_bytes(blob_len)?;
            let mut map = hanzo_ml::safetensors::load_buffer(blob, device)?;
            let k = map
                .remove("k")
                .ok_or_else(|| hanzo_ml::Error::Msg("kv payload: missing k tensor".into()))?;
            let v = map
                .remove("v")
                .ok_or_else(|| hanzo_ml::Error::Msg("kv payload: missing v tensor".into()))?;
            Some((k, v))
        }
        other => hanzo_ml::bail!("kv payload: bad has_data flag {other}"),
    };
    Ok((dim, current_seq_len, max_seq_len, capacity_seq_len, data))
}

fn rebuild_single(
    data: Tensor,
    dim: usize,
    current_seq_len: usize,
    max_seq_len: usize,
    capacity_seq_len: usize,
    limits: &RestoreLimits,
) -> Result<SingleCache> {
    let stored = data.dim(dim)?;
    if stored != current_seq_len {
        hanzo_ml::bail!("kv payload: normal seq dim {stored} != current_seq_len {current_seq_len}");
    }
    let cap = capacity_seq_len.max(current_seq_len).max(1);
    let mut shape = data.dims().to_vec();
    shape[dim] = cap;
    bound_alloc(&shape, data.dtype(), limits)?;
    let all_data = Tensor::zeros(shape, data.dtype(), data.device())?;
    all_data.slice_set(&data, dim, 0)?;
    Ok(SingleCache {
        all_data: Some(all_data),
        dim,
        current_seq_len,
        max_seq_len,
        capacity_seq_len: cap,
    })
}

fn rebuild_rotating(
    data: Tensor,
    dim: usize,
    current_seq_len: usize,
    max_seq_len: usize,
    capacity_seq_len: usize,
    limits: &RestoreLimits,
) -> Result<RotatingCache> {
    let retained_len = current_seq_len.min(max_seq_len);
    let stored = data.dim(dim)?;
    if stored != retained_len {
        hanzo_ml::bail!("kv payload: rotating seq dim {stored} != retained_len {retained_len}");
    }
    // cap must hold the retained window and never exceed the sliding window.
    let cap = capacity_seq_len
        .clamp(retained_len, max_seq_len)
        .max(retained_len);
    let mut shape = data.dims().to_vec();
    shape[dim] = cap.max(1);
    bound_alloc(&shape, data.dtype(), limits)?;
    let all_data = Tensor::zeros(shape, data.dtype(), data.device())?;
    if retained_len > 0 {
        all_data.slice_set(&data, dim, 0)?;
    }
    Ok(RotatingCache {
        all_data: Some(all_data),
        dim,
        current_seq_len,
        max_seq_len,
        capacity_seq_len: cap.max(1),
        last_append_result: None,
    })
}

fn usize_from_u64(v: u64, what: &str) -> Result<usize> {
    usize::try_from(v)
        .map_err(|_| hanzo_ml::Error::Msg(format!("kv payload: {what} exceeds usize")))
}

/// Reject a reconstruction whose tensor would allocate beyond the disk budget,
/// before [`Tensor::zeros`] is called. The seq dimension is already bounded by the
/// model max context in [`read_kv_tensor_payload`]; this caps the full product
/// (heads x seq x head_dim x dtype) so a small-data/large-cap payload cannot OOM.
fn bound_alloc(shape: &[usize], dtype: hanzo_ml::DType, limits: &RestoreLimits) -> Result<()> {
    let bytes = checked_tensor_bytes(shape, dtype)
        .ok_or_else(|| hanzo_ml::Error::Msg("kv payload: tensor byte size overflow".into()))?;
    if bytes > limits.max_payload_bytes {
        hanzo_ml::bail!(
            "kv payload: reconstructed tensor {bytes} bytes exceeds budget {}",
            limits.max_payload_bytes
        );
    }
    Ok(())
}

/// Minimal forward-only reader over a byte payload. Shared by [`KvCache::from_payload`]
/// and the layer framing in `prefix_cacher`. Bounds-checks every read so a corrupt or
/// truncated payload fails cleanly instead of panicking.
pub(crate) struct ByteReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteReader<'a> {
    pub(crate) fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    pub(crate) fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| hanzo_ml::Error::Msg("kv payload: length overflow".into()))?;
        if end > self.buf.len() {
            hanzo_ml::bail!(
                "kv payload: truncated (need {end} bytes, have {})",
                self.buf.len()
            );
        }
        let out = &self.buf[self.pos..end];
        self.pos = end;
        Ok(out)
    }

    pub(crate) fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    pub(crate) fn read_u32(&mut self) -> Result<u32> {
        let bytes = self.read_bytes(4)?;
        Ok(u32::from_le_bytes(
            bytes.try_into().expect("read_bytes(4) yields 4 bytes"),
        ))
    }

    pub(crate) fn read_u64(&mut self) -> Result<u64> {
        let bytes = self.read_bytes(8)?;
        Ok(u64::from_le_bytes(
            bytes.try_into().expect("read_bytes(8) yields 8 bytes"),
        ))
    }
}

#[cfg(test)]
mod payload_tests {
    use super::*;

    fn ramp(start: f32, len: usize) -> Tensor {
        let mut vals = Vec::with_capacity(len);
        let mut x = start;
        for _ in 0..len {
            vals.push(x);
            x += 1.0;
        }
        Tensor::from_vec(vals, (1, 1, len, 1), &Device::Cpu).unwrap()
    }

    fn vec1(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    /// Permissive limits for the happy-path round-trip tests.
    fn lim() -> RestoreLimits {
        RestoreLimits {
            fingerprint: 0,
            max_layers: 4096,
            max_seq_len: 1 << 20,
            max_payload_bytes: 1 << 32,
        }
    }

    fn normal_with(len: usize) -> KvCache {
        let mut k = SingleCache::new(2, 4096, NormalCache::CACHE_GROW_SIZE);
        let mut v = SingleCache::new(2, 4096, NormalCache::CACHE_GROW_SIZE);
        k.append(&ramp(0.0, len)).unwrap();
        v.append(&ramp(1000.0, len)).unwrap();
        KvCache::Normal { k, v }
    }

    #[test]
    fn normal_round_trips_values_and_shape() {
        let cache = normal_with(20);
        let bytes = cache.to_payload().unwrap();
        let back = KvCache::from_payload(&bytes, &Device::Cpu, &lim()).unwrap();

        assert_eq!(cache.current_seq_len(), back.current_seq_len());
        assert_eq!(
            vec1(&cache.k().unwrap().unwrap()),
            vec1(&back.k().unwrap().unwrap())
        );
        assert_eq!(
            vec1(&cache.v().unwrap().unwrap()),
            vec1(&back.v().unwrap().unwrap())
        );
        assert_eq!(
            cache.k().unwrap().unwrap().dims(),
            back.k().unwrap().unwrap().dims()
        );
        match (&cache, &back) {
            (KvCache::Normal { k: a, .. }, KvCache::Normal { k: b, .. }) => {
                assert_eq!(a.dim, b.dim);
                assert_eq!(a.max_seq_len, b.max_seq_len);
                assert_eq!(a.capacity_seq_len, b.capacity_seq_len);
            }
            _ => panic!("variant changed across round-trip"),
        }
    }

    #[test]
    fn rotating_round_trips_after_rollover_and_keeps_decoding() {
        // window = 4, prefill 7 tokens => rolled over (current_seq_len 7 > window).
        let mut k = RotatingCache::new(2, 4, 4);
        let mut v = RotatingCache::new(2, 4, 4);
        let _ = k.append(&ramp(0.0, 7)).unwrap();
        let _ = v.append(&ramp(1000.0, 7)).unwrap();
        let cache = KvCache::Rotating { k, v };

        let bytes = cache.to_payload().unwrap();
        let back = KvCache::from_payload(&bytes, &Device::Cpu, &lim()).unwrap();

        assert!(back.is_rotating());
        assert_eq!(cache.current_seq_len(), back.current_seq_len());
        // current_data is the retained window: [3, 4, 5, 6].
        assert_eq!(vec1(&cache.k().unwrap().unwrap()), vec![3.0, 4.0, 5.0, 6.0]);
        assert_eq!(
            vec1(&cache.k().unwrap().unwrap()),
            vec1(&back.k().unwrap().unwrap())
        );
        assert_eq!(
            vec1(&cache.v().unwrap().unwrap()),
            vec1(&back.v().unwrap().unwrap())
        );

        // The restored cache continues decoding correctly (window slides on).
        if let KvCache::Rotating { mut k, .. } = back {
            let next = k.append(&ramp(7.0, 1)).unwrap();
            assert_eq!(vec1(&next), vec![4.0, 5.0, 6.0, 7.0]);
        }
    }

    #[test]
    fn shared_round_trips() {
        let bytes = KvCache::Shared { owner: 5 }.to_payload().unwrap();
        let back = KvCache::from_payload(&bytes, &Device::Cpu, &lim()).unwrap();
        assert!(matches!(back, KvCache::Shared { owner: 5 }));
    }

    #[test]
    fn empty_normal_round_trips() {
        let cache = KvCache::new_normal(2, 4096, NormalCache::CACHE_GROW_SIZE);
        let bytes = cache.to_payload().unwrap();
        let back = KvCache::from_payload(&bytes, &Device::Cpu, &lim()).unwrap();
        assert_eq!(back.current_seq_len(), 0);
        assert!(back.k().unwrap().is_none());
    }

    #[test]
    fn truncated_payload_errors_not_panics() {
        let bytes = normal_with(8).to_payload().unwrap();
        assert!(KvCache::from_payload(&bytes[..bytes.len() / 2], &Device::Cpu, &lim()).is_err());
    }

    #[test]
    fn unknown_variant_errors() {
        assert!(KvCache::from_payload(&[99u8], &Device::Cpu, &lim()).is_err());
    }

    #[test]
    fn oversized_capacity_is_rejected_not_allocated() {
        // A valid 2-token Normal payload with the capacity_seq_len field overwritten
        // to an absurd value. Must error (bounded) rather than attempt a huge alloc.
        // Layout: [u8 variant][u64 dim][u64 csl][u64 msl][u64 cap]... → cap at offset 25.
        let mut bytes = normal_with(2).to_payload().unwrap();
        let cap_off = 1 + 8 + 8 + 8;
        bytes[cap_off..cap_off + 8].copy_from_slice(&(1u64 << 40).to_le_bytes());
        let strict = RestoreLimits {
            fingerprint: 0,
            max_layers: 64,
            max_seq_len: 4096,
            max_payload_bytes: 1 << 30,
        };
        assert!(KvCache::from_payload(&bytes, &Device::Cpu, &strict).is_err());
    }

    #[test]
    fn single_seq_zero_copy_invariants_and_rotating_view_clearing() -> hanzo_ml::Result<()> {
        let mut normal = KvCache::new_normal(2, 1024, 64);
        assert!(!super::single_seq_zero_copy_eligible(&normal));

        let k1 = Tensor::full(1.0f32, (1, 2, 4, 8), &Device::Cpu)?;
        let v1 = Tensor::full(2.0f32, (1, 2, 4, 8), &Device::Cpu)?;
        normal.append(&k1, &v1)?;
        assert!(super::single_seq_zero_copy_eligible(&normal));

        let mut batched = KvCache::new_normal(2, 1024, 64);
        let kb = Tensor::full(1.0f32, (2, 2, 4, 8), &Device::Cpu)?;
        let vb = Tensor::full(2.0f32, (2, 2, 4, 8), &Device::Cpu)?;
        batched.append(&kb, &vb)?;
        assert!(!super::single_seq_zero_copy_eligible(&batched));

        let mut transferred = super::clone_kv_for_transfer(&normal);
        let cap_before = match &transferred {
            KvCache::Normal { k, .. } => k.capacity_seq_len,
            _ => unreachable!(),
        };
        assert_eq!(cap_before, 64);
        let k2 = Tensor::full(3.0f32, (1, 2, 2, 8), &Device::Cpu)?;
        let v2 = Tensor::full(4.0f32, (1, 2, 2, 8), &Device::Cpu)?;
        transferred.append(&k2, &v2)?;
        assert_eq!(transferred.current_seq_len(), 6);
        transferred.set_len(4)?;
        let k_rb = Tensor::full(9.0f32, (1, 2, 1, 8), &Device::Cpu)?;
        let v_rb = Tensor::full(-9.0f32, (1, 2, 1, 8), &Device::Cpu)?;
        transferred.append(&k_rb, &v_rb)?;
        assert_eq!(transferred.current_seq_len(), 5);
        let cap_after = match &transferred {
            KvCache::Normal { k, .. } => k.capacity_seq_len,
            _ => unreachable!(),
        };
        assert_eq!(cap_after, 64, "rollback + append must not reallocate");
        let k_vals = transferred.k()?.unwrap().flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(k_vals[3 * 8], 1.0);
        assert_eq!(k_vals[4 * 8], 9.0);

        let mut rot = KvCache::new_rotating(2, 8, 8);
        rot.append(&k1, &v1)?;
        assert!(super::single_seq_zero_copy_eligible(&rot));
        let rot_copy = super::clone_kv_for_transfer(&rot);
        if let KvCache::Rotating { k, v } = rot_copy {
            assert!(k.last_append_result.is_none());
            assert!(v.last_append_result.is_none());
        } else {
            panic!("expected rotating cache");
        }
        Ok(())
    }

    #[test]
    fn engine_hybrid_kv_zero_copy_env_precedes_legacy_hanzo() {
        use std::sync::atomic::Ordering;
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());

        std::env::remove_var("ENGINE_HYBRID_KV_ZERO_COPY");
        std::env::remove_var("HANZO_HYBRID_KV_ZERO_COPY");
        super::HYBRID_KV_ZERO_COPY_STATE.store(0, Ordering::Relaxed);
        assert!(super::hybrid_kv_zero_copy_enabled());

        std::env::set_var("HANZO_HYBRID_KV_ZERO_COPY", "0");
        super::HYBRID_KV_ZERO_COPY_STATE.store(0, Ordering::Relaxed);
        assert!(!super::hybrid_kv_zero_copy_enabled());

        std::env::set_var("ENGINE_HYBRID_KV_ZERO_COPY", "1");
        super::HYBRID_KV_ZERO_COPY_STATE.store(0, Ordering::Relaxed);
        assert!(super::hybrid_kv_zero_copy_enabled());

        std::env::set_var("ENGINE_HYBRID_KV_ZERO_COPY", "legacy");
        std::env::set_var("HANZO_HYBRID_KV_ZERO_COPY", "1");
        super::HYBRID_KV_ZERO_COPY_STATE.store(0, Ordering::Relaxed);
        assert!(!super::hybrid_kv_zero_copy_enabled());

        std::env::remove_var("ENGINE_HYBRID_KV_ZERO_COPY");
        std::env::remove_var("HANZO_HYBRID_KV_ZERO_COPY");
        super::HYBRID_KV_ZERO_COPY_STATE.store(0, Ordering::Relaxed);
    }
}
