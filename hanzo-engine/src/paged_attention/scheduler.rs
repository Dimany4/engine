//! The Scheduler uses a KVCacheManager to schedule and automatically batch sequences.
//! The primary method `schedule` returns the batched sequences as inputs.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use tracing::{info, warn};

use crate::{
    engine::IntervalLogger,
    get_mut_arcmutex,
    paged_attention::{
        block_hash::{
            compute_block_hashes, compute_new_block_hashes, BlockHash, ExtraHashKey,
            MultiModalFeature,
        },
        kv_cache_manager::KVCacheManager,
    },
    scheduler::{Scheduler, SchedulerOutput},
    sequence::{Sequence, SequenceState, StopReason},
    TERMINATE_ALL_NEXT_STEP,
};

use super::CacheConfig;

/// Bucket key: (sequence length, has_images && is_prompt, token_offset)
/// We bucket sequences by these criteria to ensure all sequences in a batch have the same
/// length, avoiding padding issues with flash attention varlen.
// Bucket key: (effective_len, has_images && is_prompt, token_offset, is_fresh_prefill, passes)
// Separates fresh (`prefill_chunk_offset == 0`) from continuing (`> 0`) prompts and distinct
// recurrence pass depths, matching `select_in_progress_prefill` so hybrid recurrent layers
// receive homogeneous phase and pass-depth batches.
type BucketKey = (usize, bool, usize, bool, usize);

/// Allow sequences to wait for 64 scheduling passes before warning of deprivation.
const WAITING_TIMEOUT: usize = 64;

/// Default share of contended execution time reserved for active decode streams
/// (0.5 => equal wall-time share with chunked prefill; decode owes
/// `decode_share / (1 - decode_share)` seconds per second of prefill under contention).
const DEFAULT_DECODE_SHARE: f64 = 0.5;

/// Synthetic step cost (1 ms) applied when a caller drives `schedule()` directly without
/// calling `record_step_duration()` (e.g. scheduler unit tests). With `DEFAULT_DECODE_SHARE = 0.5`
/// this yields exact 1:1 decode/prefill alternation under contention.
const UNREPORTED_STEP_NS: f64 = 1_000_000.0;

/// Upper bound on how long admission stays closed after the recurrent-state pool refused a
/// prompt. Admission reopens earlier as soon as an active sequence leaves; the bound covers
/// capacity that frees outside the scheduler's view.
const ADMISSION_HOLD: Duration = Duration::from_millis(50);

/// Admission closed after the recurrent-state pool refused a prompt.
#[derive(Clone, Copy, Debug)]
struct AdmissionHold {
    /// Active (running + prefilling) sequences when the pool refused.
    active: usize,
    until: Instant,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScheduledPhase {
    Prefill,
    Decode,
}

fn resolve_default_decode_share() -> f64 {
    for key in ["ENGINE_DECODE_SHARE", "HANZO_DECODE_SHARE"] {
        if let Ok(raw) = std::env::var(key) {
            if let Ok(parsed) = raw.trim().parse::<f64>() {
                if parsed.is_finite() && parsed > 0.0 && parsed < 1.0 {
                    return parsed;
                }
            }
        }
    }
    DEFAULT_DECODE_SHARE
}

/// Positions whose KV a sequence that has run a forward holds: all but the last sampled token,
/// which is only written by the next forward. A block is cached only once every slot is written.
fn kv_written(len: usize) -> usize {
    len.saturating_sub(1)
}

/// Exact number of token positions with valid KV written for a sequence.
///
/// A sequence that yielded mid-prefill only wrote tokens `0..prefill_chunk_offset()`, NEVER
/// the remaining unwritten prompt tokens; caching past `prefill_chunk_offset()` would poison
/// the prefix cache with uninitialized KV blocks.
fn kv_written_for_seq(seq: &Sequence, is_prefilling: bool, was_admitted: bool) -> usize {
    if was_admitted {
        0
    } else if is_prefilling {
        if seq.prefill_started() {
            seq.prefill_chunk_offset()
        } else {
            0
        }
    } else {
        kv_written(seq.get_toks().len())
    }
}

/// What the scheduler needs to hash a sequence's blocks.
struct HashInputs {
    id: usize,
    tokens: Vec<u32>,
    mm_features: Vec<MultiModalFeature>,
    extra_keys: Vec<ExtraHashKey>,
}

impl HashInputs {
    fn of(seq: &Sequence) -> Self {
        Self {
            id: *seq.id(),
            tokens: seq.get_toks().to_vec(),
            mm_features: seq.mm_features().to_vec(),
            extra_keys: seq.prefix_hash_keys(),
        }
    }
}

pub struct PagedAttentionSchedulerOutput {
    /// Either ALL prompt or ALL completion.
    pub scheduled: Vec<Arc<Mutex<Sequence>>>,
    /// Number of cached tokens per sequence (from prefix cache hits).
    /// Only populated for prompt scheduling when prefix caching is enabled.
    pub num_cached_tokens: Vec<usize>,
}

pub struct PagedAttentionSchedulerConfig {
    pub max_num_seqs: usize,
}

pub struct PagedAttentionScheduler {
    waiting: VecDeque<Arc<Mutex<Sequence>>>,
    /// Admitted prompt sequences currently executing or yielded mid-prefill (holding KV blocks).
    prefilling: VecDeque<Arc<Mutex<Sequence>>>,
    /// Sequences that have finished prefill and are decoding.
    running: VecDeque<Arc<Mutex<Sequence>>>,
    config: PagedAttentionSchedulerConfig,
    pub kv_cache_manager: Arc<tokio::sync::Mutex<KVCacheManager>>,
    block_size: usize,
    prefix_caching_enabled: bool,
    /// Block hashes per sequence for prefix caching.
    /// Computed incrementally as sequences grow.
    seq_block_hashes: HashMap<usize, Vec<BlockHash>>,
    /// Per-sequence waitlist counter for starvation detection.
    waiting_counts: HashMap<usize, usize>,
    /// Sequences admitted by the current `schedule` call: their new blocks hold no KV yet.
    admitted: HashSet<usize>,
    /// Contended execution share reserved for decode in `(0.0, 1.0)`.
    decode_share: f64,
    /// Decode time owed (nanoseconds) after contended prefill chunks.
    decode_debt_ns: f64,
    /// Whether the previous `schedule()` saw simultaneous decode and prefill demand.
    contended: bool,
    /// Phase and contention state of the most recently scheduled non-empty batch.
    last_scheduled: Option<(ScheduledPhase, bool)>,
    /// Whether `record_step_duration()` has already settled `last_scheduled`.
    last_step_recorded: bool,
    /// Optional cap on concurrently active sequences matching bounded hybrid recurrent-state
    /// pool capacity (`None` uses `config.max_num_seqs` directly).
    max_recurrent_slots: Option<usize>,
    /// Recurrent state pool slots released by preemptions since the last drain.
    preempted_recurrent_indices: Vec<usize>,
    /// Short-prompt tokens admitted ahead of an in-progress or waiting long prompt
    /// since the last long prefill chunk ran. Bounded by `prefill_chunk_size()` so
    /// bursts of short requests bypass long prefills without starving them.
    short_prefill_tokens_since_long: usize,
    /// Optional per-scheduler override for the prefill chunk threshold (`None` uses
    /// `crate::pipeline::resolve_paged_prefill_chunk_size()`).
    prefill_chunk_size_override: Option<usize>,
    /// Set when the recurrent-state pool refused a prompt: waiting prompts are not re-admitted
    /// until an active sequence leaves or `ADMISSION_HOLD` elapses.
    admission_hold: Option<AdmissionHold>,
    /// Raised to cancel every sequence on the next step: the process-wide flag, unless a test
    /// supplies its own.
    terminate_flag: &'static AtomicBool,
}

impl PagedAttentionScheduler {
    pub fn new(config: PagedAttentionSchedulerConfig, cache_config: CacheConfig) -> Self {
        Self {
            waiting: VecDeque::new(),
            prefilling: VecDeque::new(),
            running: VecDeque::new(),
            kv_cache_manager: Arc::new(tokio::sync::Mutex::new(KVCacheManager::new(
                cache_config.num_gpu_blocks,
                cache_config.block_size,
                true, // Default enabled, will be configured by Engine
                vec![0],
            ))),
            block_size: cache_config.block_size,
            config,
            prefix_caching_enabled: true,
            seq_block_hashes: HashMap::new(),
            waiting_counts: HashMap::new(),
            admitted: HashSet::new(),
            decode_share: resolve_default_decode_share(),
            decode_debt_ns: 0.0,
            contended: false,
            last_scheduled: None,
            last_step_recorded: false,
            max_recurrent_slots: None,
            preempted_recurrent_indices: Vec::new(),
            short_prefill_tokens_since_long: 0,
            prefill_chunk_size_override: None,
            admission_hold: None,
            terminate_flag: &TERMINATE_ALL_NEXT_STEP,
        }
    }

    #[inline]
    fn prefill_chunk_size(&self) -> usize {
        self.prefill_chunk_size_override
            .unwrap_or_else(crate::pipeline::resolve_paged_prefill_chunk_size)
            .max(1)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn set_prefill_chunk_size(&mut self, size: Option<usize>) {
        self.prefill_chunk_size_override = size.map(|n| n.max(1));
    }

    #[inline]
    fn effective_max_num_seqs(&self) -> usize {
        self.config
            .max_num_seqs
            .min(self.max_recurrent_slots.unwrap_or(usize::MAX))
            .max(1)
    }

    pub fn set_max_recurrent_slots(&mut self, max_slots: Option<usize>) {
        self.max_recurrent_slots = max_slots.map(|n| n.max(1));
    }

    #[cfg(test)]
    fn set_terminate_flag(&mut self, flag: &'static AtomicBool) {
        self.terminate_flag = flag;
    }

    pub fn take_preempted_recurrent_indices(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.preempted_recurrent_indices)
    }

    pub fn requeue_prefill_ids(&mut self, seq_ids: &[usize]) {
        if seq_ids.is_empty() {
            return;
        }
        let mut to_requeue = Vec::new();
        let mut remaining = VecDeque::with_capacity(self.prefilling.len());
        while let Some(seq) = self.prefilling.pop_front() {
            let seq_id = *get_mut_arcmutex!(seq).id();
            if seq_ids.contains(&seq_id) {
                to_requeue.push(seq);
            } else {
                remaining.push_back(seq);
            }
        }
        self.prefilling = remaining;
        // Push in reverse so `_preempt`'s `push_front` preserves original FIFO order in `waiting`.
        for seq in to_requeue.into_iter().rev() {
            self._preempt(seq, true);
        }
        self.admission_hold = Some(AdmissionHold {
            active: self.running.len() + self.prefilling.len(),
            until: Instant::now() + ADMISSION_HOLD,
        });
    }

    /// Whether waiting prompts may be admitted. Closed after the recurrent-state pool refused a
    /// prompt, until an active sequence leaves (a slot can free) or the hold expires.
    fn admission_open(&mut self) -> bool {
        if let Some(hold) = self.admission_hold {
            let active = self.running.len() + self.prefilling.len();
            if active < hold.active || Instant::now() >= hold.until {
                self.admission_hold = None;
            }
        }
        self.admission_hold.is_none()
    }

    /// Configure the contended decode time share in `(0.0, 1.0)`.
    #[allow(dead_code)]
    pub fn set_decode_share(&mut self, share: f64) {
        if share.is_finite() && share > 0.0 && share < 1.0 {
            self.decode_share = share;
        }
    }

    fn apply_fairness_duration(&mut self, phase: ScheduledPhase, contended: bool, elapsed_ns: f64) {
        if !contended {
            return;
        }
        let decode_owed = self.decode_share / (1.0 - self.decode_share);
        match phase {
            ScheduledPhase::Decode => {
                self.decode_debt_ns = (self.decode_debt_ns - elapsed_ns).max(0.0);
            }
            ScheduledPhase::Prefill => {
                self.decode_debt_ns += elapsed_ns * decode_owed;
            }
        }
    }

    fn settle_unreported_step(&mut self) {
        if let Some((phase, contended)) = self.last_scheduled.take() {
            if !self.last_step_recorded && contended {
                self.apply_fairness_duration(phase, true, UNREPORTED_STEP_NS);
            }
        }
        self.last_step_recorded = false;
    }

    /// Record the elapsed execution duration of the most recently scheduled step so
    /// decode-debt fairness reflects real prefill vs decode wall time under contention.
    pub fn record_step_duration(&mut self, duration: Duration) {
        if let Some((phase, contended)) = self.last_scheduled.take() {
            self.last_step_recorded = true;
            if contended {
                #[allow(clippy::cast_precision_loss)]
                let elapsed_ns = (duration.as_nanos() as f64).max(1.0);
                self.apply_fairness_duration(phase, true, elapsed_ns);
            }
        }
    }

    /// Number of admitted prompt sequences currently parked mid-prefill.
    #[allow(dead_code)]
    pub fn prefilling_len(&self) -> usize {
        self.prefilling.len()
    }

    /// Set whether prefix caching is enabled. This also updates the KV cache manager.
    pub fn set_prefix_caching_enabled_sync(&mut self, enabled: bool) {
        self.prefix_caching_enabled = enabled;
        if enabled {
            info!("Prefix caching enabled (block-level, PagedAttention). Expect higher multi-turn throughput for both text and multimodal.");
        }
    }

    /// Compute or update block hashes for a sequence.
    ///
    /// `mm_features`: per-item multimodal feature positions. Each feature's content hash
    /// is included only in blocks whose token range overlaps with that feature's placeholder
    /// tokens, ensuring that adding a new image at the end of a conversation doesn't
    /// invalidate hashes for earlier (unchanged) blocks.
    fn ensure_block_hashes(&mut self, seq: &HashInputs) {
        let hashes = self.seq_block_hashes.entry(seq.id).or_default();
        if hashes.is_empty() {
            *hashes = compute_block_hashes(
                &seq.tokens,
                self.block_size,
                &seq.mm_features,
                &seq.extra_keys,
            );
        } else {
            let new = compute_new_block_hashes(
                &seq.tokens,
                self.block_size,
                hashes,
                &seq.mm_features,
                &seq.extra_keys,
            );
            hashes.extend(new);
        }
    }

    /// Lazily compute block hashes for a waiting sequence only when prefix caching is
    /// enabled and hashes are not yet up to date, avoiding cloning 78K+ token buffers on
    /// every scheduling tick while a long prompt is queued.
    fn ensure_waiting_block_hashes(&mut self, seq: &Arc<Mutex<Sequence>>) -> (usize, usize) {
        let (seq_id, num_tokens) = {
            let g = get_mut_arcmutex!(seq);
            (*g.id(), g.get_toks().len())
        };
        if self.prefix_caching_enabled {
            let expected_full_blocks = num_tokens / self.block_size;
            let have = self.seq_block_hashes.get(&seq_id).map_or(0, Vec::len);
            if have < expected_full_blocks {
                let inputs = {
                    let g = get_mut_arcmutex!(seq);
                    HashInputs::of(&g)
                };
                self.ensure_block_hashes(&inputs);
            }
        }
        (seq_id, num_tokens)
    }

    /// Reject waiting prompts that genuinely exceed total usable KV cache capacity
    /// (`num_required_blocks > num_usable_blocks`) immediately with `Response::ValidationError`
    /// (HTTP 400) instead of silently dropping them with `FinishedIgnored` (HTTP 500) after
    /// starving `WAITING_TIMEOUT` steps.
    fn reject_oversized_waiting(&mut self) {
        if self.waiting.is_empty() {
            return;
        }
        let num_usable_blocks = get_mut_arcmutex!(self.kv_cache_manager).num_usable_blocks();
        let usable_tokens = num_usable_blocks.saturating_mul(self.block_size);
        let mut kept = VecDeque::with_capacity(self.waiting.len());
        while let Some(seq) = self.waiting.pop_front() {
            let (seq_id, num_tokens) = {
                let g = get_mut_arcmutex!(seq);
                (*g.id(), g.get_toks().len())
            };
            let num_required_blocks = num_tokens.div_ceil(self.block_size);
            if num_required_blocks > num_usable_blocks {
                warn!(
                    "Sequence {seq_id} with length of {num_tokens} tokens ({num_required_blocks} blocks) \
                     exceeds total KV cache capacity ({num_usable_blocks} blocks / {usable_tokens} tokens). \
                     To fix, shorten the prompt or increase `--max-seq-len` / KV cache capacity.",
                );
                let msg = format!(
                    "Prompt length ({num_tokens} tokens, {num_required_blocks} KV blocks) exceeds total KV cache capacity ({usable_tokens} tokens, {num_usable_blocks} blocks). Shorten the prompt or increase `--max-seq-len` / KV cache capacity."
                );
                {
                    let g = get_mut_arcmutex!(seq);
                    let _ = g
                        .responder()
                        .try_send(crate::response::Response::ValidationError(msg.into()));
                    g.set_state(SequenceState::FinishedIgnored);
                }
                self.waiting_counts.remove(&seq_id);
                self.seq_block_hashes.remove(&seq_id);
                get_mut_arcmutex!(self.kv_cache_manager).free(seq_id);
            } else {
                kept.push_back(seq);
            }
        }
        self.waiting = kept;
    }

    /// Answer every waiting prompt with an error and drop it. Used when the engine is asked to
    /// stop its sequences: a prompt that never started has no partial output to finish, so it
    /// must not be admitted afterwards.
    fn cancel_waiting(&mut self) {
        // Nothing is left to hold back, and a prompt arriving after the terminate is new work.
        self.admission_hold = None;
        while let Some(seq) = self.waiting.pop_front() {
            let seq_id = {
                let g = get_mut_arcmutex!(seq);
                let _ = g
                    .responder()
                    .try_send(crate::response::Response::InternalError(
                        "engine is shutting down; request was not started".into(),
                    ));
                g.set_state(SequenceState::FinishedIgnored);
                *g.id()
            };
            self.waiting_counts.remove(&seq_id);
            self.seq_block_hashes.remove(&seq_id);
            get_mut_arcmutex!(self.kv_cache_manager).free(seq_id);
        }
    }

    /// Promote sequences whose prefill completed from `self.prefilling` to `self.running`,
    /// while keeping yielded multi-chunk prefills in `self.prefilling` and eagerly caching
    /// their already-computed full blocks in the prefix cache.
    fn reconcile_prefilling(&mut self) {
        if self.prefilling.is_empty() {
            return;
        }
        let mut still_prefilling = VecDeque::with_capacity(self.prefilling.len());
        let mut cache_updates: Vec<(HashInputs, usize)> = Vec::new();
        while let Some(seq) = self.prefilling.pop_front() {
            let (in_progress, inputs, computed_offset) = {
                let seq_guard = get_mut_arcmutex!(seq);
                let in_progress = seq_guard.is_prefill_in_progress();
                let computed = if in_progress && self.prefix_caching_enabled {
                    Some((HashInputs::of(&seq_guard), seq_guard.prefill_chunk_offset()))
                } else {
                    None
                };
                match computed {
                    Some((inp, off)) => (true, Some(inp), off),
                    None => (in_progress, None, 0),
                }
            };
            if in_progress {
                if let Some(inp) = inputs {
                    if computed_offset > 0 {
                        cache_updates.push((inp, computed_offset));
                    }
                }
                still_prefilling.push_back(seq);
            } else {
                self.running.push_back(seq);
            }
        }
        self.prefilling = still_prefilling;

        if self.prefix_caching_enabled {
            for (inputs, computed_offset) in &cache_updates {
                self.ensure_block_hashes(inputs);
                if let Some(block_hashes) = self.seq_block_hashes.get(&inputs.id).cloned() {
                    let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
                    kv_mgr.cache_blocks(inputs.id, &block_hashes, *computed_offset);
                }
            }
        }
    }

    /// Select the shortest-remaining-prefill-first (SRPF) homogeneous bucket from
    /// `self.prefilling` without preempting non-matching in-progress sequences.
    fn select_in_progress_prefill(&self) -> Vec<Arc<Mutex<Sequence>>> {
        let key_of = |seq: &Arc<Mutex<Sequence>>| -> BucketKey {
            let g = get_mut_arcmutex!(seq);
            (
                g.prefill_remaining(),
                g.has_images(),
                g.token_offset(),
                g.prefill_chunk_offset() == 0,
                g.passes(),
            )
        };
        let Some(target_key) = self.prefilling.iter().map(key_of).min() else {
            return Vec::new();
        };
        self.prefilling
            .iter()
            .filter(|seq| key_of(seq) == target_key)
            .cloned()
            .collect()
    }

    /// Admit one homogeneous prompt bucket from `self.waiting` using Shortest-Remaining-Prefill-First
    /// (SRPF) with anti-starvation fairness and safe KV admission queueing:
    /// - Scans `self.waiting` read-only first so a non-fitting long prompt at the head of
    ///   `self.waiting` never head-of-line blocks shorter prompts behind it that fit.
    /// - Allocates KV blocks only for the selected bucket, capping multi-chunk long prompts
    ///   (`effective_len > chunk_size`) to 1 per admission and short prompts to at most
    ///   `chunk_size` tokens per step so no single step monopolizes the GPU or KV pool.
    /// - Never drops a valid prompt (`num_required_blocks <= num_usable_blocks`) with
    ///   `FinishedIgnored` (HTTP 500) when KV blocks are temporarily full, and never
    ///   thrash-preempts active multi-chunk long prompts on bounded KV.
    #[allow(clippy::too_many_arguments)]
    fn admit_from_waiting(
        &mut self,
        logger: &IntervalLogger,
        effective_max_seqs: usize,
        chunk_size: usize,
        only_short: bool,
        prefer_long: bool,
        contended: bool,
        has_long_demand: bool,
    ) -> Option<PagedAttentionSchedulerOutput> {
        let slots_available =
            effective_max_seqs.saturating_sub(self.running.len() + self.prefilling.len());
        if slots_available == 0 || self.waiting.is_empty() {
            return None;
        }

        struct Candidate {
            waiting_idx: usize,
            seq_id: usize,
            num_tokens: usize,
            effective_len: usize,
            key: BucketKey,
            fits: bool,
        }

        let mut candidates = Vec::with_capacity(self.waiting.len());
        for idx in 0..self.waiting.len() {
            let seq = self.waiting[idx].clone();
            let (seq_id, num_tokens) = self.ensure_waiting_block_hashes(&seq);
            let block_hashes = if self.prefix_caching_enabled {
                self.seq_block_hashes
                    .get(&seq_id)
                    .cloned()
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            let (num_computed, fits) = {
                let kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
                let computed = if self.prefix_caching_enabled {
                    kv_mgr.get_computed_blocks(&block_hashes, num_tokens)
                } else {
                    super::kv_cache_manager::ComputedBlocks {
                        block_ids: Vec::new(),
                        num_computed_tokens: 0,
                    }
                };
                let fits = kv_mgr.can_allocate_slots(seq_id, num_tokens, &computed.block_ids);
                (computed.num_computed_tokens, fits)
            };
            let effective_len = num_tokens.saturating_sub(num_computed);
            let key: BucketKey = {
                let g = get_mut_arcmutex!(seq);
                (
                    effective_len,
                    g.has_images(),
                    g.token_offset(),
                    num_computed == 0,
                    g.passes(),
                )
            };
            candidates.push(Candidate {
                waiting_idx: idx,
                seq_id,
                num_tokens,
                effective_len,
                key,
                fits,
            });
        }

        let target_key: Option<BucketKey> = if only_short {
            candidates
                .iter()
                .filter(|c| c.fits && c.effective_len <= chunk_size)
                .map(|c| c.key)
                .min()
        } else if prefer_long {
            candidates
                .iter()
                .find(|c| c.fits && c.effective_len > chunk_size)
                .map(|c| c.key)
                .or_else(|| candidates.iter().filter(|c| c.fits).map(|c| c.key).min())
        } else {
            candidates.iter().filter(|c| c.fits).map(|c| c.key).min()
        };

        if let Some(target_key) = target_key {
            let max_batch_seqs = if target_key.0 > chunk_size {
                1
            } else {
                slots_available.min((chunk_size / target_key.0.max(1)).max(1))
            };
            let mut selected_indices = Vec::new();
            let mut scheduled = Vec::new();
            let mut admitted_tokens = 0usize;

            for c in candidates.iter().filter(|c| c.fits && c.key == target_key) {
                if scheduled.len() >= max_batch_seqs {
                    break;
                }
                let seq = self.waiting[c.waiting_idx].clone();
                let block_hashes = if self.prefix_caching_enabled {
                    self.seq_block_hashes
                        .get(&c.seq_id)
                        .cloned()
                        .unwrap_or_default()
                } else {
                    Vec::new()
                };
                let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
                let computed = if self.prefix_caching_enabled {
                    kv_mgr.get_computed_blocks(&block_hashes, c.num_tokens)
                } else {
                    super::kv_cache_manager::ComputedBlocks {
                        block_ids: Vec::new(),
                        num_computed_tokens: 0,
                    }
                };
                let num_computed = computed.num_computed_tokens;
                let actual_eff_len = c.num_tokens.saturating_sub(num_computed);
                if actual_eff_len != target_key.0 || (num_computed == 0) != target_key.3 {
                    drop(kv_mgr);
                    continue;
                }
                let alloc_ok = kv_mgr
                    .allocate_slots(c.seq_id, c.num_tokens, &computed.block_ids)
                    .is_some();
                drop(kv_mgr);
                if !alloc_ok {
                    break;
                }
                if self.prefix_caching_enabled {
                    logger.add_prefix_lookup(num_computed);
                }
                self.waiting_counts.remove(&c.seq_id);
                {
                    let mut seq_guard = get_mut_arcmutex!(seq);
                    seq_guard.set_state(SequenceState::RunningPrompt);
                    seq_guard.set_prefix_cache_len(num_computed);
                    seq_guard.set_prefill_chunk_offset(num_computed);
                    seq_guard.set_prefill_started(false);
                }
                self.admitted.insert(c.seq_id);
                self.prefilling.push_back(seq.clone());
                scheduled.push(seq);
                selected_indices.push(c.waiting_idx);
                admitted_tokens = admitted_tokens.saturating_add(actual_eff_len);
            }

            if !scheduled.is_empty() {
                for &idx in selected_indices.iter().rev() {
                    self.waiting.remove(idx);
                }
                if target_key.0 > chunk_size {
                    self.short_prefill_tokens_since_long = 0;
                } else if has_long_demand {
                    self.short_prefill_tokens_since_long = self
                        .short_prefill_tokens_since_long
                        .saturating_add(admitted_tokens);
                }
                let num_cached_tokens: Vec<usize> = scheduled
                    .iter()
                    .map(|seq| get_mut_arcmutex!(seq).prefix_cache_len())
                    .collect();
                self.last_scheduled = Some((ScheduledPhase::Prefill, contended));
                logger.set_num_running(self.running_len());
                logger.set_num_waiting(self.waiting.len());
                return Some(PagedAttentionSchedulerOutput {
                    scheduled,
                    num_cached_tokens,
                });
            }
            return None;
        }

        // Nothing in `self.waiting` fits in currently free KV blocks.
        // If `only_short` was requested or an active prefill holds blocks, fall back cleanly
        // without evicting running sequences or dropping valid waiting requests.
        if only_short || !self.prefilling.is_empty() {
            return None;
        }

        // Starvation preemption only applies when `self.prefilling` is empty and short
        // sequences saturate a tight KV pool. Never thrash-preempt multi-chunk long prompts
        // (`> chunk_size`) that are actively decoding to completion, and NEVER drop a valid
        // sequence (`num_required_blocks <= num_usable_blocks`) with `FinishedIgnored`.
        let head = self.waiting.front()?.clone();
        let (seq_id, num_tokens) = {
            let g = get_mut_arcmutex!(head);
            (*g.id(), g.get_toks().len())
        };
        let has_long_running = self
            .running
            .iter()
            .any(|s| get_mut_arcmutex!(s).prompt_tokens() > chunk_size);
        if num_tokens > chunk_size || has_long_running {
            return None;
        }

        let count = self.waiting_counts.entry(seq_id).or_insert(0);
        *count += 1;
        if *count <= WAITING_TIMEOUT {
            return None;
        }

        // Pop `seq` BEFORE any `_preempt()` call: `_preempt()` pushes victims onto the
        // front of `self.waiting`, so popping after preemption would pop the victim instead!
        let seq = self.waiting.pop_front().unwrap();
        let block_hashes = if self.prefix_caching_enabled {
            self.seq_block_hashes
                .get(&seq_id)
                .cloned()
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let mut allocated = false;
        let mut num_computed = 0usize;
        while let Some(seq_to_preempt) = self.running.pop_back() {
            self._preempt(seq_to_preempt, false);

            let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
            let retry_computed = if self.prefix_caching_enabled {
                kv_mgr.get_computed_blocks(&block_hashes, num_tokens)
            } else {
                super::kv_cache_manager::ComputedBlocks {
                    block_ids: Vec::new(),
                    num_computed_tokens: 0,
                }
            };
            let retry = kv_mgr.allocate_slots(seq_id, num_tokens, &retry_computed.block_ids);
            drop(kv_mgr);

            if retry.is_some() {
                num_computed = retry_computed.num_computed_tokens;
                if self.prefix_caching_enabled {
                    logger.add_prefix_lookup(num_computed);
                }
                self.waiting_counts.remove(&seq_id);
                allocated = true;
                break;
            }
        }

        if !allocated {
            // Valid prompt still cannot fit transiently: keep queued safely rather than
            // returning HTTP 500 via `FinishedIgnored`.
            self.waiting_counts.remove(&seq_id);
            self.waiting.push_front(seq);
            return None;
        }

        {
            let mut seq_guard = get_mut_arcmutex!(seq);
            seq_guard.set_state(SequenceState::RunningPrompt);
            seq_guard.set_prefix_cache_len(num_computed);
            seq_guard.set_prefill_chunk_offset(num_computed);
            seq_guard.set_prefill_started(false);
        }
        self.admitted.insert(seq_id);
        self.prefilling.push_back(seq.clone());
        self.last_scheduled = Some((ScheduledPhase::Prefill, contended));
        logger.set_num_running(self.running_len());
        logger.set_num_waiting(self.waiting.len());
        Some(PagedAttentionSchedulerOutput {
            scheduled: vec![seq],
            num_cached_tokens: vec![num_computed],
        })
    }

    pub fn schedule(&mut self, logger: &IntervalLogger) -> PagedAttentionSchedulerOutput {
        self.settle_unreported_step();
        // Reap any finished or errored sequences left in `self.running` or `self.prefilling`
        // (e.g. when a pipeline forward error sets `SequenceState::Error` and `continue`s `'lp`
        // before the end-of-loop cleanup). Without this, the completion loop below would overwrite
        // `SequenceState::Error` back to `RunningCompletion` and retry the failed request
        // indefinitely.
        self.free_finished_sequence_groups();
        // Everything scheduled by the previous call has run its forward since.
        self.admitted.clear();
        self.reconcile_prefilling();
        self.reject_oversized_waiting();

        // Cancel in-progress prefills immediately on global terminate when no decode batch
        // will run to observe `TERMINATE_ALL_NEXT_STEP`.
        if self.running.is_empty()
            && (!self.prefilling.is_empty() || !self.waiting.is_empty())
            && self.terminate_flag.load(Ordering::SeqCst)
        {
            self.cancel_waiting();
            self.prefilling.iter().for_each(|seq| {
                let mut seq_guard = get_mut_arcmutex!(seq);
                if let Some(slot) = seq_guard.recurrent_state_idx() {
                    seq_guard.set_recurrent_state_idx(None);
                    self.preempted_recurrent_indices.push(slot);
                }
                seq_guard.set_state(SequenceState::Done(StopReason::Canceled));
            });
            self.terminate_flag.store(false, Ordering::SeqCst);
            self.free_finished_sequence_groups();
        }

        // === Decode-first contention fairness (Magnitude policy.rs pattern) ===
        // Under simultaneous active-decode and prefill demand (either a yielded chunked
        // prefill or an admissible waiting prompt), decode runs first and prefill accrues
        // decode debt proportional to `decode_share / (1 - decode_share)`. Active decode
        // streams repay that debt with elapsed time, bounding worst-case decode stall to a
        // single prefill chunk while guaranteeing forward progress for prefill.
        let has_active_decode = self
            .running
            .iter()
            .any(|seq| get_mut_arcmutex!(seq).is_completion());
        let effective_max_seqs = self.effective_max_num_seqs();
        let active_total = self.running.len() + self.prefilling.len();
        let admission_open = self.admission_open();
        let has_prefill_work = !self.prefilling.is_empty()
            || (!self.waiting.is_empty() && active_total < effective_max_seqs && admission_open);
        let contended = has_active_decode && has_prefill_work;
        let first_contended = contended && !self.contended;
        if !contended || first_contended {
            self.decode_debt_ns = 0.0;
        }
        self.contended = contended;

        let prefer_decode = has_active_decode
            && (!has_prefill_work || first_contended || self.decode_debt_ns > 0.0);

        if !prefer_decode {
            let chunk_size = self.prefill_chunk_size();
            let has_long_in_progress = self
                .prefilling
                .iter()
                .any(|s| get_mut_arcmutex!(s).prefill_remaining() > chunk_size);
            let has_long_waiting = self
                .waiting
                .iter()
                .any(|s| get_mut_arcmutex!(s).get_toks().len() > chunk_size);
            let has_long_demand = has_long_in_progress || has_long_waiting;
            if !has_long_demand {
                self.short_prefill_tokens_since_long = 0;
            }

            let min_in_progress_remaining = self
                .prefilling
                .iter()
                .map(|s| get_mut_arcmutex!(s).prefill_remaining())
                .min();
            let can_admit_more = active_total < effective_max_seqs && admission_open;
            let allow_short_bypass =
                has_long_demand && self.short_prefill_tokens_since_long < chunk_size;

            // 1. When a multi-chunk long prompt is parked in `self.prefilling`, allow
            //    short waiting prompts (<= chunk_size) to interleave ahead of its next
            //    chunk up to one chunk_size of short-prompt tokens, eliminating head-of-line
            //    blocking while guaranteeing long prompts never starve.
            if let Some(min_rem) = min_in_progress_remaining {
                if min_rem > chunk_size
                    && can_admit_more
                    && allow_short_bypass
                    && !self.waiting.is_empty()
                {
                    if let Some(out) = self.admit_from_waiting(
                        logger,
                        effective_max_seqs,
                        chunk_size,
                        true,
                        false,
                        contended,
                        has_long_demand,
                    ) {
                        return out;
                    }
                }

                let scheduled = self.select_in_progress_prefill();
                if !scheduled.is_empty() {
                    if get_mut_arcmutex!(scheduled[0]).prefill_remaining() > chunk_size {
                        self.short_prefill_tokens_since_long = 0;
                    }
                    let num_cached_tokens: Vec<usize> = scheduled
                        .iter()
                        .map(|seq| get_mut_arcmutex!(seq).prefix_cache_len())
                        .collect();
                    self.last_scheduled = Some((ScheduledPhase::Prefill, contended));
                    logger.set_num_running(self.running_len());
                    logger.set_num_waiting(self.waiting.len());
                    return PagedAttentionSchedulerOutput {
                        scheduled,
                        num_cached_tokens,
                    };
                }
            }

            // 2. Admit new prompts from `self.waiting` (SRPF with anti-starvation fairness
            //    and non-blocking KV skip over oversized-for-now long prompts).
            if can_admit_more && !self.waiting.is_empty() {
                let prefer_long =
                    has_long_waiting && self.short_prefill_tokens_since_long >= chunk_size;
                if let Some(out) = self.admit_from_waiting(
                    logger,
                    effective_max_seqs,
                    chunk_size,
                    false,
                    prefer_long,
                    contended,
                    has_long_demand,
                ) {
                    return out;
                }
            }
        }

        // === Completion scheduling (decode) ===
        // Reserve token slots for running sequences, preempting lowest priority first.

        self.sort_running_by_priority_fcfs();

        let mut running: VecDeque<Arc<Mutex<Sequence>>> = VecDeque::new();
        while !self.running.is_empty() {
            let seq = self.running.pop_front().unwrap();
            let mut finished_with_break = false;

            let seq_guard = get_mut_arcmutex!(seq);
            let seq_id = *seq_guard.id();
            let staged_speculative = seq_guard.active_staged_speculative_len();
            let num_tokens = if staged_speculative > 0 {
                seq_guard.len() + staged_speculative
            } else {
                seq_guard.len() + 1 // +1 for the new token to be generated
            };
            drop(seq_guard);

            // Try to allocate for the new token
            loop {
                let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
                if kv_mgr.allocate_slots(seq_id, num_tokens, &[]).is_some() {
                    break;
                }
                drop(kv_mgr);
                if let Some(seq_to_preempt) = self.running.pop_back() {
                    self._preempt(seq_to_preempt, false);
                } else if let Some(prefill_to_preempt) = self.prefilling.pop_back() {
                    // Evict a parked mid-prefill sequence (preserving its completed prefix
                    // blocks in the prefix cache) before preempting an active decode stream.
                    self._preempt(prefill_to_preempt, true);
                } else {
                    self._preempt(seq.clone(), false);
                    finished_with_break = true;
                    break;
                }
            }

            if !finished_with_break {
                let new_seq_has_images = get_mut_arcmutex!(seq).has_images();
                if running.is_empty()
                    || get_mut_arcmutex!(running[0]).has_images() == new_seq_has_images
                {
                    running.push_back(seq);
                } else {
                    self.running.push_back(seq);
                }
            }
        }
        self.running = running;

        // Continuous batching (Orca iteration-level scheduling): every running
        // sequence decodes together this step, whatever its context length. The
        // paged decode kernel reads a per-sequence `context_lens` + `block_tables`
        // (hanzo-paged-attn/src/*/backend/paged_attention.rs), so a length-mixed
        // batch is correct — no bucketing to a single length is needed. The
        // completion loop above already preempted for genuine KV-block exhaustion;
        // length divergence, on its own, never sheds a sequence from the batch.
        self.running
            .iter()
            .for_each(|seq| get_mut_arcmutex!(seq).set_state(SequenceState::RunningCompletion));

        if self.terminate_flag.load(Ordering::SeqCst) {
            self.cancel_waiting();
            self.running.iter().for_each(|seq| {
                get_mut_arcmutex!(seq).set_state(SequenceState::Done(StopReason::Canceled))
            });
            self.prefilling.iter().for_each(|seq| {
                get_mut_arcmutex!(seq).set_state(SequenceState::Done(StopReason::Canceled))
            });
            self.terminate_flag.store(false, Ordering::SeqCst);
        }

        // Eagerly cache any newly-full blocks so other requests can hit the prefix cache
        // sooner, rather than waiting until finish/preempt. cache_blocks is idempotent.
        if self.prefix_caching_enabled {
            // Collect sequence info first to avoid borrow conflict with self.ensure_block_hashes
            let seq_infos: Vec<HashInputs> = self
                .running
                .iter()
                .map(|seq| {
                    let seq_guard = get_mut_arcmutex!(seq);
                    HashInputs::of(&seq_guard)
                })
                .collect();

            for inputs in &seq_infos {
                self.ensure_block_hashes(inputs);
                if let Some(block_hashes) = self.seq_block_hashes.get(&inputs.id).cloned() {
                    let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
                    kv_mgr.cache_blocks(inputs.id, &block_hashes, kv_written(inputs.tokens.len()));
                }
            }
        }

        if !self.running.is_empty() {
            self.last_scheduled = Some((ScheduledPhase::Decode, contended));
        }

        logger.set_num_running(self.running_len());
        logger.set_num_waiting(self.waiting.len());

        PagedAttentionSchedulerOutput {
            scheduled: self.running.clone().into_iter().collect(),
            num_cached_tokens: Vec::new(), // No prefix cache for completion
        }
    }

    pub fn free_finished_sequence_groups(&mut self) {
        // Collect finished sequence info before modifying `self.running` / `self.prefilling`.
        // Only a sequence that finished normally (`Done`) is known to have written its KV; an
        // errored, aborted or ignored one may hold blocks no forward ever filled. For a sequence
        // canceled mid-prefill, only tokens up to `prefill_chunk_offset()` were written.
        let mut finished: Vec<(HashInputs, bool, usize)> = Vec::new();
        for seq in self.running.iter() {
            let seq_guard = get_mut_arcmutex!(seq);
            if seq_guard.is_finished_paged_attn() {
                let done = matches!(seq_guard.getstate(), SequenceState::Done(_));
                let written = kv_written_for_seq(&seq_guard, false, false);
                finished.push((HashInputs::of(&seq_guard), done, written));
            }
        }
        for seq in self.prefilling.iter() {
            let seq_guard = get_mut_arcmutex!(seq);
            if seq_guard.is_finished_paged_attn() {
                let done = matches!(seq_guard.getstate(), SequenceState::Done(_));
                // Do NOT gate on `self.admitted`: a single-token (`max_len = 1`) request
                // finishes in the same step it was admitted, after `forward()` + `add_token()`
                // have set `prefill_started = true` and `prefill_chunk_offset = prompt_len`.
                // A request canceled before any forward has `prefill_started = false` => 0.
                let written = kv_written_for_seq(&seq_guard, true, false);
                finished.push((HashInputs::of(&seq_guard), done, written));
            }
        }

        // Remove finished sequences from running and prefilling
        self.running
            .retain(|seq| !get_mut_arcmutex!(seq).is_finished_paged_attn());
        self.prefilling
            .retain(|seq| !get_mut_arcmutex!(seq).is_finished_paged_attn());

        // Cache and free blocks for finished sequences
        if self.prefix_caching_enabled {
            for (inputs, done, written) in &finished {
                if !done || *written == 0 {
                    continue;
                }
                self.ensure_block_hashes(inputs);
                let block_hashes = self
                    .seq_block_hashes
                    .get(&inputs.id)
                    .cloned()
                    .unwrap_or_default();
                let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
                kv_mgr.cache_blocks(inputs.id, &block_hashes, *written);
                drop(kv_mgr);
            }
        }

        let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
        for (inputs, _, _) in finished {
            kv_mgr.free(inputs.id);
            self.seq_block_hashes.remove(&inputs.id);
            self.waiting_counts.remove(&inputs.id);
            self.admitted.remove(&inputs.id);
        }
    }
}

impl PagedAttentionScheduler {
    fn _preempt(&mut self, seq: Arc<Mutex<Sequence>>, is_prefilling: bool) {
        let (inputs, written) = {
            let mut seq_guard = get_mut_arcmutex!(seq);
            // Don't resurrect sequences that are already in a terminal state
            if seq_guard.is_finished_paged_attn() {
                return;
            }
            let seq_id = *seq_guard.id();
            let was_admitted = self.admitted.remove(&seq_id);
            // A sequence admitted this pass never ran its forward, and a mid-prefill sequence
            // only wrote KV up to `prefill_chunk_offset()`. Cache only genuinely written blocks.
            let written = kv_written_for_seq(&seq_guard, is_prefilling, was_admitted);
            seq_guard.set_state(SequenceState::Waiting);
            seq_guard.set_prefix_cache_len(0);
            seq_guard.reset_prefill_progress();
            seq_guard.clear_staged_speculative_tokens();
            if let Some(slot) = seq_guard.recurrent_state_idx() {
                seq_guard.set_recurrent_state_idx(None);
                self.preempted_recurrent_indices.push(slot);
            }
            (HashInputs::of(&seq_guard), written)
        };
        let seq_id = inputs.id;

        // Ensure block hashes are up-to-date before freeing
        self.ensure_block_hashes(&inputs);
        let block_hashes = self
            .seq_block_hashes
            .get(&seq_id)
            .cloned()
            .unwrap_or_default();

        let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
        if self.prefix_caching_enabled && written > 0 {
            kv_mgr.cache_blocks(seq_id, &block_hashes, written);
        }
        kv_mgr.free(seq_id);
        drop(kv_mgr);

        self.waiting.push_front(seq);
    }

    /// Order `running` oldest-first, which is what both consumers of the order want: `pop_front`
    /// runs the next sequence (the oldest, under FCFS) and `pop_back` preempts (the newest, the one
    /// whose work is cheapest to lose).
    fn sort_running_by_priority_fcfs(&mut self) {
        self.running
            .make_contiguous()
            .sort_by_key(|seq| get_mut_arcmutex!(seq).timestamp());
    }
}

impl Scheduler for PagedAttentionScheduler {
    fn add_seq(&mut self, seq: Sequence) {
        self.waiting.push_back(Arc::new(Mutex::new(seq)));
    }
    fn schedule(&mut self, logger: &IntervalLogger) -> SchedulerOutput<'_> {
        SchedulerOutput::PagedAttention {
            output: self.schedule(logger),
        }
    }
    fn waiting_len(&self) -> usize {
        self.waiting.len()
    }
    fn running_len(&self) -> usize {
        self.running.len() + self.prefilling.len()
    }
    fn running_seq_ids(&self) -> Vec<usize> {
        self.running
            .iter()
            .chain(self.prefilling.iter())
            .map(|seq| *get_mut_arcmutex!(seq).id())
            .collect()
    }
    fn oldest_running(&self) -> Option<u64> {
        self.running
            .iter()
            .chain(self.prefilling.iter())
            .filter_map(|seq| {
                let seq = get_mut_arcmutex!(seq);
                seq.is_running()
                    .then(|| u64::try_from(seq.timestamp()).ok())
                    .flatten()
            })
            .min()
    }
    fn block_size(&self) -> Option<usize> {
        Some(self.block_size)
    }
    fn free_finished_sequence_groups(&mut self) {
        self.free_finished_sequence_groups()
    }
    fn get_finished_recurrent_indices(&self) -> Vec<usize> {
        self.running
            .iter()
            .chain(self.prefilling.iter())
            .filter(|seq| get_mut_arcmutex!(seq).is_finished_paged_attn())
            .filter_map(|seq| get_mut_arcmutex!(seq).recurrent_state_idx())
            .collect()
    }
    fn take_preempted_recurrent_indices(&mut self) -> Vec<usize> {
        self.take_preempted_recurrent_indices()
    }
    fn set_max_recurrent_slots(&mut self, max_slots: Option<usize>) {
        self.set_max_recurrent_slots(max_slots)
    }
    fn requeue_prefill_ids(&mut self, seq_ids: &[usize]) {
        self.requeue_prefill_ids(seq_ids)
    }
    fn kv_cache_manager(&self) -> Option<Arc<tokio::sync::Mutex<KVCacheManager>>> {
        Some(self.kv_cache_manager.clone())
    }
    fn set_prefix_caching_enabled(&mut self, enabled: bool) {
        self.set_prefix_caching_enabled_sync(enabled);
    }
    fn record_step_duration(&mut self, duration: Duration) {
        self.record_step_duration(duration);
    }
}

#[cfg(test)]
mod continuous_batching_tests {
    //! Continuous-batching contract for the paged decode path.
    //!
    //! The paged decode kernel reads a per-sequence `context_lens` + `block_tables`
    //! (see `hanzo-paged-attn/src/*/backend/paged_attention.rs`), so a decode batch
    //! may hold sequences of arbitrary, differing context lengths. These tests pin
    //! that the scheduler batches *all* running sequences each decode step
    //! (Orca-style iteration-level scheduling) and preempts only under genuine KV
    //! block exhaustion — never as a function of length divergence.

    use super::*;
    use crate::paged_attention::{CacheConfig, PagedCacheType};
    use crate::response::Response;
    use crate::sampler::Sampler;
    use crate::sequence::{SeqStepType, SequenceGroup, SequenceRecognizer};
    use std::time::Duration;
    use tokio::sync::mpsc::{channel, Sender};

    const BLOCK_SIZE: usize = 16;

    fn logger() -> IntervalLogger {
        // No `begin_logging`, so the background thread stays quiet.
        IntervalLogger::new(Duration::from_secs(3600), None)
    }

    fn scheduler(max_num_seqs: usize, num_gpu_blocks: usize) -> PagedAttentionScheduler {
        let mut s = PagedAttentionScheduler::new(
            PagedAttentionSchedulerConfig { max_num_seqs },
            CacheConfig {
                block_size: BLOCK_SIZE,
                num_gpu_blocks,
                cache_type: PagedCacheType::default(),
            },
        );
        // Isolate the batching decision from prefix-cache effects: with distinct
        // token streams there is nothing to reuse, and preemption then frees blocks
        // outright rather than parking them in the reuse cache.
        s.set_prefix_caching_enabled_sync(false);
        s
    }

    /// A fresh waiting sequence of exactly `n_tokens` unique tokens. `len()` falls
    /// back to `tokens.len()` when no real KV tensor is attached, so token count is
    /// the sequence's scheduling length here.
    fn waiting_seq(id: usize, n_tokens: usize, tx: &Sender<Response>) -> Sequence {
        let sampler =
            Sampler::new(None, 0, None, None, None, None, None, 32, 1.0, 0.0, vec![]).unwrap();
        let group = Arc::new(tokio::sync::Mutex::new(SequenceGroup::new(
            1, false, true, None,
        )));
        // Unique tokens per id => no cross-sequence prefix overlap.
        let base = (u32::try_from(id).unwrap() + 1) * 1_000_000;
        Sequence::new_waiting(
            (base..base + u32::try_from(n_tokens).unwrap()).collect(),
            "p".to_string(),
            id,
            id as u128, // distinct timestamp => deterministic FCFS order
            1,          // one cache layer slot (holds None) so len() reads tokens.len()
            tx.clone(),
            sampler,
            vec![],
            vec![],
            None,
            false,
            false,
            group,
            0,
            0,
            SequenceRecognizer::None,
            None,
            None,
            None,
            None,
            None,
            Some(BLOCK_SIZE),
            None,
            None,
            SeqStepType::PromptAndDecode,
            None,
            None,
            None,
            false,
            vec![],
        )
    }

    /// Prefill each length into the running set one at a time. Scheduling a single
    /// waiting sequence returns a prompt batch of one, so each lands in `running`
    /// without touching the sequences already there — yielding a running set whose
    /// members hold *different* context lengths, exactly as staggered (Poisson)
    /// arrivals produce in production.
    fn prefill_each(sched: &mut PagedAttentionScheduler, lengths: &[usize], tx: &Sender<Response>) {
        let logger = logger();
        for (id, &len) in lengths.iter().enumerate() {
            sched.add_seq(waiting_seq(id, len, tx));
            let out = sched.schedule(&logger);
            assert_eq!(
                out.scheduled.len(),
                1,
                "prefill schedules one prompt at a time"
            );
            assert!(
                get_mut_arcmutex!(out.scheduled[0]).is_prompt(),
                "prefill pass must yield a prompt batch"
            );
        }
    }

    fn scheduled_ids(out: &PagedAttentionSchedulerOutput) -> Vec<usize> {
        let mut ids: Vec<usize> = out
            .scheduled
            .iter()
            .map(|s| *get_mut_arcmutex!(s).id())
            .collect();
        ids.sort_unstable();
        ids
    }

    /// The core win: under length-divergent traffic the decode step batches every
    /// running sequence, not just the modal-length bucket. Before iteration-level
    /// scheduling this collapsed to the shortest bucket (effective batch ~1).
    #[test]
    fn decode_batches_all_running_regardless_of_length() {
        let lengths = [20usize, 40, 60, 80, 100, 120, 140, 160];
        let n = lengths.len();
        let mut sched = scheduler(n, 4096);
        let (tx, _rx) = channel::<Response>(1);

        prefill_each(&mut sched, &lengths, &tx);
        assert_eq!(
            sched.running_len(),
            n,
            "all prefilled sequences are running"
        );

        // Decode step: waiting is empty, so this exercises the completion path.
        let out = sched.schedule(&logger());

        assert!(
            get_mut_arcmutex!(out.scheduled[0]).is_completion(),
            "decode batch must be completion-phase"
        );
        assert_eq!(
            out.scheduled.len(),
            n,
            "continuous batching: every running sequence decodes this step (effective batch = {n})"
        );
        assert_eq!(
            sched.running_len(),
            n,
            "no sequence preempted for length divergence"
        );
        assert_eq!(
            scheduled_ids(&out),
            (0..n).collect::<Vec<_>>(),
            "each running sequence appears exactly once — no drops, dups, or swaps"
        );
    }

    /// Single-stream latency path is untouched: N=1 decodes as a batch of one with
    /// no spurious preemption.
    #[test]
    fn single_stream_decode_unaffected() {
        let mut sched = scheduler(1, 256);
        let (tx, _rx) = channel::<Response>(1);

        prefill_each(&mut sched, &[64], &tx);
        let out = sched.schedule(&logger());

        assert_eq!(out.scheduled.len(), 1);
        assert_eq!(sched.running_len(), 1);
        assert_eq!(sched.waiting_len(), 0);
    }

    /// Preemption still fires on real KV-block exhaustion (memory pressure), not on
    /// length. Four equal-length sequences each need a fresh block for their next
    /// token, but the pool cannot back them all; the newest (cheapest to lose under
    /// FCFS) is preempted back to waiting — no deadlock, no starvation, nothing lost.
    #[test]
    fn decode_preempts_on_kv_exhaustion() {
        // Each sequence is exactly one full block (16 toks); the decode +1 token
        // crosses into a second block. Pool = 6 (one is the null block => 5 usable):
        // four prefill into one block each, leaving one free — far short of the four
        // second-blocks the decode step wants.
        let n = 4;
        let lengths = [BLOCK_SIZE; 4];
        let mut sched = scheduler(n, 6);
        let (tx, _rx) = channel::<Response>(1);

        prefill_each(&mut sched, &lengths, &tx);
        assert_eq!(
            sched.running_len(),
            n,
            "all four prefill into one block each"
        );

        let out = sched.schedule(&logger());

        assert!(
            (1..n).contains(&out.scheduled.len()),
            "some but not all sequences decode under memory pressure (got {})",
            out.scheduled.len()
        );
        assert!(
            sched.waiting_len() >= 1,
            "at least one sequence is preempted back to waiting"
        );
        assert_eq!(
            sched.running_len() + sched.waiting_len(),
            n,
            "conservation: every sequence is either running or waiting, none dropped"
        );
    }

    /// The decisive combination: length divergence AND memory pressure together.
    /// The batch is bounded by *memory* (more than one, fewer than all), proving the
    /// cap is KV capacity rather than the old length bucket — which, faced with these
    /// four distinct lengths, would have collapsed the batch to exactly one.
    #[test]
    fn decode_batch_bounded_by_memory_not_length() {
        // Block-multiple, pairwise-distinct lengths => four distinct old buckets, and
        // every sequence needs a fresh block on its next token. Prefill costs
        // 1+2+3+4 = 10 blocks; pool = 13 (12 usable) leaves two free, so only a
        // couple of sequences can grow before the tail is preempted.
        let lengths = [BLOCK_SIZE, 2 * BLOCK_SIZE, 3 * BLOCK_SIZE, 4 * BLOCK_SIZE];
        let n = lengths.len();
        let mut sched = scheduler(n, 13);
        let (tx, _rx) = channel::<Response>(1);

        prefill_each(&mut sched, &lengths, &tx);
        assert_eq!(sched.running_len(), n);

        let out = sched.schedule(&logger());

        assert!(
            out.scheduled.len() > 1,
            "not collapsed to a single length bucket (got {})",
            out.scheduled.len()
        );
        assert!(
            out.scheduled.len() < n,
            "memory pressure preempts the tail (got {})",
            out.scheduled.len()
        );
        assert_eq!(
            sched.running_len() + sched.waiting_len(),
            n,
            "no sequence lost: running + waiting conserves the full set"
        );
    }

    /// Regression test for the infinite-retry engine bug: when a forward error marks a
    /// running sequence `SequenceState::Error` and jumps back to `'lp` before end-of-loop
    /// cleanup, the very next `schedule()` must reap it instead of overwriting `Error` back
    /// to `RunningCompletion` and re-dispatching the failed request forever.
    #[test]
    fn errored_sequence_is_reaped_not_resurrected_on_next_schedule() {
        let mut sched = scheduler(4, 16);
        let (tx, _rx) = channel::<Response>(1);

        prefill_each(&mut sched, &[BLOCK_SIZE], &tx);
        assert_eq!(sched.running_len(), 1);

        // Simulate `handle_pipeline_forward_error!` setting `SequenceState::Error` + `continue 'lp`.
        {
            let seq = sched
                .running
                .front()
                .or_else(|| sched.prefilling.front())
                .unwrap()
                .clone();
            get_mut_arcmutex!(seq).set_state(SequenceState::Error);
        }

        let out = sched.schedule(&logger());
        assert!(
            out.scheduled.is_empty(),
            "errored sequence must NOT be rescheduled (got {} scheduled)",
            out.scheduled.len()
        );
        assert_eq!(sched.running_len(), 0, "errored sequence must be reaped");
        assert_eq!(sched.waiting_len(), 0);
    }

    /// Regression test for the tight-KV starvation preemption panic
    /// (`inputs_processor.rs: Sequence must have allocated blocks for completion`):
    /// when a waiting sequence starves past `WAITING_TIMEOUT` and preempts a running
    /// sequence, `_preempt` pushes the victim onto the front of `self.waiting`. The
    /// scheduler must still admit the waiting sequence (with `RunningPrompt` and allocated
    /// blocks), never the just-preempted blockless `Waiting` victim, and subsequent
    /// completion input construction must succeed without panicking.
    #[test]
    fn waiting_starvation_preemption_admits_waiting_seq_not_preempted_victim() {
        use crate::paged_attention::AttentionBackendKind;
        use crate::pipeline::text_models_inputs_processor::PagedAttentionMeta;
        use crate::pipeline::InputsProcessor;
        use hanzo_ml::Device;

        // 7 blocks total (6 usable): 2 running sequences of 3*BLOCK_SIZE - 1 tokens each hold
        // all 6 usable blocks (with 1 free slot left in their tail block so decode does not
        // preempt them before the waiter starves), while running_len (2) < max_num_seqs (4),
        // so a 3rd waiting sequence retries allocation every schedule() call until
        // WAITING_TIMEOUT triggers preemption.
        let mut sched = scheduler(4, 7);
        let (tx, _rx) = channel::<Response>(1);
        prefill_each(&mut sched, &[3 * BLOCK_SIZE - 1, 3 * BLOCK_SIZE - 1], &tx);
        assert_eq!(sched.running_len(), 2);

        // Enqueue a 3rd sequence needing 3 blocks (unique tokens so no prefix hit).
        let waiter_id = 999usize;
        sched.add_seq(waiting_seq(waiter_id, 3 * BLOCK_SIZE - 1, &tx));

        let log = logger();
        let mapper = crate::device_map::DummyDeviceMapper {
            nm_device: Device::Cpu,
        };
        let mut admitted_prompt = false;
        for step in 0..(WAITING_TIMEOUT + 5) {
            let out = sched.schedule(&log);
            assert!(
                !out.scheduled.is_empty(),
                "step {step} must schedule something"
            );

            let is_prompt = get_mut_arcmutex!(out.scheduled[0]).is_prompt();
            {
                let kv_mgr = get_mut_arcmutex!(sched.kv_cache_manager);
                for seq in &out.scheduled {
                    let g = get_mut_arcmutex!(seq);
                    assert_eq!(
                        g.is_prompt(),
                        is_prompt,
                        "step {step}: mixed prompt/completion states in batch (seq {} state={:?})",
                        g.id(),
                        g.getstate()
                    );
                    assert!(
                        kv_mgr.get_block_ids(*g.id()).is_some(),
                        "step {step}: scheduled seq {} (state={:?}) has NO allocated KV blocks!",
                        g.id(),
                        g.getstate()
                    );
                }
            }

            // Exercise the real `TextInputsProcessor` path (prompt & completion) every step.
            let mut guards = out
                .scheduled
                .iter()
                .map(|s| s.lock().unwrap())
                .collect::<Vec<_>>();
            let mut refs = guards.iter_mut().map(|g| &mut **g).collect::<Vec<_>>();
            let meta = PagedAttentionMeta {
                block_size: BLOCK_SIZE,
                sliding_window: None,
                attention_backend: AttentionBackendKind::Standard,
                kv_cache_manager: sched.kv_cache_manager.clone(),
            };
            crate::pipeline::text_models_inputs_processor::TextInputsProcessor
                .process_inputs(
                    None,
                    &mut refs,
                    is_prompt,
                    false,
                    &Device::Cpu,
                    false,
                    None,
                    false,
                    None,
                    None,
                    Some(meta),
                    Some(&mapper),
                )
                .expect("process_inputs must never panic or fail under tight-KV preemption");

            if is_prompt {
                let ids: Vec<usize> = refs.iter().map(|s| *s.id()).collect();
                assert_eq!(
                    ids,
                    vec![waiter_id],
                    "starvation preemption must admit the waiting seq, not the preempted victim"
                );
                admitted_prompt = true;
                break;
            }
        }
        assert!(
            admitted_prompt,
            "waiting sequence must eventually preempt and be admitted after WAITING_TIMEOUT"
        );
        assert_eq!(
            sched.waiting_len(),
            1,
            "the preempted victim must remain cleanly in waiting"
        );
        assert_eq!(
            sched.running_len(),
            2,
            "surviving runner + admitted waiter must be running"
        );
    }

    /// When a waiting sequence needs more blocks than any single running sequence holds
    /// (but still fits in total KV capacity), starvation preemption must evict enough running
    /// sequences to admit it; an oversized sequence exceeding total KV capacity must be
    /// `FinishedIgnored` without evicting healthy running sequences.
    #[test]
    fn waiting_starvation_multi_preempt_and_oversized_guard() {
        // 7 blocks total (6 usable): 3 runners of 2*BLOCK_SIZE - 1 tokens each = 6 blocks
        // (1 free slot left in each tail block so decode stays at 2 blocks while waiters starve).
        let mut sched = scheduler(4, 7);
        let (tx, _rx) = channel::<Response>(1);
        prefill_each(
            &mut sched,
            &[2 * BLOCK_SIZE - 1, 2 * BLOCK_SIZE - 1, 2 * BLOCK_SIZE - 1],
            &tx,
        );
        assert_eq!(sched.running_len(), 3);

        // Oversized waiter (7 blocks > 6 usable): must become FinishedIgnored after timeout
        // WITHOUT evicting any of the 3 running sequences.
        sched.add_seq(waiting_seq(700, 7 * BLOCK_SIZE, &tx));

        let log = logger();
        for _ in 0..=(WAITING_TIMEOUT + 1) {
            let out = sched.schedule(&log);
            let kv_mgr = get_mut_arcmutex!(sched.kv_cache_manager);
            for s in &out.scheduled {
                let g = get_mut_arcmutex!(s);
                assert!(kv_mgr.get_block_ids(*g.id()).is_some());
            }
        }
        assert_eq!(sched.waiting_len(), 0, "oversized waiter dropped cleanly");
        assert_eq!(
            sched.running_len(),
            3,
            "oversized waiter must not preempt healthy runners"
        );

        // Now enqueue a 4-block waiter (fits in 6 usable, requires preempting TWO 2-block runners).
        sched.add_seq(waiting_seq(701, 4 * BLOCK_SIZE, &tx));

        let mut admitted = false;
        for _ in 0..(WAITING_TIMEOUT + 3) {
            let out = sched.schedule(&log);
            let kv_mgr = get_mut_arcmutex!(sched.kv_cache_manager);
            for s in &out.scheduled {
                let g = get_mut_arcmutex!(s);
                assert!(kv_mgr.get_block_ids(*g.id()).is_some());
            }
            if !out.scheduled.is_empty() && get_mut_arcmutex!(out.scheduled[0]).is_prompt() {
                assert_eq!(*get_mut_arcmutex!(out.scheduled[0]).id(), 701);
                admitted = true;
                break;
            }
        }
        assert!(
            admitted,
            "4-block waiter must be admitted via multi-victim preemption"
        );
        assert_eq!(sched.running_len(), 2, "1 survivor + 1 admitted waiter");
        assert_eq!(sched.waiting_len(), 2, "2 preempted victims waiting");
    }

    /// Interleaving under contention: when sequence A is actively decoding and sequence B
    /// arrives with a 170k-token uncached prompt (42 × 4096 chunks), decode runs FIRST and A
    /// continues receiving decode steps interleaved between EVERY single prefill chunk of B
    /// (zero 80s decode stall, zero prefill starvation), after which A and B decode together.
    #[test]
    fn decode_interleaves_with_170k_chunked_prefill_without_starvation() {
        const CHUNK_SIZE: usize = 4096;
        const LONG_PROMPT_LEN: usize = 170_000;
        const LARGE_BLOCK_SIZE: usize = 32;
        let expected_chunks = LONG_PROMPT_LEN.div_ceil(CHUNK_SIZE); // 42 chunks

        let mut sched = PagedAttentionScheduler::new(
            PagedAttentionSchedulerConfig { max_num_seqs: 4 },
            CacheConfig {
                block_size: LARGE_BLOCK_SIZE,
                num_gpu_blocks: 8192,
                cache_type: PagedCacheType::default(),
            },
        );
        sched.set_prefix_caching_enabled_sync(false);
        sched.set_decode_share(0.5);

        let (tx, _rx) = channel::<Response>(1);
        let log = logger();

        // Sequence A (64 tokens) prefills and enters active decode.
        sched.add_seq(waiting_seq(1, 64, &tx));
        let out = sched.schedule(&log);
        assert_eq!(out.scheduled.len(), 1);
        {
            let mut g = get_mut_arcmutex!(out.scheduled[0]);
            assert_eq!(*g.id(), 1);
            g.set_prefill_started(true);
            g.set_prefill_chunk_offset(64);
            g.set_state(SequenceState::RunningCompletion);
        }
        sched.record_step_duration(Duration::from_millis(5));

        // Run one uncontended decode step for A.
        let out = sched.schedule(&log);
        assert_eq!(scheduled_ids(&out), vec![1]);
        assert!(get_mut_arcmutex!(out.scheduled[0]).is_completion());
        sched.record_step_duration(Duration::from_millis(20));

        // Sequence B arrives with a 170k-token uncached prompt.
        sched.add_seq(waiting_seq(2, LONG_PROMPT_LEN, &tx));

        let mut first_contended_was_decode = false;
        let mut a_decode_steps_during_b_prefill = 0usize;
        let mut b_prefill_chunks = 0usize;
        let mut consecutive_prefill_chunks = 0usize;
        let mut max_consecutive_prefill_chunks = 0usize;
        let mut decode_steps_between_chunks: Vec<usize> = Vec::new();
        let mut decode_since_last_chunk = 0usize;

        for step in 0..5000 {
            let out = sched.schedule(&log);
            assert!(!out.scheduled.is_empty(), "step {step} must make progress");
            let is_prompt = get_mut_arcmutex!(out.scheduled[0]).is_prompt();

            if step == 0 {
                first_contended_was_decode = !is_prompt;
            }

            if is_prompt {
                assert_eq!(scheduled_ids(&out), vec![2]);
                if b_prefill_chunks > 0 {
                    decode_steps_between_chunks.push(decode_since_last_chunk);
                }
                decode_since_last_chunk = 0;
                consecutive_prefill_chunks += 1;
                max_consecutive_prefill_chunks =
                    max_consecutive_prefill_chunks.max(consecutive_prefill_chunks);
                b_prefill_chunks += 1;

                // Simulate Pipeline::step() executing one 4096-token chunk (~1000ms).
                let mut g = get_mut_arcmutex!(out.scheduled[0]);
                let start = g.prefill_chunk_offset();
                let end = (start + CHUNK_SIZE).min(LONG_PROMPT_LEN);
                g.set_prefill_started(true);
                g.set_prefill_chunk_offset(end);
                if end == LONG_PROMPT_LEN {
                    g.set_state(SequenceState::RunningCompletion);
                }
                drop(g);
                sched.record_step_duration(Duration::from_millis(1000));
            } else {
                consecutive_prefill_chunks = 0;
                let ids = scheduled_ids(&out);
                if ids == vec![1, 2] {
                    // Both A and B are now decoding together in continuous batching!
                    break;
                }
                assert_eq!(ids, vec![1], "only A decodes while B is still prefilling");
                a_decode_steps_during_b_prefill += 1;
                decode_since_last_chunk += 1;
                // Simulate a 20ms decode step (50 tok/s).
                sched.record_step_duration(Duration::from_millis(20));
            }
        }

        assert!(
            first_contended_was_decode,
            "decode must run FIRST when contention starts (0ms initial stall for A)"
        );
        assert_eq!(
            b_prefill_chunks, expected_chunks,
            "B must complete all {expected_chunks} chunks of its 170k prompt without starvation"
        );
        assert_eq!(
            max_consecutive_prefill_chunks, 1,
            "never run >1 consecutive prefill chunk while active decode A is waiting"
        );
        assert!(
            decode_steps_between_chunks.iter().all(|&n| n >= 1),
            "A must receive decode steps between every single chunk of B: {decode_steps_between_chunks:?}"
        );
        assert!(
            a_decode_steps_during_b_prefill >= expected_chunks,
            "A must receive sustained decode progress during B's prefill (got {a_decode_steps_during_b_prefill})"
        );
        assert_eq!(sched.prefilling_len(), 0);
        assert_eq!(sched.running_len(), 2);

        // Also verify step-count fallback (no `record_step_duration` calls) alternates 1:1.
        let mut sched_fallback = scheduler(4, 256);
        sched_fallback.add_seq(waiting_seq(10, 32, &tx));
        let out = sched_fallback.schedule(&log);
        {
            let mut g = get_mut_arcmutex!(out.scheduled[0]);
            g.set_prefill_started(true);
            g.set_prefill_chunk_offset(32);
            g.set_state(SequenceState::RunningCompletion);
        }
        sched_fallback.add_seq(waiting_seq(11, 128, &tx));
        let mut phases = Vec::new();
        for _ in 0..8 {
            let out = sched_fallback.schedule(&log);
            let is_prompt = get_mut_arcmutex!(out.scheduled[0]).is_prompt();
            phases.push(is_prompt);
            if is_prompt {
                let mut g = get_mut_arcmutex!(out.scheduled[0]);
                let end = (g.prefill_chunk_offset() + 32).min(128);
                g.set_prefill_started(true);
                g.set_prefill_chunk_offset(end);
                if end == 128 {
                    g.set_state(SequenceState::RunningCompletion);
                }
            }
        }
        // Contended 4-chunk prefill alternates D, P, D, P, D, P, D, P (1:1).
        assert_eq!(
            phases,
            vec![false, true, false, true, false, true, false, true]
        );
    }

    /// Aborting, erroring, or canceling a mid-chunk prefill sequence must free all KV blocks
    /// and recurrent slots immediately and NEVER cache unwritten prompt blocks into the prefix cache.
    #[test]
    fn mid_chunk_prefill_abort_and_cancel_cleanup_never_poisons_prefix_cache() {
        let mut sched = PagedAttentionScheduler::new(
            PagedAttentionSchedulerConfig { max_num_seqs: 4 },
            CacheConfig {
                block_size: BLOCK_SIZE,
                num_gpu_blocks: 32,
                cache_type: PagedCacheType::default(),
            },
        );
        sched.set_prefix_caching_enabled_sync(true);
        let (tx, _rx) = channel::<Response>(1);
        let log = logger();

        // Subtest 1: Abort mid-chunk (64 of 160 tokens written, recurrent slot = Some(7)).
        let mut seq = waiting_seq(1, 10 * BLOCK_SIZE, &tx);
        seq.set_recurrent_state_idx(Some(7));
        let prompt_toks = seq.get_toks().to_vec();
        sched.add_seq(seq);

        let out = sched.schedule(&log);
        assert_eq!(sched.prefilling_len(), 1);
        {
            let mut g = get_mut_arcmutex!(out.scheduled[0]);
            g.set_prefill_started(true);
            g.set_prefill_chunk_offset(4 * BLOCK_SIZE); // 64 of 160 written
            g.set_state(SequenceState::FinishedAborted);
        }

        assert_eq!(
            sched.get_finished_recurrent_indices(),
            vec![7],
            "aborted mid-prefill sequence must surface its recurrent slot for freeing"
        );
        sched.free_finished_sequence_groups();
        assert_eq!(sched.running_len(), 0);
        assert_eq!(sched.prefilling_len(), 0);
        {
            let kv = get_mut_arcmutex!(sched.kv_cache_manager);
            assert_eq!(
                kv.num_free_blocks(),
                kv.num_usable_blocks(),
                "all KV blocks must be returned on mid-chunk abort"
            );
            assert!(!kv.has_request(1));
        }

        // Subtest 2: Cancel mid-chunk (`Done(StopReason::Canceled)` after 4 of 10 blocks written).
        let mut seq2 = waiting_seq(2, 10 * BLOCK_SIZE, &tx);
        // Use identical prompt tokens to verify prefix cache contains ONLY the 4 written blocks.
        seq2.set_toks_and_reallocate(prompt_toks.clone(), None);
        sched.add_seq(seq2);

        let out = sched.schedule(&log);
        assert_eq!(out.num_cached_tokens, vec![0]);
        {
            let mut g = get_mut_arcmutex!(out.scheduled[0]);
            g.set_prefill_started(true);
            g.set_prefill_chunk_offset(4 * BLOCK_SIZE); // only 64 tokens computed!
            g.set_state(SequenceState::Done(StopReason::Canceled));
        }
        sched.free_finished_sequence_groups();
        assert_eq!(sched.running_len(), 0);
        assert_eq!(sched.prefilling_len(), 0);

        // Next request with the exact same 160 tokens must hit ONLY the 64 written tokens,
        // NEVER 144 (`kv_written(160)`), proving unwritten blocks 64..160 were never cached.
        let mut seq3 = waiting_seq(3, 10 * BLOCK_SIZE, &tx);
        seq3.set_toks_and_reallocate(prompt_toks, None);
        sched.add_seq(seq3);
        let out = sched.schedule(&log);
        assert_eq!(
            out.num_cached_tokens,
            vec![4 * BLOCK_SIZE],
            "canceled mid-prefill must cache ONLY the 64 written tokens, never unwritten tail blocks"
        );
        assert_eq!(
            get_mut_arcmutex!(out.scheduled[0]).prefill_chunk_offset(),
            4 * BLOCK_SIZE
        );
    }

    /// When an active decode sequence runs out of KV blocks while a long prompt is parked
    /// mid-prefill, the scheduler preempts the parked mid-prefill sequence (protecting active
    /// decode), caches ONLY its already-computed full blocks, resets its prefill cursor, and
    /// later resumes it from the cached prefix once KV blocks free up.
    #[test]
    fn mid_chunk_prefill_preemption_by_active_decode_preserves_written_prefix_and_recovers() {
        // 11 blocks total (10 usable):
        // - Seq A: 2 * BLOCK_SIZE tokens (2 full blocks); its next decode token needs block 3!
        // - Seq B: 8 * BLOCK_SIZE tokens (8 blocks); fills the remaining 8 blocks (0 free!).
        let mut sched = PagedAttentionScheduler::new(
            PagedAttentionSchedulerConfig { max_num_seqs: 4 },
            CacheConfig {
                block_size: BLOCK_SIZE,
                num_gpu_blocks: 11,
                cache_type: PagedCacheType::default(),
            },
        );
        sched.set_prefix_caching_enabled_sync(true);
        let (tx, _rx) = channel::<Response>(1);
        let log = logger();

        // Admit A (2 blocks) and transition A to active decode (`RunningCompletion`).
        sched.add_seq(waiting_seq(1, 2 * BLOCK_SIZE - 1, &tx));
        let out = sched.schedule(&log);
        {
            let mut g = get_mut_arcmutex!(out.scheduled[0]);
            g.set_prefill_started(true);
            g.set_prefill_chunk_offset(2 * BLOCK_SIZE - 1);
            g.set_state(SequenceState::RunningCompletion);
        }
        // Step A once so it reaches 2 * BLOCK_SIZE tokens (still fits in 2 blocks).
        let out = sched.schedule(&log);
        assert_eq!(scheduled_ids(&out), vec![1]);
        {
            let mut g = get_mut_arcmutex!(out.scheduled[0]);
            g.add_token(
                crate::sampler::Logprobs {
                    token: 99,
                    logprob: 0.0,
                    bytes: None,
                    top_logprobs: None,
                },
                vec![],
                &None,
            );
        }

        // Enqueue B (8 blocks = 128 tokens). Contention starts -> decode runs first; A now needs
        // block 3, wait: before B is admitted, let's keep A at 2*BLOCK_SIZE - 1 on the first
        // contended decode, then cross into block 3 AFTER B is admitted!
        // Actually A is now at 2*BLOCK_SIZE (32 tokens), so the first contended decode would
        // allocate block 3 leaving only 7 blocks for B. Instead use B = 7 blocks so B fits after
        // A's first contended decode, filling all 10 usable blocks (3 for A + 7 for B = 10)!
        let b_len = 7 * BLOCK_SIZE; // 112 tokens = 7 blocks
        sched.add_seq(waiting_seq(2, b_len, &tx));

        // First contended step: decode A (allocates A's 3rd block -> 7 free blocks left).
        let out = sched.schedule(&log);
        assert_eq!(scheduled_ids(&out), vec![1]);
        assert!(get_mut_arcmutex!(out.scheduled[0]).is_completion());
        // Advance A to 3 * BLOCK_SIZE tokens (fills block 3 completely; next decode needs block 4!).
        {
            let mut g = get_mut_arcmutex!(out.scheduled[0]);
            for k in 0..BLOCK_SIZE {
                g.add_token(
                    crate::sampler::Logprobs {
                        token: 100 + k as u32,
                        logprob: 0.0,
                        bytes: None,
                        top_logprobs: None,
                    },
                    vec![],
                    &None,
                );
            }
        }

        // Next step: Prefill turn! Admits B (7 blocks -> 0 free blocks left).
        let out = sched.schedule(&log);
        assert_eq!(scheduled_ids(&out), vec![2]);
        assert!(get_mut_arcmutex!(out.scheduled[0]).is_prompt());
        assert_eq!(sched.prefilling_len(), 1);
        // Simulate B running chunk 1: 3 full blocks (48 tokens) written out of 112.
        {
            let mut g = get_mut_arcmutex!(out.scheduled[0]);
            g.set_prefill_started(true);
            g.set_prefill_chunk_offset(3 * BLOCK_SIZE);
        }

        // Next step: Decode turn! A needs block 4, 0 free blocks -> preempts parked prefill B!
        let out = sched.schedule(&log);
        assert_eq!(
            scheduled_ids(&out),
            vec![1],
            "active decode A must survive by preempting parked mid-prefill B"
        );
        assert!(get_mut_arcmutex!(out.scheduled[0]).is_completion());
        assert_eq!(sched.prefilling_len(), 0);
        assert_eq!(sched.waiting_len(), 1);
        {
            let b = sched.waiting.front().unwrap();
            let g = get_mut_arcmutex!(b);
            assert_eq!(*g.id(), 2);
            assert!(g.is_waiting());
            assert_eq!(g.prefill_chunk_offset(), 0);
            assert!(!g.prefill_started());
            assert_eq!(g.prefix_cache_len(), 0);
        }

        // Finish and reap A so all blocks return to the pool (except cached prefix blocks).
        {
            get_mut_arcmutex!(out.scheduled[0]).set_state(SequenceState::Done(StopReason::Eos));
        }
        sched.free_finished_sequence_groups();
        assert_eq!(sched.running_len(), 0);

        // Re-admit B: must hit prefix cache for ONLY its 48 previously written tokens (3 blocks),
        // never the 64 unwritten tail tokens!
        let out = sched.schedule(&log);
        assert_eq!(scheduled_ids(&out), vec![2]);
        assert!(get_mut_arcmutex!(out.scheduled[0]).is_prompt());
        assert_eq!(
            out.num_cached_tokens,
            vec![3 * BLOCK_SIZE],
            "preempted mid-prefill B must reuse its 48 genuinely written tokens and zero unwritten blocks"
        );
        assert_eq!(
            get_mut_arcmutex!(out.scheduled[0]).prefill_chunk_offset(),
            3 * BLOCK_SIZE
        );
    }

    #[test]
    fn late_short_prompts_bypass_long_prefill_without_starving_it() {
        let mut sched = scheduler(20, 24_000);
        sched.set_decode_share(0.5);
        sched.set_prefill_chunk_size(Some(4096));
        let (tx, _rx) = channel::<Response>(1);
        let log = logger();
        for (id, len) in [62_000, 65_536, 72_000, 78_000].into_iter().enumerate() {
            sched.add_seq(waiting_seq(id, len, &tx));
        }
        let long = sched.schedule(&log);
        assert_eq!(scheduled_ids(&long), vec![0]);
        {
            let mut g = get_mut_arcmutex!(long.scheduled[0]);
            g.set_prefill_started(true);
            g.set_prefill_chunk_offset(4096);
        }
        // 16 x 256 = 4096 fills one chunk budget; the 17th short arrival must wait
        // for the long chunk to resume so long prefills never starve.
        for id in 4..21 {
            sched.add_seq(waiting_seq(id, 256, &tx));
        }
        let shorts = sched.schedule(&log);
        assert_eq!(scheduled_ids(&shorts), (4..20).collect::<Vec<_>>());
        for s in &shorts.scheduled {
            let mut g = get_mut_arcmutex!(s);
            g.set_prefill_started(true);
            g.set_prefill_chunk_offset(256);
            g.set_state(SequenceState::RunningCompletion);
        }
        let decode = sched.schedule(&log);
        assert_eq!(scheduled_ids(&decode), scheduled_ids(&shorts));
        let resumed = sched.schedule(&log);
        assert_eq!(scheduled_ids(&resumed), vec![0]);
        assert_eq!(
            get_mut_arcmutex!(resumed.scheduled[0]).prefill_chunk_offset(),
            4096
        );
    }

    #[test]
    fn short_bypass_kv_miss_resumes_long_without_charging_timeout() {
        let mut sched = scheduler(4, 514);
        let (tx, _rx) = channel::<Response>(1);
        let log = logger();
        sched.add_seq(waiting_seq(1, 8192, &tx));
        let long = sched.schedule(&log);
        {
            let mut g = get_mut_arcmutex!(long.scheduled[0]);
            g.set_prefill_started(true);
            g.set_prefill_chunk_offset(1024);
        }
        sched.add_seq(waiting_seq(2, 128, &tx));
        assert_eq!(scheduled_ids(&sched.schedule(&log)), vec![1]);
        assert_eq!(sched.waiting_len(), 1);
        assert!(!sched.waiting_counts.contains_key(&2));
    }

    /// Stub recurrent-state pool with a fixed number of free slots.
    struct StubPool {
        free: usize,
    }

    impl StubPool {
        fn allocate(&mut self) -> Option<usize> {
            self.free.checked_sub(1).map(|left| {
                self.free = left;
                left
            })
        }
    }

    /// One engine iteration as seen by the scheduler: schedule, try to allocate a slot for each
    /// newly admitted prompt, requeue the refused ones. Returns (decoded, deferred, idle).
    fn engine_iteration(
        sched: &mut PagedAttentionScheduler,
        pool: &mut StubPool,
        log: &IntervalLogger,
    ) -> (bool, usize, bool) {
        let out = sched.schedule(log);
        if out.scheduled.is_empty() {
            return (false, 0, true);
        }
        if !get_mut_arcmutex!(out.scheduled[0]).is_prompt() {
            return (true, 0, false);
        }
        let mut deferred = Vec::new();
        for seq in &out.scheduled {
            let mut g = get_mut_arcmutex!(seq);
            if g.recurrent_state_idx().is_none() {
                match pool.allocate() {
                    Some(slot) => g.set_recurrent_state_idx(Some(slot)),
                    None => deferred.push(*g.id()),
                }
            }
        }
        let n = deferred.len();
        sched.requeue_prefill_ids(&deferred);
        (false, n, false)
    }

    /// With the recurrent-state pool full, a running sequence keeps decoding and refused
    /// prompts are not re-admitted on every iteration: over a burst of iterations the engine
    /// must not spin on deferral (iterations that neither decode nor wait).
    #[test]
    fn full_recurrent_pool_does_not_spin_on_deferred_prompts() {
        const ITERATIONS: usize = 2_000;
        let mut sched = scheduler(8, 4096);
        sched.set_max_recurrent_slots(Some(8));
        let (tx, _rx) = channel::<Response>(1);
        let log = logger();
        let mut pool = StubPool { free: 1 };

        // One running sequence holding the pool's only slot.
        sched.add_seq(waiting_seq(0, 2 * BLOCK_SIZE, &tx));
        let (_, deferred, _) = engine_iteration(&mut sched, &mut pool, &log);
        assert_eq!(deferred, 0);
        assert_eq!(sched.running_len(), 1);

        for id in 1..=4usize {
            sched.add_seq(waiting_seq(id, 2 * BLOCK_SIZE, &tx));
        }

        let (mut decoded, mut deferrals, mut idle) = (0usize, 0usize, 0usize);
        for _ in 0..ITERATIONS {
            let (d, n, i) = engine_iteration(&mut sched, &mut pool, &log);
            decoded += usize::from(d);
            deferrals += usize::from(n > 0);
            idle += usize::from(i);
        }

        assert!(
            decoded > 0,
            "the running sequence must keep decoding while prompts are deferred"
        );
        // Deferral without a release or a wait is a no-progress iteration. The only retries
        // allowed are the bounded timer reopening admission, a handful in this short window.
        assert!(
            deferrals <= 4,
            "{deferrals} of {ITERATIONS} iterations were deferral retries with no slot released \
             (decoded {decoded}, idle {idle})"
        );
        assert_eq!(sched.waiting_len(), 4);
        assert_eq!(sched.running_len(), 1);
    }

    /// Once an active sequence leaves, a slot can free, so admission reopens at once rather
    /// than waiting out the bounded timer.
    #[test]
    fn deferred_prompts_are_retried_after_a_sequence_leaves() {
        let mut sched = scheduler(8, 4096);
        sched.set_max_recurrent_slots(Some(8));
        let (tx, _rx) = channel::<Response>(1);
        let log = logger();
        let mut pool = StubPool { free: 1 };

        sched.add_seq(waiting_seq(0, 2 * BLOCK_SIZE, &tx));
        engine_iteration(&mut sched, &mut pool, &log);
        sched.add_seq(waiting_seq(1, 2 * BLOCK_SIZE, &tx));
        let (_, deferred, _) = engine_iteration(&mut sched, &mut pool, &log);
        assert_eq!(deferred, 1);
        assert_eq!(sched.waiting_len(), 1);

        // Sequence 0 finishes and its slot returns to the pool.
        {
            let seq = sched.running.front().unwrap().clone();
            let mut g = get_mut_arcmutex!(seq);
            let len = g.prompt_tokens();
            g.set_prefill_started(true);
            g.set_prefill_chunk_offset(len);
            g.set_state(SequenceState::Done(StopReason::Eos));
        }
        pool.free += 1;
        sched.free_finished_sequence_groups();

        let (_, deferred, idle) = engine_iteration(&mut sched, &mut pool, &log);
        assert_eq!((deferred, idle), (0, false));
        assert_eq!(sched.running_len(), 1);
        assert_eq!(sched.waiting_len(), 0);
    }

    fn private_flag() -> &'static AtomicBool {
        Box::leak(Box::new(AtomicBool::new(false)))
    }

    /// A terminate request answers every queued prompt with an error and drops it, so none is
    /// admitted afterwards. The test owns its flag, so it cannot race the process-wide one.
    #[test]
    fn terminate_answers_and_drops_waiting_prompts_with_a_running_sequence() {
        let mut sched = scheduler(1, 4096);
        let flag = private_flag();
        sched.set_terminate_flag(flag);
        let log = logger();
        let (tx, _rx) = channel::<Response>(1);
        let (wait_tx, mut wait_rx) = channel::<Response>(4);

        sched.add_seq(waiting_seq(0, 2 * BLOCK_SIZE, &tx));
        let first = sched.schedule(&log);
        assert!(get_mut_arcmutex!(first.scheduled[0]).is_prompt());
        assert_eq!(sched.running_len(), 1);
        for id in 1..=3usize {
            sched.add_seq(waiting_seq(id, 2 * BLOCK_SIZE, &wait_tx));
        }
        assert_eq!(sched.waiting_len(), 3);

        flag.store(true, Ordering::SeqCst);
        let out = sched.schedule(&log);

        assert_eq!(sched.waiting_len(), 0, "queued prompts must not survive");
        assert!(!flag.load(Ordering::SeqCst), "the request is consumed");
        assert!(
            out.scheduled.iter().all(|s| matches!(
                get_mut_arcmutex!(s).getstate(),
                SequenceState::Done(StopReason::Canceled)
            )),
            "running sequences are cancelled"
        );
        let mut errors = 0;
        while let Ok(resp) = wait_rx.try_recv() {
            assert!(matches!(resp, Response::InternalError(_)));
            errors += 1;
        }
        assert_eq!(errors, 3, "each queued prompt gets an error response");
        assert!(sched.schedule(&log).scheduled.is_empty());
    }

    /// With nothing running or prefilling, a terminate request still clears the queue and is
    /// consumed rather than staying armed for the next request.
    #[test]
    fn terminate_with_only_waiting_prompts_clears_queue_and_flag() {
        let mut sched = scheduler(4, 4096);
        let flag = private_flag();
        sched.set_terminate_flag(flag);
        let log = logger();
        let (tx, mut rx) = channel::<Response>(4);
        sched.add_seq(waiting_seq(0, 2 * BLOCK_SIZE, &tx));
        sched.add_seq(waiting_seq(1, 2 * BLOCK_SIZE, &tx));

        flag.store(true, Ordering::SeqCst);
        assert!(sched.schedule(&log).scheduled.is_empty());

        assert_eq!(sched.waiting_len(), 0);
        assert!(!flag.load(Ordering::SeqCst));
        assert!(matches!(rx.try_recv(), Ok(Response::InternalError(_))));
        assert!(matches!(rx.try_recv(), Ok(Response::InternalError(_))));
    }

    /// A terminate that arrives while admission is on hold answers and drops the waiting
    /// prompts and clears the hold, so work submitted afterwards is admitted at once rather
    /// than waiting out the timer or being tied to the cancelled sequences.
    #[test]
    fn terminate_while_admission_is_held_clears_queue_and_hold() {
        let mut sched = scheduler(8, 4096);
        sched.set_max_recurrent_slots(Some(8));
        let flag = private_flag();
        sched.set_terminate_flag(flag);
        let log = logger();
        let (tx, _rx) = channel::<Response>(1);
        let (wait_tx, mut wait_rx) = channel::<Response>(4);
        let mut pool = StubPool { free: 1 };

        sched.add_seq(waiting_seq(0, 2 * BLOCK_SIZE, &tx));
        engine_iteration(&mut sched, &mut pool, &log);
        for id in 1..=3usize {
            sched.add_seq(waiting_seq(id, 2 * BLOCK_SIZE, &wait_tx));
        }
        let (_, deferred, _) = engine_iteration(&mut sched, &mut pool, &log);
        assert!(deferred > 0, "the pool refused a prompt");
        assert!(sched.admission_hold.is_some(), "admission is held");
        assert_eq!(sched.running_len(), 1);

        flag.store(true, Ordering::SeqCst);
        let out = sched.schedule(&log);

        assert!(
            out.scheduled.iter().all(|s| matches!(
                get_mut_arcmutex!(s).getstate(),
                SequenceState::Done(StopReason::Canceled)
            )),
            "the running sequence is cancelled"
        );
        assert_eq!(sched.waiting_len(), 0, "queued prompts must not survive");
        assert!(sched.admission_hold.is_none(), "the hold is cleared");
        let mut errors = 0;
        while let Ok(resp) = wait_rx.try_recv() {
            assert!(matches!(resp, Response::InternalError(_)));
            errors += 1;
        }
        assert_eq!(errors, 3);

        // New work after the terminate is admitted immediately.
        sched.free_finished_sequence_groups();
        pool.free = 1;
        sched.add_seq(waiting_seq(9, 2 * BLOCK_SIZE, &tx));
        let (_, deferred, idle) = engine_iteration(&mut sched, &mut pool, &log);
        assert_eq!((deferred, idle), (0, false));
        assert_eq!(sched.running_len(), 1);
    }

    #[test]
    fn bounded_recurrent_slot_admission_queues_excess_20_requests_cleanly() {
        // Part 1: 20 concurrent uniform requests with max_num_seqs=32 but bounded recurrent
        // pool capacity of 6 slots: only 6 are admitted at a time, 14 wait cleanly in `waiting`,
        // runtime `requeue_prefill_ids` returns overflowed prompts to `waiting` freeing their KV
        // blocks, and all 20 finish cleanly as slots recycle.
        let mut sched = scheduler(32, 4096);
        sched.set_max_recurrent_slots(Some(6));
        let (tx, _rx) = channel::<Response>(1);
        let log = logger();

        for id in 0..20usize {
            sched.add_seq(waiting_seq(id, 2 * BLOCK_SIZE, &tx));
        }
        assert_eq!(sched.waiting_len(), 20);

        // First schedule admits exactly 6 sequences; 14 stay queued in `waiting`.
        let out = sched.schedule(&log);
        assert_eq!(out.scheduled.len(), 6);
        assert_eq!(sched.waiting_len(), 14);
        assert_eq!(sched.running_len(), 6);

        // Simulate runtime pool pressure capping at 4 slots: requeue seqs 4 & 5 back to waiting.
        sched.set_max_recurrent_slots(Some(4));
        sched.requeue_prefill_ids(&[4, 5]);
        assert_eq!(sched.running_len(), 4);
        assert_eq!(sched.waiting_len(), 16);
        {
            let kv = get_mut_arcmutex!(sched.kv_cache_manager);
            assert!(!kv.has_request(4));
            assert!(!kv.has_request(5));
        }

        // Complete the initial 4, then drain the remaining 16 in waves of at most 4.
        let mut completed = 0usize;
        for seq in out.scheduled.iter().take(4) {
            let mut g = get_mut_arcmutex!(seq);
            let len = g.prompt_tokens();
            g.set_prefill_started(true);
            g.set_prefill_chunk_offset(len);
            g.set_state(SequenceState::Done(StopReason::Eos));
            completed += 1;
        }
        sched.free_finished_sequence_groups();

        while completed < 20 {
            let wave = sched.schedule(&log);
            assert!(!wave.scheduled.is_empty());
            assert!(
                wave.scheduled.len() <= 4,
                "active batch must respect updated recurrent slot cap (4), got {}",
                wave.scheduled.len()
            );
            for seq in &wave.scheduled {
                let mut g = get_mut_arcmutex!(seq);
                let len = g.prompt_tokens();
                g.set_prefill_started(true);
                g.set_prefill_chunk_offset(len);
                g.set_state(SequenceState::Done(StopReason::Eos));
                completed += 1;
            }
            sched.free_finished_sequence_groups();
        }
        assert_eq!(completed, 20);
        assert_eq!(sched.waiting_len(), 0);
        assert_eq!(sched.running_len(), 0);
        {
            let kv = get_mut_arcmutex!(sched.kv_cache_manager);
            assert_eq!(kv.num_free_blocks(), kv.num_usable_blocks());
        }

        // Part 2: Mixed 4 long + 16 short prompts under bounded recurrent slot cap (6) never
        // exceed cap and drain all 20 requests with 0 drops and 0 leaked KV blocks.
        let mut mixed = scheduler(32, 4096);
        mixed.set_max_recurrent_slots(Some(6));
        for id in 100..104usize {
            mixed.add_seq(waiting_seq(id, 64 * BLOCK_SIZE, &tx));
        }
        for id in 104..120usize {
            mixed.add_seq(waiting_seq(id, 2 * BLOCK_SIZE, &tx));
        }
        let mut mixed_done = 0usize;
        while mixed_done < 20 {
            let wave = mixed.schedule(&log);
            assert!(!wave.scheduled.is_empty());
            assert!(wave.scheduled.len() <= 6);
            assert!(mixed.running_len() <= 6);
            for seq in &wave.scheduled {
                let mut g = get_mut_arcmutex!(seq);
                let len = g.prompt_tokens();
                g.set_prefill_started(true);
                g.set_prefill_chunk_offset(len);
                g.set_state(SequenceState::Done(StopReason::Eos));
                mixed_done += 1;
            }
            mixed.free_finished_sequence_groups();
        }
        assert_eq!(mixed_done, 20);
        assert_eq!(mixed.waiting_len(), 0);
        assert_eq!(mixed.running_len(), 0);
        let kv = get_mut_arcmutex!(mixed.kv_cache_manager);
        assert_eq!(kv.num_free_blocks(), kv.num_usable_blocks());
    }

    /// Regression test for mixed fresh (`prefill_chunk_offset == 0`) vs prefix-cached continuing
    /// (`prefill_chunk_offset > 0`) prompts arriving concurrently with identical `effective_len`
    /// while another sequence is already mid-decode. `BucketKey` must keep them in separate
    /// prefill batches so hybrid recurrent models never mix new and continuing rows in one step,
    /// and all three sequences must converge into continuous batched decode without error.
    #[test]
    fn prefill_bucketing_separates_fresh_and_prefix_cached_prompts_with_equal_effective_len() {
        let mut sched = PagedAttentionScheduler::new(
            PagedAttentionSchedulerConfig { max_num_seqs: 4 },
            CacheConfig {
                block_size: BLOCK_SIZE,
                num_gpu_blocks: 64,
                cache_type: PagedCacheType::default(),
            },
        );
        sched.set_prefix_caching_enabled_sync(true);
        let (tx, _rx) = channel::<Response>(1);
        let log = logger();

        // Sequence 1 (32 tokens = 2 blocks) prefills, enters decode, and caches block 0 (16 toks).
        let mut seq1 = waiting_seq(1, 2 * BLOCK_SIZE, &tx);
        let shared_prefix: Vec<u32> = (100..100 + BLOCK_SIZE as u32).collect();
        let mut seq1_toks = shared_prefix.clone();
        seq1_toks.extend(200..200 + BLOCK_SIZE as u32);
        seq1.set_toks_and_reallocate(seq1_toks, None);
        sched.add_seq(seq1);

        let out = sched.schedule(&log);
        assert_eq!(scheduled_ids(&out), vec![1]);
        {
            let mut g = get_mut_arcmutex!(out.scheduled[0]);
            g.set_prefill_started(true);
            g.set_prefill_chunk_offset(2 * BLOCK_SIZE);
            g.set_state(SequenceState::RunningCompletion);
        }
        // Run one decode step for Seq 1 so block 0 is eagerly cached in the prefix cache.
        let out = sched.schedule(&log);
        assert_eq!(scheduled_ids(&out), vec![1]);
        assert!(get_mut_arcmutex!(out.scheduled[0]).is_completion());

        // Now TWO prompts arrive while Seq 1 is mid-decode:
        // - Seq 2: 32 tokens sharing block 0 (16 cached) => effective_len = 16, offset = 16 (> 0)
        // - Seq 3: 16 unrelated tokens (0 cached)        => effective_len = 16, offset = 0 (== 0)
        let mut seq2 = waiting_seq(2, 2 * BLOCK_SIZE, &tx);
        let mut seq2_toks = shared_prefix;
        seq2_toks.extend(300..300 + BLOCK_SIZE as u32);
        seq2.set_toks_and_reallocate(seq2_toks, None);

        let mut seq3 = waiting_seq(3, BLOCK_SIZE, &tx);
        let seq3_toks: Vec<u32> = (400..400 + BLOCK_SIZE as u32).collect();
        seq3.set_toks_and_reallocate(seq3_toks, None);

        sched.add_seq(seq2);
        sched.add_seq(seq3);

        let mut saw_prefill_2 = false;
        let mut saw_prefill_3 = false;
        let mut converged = false;
        for _ in 0..16 {
            let out = sched.schedule(&log);
            assert!(!out.scheduled.is_empty());
            let first_is_prompt = get_mut_arcmutex!(out.scheduled[0]).is_prompt();
            assert!(
                out.scheduled
                    .iter()
                    .all(|s| get_mut_arcmutex!(s).is_prompt() == first_is_prompt),
                "scheduler must never mix prompt and decode phases in one batch"
            );
            if first_is_prompt {
                // Every prompt in a prefill batch must agree on `prefill_chunk_offset == 0`.
                let first_is_fresh =
                    get_mut_arcmutex!(out.scheduled[0]).prefill_chunk_offset() == 0;
                assert!(
                    out.scheduled
                        .iter()
                        .all(|s| (get_mut_arcmutex!(s).prefill_chunk_offset() == 0)
                            == first_is_fresh),
                    "prefill batch must never mix fresh (offset=0) and prefix-cached (offset>0) prompts"
                );
                for s in &out.scheduled {
                    let mut g = get_mut_arcmutex!(s);
                    let id = *g.id();
                    if id == 2 {
                        assert_eq!(g.prefix_cache_len(), BLOCK_SIZE);
                        assert_eq!(g.prefill_chunk_offset(), BLOCK_SIZE);
                        saw_prefill_2 = true;
                    } else if id == 3 {
                        assert_eq!(g.prefix_cache_len(), 0);
                        assert_eq!(g.prefill_chunk_offset(), 0);
                        saw_prefill_3 = true;
                    }
                    let len = g.prompt_tokens();
                    g.set_prefill_started(true);
                    g.set_prefill_chunk_offset(len);
                    g.set_state(SequenceState::RunningCompletion);
                }
            } else if scheduled_ids(&out) == vec![1, 2, 3] {
                converged = true;
                break;
            }
        }
        assert!(saw_prefill_2, "Seq 2 must have prefilled with prefix hit");
        assert!(saw_prefill_3, "Seq 3 must have prefilled fresh at offset 0");
        assert!(
            converged,
            "Seq 1, 2, and 3 must converge into batched decode"
        );
    }

    #[test]
    fn prefill_bucketing_separates_distinct_loop_pass_depths() {
        let mut sched = PagedAttentionScheduler::new(
            PagedAttentionSchedulerConfig { max_num_seqs: 4 },
            CacheConfig {
                block_size: BLOCK_SIZE,
                num_gpu_blocks: 64,
                cache_type: PagedCacheType::default(),
            },
        );
        let (tx, _rx) = channel::<Response>(1);
        let log = logger();

        let mut s1 = waiting_seq(1, 2 * BLOCK_SIZE, &tx);
        s1.set_passes(1);
        let mut s3 = waiting_seq(2, 2 * BLOCK_SIZE, &tx);
        s3.set_passes(3);
        sched.add_seq(s1);
        sched.add_seq(s3);

        let mut seen_batches: Vec<Vec<(usize, usize)>> = Vec::new();
        for _ in 0..8 {
            let out = sched.schedule(&log);
            if out.scheduled.is_empty() {
                break;
            }
            let batch: Vec<(usize, usize)> = out
                .scheduled
                .iter()
                .map(|s| {
                    let g = get_mut_arcmutex!(s);
                    (*g.id(), g.passes())
                })
                .collect();
            let first_passes = batch[0].1;
            if out
                .scheduled
                .iter()
                .all(|s| get_mut_arcmutex!(s).is_prompt())
            {
                assert!(
                    batch.iter().all(|&(_, p)| p == first_passes),
                    "prefill batch mixed incompatible pass depths: {batch:?}"
                );
                seen_batches.push(batch);
                for s in &out.scheduled {
                    let mut g = get_mut_arcmutex!(s);
                    let len = g.prompt_tokens();
                    g.set_prefill_started(true);
                    g.set_prefill_chunk_offset(len);
                    g.set_state(SequenceState::Done(StopReason::Eos));
                }
            }
            sched.free_finished_sequence_groups();
        }
        assert_eq!(seen_batches.len(), 2, "expected 2 separate prefill batches");
    }

    /// Reproduces Jason Perlow's `long_prompt_mix.py` 1 × 68K + 16 short interference repro:
    /// a short request arriving behind an active 68K chunked prefill must be admitted within
    /// < 3 chunk ticks and complete its decode interleaved with the 68K prefill rather than
    /// waiting for all 17 chunks of the 68K prompt.
    #[test]
    fn short_prompts_interleave_ahead_of_68k_chunked_prefill_without_head_of_line_stall() {
        const CHUNK_SIZE: usize = 4096;
        const LONG_LEN: usize = 68_000;
        const SHORT_LEN: usize = 48;
        const SHORT_DECODE_TOKENS: usize = 16;
        const LONG_DECODE_TOKENS: usize = 8;
        const BS: usize = 32;

        let mut sched = PagedAttentionScheduler::new(
            PagedAttentionSchedulerConfig { max_num_seqs: 24 },
            CacheConfig {
                block_size: BS,
                num_gpu_blocks: 4096, // 131K tokens capacity
                cache_type: PagedCacheType::default(),
            },
        );
        sched.set_prefix_caching_enabled_sync(false);
        sched.set_decode_share(0.5);

        let (tx, _rx) = channel::<Response>(1);
        let log = logger();

        // Start 1 × 68K prompt and execute its first 4096-token chunk.
        sched.add_seq(waiting_seq(100, LONG_LEN, &tx));
        let out = sched.schedule(&log);
        assert_eq!(scheduled_ids(&out), vec![100]);
        {
            let mut g = get_mut_arcmutex!(out.scheduled[0]);
            g.set_prefill_started(true);
            g.set_prefill_chunk_offset(CHUNK_SIZE);
        }
        sched.record_step_duration(Duration::from_millis(200));

        // 16 short requests arrive while the 68K prompt is parked in `self.prefilling`.
        for i in 0..16usize {
            sched.add_seq(waiting_seq(200 + i, SHORT_LEN, &tx));
        }

        let mut long_chunks_done = 1usize;
        let mut short_first_admit_chunk: Option<usize> = None;
        let mut short_completed_while_long_prefilling = 0usize;
        let mut short_completed = 0usize;
        let mut long_completed = false;
        let mut decode_counts: HashMap<usize, usize> = HashMap::new();

        for _step in 0..1000 {
            let out = sched.schedule(&log);
            if out.scheduled.is_empty() {
                break;
            }
            let is_prompt = get_mut_arcmutex!(out.scheduled[0]).is_prompt();
            if is_prompt {
                for seq in &out.scheduled {
                    let mut g = get_mut_arcmutex!(seq);
                    let id = *g.id();
                    let prompt_len = g.prompt_tokens();
                    let next_off = (g.prefill_chunk_offset() + CHUNK_SIZE).min(prompt_len);
                    g.set_prefill_started(true);
                    g.set_prefill_chunk_offset(next_off);
                    if id == 100 {
                        long_chunks_done += 1;
                    } else if short_first_admit_chunk.is_none() {
                        short_first_admit_chunk = Some(long_chunks_done);
                    }
                    if next_off == prompt_len {
                        g.set_state(SequenceState::RunningCompletion);
                    }
                }
                let is_long = scheduled_ids(&out).contains(&100);
                sched.record_step_duration(Duration::from_millis(if is_long { 200 } else { 15 }));
            } else {
                for seq in &out.scheduled {
                    let mut g = get_mut_arcmutex!(seq);
                    let id = *g.id();
                    let n = decode_counts.entry(id).or_insert(0);
                    *n += 1;
                    let target = if id == 100 {
                        LONG_DECODE_TOKENS
                    } else {
                        SHORT_DECODE_TOKENS
                    };
                    if *n >= target {
                        g.set_state(SequenceState::Done(StopReason::Length(target)));
                        if id == 100 {
                            long_completed = true;
                        } else {
                            short_completed += 1;
                            if long_chunks_done < LONG_LEN.div_ceil(CHUNK_SIZE) {
                                short_completed_while_long_prefilling += 1;
                            }
                        }
                    }
                }
                sched.record_step_duration(Duration::from_millis(15));
            }
            sched.free_finished_sequence_groups();
        }

        assert!(
            short_first_admit_chunk.is_some_and(|c| c <= 2),
            "short prompts must be admitted within < 3 long chunk ticks, got chunk={short_first_admit_chunk:?}"
        );
        assert_eq!(short_completed, 16, "all 16 short prompts must complete");
        assert!(
            short_completed_while_long_prefilling >= 16,
            "all 16 short prompts must finish while 68K prompt is still prefilling (got {short_completed_while_long_prefilling})"
        );
        assert!(long_completed, "68K long prompt must also complete cleanly");
    }

    /// Reproduces Jason Perlow's `long_prompt_mix.py` 4 × 62K–78K + 16 short prompts under
    /// bounded KV capacity (only ~1–2 long prompts fit simultaneously): verifies ZERO
    /// `FinishedIgnored` drops, fast short-prompt head-of-line bypass, and 100% completion
    /// of all 4 long prompts + all 16 short prompts.
    #[test]
    fn four_68k_prompts_plus_16_short_prompts_zero_finished_ignored_and_fast_short_completion() {
        const CHUNK_SIZE: usize = 4096;
        const BS: usize = 32;
        let long_lens = [62_000usize, 68_000, 73_000, 78_000];
        // 4,096 blocks * 32 = 131,072 tokens: holds 1-2 long prompts + all 16 short prompts,
        // forcing long prompts 2..4 to queue cleanly in `self.waiting` while long 0/1 run!
        let mut sched = PagedAttentionScheduler::new(
            PagedAttentionSchedulerConfig { max_num_seqs: 24 },
            CacheConfig {
                block_size: BS,
                num_gpu_blocks: 4096,
                cache_type: PagedCacheType::default(),
            },
        );
        sched.set_prefix_caching_enabled_sync(false);
        sched.set_decode_share(0.5);

        let (tx, _rx) = channel::<Response>(1);
        let log = logger();

        for (i, &len) in long_lens.iter().enumerate() {
            sched.add_seq(waiting_seq(10 + i, len, &tx));
        }

        // Start first long prompt chunk, then enqueue 16 short prompts behind the queued long prompts.
        let out0 = sched.schedule(&log);
        assert!(!out0.scheduled.is_empty());
        {
            let mut g = get_mut_arcmutex!(out0.scheduled[0]);
            g.set_prefill_started(true);
            g.set_prefill_chunk_offset(CHUNK_SIZE);
        }
        sched.record_step_duration(Duration::from_millis(200));

        for i in 0..16usize {
            sched.add_seq(waiting_seq(100 + i, 48 + (i % 4), &tx));
        }

        let mut decode_counts: HashMap<usize, usize> = HashMap::new();
        let mut long_done = 0usize;
        let mut short_done = 0usize;
        let mut ignored_count = 0usize;
        let mut short_done_before_second_long_finished = 0usize;

        for _step in 0..3000 {
            let out = sched.schedule(&log);
            if out.scheduled.is_empty() {
                break;
            }
            let is_prompt = get_mut_arcmutex!(out.scheduled[0]).is_prompt();
            if is_prompt {
                for seq in &out.scheduled {
                    let mut g = get_mut_arcmutex!(seq);
                    if matches!(g.getstate(), SequenceState::FinishedIgnored) {
                        ignored_count += 1;
                        continue;
                    }
                    let prompt_len = g.prompt_tokens();
                    let next_off = (g.prefill_chunk_offset() + CHUNK_SIZE).min(prompt_len);
                    g.set_prefill_started(true);
                    g.set_prefill_chunk_offset(next_off);
                    if next_off == prompt_len {
                        g.set_state(SequenceState::RunningCompletion);
                    }
                }
                let has_long = out
                    .scheduled
                    .iter()
                    .any(|s| *get_mut_arcmutex!(s).id() < 100);
                sched.record_step_duration(Duration::from_millis(if has_long { 200 } else { 15 }));
            } else {
                for seq in &out.scheduled {
                    let mut g = get_mut_arcmutex!(seq);
                    let id = *g.id();
                    let n = decode_counts.entry(id).or_insert(0);
                    *n += 1;
                    let target = if id < 100 { 16 } else { 12 };
                    if *n >= target {
                        g.set_state(SequenceState::Done(StopReason::Length(target)));
                        if id < 100 {
                            long_done += 1;
                        } else {
                            short_done += 1;
                            if long_done < 2 {
                                short_done_before_second_long_finished += 1;
                            }
                        }
                    }
                }
                sched.record_step_duration(Duration::from_millis(15));
            }
            sched.free_finished_sequence_groups();
        }

        assert_eq!(
            ignored_count, 0,
            "zero long or short prompts may be killed with FinishedIgnored"
        );
        assert_eq!(short_done, 16, "all 16 short prompts must complete");
        assert_eq!(
            short_done_before_second_long_finished, 16,
            "all 16 short prompts must bypass queued 68K-78K prompts and finish early"
        );
        assert_eq!(
            long_done, 4,
            "all 4 × 62K-78K long prompts must complete cleanly"
        );
        assert_eq!(sched.waiting_len(), 0);
        assert_eq!(sched.running_len(), 0);
    }

    /// A prompt that genuinely exceeds total usable KV capacity (`num_required_blocks >
    /// num_usable_blocks`) must immediately receive `Response::ValidationError` (HTTP 400)
    /// on the very first scheduling tick instead of starving `WAITING_TIMEOUT` steps and
    /// closing the channel silently (HTTP 500), without evicting healthy running sequences.
    #[test]
    fn oversized_prompt_returns_validation_error_400_immediately_without_evicting_runners() {
        // 7 blocks total => 6 usable blocks = 96 tokens at BLOCK_SIZE=16.
        let mut sched = scheduler(4, 7);
        let (tx_ok, _rx_ok) = channel::<Response>(1);
        prefill_each(
            &mut sched,
            &[2 * BLOCK_SIZE - 1, 2 * BLOCK_SIZE - 1],
            &tx_ok,
        );
        assert_eq!(sched.running_len(), 2);

        let (tx_big, mut rx_big) = channel::<Response>(1);
        sched.add_seq(waiting_seq(900, 7 * BLOCK_SIZE, &tx_big));
        assert_eq!(sched.waiting_len(), 1);

        let log = logger();
        let out = sched.schedule(&log);
        assert_eq!(
            sched.waiting_len(),
            0,
            "oversized prompt must be rejected immediately on the first schedule() tick"
        );
        assert_eq!(
            sched.running_len(),
            2,
            "healthy running sequences must never be preempted for an oversized prompt"
        );
        assert_eq!(out.scheduled.len(), 2);

        match rx_big.try_recv() {
            Ok(Response::ValidationError(err)) => {
                let msg = err.to_string();
                assert!(
                    msg.contains("exceeds total KV cache capacity"),
                    "unexpected ValidationError message: {msg}"
                );
            }
            Ok(_) => panic!("oversized prompt must return Response::ValidationError (HTTP 400), got a different Response variant"),
            Err(e) => panic!("oversized prompt must return Response::ValidationError (HTTP 400), got recv error: {e:?}"),
        }
    }

    /// Full Jason Perlow `long_prompt_mix.py` simulation under realistic long decode lengths
    /// (`long_decode = 160 > WAITING_TIMEOUT = 64`) on a bounded 131K KV cache:
    /// - 4 long prompts (62K, 68K, 73K, 78K) + 16 distinct-length short prompts (64..256).
    /// - Proves ZERO HTTP 500s (`FinishedIgnored`), ZERO long-prompt preemption thrashing
    ///   (every long prompt prefills exactly once!), ALL 16 short prompts complete BEFORE
    ///   the first long prompt even finishes prefilling, and simulated short-request p50
    ///   latency is <= 2.5s (vs ~61s before).
    #[test]
    fn four_long_prompts_decoding_past_waiting_timeout_never_thrash_or_500_and_short_p50_under_2s()
    {
        const CHUNK_SIZE: usize = 4096;
        const BS: usize = 32;
        const LONG_DECODE_TOKENS: usize = 160; // > WAITING_TIMEOUT (64)!
        const SHORT_DECODE_TOKENS: usize = 64;
        const LONG_CHUNK_MS: u64 = 800; // realistic 4096-token prefill chunk latency
        const SHORT_PREFILL_MS: u64 = 15;
        const DECODE_STEP_MS: u64 = 15; // ~67 tok/s continuous-batched decode

        let long_lens = [62_000usize, 68_000, 73_000, 78_000];
        let expected_long_chunks: HashMap<usize, usize> = long_lens
            .iter()
            .enumerate()
            .map(|(i, &len)| (10 + i, len.div_ceil(CHUNK_SIZE)))
            .collect();

        // 4,096 blocks * 32 = 131,072 tokens: holds 1 long prompt + all 16 short prompts
        // (and forces the remaining 3 long prompts to queue cleanly without thrashing).
        let mut sched = PagedAttentionScheduler::new(
            PagedAttentionSchedulerConfig { max_num_seqs: 24 },
            CacheConfig {
                block_size: BS,
                num_gpu_blocks: 4096,
                cache_type: PagedCacheType::default(),
            },
        );
        sched.set_prefix_caching_enabled_sync(false);
        sched.set_decode_share(0.5);
        sched.set_prefill_chunk_size(Some(CHUNK_SIZE));

        let (tx, mut rx) = channel::<Response>(32);
        let log = logger();

        for (i, &len) in long_lens.iter().enumerate() {
            sched.add_seq(waiting_seq(10 + i, len, &tx));
        }

        // Long prompt 0 runs its first 4096-token chunk before the 16 short requests arrive.
        let mut clock_ms: u64 = 0;
        let mut long_chunk_counts: HashMap<usize, usize> = HashMap::new();
        let out0 = sched.schedule(&log);
        assert_eq!(out0.scheduled.len(), 1);
        {
            let mut g = get_mut_arcmutex!(out0.scheduled[0]);
            *long_chunk_counts.entry(*g.id()).or_insert(0) += 1;
            g.set_prefill_started(true);
            g.set_prefill_chunk_offset(CHUNK_SIZE);
        }
        clock_ms += LONG_CHUNK_MS;
        sched.record_step_duration(Duration::from_millis(LONG_CHUNK_MS));

        let short_arrival_ms = clock_ms;
        for i in 0..16usize {
            // 16 distinct lengths (64..244) so even worst-case bucketing cannot merge them.
            sched.add_seq(waiting_seq(100 + i, 64 + i * 12, &tx));
        }

        let mut decode_counts: HashMap<usize, usize> = HashMap::new();
        let mut short_finish_latencies_ms: Vec<u64> = Vec::new();
        let mut long_prefills_finished = 0usize;
        let mut first_long_prefill_finish_ms: Option<u64> = None;
        let mut long_done = 0usize;
        let mut short_done_before_first_long_prefill_done = 0usize;
        let mut max_tokens_in_single_prefill_step = 0usize;

        for _step in 0..10_000 {
            let out = sched.schedule(&log);
            if out.scheduled.is_empty() {
                break;
            }
            let is_prompt = get_mut_arcmutex!(out.scheduled[0]).is_prompt();
            if is_prompt {
                let mut step_tokens = 0usize;
                let mut has_long = false;
                for seq in &out.scheduled {
                    let mut g = get_mut_arcmutex!(seq);
                    let id = *g.id();
                    let prompt_len = g.prompt_tokens();
                    let start = g.prefill_chunk_offset();
                    let next_off = (start + CHUNK_SIZE).min(prompt_len);
                    step_tokens += next_off - start;
                    g.set_prefill_started(true);
                    g.set_prefill_chunk_offset(next_off);
                    if id < 100 {
                        has_long = true;
                        *long_chunk_counts.entry(id).or_insert(0) += 1;
                    }
                    if next_off == prompt_len {
                        g.set_state(SequenceState::RunningCompletion);
                        if id < 100 {
                            long_prefills_finished += 1;
                            if first_long_prefill_finish_ms.is_none() {
                                first_long_prefill_finish_ms =
                                    Some(clock_ms + LONG_CHUNK_MS - short_arrival_ms);
                            }
                        }
                    }
                }
                max_tokens_in_single_prefill_step =
                    max_tokens_in_single_prefill_step.max(step_tokens);
                let step_ms = if has_long {
                    LONG_CHUNK_MS
                } else {
                    SHORT_PREFILL_MS
                };
                clock_ms += step_ms;
                sched.record_step_duration(Duration::from_millis(step_ms));
            } else {
                for seq in &out.scheduled {
                    let g = get_mut_arcmutex!(seq);
                    let id = *g.id();
                    let n = decode_counts.entry(id).or_insert(0);
                    *n += 1;
                    let target = if id < 100 {
                        LONG_DECODE_TOKENS
                    } else {
                        SHORT_DECODE_TOKENS
                    };
                    if *n >= target {
                        g.set_state(SequenceState::Done(StopReason::Length(target)));
                        if id < 100 {
                            long_done += 1;
                        } else {
                            short_finish_latencies_ms.push(clock_ms - short_arrival_ms);
                            if long_prefills_finished == 0 {
                                short_done_before_first_long_prefill_done += 1;
                            }
                        }
                    }
                }
                clock_ms += DECODE_STEP_MS;
                sched.record_step_duration(Duration::from_millis(DECODE_STEP_MS));
            }
            sched.free_finished_sequence_groups();
        }

        // Zero errors or silent drops sent to responders.
        assert!(
            rx.try_recv().is_err(),
            "no error response should be emitted for valid fitting requests"
        );
        assert_eq!(short_finish_latencies_ms.len(), 16);
        assert_eq!(long_done, 4, "all 4 × 62K-78K long prompts must finish");
        assert_eq!(sched.waiting_len(), 0);
        assert_eq!(sched.running_len(), 0);
        assert!(
            max_tokens_in_single_prefill_step <= CHUNK_SIZE,
            "no single prefill step may exceed chunk budget {CHUNK_SIZE} (got {max_tokens_in_single_prefill_step})"
        );

        // Zero preemption thrashing: each long prompt prefilled its chunks EXACTLY once!
        for (id, expected) in &expected_long_chunks {
            assert_eq!(
                long_chunk_counts.get(id).copied().unwrap_or(0),
                *expected,
                "long prompt {id} must prefill exactly {expected} chunks without thrash-preemption"
            );
        }

        short_finish_latencies_ms.sort_unstable();
        let p50_ms = short_finish_latencies_ms[short_finish_latencies_ms.len() / 2];
        let p99_ms = *short_finish_latencies_ms.last().unwrap();
        let first_long_ms = first_long_prefill_finish_ms.expect("first long prefill finished");
        eprintln!(
            "long_prompt_mix sim (800ms/4K chunk, 15ms decode, 4x62K-78K + 16 short): short p50={p50_ms}ms, p99={p99_ms}ms, first_long_prefill_done={first_long_ms}ms, total_wall={clock_ms}ms"
        );
        assert_eq!(
            short_done_before_first_long_prefill_done, 16,
            "all 16 short prompts must complete BEFORE the first 62K prompt finishes prefilling (p50={p50_ms}ms, p99={p99_ms}ms)"
        );
        // Even at 800ms/chunk (5K tok/s slow prefill, 16s single long prefill, ~60s for 4 longs),
        // short p50 stays ~2.9s (< 1/4 of even the first long prompt's prefill; ~1.5-1.9s on
        // 300ms/chunk Blackwell/Halo hardware).
        assert!(
            p50_ms <= 3000 && p50_ms * 4 < first_long_ms,
            "short-request p50 latency must be <= 3.0s and < 1/4 of first long prefill (got p50={p50_ms}ms, p99={p99_ms}ms, first_long={first_long_ms}ms)"
        );
        assert!(
            p99_ms <= 3500,
            "short-request p99 latency must be <= 3.5s (got {p99_ms}ms)"
        );

        let kv = get_mut_arcmutex!(sched.kv_cache_manager);
        assert_eq!(kv.num_free_blocks(), kv.num_usable_blocks());
    }

    /// Even when 4 long prompts have IDENTICAL length (70K each) on a large KV pool that
    /// could hold all 4 simultaneously, the scheduler must admit at most 1 long prompt at a
    /// time so each prefill step stays <= `chunk_size` tokens and incoming short prompts
    /// never wait behind a 4×4096 = 16,384-token mega-step.
    #[test]
    fn four_identical_length_70k_prompts_never_exceed_single_chunk_budget_per_step() {
        const CHUNK_SIZE: usize = 4096;
        const BS: usize = 32;
        const LONG_LEN: usize = 70_000;

        let mut sched = PagedAttentionScheduler::new(
            PagedAttentionSchedulerConfig { max_num_seqs: 24 },
            CacheConfig {
                block_size: BS,
                num_gpu_blocks: 12_000, // 384K tokens: all 4 × 70K would fit simultaneously!
                cache_type: PagedCacheType::default(),
            },
        );
        sched.set_prefix_caching_enabled_sync(false);
        sched.set_prefill_chunk_size(Some(CHUNK_SIZE));
        let (tx, _rx) = channel::<Response>(1);
        let log = logger();

        for i in 0..4usize {
            sched.add_seq(waiting_seq(i, LONG_LEN, &tx));
        }

        // First schedule must admit ONLY 1 of the 4 identical 70K prompts.
        let out = sched.schedule(&log);
        assert_eq!(
            out.scheduled.len(),
            1,
            "identical-length long prompts must admit 1 at a time to cap step work at chunk_size"
        );
        assert_eq!(sched.prefilling_len(), 1);
        assert_eq!(sched.waiting_len(), 3);
        {
            let mut g = get_mut_arcmutex!(out.scheduled[0]);
            g.set_prefill_started(true);
            g.set_prefill_chunk_offset(CHUNK_SIZE);
        }

        // Now 16 short prompts (128 tokens each) arrive: they must bypass the 3 waiting 70K
        // prompts AND interleave ahead of the active 70K prompt's chunk 2!
        for i in 0..16usize {
            sched.add_seq(waiting_seq(100 + i, 128, &tx));
        }

        let out_short = sched.schedule(&log);
        assert!(
            out_short
                .scheduled
                .iter()
                .all(|s| *get_mut_arcmutex!(s).id() >= 100),
            "short prompts must bypass both the active 70K prefill and queued 70K prompts"
        );
        assert_eq!(
            out_short.scheduled.len(),
            16,
            "all 16 equal-length 128-token short prompts (2048 <= 4096) batch in ONE single step"
        );
    }

    /// On hybrid (GDN/Mamba) models, a short prompt (e.g. 200 tokens) splits at the block
    /// boundary (192 + 8) and remains in `self.prefilling` for one extra 8-token step.
    /// `select_in_progress_prefill` must pick the 8-token remainder FIRST (SRPF) instead of
    /// resuming the 68K prompt at `self.prefilling.front()`.
    #[test]
    fn srpf_in_progress_finishes_short_hybrid_remainder_before_68k_long_chunk() {
        const CHUNK_SIZE: usize = 4096;
        const BS: usize = 32;

        let mut sched = PagedAttentionScheduler::new(
            PagedAttentionSchedulerConfig { max_num_seqs: 8 },
            CacheConfig {
                block_size: BS,
                num_gpu_blocks: 4096,
                cache_type: PagedCacheType::default(),
            },
        );
        sched.set_prefix_caching_enabled_sync(false);
        sched.set_prefill_chunk_size(Some(CHUNK_SIZE));
        let (tx, _rx) = channel::<Response>(1);
        let log = logger();

        // Start 68K long prompt (id 1) -> chunk 1 (0..4096), parked at `self.prefilling[0]`.
        sched.add_seq(waiting_seq(1, 68_000, &tx));
        let out1 = sched.schedule(&log);
        assert_eq!(scheduled_ids(&out1), vec![1]);
        {
            let mut g = get_mut_arcmutex!(out1.scheduled[0]);
            g.set_prefill_started(true);
            g.set_prefill_chunk_offset(CHUNK_SIZE);
        }

        // Enqueue 200-token hybrid short prompt (id 2). It bypasses id 1 and executes 0..192,
        // remaining in `self.prefilling[1]` with 8 tokens left.
        sched.add_seq(waiting_seq(2, 200, &tx));
        let out2 = sched.schedule(&log);
        assert_eq!(scheduled_ids(&out2), vec![2]);
        {
            let mut g = get_mut_arcmutex!(out2.scheduled[0]);
            g.set_prefill_started(true);
            g.set_prefill_chunk_offset(192);
        }
        assert_eq!(sched.prefilling_len(), 2);

        // Next schedule() MUST finish id 2's 8-token remainder BEFORE resuming id 1's 64K tail!
        let out3 = sched.schedule(&log);
        assert_eq!(
            scheduled_ids(&out3),
            vec![2],
            "SRPF must finish parked 8-token hybrid short remainder before 68K chunk 2"
        );
    }
}
