//! The Scheduler uses a KVCacheManager to schedule and automatically batch sequences.
//! The primary method `schedule` returns the batched sequences as inputs.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::{atomic::Ordering, Arc, Mutex},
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
type BucketKey = (usize, bool, usize);

/// Allow sequences to wait for 64 scheduling passes before warning of deprivation.
const WAITING_TIMEOUT: usize = 64;

/// Positions whose KV a sequence that has run a forward holds: all but the last sampled token,
/// which is only written by the next forward. A block is cached only once every slot is written.
fn kv_written(len: usize) -> usize {
    len.saturating_sub(1)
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
}

impl PagedAttentionScheduler {
    pub fn new(config: PagedAttentionSchedulerConfig, cache_config: CacheConfig) -> Self {
        Self {
            waiting: VecDeque::new(),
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
        }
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

    /// Bucket sequences by (length, has_images && is_prompt, token_offset).
    /// Returns the bucket with the shortest sequence length; sequences from other buckets
    /// are preempted (blocks freed, state set to Waiting, added to waiting queue).
    ///
    /// This ensures all sequences in a batch have the same length, which is required for
    /// correct flash attention varlen operation (avoiding soundness issues with padding).
    ///
    /// Also removes preempted sequences from self.running.
    fn bucket_and_preempt_sequences(
        &mut self,
        sequences: VecDeque<Arc<Mutex<Sequence>>>,
    ) -> VecDeque<Arc<Mutex<Sequence>>> {
        if sequences.len() <= 1 {
            return sequences;
        }

        let mut buckets: HashMap<BucketKey, VecDeque<Arc<Mutex<Sequence>>>> = HashMap::new();

        for seq in sequences {
            let seq_guard = get_mut_arcmutex!(seq);
            // Use effective length for prompts so sequences with different
            // prefix cache hits land in separate buckets. The causal offset
            // (seqlen_k - seqlen_q) is only correct when all Qs are the same.
            let effective_len = if seq_guard.is_prompt() {
                seq_guard.len().saturating_sub(seq_guard.prefix_cache_len())
            } else {
                seq_guard.len()
            };
            let key: BucketKey = (
                effective_len,
                seq_guard.images().is_some() && seq_guard.is_prompt(),
                seq_guard.token_offset(),
            );
            drop(seq_guard);

            buckets.entry(key).or_default().push_back(seq);
        }

        if buckets.len() == 1 {
            return buckets.into_values().next().unwrap();
        }

        // Find the bucket with the shortest sequence length
        let min_key = *buckets
            .keys()
            .min_by_key(|(len, _, _)| *len)
            .expect("No sequence buckets");

        let selected = buckets.remove(&min_key).unwrap();

        // Collect IDs of sequences to preempt
        let mut ids_to_preempt = Vec::new();

        // Preempt sequences from other buckets
        for (_, seqs) in buckets {
            for seq in seqs.into_iter().rev() {
                ids_to_preempt.push(*get_mut_arcmutex!(seq).id());
                self._preempt(seq);
            }
        }

        // Remove preempted sequences from self.running
        self.running
            .retain(|seq| !ids_to_preempt.contains(get_mut_arcmutex!(seq).id()));

        selected
    }

    pub fn schedule(&mut self, logger: &IntervalLogger) -> PagedAttentionSchedulerOutput {
        // Reap any finished or errored sequences left in `self.running` (e.g. when a
        // pipeline forward error sets `SequenceState::Error` and `continue`s `'lp` before
        // the end-of-loop cleanup). Without this, the completion loop below would overwrite
        // `SequenceState::Error` back to `RunningCompletion` and retry the failed request
        // indefinitely.
        self.free_finished_sequence_groups();
        // Everything scheduled by the previous call has run its forward since.
        self.admitted.clear();
        let mut scheduled: VecDeque<Arc<Mutex<Sequence>>> = VecDeque::new();
        let mut for_waiting_again: VecDeque<Arc<Mutex<Sequence>>> = VecDeque::new();
        while !self.waiting.is_empty() {
            if self.running.len() >= self.config.max_num_seqs {
                break;
            }

            let mut did_ignore = false;
            // Pop `seq` BEFORE any `_preempt()` call: `_preempt()` pushes the victim onto the
            // front of `self.waiting`, so popping after preemption would pop the just-preempted
            // (Waiting, blockless) victim instead of `seq`!
            let seq = self.waiting.pop_front().unwrap();

            let inputs = {
                let seq_guard = get_mut_arcmutex!(seq);
                HashInputs::of(&seq_guard)
            };
            let seq_id = inputs.id;
            let num_tokens = inputs.tokens.len();

            // Compute block hashes for prefix cache lookup
            self.ensure_block_hashes(&inputs);
            let block_hashes = self
                .seq_block_hashes
                .get(&seq_id)
                .cloned()
                .unwrap_or_default();

            // Look up prefix cache hits
            let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
            let computed = if self.prefix_caching_enabled {
                kv_mgr.get_computed_blocks(&block_hashes, num_tokens)
            } else {
                super::kv_cache_manager::ComputedBlocks {
                    block_ids: Vec::new(),
                    num_computed_tokens: 0,
                }
            };
            let mut num_computed = computed.num_computed_tokens;
            let num_required_blocks = num_tokens.div_ceil(self.block_size);
            let num_usable_blocks = kv_mgr.num_usable_blocks();
            // Try to allocate blocks
            let alloc_result = kv_mgr.allocate_slots(seq_id, num_tokens, &computed.block_ids);
            drop(kv_mgr);

            match alloc_result {
                Some(_) => {
                    // Allocation succeeded
                    if self.prefix_caching_enabled {
                        logger.add_prefix_lookup(num_computed);
                    }
                    // Reset waiting count on successful allocation
                    self.waiting_counts.remove(&seq_id);
                }
                None => {
                    // If we already admitted prompts in this pass, stop here instead of
                    // preempting (which could evict a prompt already placed in `scheduled`).
                    if !scheduled.is_empty() {
                        self.waiting.push_front(seq);
                        break;
                    }

                    // Not enough blocks, check starvation
                    let count = self.waiting_counts.entry(seq_id).or_insert(0);
                    *count += 1;

                    if *count > WAITING_TIMEOUT {
                        if num_required_blocks > num_usable_blocks {
                            warn!(
                                "Sequence {seq_id} with length of {num_tokens} tokens ({num_required_blocks} blocks) \
                                 exceeds total KV cache capacity ({num_usable_blocks} blocks). \
                                 To fix, increase the maximum sequence length for the KV cache, for example with \
                                 `--max-seq-len`/ `max_seq_len` in automatic device mapping parameters.",
                            );
                            get_mut_arcmutex!(seq).set_state(SequenceState::FinishedIgnored);
                            did_ignore = true;
                        } else {
                            // Preempt lowest-priority running sequences until `seq` fits or
                            // no running sequences remain.
                            let mut allocated = false;
                            while let Some(seq_to_preempt) = self.running.pop_back() {
                                self._preempt(seq_to_preempt);

                                let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
                                let retry_computed = if self.prefix_caching_enabled {
                                    kv_mgr.get_computed_blocks(&block_hashes, num_tokens)
                                } else {
                                    super::kv_cache_manager::ComputedBlocks {
                                        block_ids: Vec::new(),
                                        num_computed_tokens: 0,
                                    }
                                };
                                let retry = kv_mgr.allocate_slots(
                                    seq_id,
                                    num_tokens,
                                    &retry_computed.block_ids,
                                );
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
                                warn!(
                                    "Sequence {seq_id} with length of {num_tokens} tokens still exceeds KV cache size \
                                     even after evicting running sequences.",
                                );
                                get_mut_arcmutex!(seq).set_state(SequenceState::FinishedIgnored);
                                did_ignore = true;
                            }
                        }
                    } else {
                        self.waiting.push_front(seq);
                        break;
                    }
                }
            }

            let new_seq_has_images = get_mut_arcmutex!(seq).has_images();
            if !scheduled.is_empty()
                && get_mut_arcmutex!(scheduled[0]).has_images() != new_seq_has_images
            {
                // Free allocated blocks before deferring this image-incompatible sequence
                if !did_ignore {
                    let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
                    kv_mgr.free(seq_id);
                    drop(kv_mgr);
                }
                for_waiting_again.push_back(seq);
                continue;
            }

            if !did_ignore {
                get_mut_arcmutex!(seq).set_state(SequenceState::RunningPrompt);
                // Set prefix cache len so the pipeline knows to skip cached tokens
                get_mut_arcmutex!(seq).set_prefix_cache_len(num_computed);
            }

            if did_ignore {
                // Sequence is terminal (FinishedIgnored), do NOT add to running queue.
                // Clean up associated state and free any allocated blocks.
                self.waiting_counts.remove(&seq_id);
                self.seq_block_hashes.remove(&seq_id);
                let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
                kv_mgr.free(seq_id);
                drop(kv_mgr);
                continue;
            }
            self.admitted.insert(seq_id);
            self.running.push_back(seq.clone());
            scheduled.push_back(seq);
        }
        self.waiting.extend(for_waiting_again);

        if !scheduled.is_empty() {
            // Bucket scheduled prompts by sequence length to ensure all sequences in a batch
            // have the same length (required for correct flash attention varlen operation).
            let scheduled = self.bucket_and_preempt_sequences(scheduled);

            // Rebuild num_cached_tokens from the bucketed sequences.
            // prefix_cache_len was set per-sequence above, so this stays aligned
            // even after bucketing removes sequences from non-contiguous positions.
            let num_cached_tokens: Vec<usize> = scheduled
                .iter()
                .map(|seq| get_mut_arcmutex!(seq).prefix_cache_len())
                .collect();

            logger.set_num_running(self.running.len());
            logger.set_num_waiting(self.waiting.len());

            return PagedAttentionSchedulerOutput {
                scheduled: scheduled.into_iter().collect(),
                num_cached_tokens,
            };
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
                if !self.running.is_empty() {
                    let seq_to_preempt = self.running.pop_back().unwrap();
                    self._preempt(seq_to_preempt);
                } else {
                    self._preempt(seq.clone());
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

        if TERMINATE_ALL_NEXT_STEP.load(Ordering::SeqCst) {
            self.running.iter().for_each(|seq| {
                get_mut_arcmutex!(seq).set_state(SequenceState::Done(StopReason::Canceled))
            });
            TERMINATE_ALL_NEXT_STEP.store(false, Ordering::SeqCst);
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

        logger.set_num_running(self.running.len());
        logger.set_num_waiting(self.waiting.len());

        PagedAttentionSchedulerOutput {
            scheduled: self.running.clone().into_iter().collect(),
            num_cached_tokens: Vec::new(), // No prefix cache for completion
        }
    }

    pub fn free_finished_sequence_groups(&mut self) {
        // Collect finished sequence info before modifying self.running. Only a sequence that
        // finished normally (`Done`) is known to have written its KV; an errored, aborted or
        // ignored one may hold blocks no forward ever filled.
        let mut finished: Vec<(HashInputs, bool)> = Vec::new();
        for seq in self.running.iter() {
            let seq_guard = get_mut_arcmutex!(seq);
            if seq_guard.is_finished_paged_attn() {
                let done = matches!(seq_guard.getstate(), SequenceState::Done(_));
                finished.push((HashInputs::of(&seq_guard), done));
            }
        }

        // Remove finished sequences from running
        self.running
            .retain(|seq| !get_mut_arcmutex!(seq).is_finished_paged_attn());

        // Cache and free blocks for finished sequences
        if self.prefix_caching_enabled {
            for (inputs, done) in &finished {
                if !done {
                    continue;
                }
                self.ensure_block_hashes(inputs);
                let block_hashes = self
                    .seq_block_hashes
                    .get(&inputs.id)
                    .cloned()
                    .unwrap_or_default();
                let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
                kv_mgr.cache_blocks(inputs.id, &block_hashes, kv_written(inputs.tokens.len()));
                drop(kv_mgr);
            }
        }

        let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
        for (inputs, _) in finished {
            kv_mgr.free(inputs.id);
            self.seq_block_hashes.remove(&inputs.id);
            self.waiting_counts.remove(&inputs.id);
            self.admitted.remove(&inputs.id);
        }
    }
}

impl PagedAttentionScheduler {
    fn _preempt(&mut self, seq: Arc<Mutex<Sequence>>) {
        let mut seq_guard = get_mut_arcmutex!(seq);
        // Don't resurrect sequences that are already in a terminal state
        if seq_guard.is_finished_paged_attn() {
            return;
        }
        seq_guard.set_state(SequenceState::Waiting);
        seq_guard.set_prefix_cache_len(0);
        seq_guard.clear_staged_speculative_tokens();
        let inputs = HashInputs::of(&seq_guard);
        let seq_id = inputs.id;
        drop(seq_guard);

        // Ensure block hashes are up-to-date before freeing
        self.ensure_block_hashes(&inputs);
        let block_hashes = self
            .seq_block_hashes
            .get(&seq_id)
            .cloned()
            .unwrap_or_default();

        // A sequence admitted this pass never ran its forward, so only its prefix hits (already
        // cached) hold KV. Cache what is written and free; cached blocks stay for LRU reuse.
        let written = if self.admitted.remove(&seq_id) {
            0
        } else {
            kv_written(inputs.tokens.len())
        };
        let mut kv_mgr = get_mut_arcmutex!(self.kv_cache_manager);
        if self.prefix_caching_enabled {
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
        self.running.len()
    }
    fn running_seq_ids(&self) -> Vec<usize> {
        self.running
            .iter()
            .map(|seq| *get_mut_arcmutex!(seq).id())
            .collect()
    }
    fn oldest_running(&self) -> Option<u64> {
        self.running
            .iter()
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
            .filter(|seq| get_mut_arcmutex!(seq).is_finished_paged_attn())
            .filter_map(|seq| get_mut_arcmutex!(seq).recurrent_state_idx())
            .collect()
    }
    fn kv_cache_manager(&self) -> Option<Arc<tokio::sync::Mutex<KVCacheManager>>> {
        Some(self.kv_cache_manager.clone())
    }
    fn set_prefix_caching_enabled(&mut self, enabled: bool) {
        self.set_prefix_caching_enabled_sync(enabled);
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
            let seq = sched.running.front().unwrap().clone();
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
}
