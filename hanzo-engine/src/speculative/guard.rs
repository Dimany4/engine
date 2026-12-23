//! Per-sequence adaptive speculative regression guard.
//!
//! Tracks rolling verified acceptance per proposer path and temporarily cools
//! down speculation when acceptance drops below breakeven, then probes one step
//! after cooldown so shifting from chat back to code edits recovers automatically.

use ahash::AHashMap;

#[derive(Clone, Copy, Debug, Default)]
struct SeqGuardState {
    prev_proposed: usize,
    prev_accepted: usize,
    armed: bool,
    has_sample: bool,
    ewma_accepted: f32,
    ewma_accept_rate: f32,
    adaptive_gamma: usize,
    low_streak: u32,
    backoff_shift: u32,
    cooldown_left: u32,
    // Wall-clock net-throughput tracking (ms per committed token).
    last_step_at: Option<std::time::Instant>,
    plain_samples: u32,
    plain_warmup_seen: bool,
    spec_samples: u32,
    ewma_plain_ms_per_tok: f64,
    ewma_spec_ms_per_tok: f64,
    slow_streak: u32,
    last_stand_down_reason: Option<&'static str>,
}

const MAX_BACKOFF_SHIFT: u32 = 4;
pub(crate) const LATENCY_BATCH_MAX: usize = 4;
/// Minimum wall-clock step time (ms) to count as a real inference forward (filters out
/// microsecond synthetic unit tests that do not execute GPU forwards).
const MIN_REAL_STEP_MS: f64 = 0.5;
/// Require speculative decoding to beat plain decode by at least 2% wall-clock ms/token
/// before staying active.
const NET_SPEEDUP_RATIO: f64 = 0.98;

fn throughput_guard_disabled() -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DISABLED.get_or_init(|| {
        std::env::var("HANZO_SPEC_DISABLE_THROUGHPUT_GUARD")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Bounded cooldown regression guard keyed by `seq_id`.
#[derive(Clone, Debug)]
pub struct AdaptiveSpeculativeGuard {
    min_accepted: f32,
    max_low_streak: u32,
    cooldown_steps: u32,
    seqs: AHashMap<usize, SeqGuardState>,
    carry_across_seqs: bool,
    carried_backoff_shift: u32,
    carried_cooldown_left: u32,
    carried_plain_ms_per_tok: f64,
    carried_plain_samples: u32,
    carried_reason: Option<&'static str>,
}

impl AdaptiveSpeculativeGuard {
    pub fn new(min_accepted: f32, max_low_streak: u32, cooldown_steps: u32) -> Self {
        Self {
            min_accepted,
            max_low_streak: max_low_streak.max(1),
            cooldown_steps: cooldown_steps.max(1),
            seqs: AHashMap::new(),
            carry_across_seqs: false,
            carried_backoff_shift: 0,
            carried_cooldown_left: 0,
            carried_plain_ms_per_tok: 0.0,
            carried_plain_samples: 0,
            carried_reason: None,
        }
    }

    /// Share backoff and remaining cooldown across sequential requests (e.g. multi-turn
    /// conversations where each turn receives a fresh sequence id).
    pub fn with_cross_seq_carry(mut self, carry: bool) -> Self {
        self.carry_across_seqs = carry;
        self
    }

    fn ensure_seq(&mut self, seq_id: usize) -> &mut SeqGuardState {
        if !self.seqs.contains_key(&seq_id) {
            let mut st = SeqGuardState::default();
            if self.carry_across_seqs {
                st.backoff_shift = self.carried_backoff_shift;
                st.cooldown_left = self.carried_cooldown_left;
                st.ewma_plain_ms_per_tok = self.carried_plain_ms_per_tok;
                st.plain_samples = self.carried_plain_samples;
                st.last_stand_down_reason = self.carried_reason;
            }
            self.seqs.insert(seq_id, st);
        }
        self.seqs.get_mut(&seq_id).expect("inserted above")
    }

    fn sync_carried(&mut self) {
        if !self.carry_across_seqs || self.seqs.is_empty() {
            return;
        }
        self.carried_cooldown_left = self
            .seqs
            .values()
            .map(|s| s.cooldown_left)
            .min()
            .unwrap_or(0);
        self.carried_backoff_shift = self
            .seqs
            .values()
            .map(|s| s.backoff_shift)
            .min()
            .unwrap_or(0);
        if let Some(best) = self
            .seqs
            .values()
            .filter(|s| s.plain_samples > 0 && s.ewma_plain_ms_per_tok > 0.0)
            .max_by_key(|s| s.plain_samples)
        {
            self.carried_plain_ms_per_tok = best.ewma_plain_ms_per_tok;
            self.carried_plain_samples = best.plain_samples;
        }
        if let Some(reason) = self.seqs.values().find_map(|s| s.last_stand_down_reason) {
            self.carried_reason = Some(reason);
        }
    }

    /// Observe `current_counts = (total_draft_toks, total_draft_accepted)` for `seq_id` and
    /// update EWMA acceptance / cooldown state without ticking an active cooldown counter.
    /// Calling this repeatedly in the same round before `mark_proposed` is idempotent.
    pub fn observe(&mut self, seq_id: usize, current_counts: (usize, usize)) {
        self.observe_with_elapsed(seq_id, current_counts, None);
    }

    /// Same as [`Self::observe`], also incorporating the measured wall-clock duration (`elapsed_ms`)
    /// since the previous step so speculation stands down (`slower_than_plain_probe`) whenever its
    /// ms/committed-token is worse than plain decode, even when acceptance is positive.
    pub fn observe_with_elapsed(
        &mut self,
        seq_id: usize,
        current_counts: (usize, usize),
        elapsed_ms: Option<f64>,
    ) {
        let min_accepted = self.min_accepted;
        let max_low_streak = self.max_low_streak;
        let cooldown_steps = self.cooldown_steps;
        let use_tp_guard = !throughput_guard_disabled();
        let st = self.ensure_seq(seq_id);
        let delta_prop = current_counts.0.saturating_sub(st.prev_proposed);
        let delta_acc = current_counts.1.saturating_sub(st.prev_accepted);
        st.prev_proposed = current_counts.0;
        st.prev_accepted = current_counts.1;

        let valid_elapsed = elapsed_ms.filter(|&ms| ms.is_finite() && ms >= MIN_REAL_STEP_MS);

        if st.armed && delta_prop > 0 {
            st.plain_warmup_seen = false;
            let acc_f = f32::from(u16::try_from(delta_acc).unwrap_or(u16::MAX));
            let rate = (delta_acc as f32 / delta_prop as f32).clamp(0.0, 1.0);
            if !st.has_sample {
                st.ewma_accepted = acc_f;
                st.ewma_accept_rate = rate;
                st.has_sample = true;
            } else {
                st.ewma_accepted = 0.5 * st.ewma_accepted + 0.5 * acc_f;
                st.ewma_accept_rate = 0.5 * st.ewma_accept_rate + 0.5 * rate;
            }
            if let Some(ms) = valid_elapsed {
                let committed = (1 + delta_acc) as f64;
                let spec_ms_per_tok = ms / committed;
                if st.spec_samples == 0 {
                    st.ewma_spec_ms_per_tok = spec_ms_per_tok;
                } else {
                    st.ewma_spec_ms_per_tok = 0.5 * st.ewma_spec_ms_per_tok + 0.5 * spec_ms_per_tok;
                }
                st.spec_samples = st.spec_samples.saturating_add(1);
            }

            let mut trigger_reason: Option<&'static str> = None;

            if acc_f < min_accepted && st.ewma_accepted < min_accepted {
                st.low_streak = st.low_streak.saturating_add(1);
                let trigger_streak = if st.backoff_shift > 0 {
                    1
                } else {
                    max_low_streak
                };
                if st.low_streak >= trigger_streak {
                    trigger_reason = Some("adaptive_guard_cooldown");
                }
            } else {
                st.low_streak = 0;
            }

            // Wall-clock net-throughput check: if we have not yet measured plain decode latency
            // on this hardware, schedule a 2-step plain calibration window after 2 real spec rounds.
            if use_tp_guard && trigger_reason.is_none() && valid_elapsed.is_some() {
                if st.plain_samples == 0 && st.spec_samples == 2 && st.cooldown_left == 0 {
                    // Three plain steps: step 0 settles / captures CUDA decode graph (skipped so
                    // graph-capture latency cannot poison the baseline); steps 1 & 2 measure true
                    // steady-state plain decode latency before re-arming capture for the next probe.
                    st.cooldown_left = 3;
                    st.last_stand_down_reason = Some("plain_baseline_calibration");
                } else if st.plain_samples > 0 && st.spec_samples >= 2 {
                    if st.ewma_spec_ms_per_tok > st.ewma_plain_ms_per_tok * NET_SPEEDUP_RATIO {
                        st.slow_streak = st.slow_streak.saturating_add(1);
                        let trigger_streak = if st.backoff_shift > 0 { 1 } else { 2 };
                        if st.slow_streak >= trigger_streak {
                            trigger_reason = Some("slower_than_plain_probe");
                        }
                    } else {
                        st.slow_streak = 0;
                        if st.low_streak == 0 {
                            st.backoff_shift = 0;
                        }
                    }
                } else if st.low_streak == 0 {
                    st.backoff_shift = 0;
                }
            } else if trigger_reason.is_none() && st.low_streak == 0 {
                st.backoff_shift = 0;
            }

            if let Some(reason) = trigger_reason {
                let shift = st.backoff_shift.min(MAX_BACKOFF_SHIFT);
                st.cooldown_left = cooldown_steps.saturating_mul(1u32 << shift);
                st.backoff_shift = st.backoff_shift.saturating_add(1).min(MAX_BACKOFF_SHIFT);
                st.low_streak = 0;
                st.slow_streak = 0;
                st.last_stand_down_reason = Some(reason);
            }
        } else if !st.armed && delta_prop == 0 {
            // Plain 1-token decode step: skip step 0 right after speculation (while capture settles
            // and the CUDA/ROCm decode graph captures) so one-off capture spikes never poison the
            // steady-state plain baseline ms/token.
            if !st.plain_warmup_seen {
                st.plain_warmup_seen = true;
            } else if let Some(ms) = valid_elapsed {
                if st.plain_samples == 0 {
                    st.ewma_plain_ms_per_tok = ms;
                } else {
                    st.ewma_plain_ms_per_tok = 0.7 * st.ewma_plain_ms_per_tok + 0.3 * ms;
                }
                st.plain_samples = st.plain_samples.saturating_add(1);
            }
        }
        st.armed = false;
        self.sync_carried();
    }

    /// Return `true` if `seq_id` is allowed to speculate this step; otherwise consume one
    /// cooldown step, record a guard skip, and return `false`.
    pub fn check_or_tick_cooldown(&mut self, seq_id: usize) -> bool {
        let st = self.ensure_seq(seq_id);
        let allowed = if st.cooldown_left > 0 {
            st.cooldown_left -= 1;
            crate::speculative::stats::record_guard_skip();
            false
        } else {
            true
        };
        self.sync_carried();
        allowed
    }

    /// Stand-down reason tag recorded for `seq_id` when in cooldown.
    pub fn stand_down_reason(&self, seq_id: usize) -> &'static str {
        self.seqs
            .get(&seq_id)
            .and_then(|s| s.last_stand_down_reason)
            .or(self.carried_reason)
            .unwrap_or("adaptive_guard_cooldown")
    }

    /// Whether `seq_id` still has cooldown steps remaining before its next probe.
    pub fn in_cooldown(&self, seq_id: usize) -> bool {
        self.seqs
            .get(&seq_id)
            .map(|s| s.cooldown_left > 0)
            .unwrap_or(self.carry_across_seqs && self.carried_cooldown_left > 0)
    }

    /// Whether every live sequence (or carried session state when idle) is currently in
    /// cooldown, allowing target forwards to skip hidden capture and keep decode graphs enabled.
    pub fn global_in_cooldown(&self) -> bool {
        if self.seqs.is_empty() {
            self.carry_across_seqs && self.carried_cooldown_left > 0
        } else {
            self.seqs.values().all(|s| s.cooldown_left > 0)
        }
    }

    /// Observe `current_counts = (total_draft_toks, total_draft_accepted)` for
    /// `seq_id` and return whether the guarded proposer path should run this step.
    pub fn allow(&mut self, seq_id: usize, current_counts: (usize, usize)) -> bool {
        self.observe(seq_id, current_counts);
        self.check_or_tick_cooldown(seq_id)
    }

    /// Arm outcome tracking for `seq_id` when the guarded path actually emits
    /// speculative tokens on this step.
    pub fn mark_proposed(&mut self, seq_id: usize) {
        let st = self.ensure_seq(seq_id);
        st.armed = true;
    }

    /// Drop state for sequences no longer active in the scheduler.
    /// Compute and update an adaptive speculative draft length (`gamma`) for `seq_id` bounded by
    /// `[min_gamma, max_gamma]` based on its rolling acceptance rate:
    /// - High acceptance (`>= 0.75`, e.g. copy-heavy edits): ramps `gamma` up (`+2`, up to `max_gamma`).
    /// - Low acceptance (`< 0.40`, e.g. creative writing): shrinks `gamma` (`gamma / 2`, down to `min_gamma`).
    /// - Moderate acceptance (`0.40..0.75`): holds steady.
    pub fn adaptive_gamma(
        &mut self,
        seq_id: usize,
        min_gamma: usize,
        base_gamma: usize,
        max_gamma: usize,
    ) -> usize {
        let lo = min_gamma.max(1);
        let hi = max_gamma.max(lo);
        let init = base_gamma.clamp(lo, hi);
        let st = self.ensure_seq(seq_id);
        if st.adaptive_gamma == 0 {
            st.adaptive_gamma = init;
        }
        if st.has_sample {
            if st.ewma_accept_rate >= 0.75 {
                st.adaptive_gamma = st.adaptive_gamma.saturating_add(2).min(hi);
            } else if st.ewma_accept_rate < 0.40 {
                st.adaptive_gamma = (st.adaptive_gamma / 2).max(lo);
            }
        }
        st.adaptive_gamma
    }

    pub fn retain_seqs(&mut self, live: &[usize]) {
        self.sync_carried();
        self.seqs.retain(|id, _| live.contains(id));
    }
}

/// Self-guarding wrapper around a neural speculative proposer (e.g. an MTP head).
///
/// Tracks accepted draft tokens and wall-clock ms/token via [`AdaptiveSpeculativeGuard`] and stands
/// down during exponentially backed-off cooldown windows when acceptance falls below threshold or
/// speculative decoding is net-slower than plain decode. While in cooldown,
/// `SpeculativeProposer::needs_target_hiddens` returns `false` so target decode forwards skip
/// hidden capture / MTP KV writes and re-enter CUDA/ROCm/Vulkan decode graphs.
pub struct GuardedDraft {
    inner: Box<dyn super::proposer::SpeculativeProposer + Send + Sync>,
    guard: AdaptiveSpeculativeGuard,
}

impl GuardedDraft {
    /// Wrap `inner` with the default neural MTP guard: require EWMA >= `1.2` accepted tokens
    /// per round and measured net wall-clock speedup over plain decode, enter `16`-step cooldown
    /// (exponential backoff up to `256` steps) on regression, and carry cooldown policy across
    /// sequential turns.
    pub fn new(inner: Box<dyn super::proposer::SpeculativeProposer + Send + Sync>) -> Self {
        Self::with_guard(
            inner,
            AdaptiveSpeculativeGuard::new(1.2, 2, 16).with_cross_seq_carry(true),
        )
    }

    /// Wrap `inner` with a caller-supplied [`AdaptiveSpeculativeGuard`].
    pub fn with_guard(
        inner: Box<dyn super::proposer::SpeculativeProposer + Send + Sync>,
        guard: AdaptiveSpeculativeGuard,
    ) -> Self {
        Self { inner, guard }
    }

    pub fn in_cooldown(&self) -> bool {
        self.guard.global_in_cooldown()
    }
}

impl super::proposer::SpeculativeProposer for GuardedDraft {
    fn proposal_len(&self) -> usize {
        self.inner.proposal_len()
    }

    fn needs_target_hiddens(&self) -> bool {
        !self.guard.global_in_cooldown() && self.inner.needs_target_hiddens()
    }

    fn observe_outcomes(&mut self, seq_ids: &[usize], sequences: &[&crate::sequence::Sequence]) {
        let now = std::time::Instant::now();
        for (&seq_id, seq) in seq_ids.iter().zip(sequences.iter()) {
            let elapsed_ms = self
                .guard
                .ensure_seq(seq_id)
                .last_step_at
                .replace(now)
                .map(|prev| now.saturating_duration_since(prev).as_secs_f64() * 1e3);
            self.guard
                .observe_with_elapsed(seq_id, seq.draft_counts(), elapsed_ms);
        }
        self.inner.observe_outcomes(seq_ids, sequences);
    }

    fn propose(
        &mut self,
        ctx: super::proposer::SpeculativeProposeBatchCtx<'_>,
        target_embedder: Option<&super::proposer::TargetTokenEmbedder<'_>>,
    ) -> hanzo_ml::Result<super::proposer::SpeculativeProposalBatch> {
        self.observe_outcomes(ctx.seq_ids, ctx.sequences);
        if ctx.sampled_tokens.len() > LATENCY_BATCH_MAX {
            return Ok(super::proposer::SpeculativeProposalBatch::new(vec![
                super::proposer::SpeculativeProposal::new(Vec::new());
                ctx.sampled_tokens.len()
            ]));
        }
        let mut cooled = false;
        for (&seq_id, seq) in ctx.seq_ids.iter().zip(ctx.sequences.iter()) {
            if !self.guard.check_or_tick_cooldown(seq_id) {
                seq.record_speculative_stand_down(self.guard.stand_down_reason(seq_id));
                cooled = true;
            }
        }
        if cooled {
            return Ok(super::proposer::SpeculativeProposalBatch::new(vec![
                super::proposer::SpeculativeProposal::new(Vec::new());
                ctx.sampled_tokens.len()
            ]));
        }
        if self.inner.needs_target_hiddens()
            && ctx.target_hiddens.is_none()
            && ctx.target_hidden_layers.is_none()
        {
            return Ok(super::proposer::SpeculativeProposalBatch::new(vec![
                super::proposer::SpeculativeProposal::new(Vec::new());
                ctx.sampled_tokens.len()
            ]));
        }
        let seq_ids = ctx.seq_ids.to_vec();
        let batch = self.inner.propose(ctx, target_embedder)?;
        for (seq_id, proposal) in seq_ids.into_iter().zip(&batch.proposals) {
            if !proposal.is_empty() {
                self.guard.mark_proposed(seq_id);
            }
        }
        Ok(batch)
    }

    fn retain_seqs(&mut self, live: &[usize]) {
        self.guard.retain_seqs(live);
        self.inner.retain_seqs(live);
    }

    fn is_paused_for_seq(&self, seq_id: Option<usize>) -> bool {
        let guard_paused = seq_id.map_or_else(
            || self.guard.global_in_cooldown(),
            |id| self.guard.in_cooldown(id),
        );
        guard_paused || self.inner.is_paused_for_seq(seq_id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sequence::test_sequence;
    use crate::speculative::proposer::{
        SpeculativeProposal, SpeculativeProposalBatch, SpeculativeProposeBatchCtx,
        SpeculativeProposer, TargetTokenEmbedder,
    };
    use crate::speculative::SpeculativeKvCache;
    use rand::SeedableRng;
    use rand_isaac::Isaac64Rng;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    };

    struct CountingMtp {
        calls: Arc<AtomicUsize>,
    }

    impl SpeculativeProposer for CountingMtp {
        fn proposal_len(&self) -> usize {
            2
        }

        fn propose(
            &mut self,
            ctx: SpeculativeProposeBatchCtx<'_>,
            _target_embedder: Option<&TargetTokenEmbedder<'_>>,
        ) -> hanzo_ml::Result<SpeculativeProposalBatch> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(SpeculativeProposalBatch::new(
                ctx.seq_ids
                    .iter()
                    .map(|_| SpeculativeProposal::new(vec![10, 11]))
                    .collect(),
            ))
        }
    }

    #[test]
    fn guarded_draft_cools_down_and_reenables_decode_graphs() -> hanzo_ml::Result<()> {
        let calls = Arc::new(AtomicUsize::new(0));
        let mut draft = GuardedDraft::with_guard(
            Box::new(CountingMtp {
                calls: Arc::clone(&calls),
            }),
            AdaptiveSpeculativeGuard::new(1.2, 2, 4).with_cross_seq_carry(true),
        );

        let seq = test_sequence(vec![1, 2, 3, 4], None);
        let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(0)));
        let dummy_hidden =
            hanzo_ml::Tensor::zeros((1, 4), hanzo_ml::DType::F32, &hanzo_ml::Device::Cpu)?;
        let run_with_hidden =
            |draft: &mut GuardedDraft,
             seq: &crate::sequence::Sequence,
             id: usize,
             target_hiddens: Option<hanzo_ml::Tensor>| {
                let seq_ids = [id];
                let sampled = [*seq.get_toks().last().unwrap()];
                let base_lens = [seq.get_toks().len() - 1];
                let seqs = [seq];
                let ctx = SpeculativeProposeBatchCtx {
                    sampled_tokens: &sampled,
                    sampled_tokens_emitted: true,
                    seq_ids: &seq_ids,
                    base_lens: &base_lens,
                    sequences: &seqs,
                    cache: SpeculativeKvCache::Normal,
                    target_hiddens,
                    target_hidden_layers: None,
                    rng: Arc::clone(&rng),
                };
                draft.propose(ctx, None)
            };
        let run_round = |draft: &mut GuardedDraft, seq: &crate::sequence::Sequence, id: usize| {
            run_with_hidden(draft, seq, id, Some(dummy_hidden.clone()))
        };

        // Missing target hiddens stands down safely without calling the inner MTP head.
        let p_no_hid = run_with_hidden(&mut draft, &seq, 1, None)?;
        assert!(p_no_hid.proposals[0].tokens.is_empty());
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        assert!(draft.needs_target_hiddens());
        let p0 = run_round(&mut draft, &seq, 1)?;
        assert_eq!(p0.proposals[0].tokens, vec![10, 11]);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        // Simulate 0 accepted tokens from round 0.
        seq.record_drafts(2, 0);

        let p1 = run_round(&mut draft, &seq, 1)?;
        assert_eq!(p1.proposals[0].tokens, vec![10, 11]);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        // Second consecutive low-yield round triggers cooldown.
        seq.record_drafts(2, 0);

        // Step 2: enters 4-step cooldown (ticks 4 -> 3), returns empty, re-enables graphs!
        let p2 = run_round(&mut draft, &seq, 1)?;
        assert!(p2.proposals[0].tokens.is_empty());
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert!(
            !draft.needs_target_hiddens(),
            "cooldown should suspend target hidden capture so decode graphs re-enable"
        );

        // Steps 3 & 4 stay in cooldown (ticks 3 -> 2 -> 1).
        for _ in 0..2 {
            let p = run_round(&mut draft, &seq, 1)?;
            assert!(p.proposals[0].tokens.is_empty());
            assert!(!draft.needs_target_hiddens());
        }

        // Across turns: if seq 1 finishes mid-cooldown and seq 2 starts, cooldown carries over.
        draft.retain_seqs(&[]);
        assert!(!draft.needs_target_hiddens());

        // Step 5 (final cooldown tick 1 -> 0): skips propose on this step, AND clears
        // global_in_cooldown so the target forward on this step captures hiddens for next step!
        let seq2 = test_sequence(vec![5, 6, 7], None);
        let p5 = run_round(&mut draft, &seq2, 2)?;
        assert!(p5.proposals[0].tokens.is_empty());
        assert!(
            draft.needs_target_hiddens(),
            "final cooldown tick must re-arm hidden capture before the next probe"
        );

        // Step 6: probe runs inner draft again.
        let p6 = run_round(&mut draft, &seq2, 2)?;
        assert_eq!(p6.proposals[0].tokens, vec![10, 11]);
        assert_eq!(calls.load(Ordering::Relaxed), 3);
        Ok(())
    }

    #[test]
    fn guard_stands_down_when_positive_acceptance_is_net_slower() {
        let mut guard = AdaptiveSpeculativeGuard::new(1.2, 2, 16);
        // Simulate 2 rounds with 2/2 accepted (positive acceptance!) taking 120ms/round = 40ms/tok.
        guard.mark_proposed(1);
        guard.observe_with_elapsed(1, (2, 2), Some(120.0));
        assert!(guard.check_or_tick_cooldown(1));
        guard.mark_proposed(1);
        guard.observe_with_elapsed(1, (4, 4), Some(120.0));
        // Schedules 3-step plain baseline calibration window (1 warmup/graph-capture + 2 steady).
        assert!(!guard.check_or_tick_cooldown(1));
        assert_eq!(guard.stand_down_reason(1), "plain_baseline_calibration");
        // Plain step 0 (graph-capture spike 250ms) is ignored; steps 1 & 2 measure 23.5 ms/tok.
        guard.observe_with_elapsed(1, (4, 4), Some(250.0));
        assert!(!guard.check_or_tick_cooldown(1));
        guard.observe_with_elapsed(1, (4, 4), Some(23.5));
        assert!(!guard.check_or_tick_cooldown(1));
        guard.observe_with_elapsed(1, (4, 4), Some(23.5));
        assert!(guard.check_or_tick_cooldown(1));

        // Next 2 speculative rounds still accept 2/2, still take 120ms (40ms/tok > 23.5ms/tok).
        guard.mark_proposed(1);
        guard.observe_with_elapsed(1, (6, 6), Some(120.0));
        assert!(guard.check_or_tick_cooldown(1));
        guard.mark_proposed(1);
        guard.observe_with_elapsed(1, (8, 8), Some(120.0));
        assert!(
            guard.in_cooldown(1),
            "positive acceptance that is net slower than steady-state plain decode must enter cooldown even after a 250ms graph-capture spike"
        );
        assert_eq!(guard.stand_down_reason(1), "slower_than_plain_probe");
        assert!(guard.global_in_cooldown());
    }

    #[test]
    fn adaptive_gamma_ramps_on_copy_heavy_and_shrinks_on_low_accept() {
        let mut guard = AdaptiveSpeculativeGuard::new(0.25, 4, 8);
        assert_eq!(guard.adaptive_gamma(7, 2, 4, 12), 4);
        // Copy-heavy edit: 4/4 accepted (100% rate >= 0.75) -> ramp +2 each round up to max=12.
        guard.mark_proposed(7);
        guard.observe(7, (4, 4));
        assert_eq!(guard.adaptive_gamma(7, 2, 4, 12), 6);
        guard.mark_proposed(7);
        guard.observe(7, (10, 10));
        assert_eq!(guard.adaptive_gamma(7, 2, 4, 12), 8);
        // Shift to high-entropy writing: 0/8 accepted -> EWMA rate drops, shrinks toward min=2.
        guard.mark_proposed(7);
        guard.observe(7, (18, 10));
        guard.mark_proposed(7);
        guard.observe(7, (26, 10));
        let shrunk = guard.adaptive_gamma(7, 2, 4, 12);
        assert!(shrunk < 8 && shrunk >= 2, "expected shrink in [2,8), got {shrunk}");
    }
}
