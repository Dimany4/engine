//! Per-scheduler feedback controller. No prompts, synthetic probes or device IDs.
use std::time::Duration;

pub(super) struct PrefillTuner {
    target: Duration,
    budget: usize,
}

impl PrefillTuner {
    pub(super) fn from_env() -> Self {
        let ms = std::env::var("HANZO_PREFILL_TARGET_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(500);
        Self::new(ms)
    }

    fn new(ms: u64) -> Self {
        Self {
            target: Duration::from_millis(ms),
            budget: 128,
        }
    }

    pub(super) fn budget(&self, contended: bool) -> Option<usize> {
        (contended && !self.target.is_zero()).then_some(self.budget)
    }

    pub(super) fn observe(&mut self, tokens: usize, elapsed: Duration) {
        if tokens == 0 || self.target.is_zero() || elapsed.is_zero() {
            return;
        }
        // React immediately to overruns. Increase by at most 25% on a full
        // round with headroom. Short tails cannot inflate the next budget.
        let old = self.budget;
        if elapsed > self.target {
            let estimate =
                (tokens as u128).saturating_mul(self.target.as_nanos()) / elapsed.as_nanos();
            self.budget = estimate.clamp(1, old as u128) as usize;
        } else if elapsed <= self.target.mul_f64(0.75) && tokens >= old {
            self.budget = (old + (old / 4).max(1)).min(4096);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slows_recovers_and_ignores_partial_rounds() {
        let mut t = PrefillTuner::new(500);
        assert_eq!(t.budget(false), None);
        t.observe(128, Duration::from_millis(2000));
        assert_eq!(t.budget(true), Some(32));
        t.observe(1, Duration::from_millis(1));
        t.observe(0, Duration::from_secs(5));
        t.observe(32, Duration::ZERO);
        t.observe(32, Duration::from_millis(450));
        assert_eq!(t.budget(true), Some(32));
        t.observe(32, Duration::from_millis(200));
        assert_eq!(t.budget(true), Some(40));
        for _ in 0..64 {
            t.observe(4096, Duration::from_millis(1));
        }
        assert_eq!(t.budget(true), Some(4096));
        t.observe(1, Duration::from_secs(60));
        assert_eq!(t.budget(true), Some(1));
        assert_eq!(PrefillTuner::new(0).budget(true), None);
    }
}
