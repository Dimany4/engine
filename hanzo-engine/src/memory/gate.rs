#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Zen 8 Tier-4 Learned HMEM Read/Write/Forget Controller (`LearnedHmemGate`).
//!
//! Compact calibrated controller (`w: [f32; 4]`, `bias: f32`, per-domain utility EMA map)
//! emitting [`GateAction`] (`Read`, `Skip`, `Write`, `Forget`) for [`super::MoDEGate::Contextual`]
//! from `(query_entropy, semantic_salience, interference_risk, bank_utility_ema)` with
//! zero-allocation per-domain utility-EMA self-bypass and periodic recovery probes.

use std::collections::{BTreeMap, HashMap};

use hanzo_ml::{bail, Result};
use serde::{Deserialize, Serialize};

use super::MoDEGate;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateAction {
    Read,
    Skip,
    Write,
    Forget,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct GateFeatures {
    pub query_entropy: f32,
    pub semantic_salience: f32,
    pub interference_risk: f32,
    pub bank_utility_ema: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DomainUtilityState {
    pub utility_ema: f32,
    pub observations: u64,
    pub bypassed: bool,
    pub cooldown_remaining: u32,
    pub bypass_skips: u64,
    pub recovery_probes: u64,
    pub reads: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GateConfig {
    pub read_threshold: f32,
    pub write_salience_threshold: f32,
    pub forget_interference_threshold: f32,
    pub forget_staleness_threshold: f32,
    pub forget_utility_floor: f32,
    pub ema_alpha: f32,
    pub min_obs_for_bypass: u64,
    pub bypass_utility_threshold: f32,
    pub recover_utility_threshold: f32,
    pub cooldown_steps: u32,
    pub l2_reg: f32,
}

impl Default for GateConfig {
    fn default() -> Self {
        Self {
            read_threshold: 0.50,
            write_salience_threshold: 0.70,
            forget_interference_threshold: 0.80,
            forget_staleness_threshold: 0.85,
            forget_utility_floor: -0.10,
            ema_alpha: 0.30,
            min_obs_for_bypass: 3,
            bypass_utility_threshold: -0.05,
            recover_utility_threshold: 0.05,
            cooldown_steps: 24,
            l2_reg: 1e-4,
        }
    }
}

impl GateConfig {
    pub fn validate(&self) -> Result<()> {
        let vals = [
            self.read_threshold,
            self.write_salience_threshold,
            self.forget_interference_threshold,
            self.forget_staleness_threshold,
            self.forget_utility_floor,
            self.ema_alpha,
            self.bypass_utility_threshold,
            self.recover_utility_threshold,
            self.l2_reg,
        ];
        if vals.iter().any(|v| !v.is_finite())
            || !(0.0..=1.0).contains(&self.read_threshold)
            || !(0.0 < self.ema_alpha && self.ema_alpha <= 1.0)
            || self.recover_utility_threshold < self.bypass_utility_threshold
            || self.l2_reg < 0.0
        {
            bail!("GateConfig invalid threshold, alpha, or regularization");
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MemoryEntryMeta {
    pub key: String,
    pub revision: u64,
    pub salience: f32,
    pub staleness: f32,
    pub superseded: bool,
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        x.exp() / (1.0 + x.exp())
    }
}

/// Compact calibrated Read/Write/Forget controller with per-domain utility-EMA self-bypass.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LearnedHmemGate {
    /// Linear weights for `[query_entropy, semantic_salience, interference_risk, bank_utility_ema]`.
    pub w: [f32; 4],
    pub bias: f32,
    pub config: GateConfig,
    domains: HashMap<String, DomainUtilityState>,
}

impl Default for LearnedHmemGate {
    fn default() -> Self {
        Self::new()
    }
}

impl LearnedHmemGate {
    pub fn new() -> Self {
        Self {
            w: [0.8, 1.4, -2.0, 2.2],
            bias: -0.6,
            config: GateConfig::default(),
            domains: HashMap::new(),
        }
    }

    pub fn with_weights(w: [f32; 4], bias: f32, config: GateConfig) -> Result<Self> {
        config.validate()?;
        if !bias.is_finite() || w.iter().any(|v| !v.is_finite()) {
            bail!("LearnedHmemGate weights and bias must be finite");
        }
        Ok(Self {
            w,
            bias,
            config,
            domains: HashMap::new(),
        })
    }

    #[inline]
    pub fn score(&self, f: GateFeatures) -> f32 {
        sigmoid_f32(
            self.w[0] * f.query_entropy
                + self.w[1] * f.semantic_salience
                + self.w[2] * f.interference_risk
                + self.w[3] * f.bank_utility_ema
                + self.bias,
        )
    }

    #[inline]
    pub fn decide(&self, features: GateFeatures) -> GateAction {
        if self.score(features) >= self.config.read_threshold {
            GateAction::Read
        } else {
            GateAction::Skip
        }
    }

    /// Zero-allocation domain-aware read/skip decision with EMA self-bypass and recovery probes.
    #[inline]
    pub fn decide_domain(&mut self, domain: &str, h_ent: f32, sal: f32, risk: f32) -> GateAction {
        let ema = if let Some(st) = self.domains.get_mut(domain) {
            if st.bypassed {
                if st.cooldown_remaining > 0 {
                    st.cooldown_remaining -= 1;
                    st.bypass_skips += 1;
                    return GateAction::Skip;
                }
                st.cooldown_remaining = self.config.cooldown_steps;
                st.recovery_probes += 1;
                return GateAction::Read;
            }
            // A single poor read can suppress all future reads and strand a domain
            // below its evidence threshold. Until then score on the query alone.
            if st.observations >= self.config.min_obs_for_bypass {
                st.utility_ema
            } else {
                0.0
            }
        } else {
            0.0
        };
        let f = GateFeatures {
            query_entropy: h_ent,
            semantic_salience: sal,
            interference_risk: risk,
            bank_utility_ema: ema,
        };
        if self.score(f) >= self.config.read_threshold {
            if let Some(st) = self.domains.get_mut(domain) {
                st.reads += 1;
            }
            GateAction::Read
        } else {
            GateAction::Skip
        }
    }

    /// Gate a [`MoDEGate`] evaluation: returns `(GateAction::Skip, 0.0)` with zero allocation.
    #[inline]
    pub fn evaluate_mode_gate(
        &mut self,
        gate: &MoDEGate,
        h_mean: Option<&[f32]>,
        domain: &str,
        h_ent: f32,
        sal: f32,
        risk: f32,
    ) -> (GateAction, f32) {
        match self.decide_domain(domain, h_ent, sal, risk) {
            GateAction::Read => (GateAction::Read, gate.evaluate(h_mean)),
            other => (other, 0.0),
        }
    }

    /// Update per-domain utility EMA and self-bypass state (zero allocation on known domains).
    pub fn record_outcome(&mut self, domain: &str, utility_delta: f32) {
        if !utility_delta.is_finite() {
            return;
        }
        let cfg = &self.config;
        if !self.domains.contains_key(domain) {
            self.domains
                .insert(domain.to_owned(), DomainUtilityState::default());
        }
        let st = self.domains.get_mut(domain).expect("domain present");
        st.utility_ema = if st.observations == 0 {
            utility_delta
        } else {
            (1.0 - cfg.ema_alpha) * st.utility_ema + cfg.ema_alpha * utility_delta
        };
        st.observations += 1;
        if !st.bypassed
            && st.observations >= cfg.min_obs_for_bypass
            && st.utility_ema < cfg.bypass_utility_threshold
        {
            st.bypassed = true;
            st.cooldown_remaining = cfg.cooldown_steps;
        } else if st.bypassed && st.utility_ema >= cfg.recover_utility_threshold {
            st.bypassed = false;
            st.cooldown_remaining = 0;
        }
    }

    /// Online binary cross-entropy calibration step on `(w, bias)` with L2 regularization.
    pub fn update_weights(&mut self, f: GateFeatures, target_read: bool, lr: f32) {
        if !lr.is_finite() || lr <= 0.0 {
            return;
        }
        let err = self.score(f) - if target_read { 1.0 } else { 0.0 };
        let x = [
            f.query_entropy,
            f.semantic_salience,
            f.interference_risk,
            f.bank_utility_ema,
        ];
        for i in 0..4 {
            self.w[i] -= lr * (err * x[i] + self.config.l2_reg * self.w[i]);
        }
        self.bias -= lr * err;
    }

    /// Lifecycle decision (`Write`, `Forget`, or `Skip`) for a candidate memory entry.
    #[inline]
    pub fn decide_lifecycle(
        &self,
        domain: &str,
        sal: f32,
        risk: f32,
        stale: f32,
        contradicted: bool,
    ) -> GateAction {
        let ema = self.domains.get(domain).map_or(0.0, |s| s.utility_ema);
        if contradicted
            || stale >= self.config.forget_staleness_threshold
            || (risk >= self.config.forget_interference_threshold
                && ema <= self.config.forget_utility_floor)
        {
            GateAction::Forget
        } else if sal >= self.config.write_salience_threshold
            && risk < self.config.forget_interference_threshold
        {
            GateAction::Write
        } else {
            GateAction::Skip
        }
    }

    /// Deterministically supersede older duplicate revisions, contradicted keys, and `Forget`
    /// entries. Returns affected keys in canonical sorted order.
    pub fn reconcile_entries(
        &self,
        domain: &str,
        entries: &mut [MemoryEntryMeta],
        risk: f32,
        contradicted_keys: &[&str],
    ) -> Vec<String> {
        let mut latest: BTreeMap<String, u64> = BTreeMap::new();
        for e in entries.iter().filter(|e| !e.superseded) {
            let rev = latest.entry(e.key.clone()).or_insert(e.revision);
            *rev = (*rev).max(e.revision);
        }
        let mut forgotten = Vec::new();
        for e in entries.iter_mut().filter(|e| !e.superseded) {
            let older = latest.get(&e.key).is_some_and(|&r| e.revision < r);
            let bad = contradicted_keys.contains(&e.key.as_str());
            if older
                || self.decide_lifecycle(domain, e.salience, risk, e.staleness, bad)
                    == GateAction::Forget
            {
                e.superseded = true;
                forgotten.push(e.key.clone());
            }
        }
        forgotten.sort();
        forgotten.dedup();
        forgotten
    }

    #[inline]
    pub fn domain_state(&self, domain: &str) -> Option<DomainUtilityState> {
        self.domains.get(domain).copied()
    }
    #[inline]
    pub fn is_domain_bypassed(&self, domain: &str) -> bool {
        self.domains.get(domain).is_some_and(|s| s.bypassed)
    }
    pub fn reset_domain(&mut self, domain: &str) -> bool {
        self.domains.remove(domain).is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(key: &str, revision: u64, salience: f32, staleness: f32) -> MemoryEntryMeta {
        MemoryEntryMeta {
            key: key.into(),
            revision,
            salience,
            staleness,
            superseded: false,
        }
    }

    #[test]
    fn a_bad_first_read_cannot_prevent_recovery_probes() {
        let mut gate = LearnedHmemGate::new();
        let cfg = gate.config.clone();
        for _ in 0..cfg.min_obs_for_bypass {
            assert_eq!(gate.decide_domain("test", 0.0, 0.0, 1.0), GateAction::Skip);
            assert_eq!(
                gate.decide_domain("test", 0.6, 0.70, 0.15),
                GateAction::Read
            );
            gate.record_outcome("test", -0.30);
        }
        assert!(gate.is_domain_bypassed("test"));
        for _ in 0..cfg.cooldown_steps {
            assert_eq!(
                gate.decide_domain("test", 0.6, 0.70, 0.15),
                GateAction::Skip
            );
        }
        assert_eq!(
            gate.decide_domain("test", 0.6, 0.70, 0.15),
            GateAction::Read
        );
        assert_eq!(gate.domain_state("test").unwrap().recovery_probes, 1);
    }

    #[test]
    fn high_utility_stays_active_and_interfering_domain_self_bypasses() {
        let mut gate = LearnedHmemGate::new();
        let (mut active_reads, mut post_reads, mut post_steps) = (0usize, 0usize, 0usize);
        for _ in 0..100 {
            if gate.decide_domain("frontier_knowledge", 0.7, 0.85, 0.05) == GateAction::Read {
                active_reads += 1;
                gate.record_outcome("frontier_knowledge", 0.40);
            }
            let was_bypassed = gate.is_domain_bypassed("grid_spatial");
            let act = gate.decide_domain("grid_spatial", 0.6, 0.70, 0.15);
            if was_bypassed {
                post_steps += 1;
                post_reads += usize::from(act == GateAction::Read);
            }
            if act == GateAction::Read {
                gate.record_outcome("grid_spatial", -0.30);
            }
        }
        assert_eq!(active_reads, 100);
        assert!(!gate.is_domain_bypassed("frontier_knowledge"));
        assert!(gate.is_domain_bypassed("grid_spatial") && post_steps >= 90);
        assert!((post_reads as f64 / post_steps as f64) < 0.10);
        for _ in 0..8 {
            gate.record_outcome("grid_spatial", 0.50);
        }
        assert!(!gate.is_domain_bypassed("grid_spatial"));
    }

    #[test]
    fn contextual_mode_gate_and_online_calibration() {
        let mut ctrl = LearnedHmemGate::new();
        let mode = MoDEGate::Contextual {
            router_key: vec![1.0, 0.0, 0.0, 0.0],
            temperature: 0.5,
            bias: 0.5,
            gain: 1.0,
        };
        let h = [1.0f32, 0.0, 0.0, 0.0];
        let (act_r, g_r) = ctrl.evaluate_mode_gate(&mode, Some(&h), "coding", 0.8, 0.9, 0.0);
        assert!(act_r == GateAction::Read && g_r > 0.7);
        (0..4).for_each(|_| ctrl.record_outcome("grid_spatial", -0.4));
        let (act_s, g_s) = ctrl.evaluate_mode_gate(&mode, Some(&h), "grid_spatial", 0.9, 0.9, 0.0);
        assert!(act_s == GateAction::Skip && g_s.to_bits() == 0);
        let mk = |e, s, r, u| GateFeatures {
            query_entropy: e,
            semantic_salience: s,
            interference_risk: r,
            bank_utility_ema: u,
        };
        let (pos, neg) = (mk(0.8, 0.9, 0.05, 0.5), mk(0.2, 0.1, 0.9, -0.4));
        let (p0, n0) = (ctrl.score(pos), ctrl.score(neg));
        for _ in 0..25 {
            ctrl.update_weights(pos, true, 0.2);
            ctrl.update_weights(neg, false, 0.2);
        }
        assert!(ctrl.score(pos) > p0 && ctrl.score(neg) < n0);
        assert_eq!(
            (ctrl.decide(pos), ctrl.decide(neg)),
            (GateAction::Read, GateAction::Skip)
        );
    }

    #[test]
    fn forget_deterministically_supersedes_stale_and_contradicted_entries() {
        let gate = LearnedHmemGate::new();
        let base = vec![
            meta("endpoint", 1, 0.8, 0.1),
            meta("endpoint", 2, 0.9, 0.05),
            meta("stale_fact", 1, 0.8, 0.92),
            meta("contradicted", 1, 0.95, 0.1),
        ];
        let (mut fwd, mut rev) = (base.clone(), base);
        rev.reverse();
        let f_fwd = gate.reconcile_entries("coding", &mut fwd, 0.1, &["contradicted"]);
        let f_rev = gate.reconcile_entries("coding", &mut rev, 0.1, &["contradicted"]);
        assert_eq!(f_fwd, vec!["contradicted", "endpoint", "stale_fact"]);
        assert_eq!(f_fwd, f_rev);
        let active: Vec<(&str, u64)> = fwd
            .iter()
            .filter(|e| !e.superseded)
            .map(|e| (e.key.as_str(), e.revision))
            .collect();
        assert_eq!(active, vec![("endpoint", 2)]);
    }
}
