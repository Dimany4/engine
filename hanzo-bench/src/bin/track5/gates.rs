//! Track 5 acceptance rules. These require neither a model nor a GPU.
use anyhow::{ensure, Context, Result};
use std::collections::{BTreeMap, HashSet};

pub const BASE: &str = "base";
pub const CODER: &str = "coder";
pub const PERSONAL: &str = "personal";
pub const PROJECTS: [&str; 4] = [
    "project-alpha",
    "project-beta",
    "project-gamma",
    "project-delta",
];
pub const STACK: &str = "track5-combined";
pub const NEXT: &str = "project-alpha-v2";
pub const SINGLE: [&str; 5] = [BASE, CODER, PROJECTS[0], STACK, PERSONAL];

pub fn check_references(gold: &BTreeMap<String, String>) -> Result<()> {
    ensure!(gold.len() == 10, "need exactly ten output references");
    let mut projects = HashSet::new();
    for label in SINGLE
        .into_iter()
        .chain(PROJECTS.into_iter().skip(1))
        .chain(["base_ple", "retrieval_project"])
    {
        let digest = gold
            .get(label)
            .with_context(|| format!("missing reference for {label}"))?;
        ensure!(
            digest.len() == 64
                && digest
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()),
            "expected a lowercase SHA-256 for {label}"
        );
        if PROJECTS.contains(&label) {
            ensure!(
                projects.insert(digest),
                "project references are indistinguishable"
            );
        }
        ensure!(
            matches!(label, BASE | "base_ple" | "retrieval_project") || digest != &gold[BASE],
            "{label} is indistinguishable from base"
        );
    }
    ensure!(
        gold[STACK] != gold[CODER] && gold[STACK] != gold[PROJECTS[0]],
        "stack reference cannot distinguish both members"
    );
    Ok(())
}

pub fn admit(prompt: usize, generation: usize, streams: usize, budget: usize) -> Result<()> {
    ensure!(
        streams > 0
            && prompt > 0
            && generation > 0
            && prompt
                .checked_add(generation)
                .and_then(|n| n.checked_mul(streams))
                .is_some_and(|n| n <= budget),
        "empty, overflowing or over-budget workload"
    );
    Ok(())
}

pub fn replay_pass(
    replays: u64,
    personalized: u64,
    percent: f64,
    generated: usize,
    observed: u64,
) -> bool {
    generated > 1
        && observed == (generated - 1) as u64
        && replays > 0
        && replays == personalized
        && (99.0..=100.0).contains(&percent)
}

pub fn degradation(base: f64, candidate: f64) -> Result<f64> {
    ensure!(
        base.is_finite() && base > 0. && candidate.is_finite() && candidate > 0.,
        "missing or invalid latency sample"
    );
    Ok((candidate - base) * 100. / base)
}

/// Decode time per token is the reciprocal of throughput. A 5% throughput
/// drop costs 5.26% in decode time, which exceeds the project budget.
pub fn decode_overhead(base_tps: f64, candidate_tps: f64) -> Result<f64> {
    degradation(candidate_tps, base_tps)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_admission_accounts_for_all_streams_and_overflow() {
        assert!(admit(512, 128, 4, 2560).is_ok());
        assert!(admit(512, 128, 4, 2559).is_err());
        assert!(admit(0, 128, 4, 2560).is_err());
        assert!(admit(512, 0, 4, 2560).is_err());
        assert!(admit(512, 128, 0, 2560).is_err());
        assert!(admit(usize::MAX, 1, 4, usize::MAX).is_err());
        assert!(admit(usize::MAX / 2, 1, 4, usize::MAX).is_err());
    }

    #[test]
    fn fail_closed_on_missing_or_indistinguishable_references() {
        let refs: BTreeMap<String, String> = SINGLE
            .into_iter()
            .chain(PROJECTS.into_iter().skip(1))
            .chain(["base_ple", "retrieval_project"])
            .enumerate()
            .map(|(idx, key)| (key.to_owned(), format!("{:064x}", idx + 1)))
            .collect();
        assert!(check_references(&refs).is_ok());
        for key in refs.keys() {
            let mut bad = refs.clone();
            bad.remove(key);
            assert!(check_references(&bad).is_err());
            bad.insert(key.clone(), "x".repeat(64));
            assert!(check_references(&bad).is_err());
        }
        for (name, same_as) in [
            (PROJECTS[3], PROJECTS[2]),
            (PROJECTS[1], BASE),
            (PERSONAL, BASE),
            (STACK, CODER),
            (STACK, PROJECTS[0]),
        ] {
            let mut bad = refs.clone();
            bad.insert(name.to_string(), refs[same_as].clone());
            assert!(check_references(&bad).is_err());
        }
    }

    #[test]
    fn reject_empty_partial_or_nonpersonalized_graph_evidence() {
        assert!(replay_pass(99, 99, 99., 101, 100));
        assert!(!replay_pass(99, 99, 98.9, 101, 100));
        assert!(!replay_pass(99, 99, f64::NAN, 101, 100));
        assert!(!replay_pass(99, 99, 100., 101, 99));
        assert!(!replay_pass(99, 0, 100., 100, 99));
        assert!(!replay_pass(0, 0, 100., 1, 0));
    }

    #[test]
    fn avoid_roundoff_at_release_thresholds() {
        assert!(decode_overhead(100., 95.).unwrap() > 5.);
        assert!(decode_overhead(105., 100.).unwrap() <= 5.);
        assert!(decode_overhead(110., 100.).unwrap() <= 10.);
        assert!(decode_overhead(111., 100.).unwrap() > 10.);
    }

    #[test]
    fn compare_latency_ratios_and_reject_degenerate_data() {
        assert!((degradation(100., 105.).unwrap() - 5.).abs() < 1e-9);
        assert!(degradation(0., 3.).is_err());
        assert!(degradation(3., 0.).is_err());
        assert!(degradation(f64::NAN, 3.).is_err());
        assert!(degradation(3., f64::INFINITY).is_err());
        assert!(degradation(3., 2.).unwrap() < 0.);
    }
}
