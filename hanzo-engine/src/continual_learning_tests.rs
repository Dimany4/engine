use std::collections::BTreeMap;

use super::*;

fn sha_hex(ch: char) -> String {
    std::iter::repeat(ch).take(64).collect()
}

fn test_parent() -> ModelParentIdentity {
    ModelParentIdentity {
        base_sha256: sha_hex('a'),
        tokenizer_sha256: sha_hex('b'),
        representation_revision: "zen7:nvfp4:L40:D2048".into(),
        backend: HardwareBackend::Cuda,
    }
}

fn test_matrix() -> FormatQualificationMatrix {
    let mut m = FormatQualificationMatrix::default();
    m.mark_qualified(HardwareBackend::Cuda, WeightFormat::Int8Delta, sha_hex('9'));
    m.mark_qualified(HardwareBackend::Cpu, WeightFormat::F32, sha_hex('8'));
    m
}

fn make_candidate(
    rev: &str,
    rollback_digest: &str,
    scope: WeightEditScope,
    priority: u32,
    tensor_name: &str,
    values: Vec<f32>,
    scale: f32,
    expires: Option<u64>,
) -> (WeightEditManifest, Vec<OverlayPayload>) {
    let payload = OverlayPayload {
        tensor_name: tensor_name.into(),
        shape: vec![values.len()],
        indices: vec![],
        values: values.clone(),
    };
    let manifest = WeightEditManifest {
        revision_id: rev.into(),
        kind: WeightEditKind::CompressedOverlay,
        base_sha256: sha_hex('a'),
        tokenizer_sha256: sha_hex('b'),
        representation_revision: "zen7:nvfp4:L40:D2048".into(),
        rollback_digest: rollback_digest.into(),
        scope,
        priority,
        protected_directions_sha256: None,
        expires_at_unix_ms: expires,
        declared_tensors: vec![DeclaredTensorEdit {
            tensor_name: tensor_name.into(),
            indices: vec![],
            shape: vec![values.len()],
            format: WeightFormat::Int8Delta,
            scale,
            payload_sha256: f32_payload_sha256(&values),
            byte_len: (values.len() * 4) as u64,
        }],
    };
    (manifest, vec![payload])
}

fn pass_receipt(rev: &str, digest: &str) -> FreshProcessVerificationReceipt {
    FreshProcessVerificationReceipt {
        revision_id: rev.into(),
        manifest_digest: digest.into(),
        effective_delta_sha256: sha_hex('c'),
        fresh_process_pid: 4242,
        exact_recall_passed: true,
        protected_controls_passed: true,
        rollback_verified_bit_exact: true,
    }
}

#[test]
fn admission_rejects_bad_parent_malformed_scale_unqualified_format_eval_stream_and_unexpected_tensor(
) {
    let parent = test_parent();
    let scope = WeightEditScope::project("hanzo", "proj-a");
    let matrix = test_matrix();
    let limits = ContinualLearningLimits::default();

    let (mut m, mut p) = make_candidate(
        "rev-1",
        &parent.base_sha256,
        scope.clone(),
        10,
        "blk.39.ffn_down_shexp.weight",
        vec![0.1, -0.2, 0.3, 0.4],
        1.0,
        None,
    );

    // 1. Evaluation-stream quarantine
    assert!(matches!(
        validate_weight_edit_admission(
            &m,
            &p,
            &parent,
            &parent.base_sha256,
            &scope,
            &matrix,
            &limits,
            UpdateStreamSource::Evaluation,
            1_000,
        ),
        Err(WeightEditError::EvalStreamContamination { .. })
    ));

    // 2. Malformed scale (NaN / negative / zero)
    m.declared_tensors[0].scale = 0.0;
    assert!(matches!(
        validate_weight_edit_admission(
            &m,
            &p,
            &parent,
            &parent.base_sha256,
            &scope,
            &matrix,
            &limits,
            UpdateStreamSource::UserCorrection,
            1_000,
        ),
        Err(WeightEditError::MalformedScale { .. })
    ));
    m.declared_tensors[0].scale = 1.0;

    // 3. Unqualified format stays explicit and fails closed
    assert!(!matrix.is_qualified(HardwareBackend::Cuda, WeightFormat::Int4Delta));
    m.declared_tensors[0].format = WeightFormat::Int4Delta;
    assert!(matches!(
        validate_weight_edit_admission(
            &m,
            &p,
            &parent,
            &parent.base_sha256,
            &scope,
            &matrix,
            &limits,
            UpdateStreamSource::UserCorrection,
            1_000,
        ),
        Err(WeightEditError::UnsupportedLayout { .. })
    ));
    m.declared_tensors[0].format = WeightFormat::Int8Delta;

    // 4. Incompatible parent base hash
    m.base_sha256 = sha_hex('f');
    assert!(matches!(
        validate_weight_edit_admission(
            &m,
            &p,
            &parent,
            &parent.base_sha256,
            &scope,
            &matrix,
            &limits,
            UpdateStreamSource::UserCorrection,
            1_000,
        ),
        Err(WeightEditError::IncompatibleParent { .. })
    ));
    m.base_sha256 = parent.base_sha256.clone();

    // 5. Unexpected changed tensor outside declared manifest set
    p.push(OverlayPayload {
        tensor_name: "blk.0.attn_q.weight".into(),
        shape: vec![4],
        indices: vec![],
        values: vec![1.0, 0.0, 0.0, 0.0],
    });
    assert!(matches!(
        validate_weight_edit_admission(
            &m,
            &p,
            &parent,
            &parent.base_sha256,
            &scope,
            &matrix,
            &limits,
            UpdateStreamSource::UserCorrection,
            1_000,
        ),
        Err(WeightEditError::UnexpectedChangedTensor { .. })
    ));
}

#[test]
fn staging_atomic_switch_crash_recovery_composition_expiry_revocation_and_exact_rollback() {
    let parent = test_parent();
    let scope = WeightEditScope::project("hanzo", "proj-a");
    let mut mgr = AtomicRevisionManager::new(
        parent.clone(),
        scope.clone(),
        test_matrix(),
        ContinualLearningLimits::default(),
        CompositionConflictPolicy::AdditiveCompose,
    );

    let mut base_map = BTreeMap::new();
    base_map.insert(
        "blk.39.ffn_down_shexp.weight".to_string(),
        vec![1.0, 2.0, 3.0, 4.0],
    );
    let base = AppliedTensorSnapshot { tensors: base_map };

    // Stage rev-1 privately — active weights remain untouched until verified & committed.
    let (m1, p1) = make_candidate(
        "rev-1",
        mgr.active_digest(),
        scope.clone(),
        10,
        "blk.39.ffn_down_shexp.weight",
        vec![0.5, 0.0, -0.5, 0.0],
        1.0,
        None,
    );
    let d1 = mgr
        .stage_candidate(m1, p1, UpdateStreamSource::VerifiedExecution, 100, 1_000)
        .unwrap();

    // Unverified commit fails closed.
    assert!(matches!(
        mgr.commit_staged_candidate("rev-1", 1_000, false),
        Err(WeightEditError::UnverifiedCandidate { .. })
    ));

    // Attach fresh-process receipt, simulate crash before commit, then prove crash recovery leaves
    // zero partially active weights.
    mgr.attach_verification_receipt(pass_receipt("rev-1", &d1))
        .unwrap();
    mgr.commit_staged_candidate("rev-1", 1_000, true).unwrap();
    let discarded = mgr.recover_from_journal();
    assert_eq!(discarded, vec!["rev-1"]);
    assert_eq!(mgr.active_digest(), parent.base_sha256);
    let (after_crash, _) = mgr.apply_to_base_snapshot(&base, 1_000).unwrap();
    assert_eq!(after_crash.max_abs_diff(&base), 0.0);

    // Re-stage, verify, and commit rev-1 atomically.
    let (m1b, p1b) = make_candidate(
        "rev-1",
        mgr.active_digest(),
        scope.clone(),
        10,
        "blk.39.ffn_down_shexp.weight",
        vec![0.5, 0.0, -0.5, 0.0],
        1.0,
        None,
    );
    let d1b = mgr
        .stage_candidate(m1b, p1b, UpdateStreamSource::VerifiedExecution, 100, 1_000)
        .unwrap();
    mgr.attach_verification_receipt(pass_receipt("rev-1", &d1b))
        .unwrap();
    let gen_before = mgr.cache_invalidation_generation();
    mgr.commit_staged_candidate("rev-1", 1_000, false).unwrap();
    assert_eq!(mgr.cache_invalidation_generation(), gen_before + 1);

    let (snap_r1, comp_r1) = mgr.apply_to_base_snapshot(&base, 1_000).unwrap();
    assert_eq!(
        snap_r1.tensors["blk.39.ffn_down_shexp.weight"],
        vec![1.5, 2.0, 2.5, 4.0]
    );
    assert_ne!(comp_r1.cache_salt_tag, "weight_edit:base");

    // Add bounded session-only overlay rev-sess-1 with TTL expiring at t=5000.
    let sess_scope = WeightEditScope::session("hanzo", "proj-a", "sess-42");
    let (m2, p2) = make_candidate(
        "rev-sess-1",
        mgr.active_digest(),
        sess_scope,
        20,
        "blk.39.ffn_down_shexp.weight",
        vec![0.25, 0.25, 0.0, 0.0],
        2.0,
        Some(5_000),
    );
    let d2 = mgr
        .stage_candidate(m2, p2, UpdateStreamSource::UserCorrection, 50, 2_000)
        .unwrap();
    mgr.attach_verification_receipt(pass_receipt("rev-sess-1", &d2))
        .unwrap();
    mgr.commit_staged_candidate("rev-sess-1", 2_000, false)
        .unwrap();

    // Active before expiry: deterministic composition rev-1 + 2.0 * rev-sess-1
    let (snap_both, comp_both) = mgr.apply_to_base_snapshot(&base, 3_000).unwrap();
    assert_eq!(comp_both.active_revision_ids, vec!["rev-1", "rev-sess-1"]);
    assert_eq!(
        snap_both.tensors["blk.39.ffn_down_shexp.weight"],
        vec![2.0, 2.5, 2.5, 4.0]
    );

    // After expiry (t=5000): session effect vanishes automatically, leaving exact rev-1.
    let (snap_expired, comp_expired) = mgr.apply_to_base_snapshot(&base, 5_000).unwrap();
    assert_eq!(comp_expired.active_revision_ids, vec!["rev-1"]);
    assert_eq!(snap_expired.max_abs_diff(&snap_r1), 0.0);

    // Separate consolidation rejects unauthorized token, succeeds with valid authorization before expiry.
    let bad_auth = ConsolidationAuthorization {
        approver_principal: "".into(),
        authorization_token_sha256: "short".into(),
        target_project_scope: scope.clone(),
    };
    assert!(matches!(
        mgr.consolidate_session_revision("rev-sess-1", &bad_auth, 3_000),
        Err(WeightEditError::ConsolidationUnauthorized { .. })
    ));
    let good_auth = ConsolidationAuthorization {
        approver_principal: "did:hanzo:admin".into(),
        authorization_token_sha256: sha_hex('7'),
        target_project_scope: scope,
    };
    mgr.consolidate_session_revision("rev-sess-1", &good_auth, 3_000)
        .unwrap();
    // Now consolidated: survives past t=5000!
    let (snap_persisted, _) = mgr.apply_to_base_snapshot(&base, 9_000).unwrap();
    assert_eq!(snap_persisted.max_abs_diff(&snap_both), 0.0);

    // Revoking rev-sess-1 restores exact rev-1; rolling back to None restores bit-exact base!
    mgr.revoke_revision("rev-sess-1").unwrap();
    let (snap_after_revoke, _) = mgr.apply_to_base_snapshot(&base, 9_000).unwrap();
    assert_eq!(snap_after_revoke.max_abs_diff(&snap_r1), 0.0);

    mgr.rollback_to(None).unwrap();
    let (snap_base, comp_base) = mgr.apply_to_base_snapshot(&base, 9_000).unwrap();
    assert_eq!(comp_base.cache_salt_tag, "weight_edit:base");
    assert_eq!(snap_base.max_abs_diff(&base), 0.0);
}

#[test]
fn reject_overlap_conflict_policy_blocks_overlapping_tensor_overlays() {
    let parent = test_parent();
    let scope = WeightEditScope::project("hanzo", "proj-b");
    let mut mgr = AtomicRevisionManager::new(
        parent,
        scope.clone(),
        test_matrix(),
        ContinualLearningLimits::default(),
        CompositionConflictPolicy::RejectOverlap,
    );

    let (m1, p1) = make_candidate(
        "rev-a",
        mgr.active_digest(),
        scope.clone(),
        10,
        "blk.1.ple_value.weight",
        vec![0.1, 0.2],
        1.0,
        None,
    );
    let d1 = mgr
        .stage_candidate(m1, p1, UpdateStreamSource::RepositoryFact, 10, 1_000)
        .unwrap();
    mgr.attach_verification_receipt(pass_receipt("rev-a", &d1))
        .unwrap();
    mgr.commit_staged_candidate("rev-a", 1_000, false).unwrap();

    let (m2, p2) = make_candidate(
        "rev-b",
        mgr.active_digest(),
        scope,
        20,
        "blk.1.ple_value.weight",
        vec![0.3, 0.4],
        1.0,
        None,
    );
    let d2 = mgr
        .stage_candidate(m2, p2, UpdateStreamSource::RepositoryFact, 10, 2_000)
        .unwrap();
    mgr.attach_verification_receipt(pass_receipt("rev-b", &d2))
        .unwrap();
    assert!(matches!(
        mgr.commit_staged_candidate("rev-b", 2_000, false),
        Err(WeightEditError::CompositionConflict { .. })
    ));
}

#[test]
fn multi_arm_qualification_report_enforces_zero_leak_zero_unexpected_and_exact_rollback() {
    let arms = vec![
        ArmComparisonRecord {
            arm: QualificationArm::Base,
            exact_recall_pct: 4.0,
            paraphrase_recall_pct: 4.0,
            protected_capability_pct: 100.0,
            cumulative_forgetting_pp: 0.0,
            interference_rate_pct: 0.0,
            cross_project_leak_count: 0,
            resident_bytes: 0,
            update_latency_ms: 0.0,
            rollback_max_abs_diff: 0.0,
            unexpected_changed_tensors: 0,
        },
        ArmComparisonRecord {
            arm: QualificationArm::LocalizedFit,
            exact_recall_pct: 96.0,
            paraphrase_recall_pct: 92.0,
            protected_capability_pct: 99.5,
            cumulative_forgetting_pp: 0.5,
            interference_rate_pct: 0.5,
            cross_project_leak_count: 0,
            resident_bytes: 1_048_576,
            update_latency_ms: 91.9,
            rollback_max_abs_diff: 0.0,
            unexpected_changed_tensors: 0,
        },
    ];
    assert!(ContinualLearningQualificationReport::evaluate_invariants(
        &arms
    ));

    let mut leaky = arms;
    leaky[1].cross_project_leak_count = 1;
    assert!(!ContinualLearningQualificationReport::evaluate_invariants(
        &leaky
    ));
}
