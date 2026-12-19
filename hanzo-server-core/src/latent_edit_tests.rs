use axum::http::{HeaderMap, HeaderValue, StatusCode};
use hanzo_engine::latent_edit::{
    LatentEditCapabilities, LatentEditError, LatentEditOp, LatentEditSpec, LatentEditStage,
    LatentEditTargetSpec, LatentTokenPositions,
};

use super::*;

fn caps(rev: &str) -> LatentEditCapabilities {
    LatentEditCapabilities::native_model("zen6", &hanzo_ml::Device::Cpu, 4, 4, rev)
}

fn spec(rev: &str, expires: Option<u64>) -> LatentEditSpec {
    LatentEditSpec {
        edit_id: Some("steering-v1".into()),
        coordinate_revision: rev.to_string(),
        expires_at_unix_ms: expires,
        max_total_delta_l2_norm: Some(10.0),
        targets: vec![LatentEditTargetSpec {
            stage: LatentEditStage::FinalNorm,
            layer: None,
            positions: LatentTokenPositions::Last,
            op: LatentEditOp::AddVector {
                vector: vec![0.5, 0.0, 0.0, 0.0],
                scale: 1.0,
            },
            max_delta_l2_norm: Some(5.0),
        }],
    }
}

#[test]
fn registry_enforces_scope_isolation_revision_and_deadline() {
    let reg = LatentEditHandleRegistry::new();
    let scope_a = LatentEditScope {
        org: Some("org-a".into()),
        project: Some("proj-1".into()),
    };
    let scope_b = LatentEditScope {
        org: Some("org-b".into()),
        project: Some("proj-1".into()),
    };
    let c = caps("zen6:L4:D4:v1");

    let (handle_id, plan) = reg
        .register(
            scope_a.clone(),
            Some("zen7".into()),
            &spec("zen6:L4:D4:v1", Some(5_000)),
            &c,
            1_000,
        )
        .unwrap();

    // Authorized caller resolves cleanly
    let resolved = reg
        .resolve(&handle_id, &scope_a, Some("zen7"), &c, 2_000)
        .unwrap();
    assert_eq!(resolved.effective_edit_id, plan.effective_edit_id);

    // Cross-org caller fails closed with UnauthorizedScope (403)
    let err = reg
        .resolve(&handle_id, &scope_b, Some("zen7"), &c, 2_000)
        .unwrap_err();
    assert!(matches!(err, LatentEditError::UnauthorizedScope { .. }));
    assert_eq!(error_to_http(&err).0, StatusCode::FORBIDDEN);

    // Cross-org delete fails closed
    let del_err = reg.delete(&handle_id, &scope_b).unwrap_err();
    assert!(matches!(del_err, LatentEditError::UnauthorizedScope { .. }));

    // Stale coordinate revision fails closed with 409 Conflict
    let c_v2 = caps("zen6:L4:D4:v2");
    let rev_err = reg
        .resolve(&handle_id, &scope_a, Some("zen7"), &c_v2, 2_000)
        .unwrap_err();
    assert!(matches!(
        rev_err,
        LatentEditError::StaleCoordinateRevision { .. }
    ));
    assert_eq!(error_to_http(&rev_err).0, StatusCode::CONFLICT);

    // Expired deadline fails closed with 410 Gone
    let exp_err = reg
        .resolve(&handle_id, &scope_a, Some("zen7"), &c, 5_000)
        .unwrap_err();
    assert!(matches!(exp_err, LatentEditError::ExpiredDeadline { .. }));
    assert_eq!(error_to_http(&exp_err).0, StatusCode::GONE);

    // Model mismatch fails closed with 400
    let model_err = reg
        .resolve(&handle_id, &scope_a, Some("zen7-coder"), &c, 2_000)
        .unwrap_err();
    assert!(matches!(
        model_err,
        LatentEditError::UnsupportedTarget { .. }
    ));

    // Owner delete succeeds, subsequent resolve returns 404
    assert!(reg.delete(&handle_id, &scope_a).unwrap());
    let nf_err = reg
        .resolve(&handle_id, &scope_a, Some("zen7"), &c, 2_000)
        .unwrap_err();
    assert!(matches!(nf_err, LatentEditError::HandleNotFound { .. }));
    assert_eq!(error_to_http(&nf_err).0, StatusCode::NOT_FOUND);
}

#[test]
fn inline_disabled_fails_closed_while_authorized_handle_succeeds() {
    let reg = LatentEditHandleRegistry::new();
    let c = caps("zen6:L4:D4:v1");
    let mut headers = HeaderMap::new();
    headers.insert("x-org-id", HeaderValue::from_static("org-local"));

    // When inline_allowed == false, Inline spec fails closed with UnauthorizedScope
    let inline_req = RequestLatentEdit::Inline(spec("zen6:L4:D4:v1", None));
    let err =
        resolve_with_registry(&reg, &headers, &inline_req, None, &c, 1_000, false).unwrap_err();
    assert!(matches!(err, LatentEditError::UnauthorizedScope { .. }));

    // Server-side handle resolves cleanly even when inline_allowed == false
    let scope = derive_caller_scope(&headers).unwrap();
    let (hid, _) = reg
        .register(scope, None, &spec("zen6:L4:D4:v1", None), &c, 1_000)
        .unwrap();
    let handle_req = RequestLatentEdit::Handle { handle_id: hid };
    let plan = resolve_with_registry(&reg, &headers, &handle_req, None, &c, 1_000, false).unwrap();
    assert_eq!(plan.edit_id, "steering-v1");
}
