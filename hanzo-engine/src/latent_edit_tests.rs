use std::sync::Arc;

use hanzo_ml::{DType, Device, Tensor};

use super::*;

fn sample_caps(device: &Device) -> LatentEditCapabilities {
    LatentEditCapabilities::native_model("zen6", device, 4, 4, "zen6:L4:D4:rev1")
}

#[test]
fn validate_rejects_stale_revision_bad_dim_nan_expired_and_unqualified_backend() {
    let caps = sample_caps(&Device::Cpu);

    // Stale coordinate revision
    let stale = LatentEditSpec {
        edit_id: Some("e1".into()),
        coordinate_revision: "zen6:L4:D4:rev0".into(),
        expires_at_unix_ms: None,
        max_total_delta_l2_norm: None,
        targets: vec![LatentEditTargetSpec {
            stage: LatentEditStage::FinalNorm,
            layer: None,
            positions: LatentTokenPositions::Last,
            op: LatentEditOp::AddVector {
                vector: vec![0.1, 0.2, 0.3, 0.4],
                scale: 1.0,
            },
            max_delta_l2_norm: None,
        }],
    };
    assert!(matches!(
        validate_and_compile_plan(&stale, &caps, 1_000),
        Err(LatentEditError::StaleCoordinateRevision { .. })
    ));

    // Invalid dimension
    let mut bad_dim = stale.clone();
    bad_dim.coordinate_revision = caps.coordinate_revision.clone();
    bad_dim.targets[0].op = LatentEditOp::AddVector {
        vector: vec![1.0, 2.0],
        scale: 1.0,
    };
    assert!(matches!(
        validate_and_compile_plan(&bad_dim, &caps, 1_000),
        Err(LatentEditError::InvalidDimension {
            expected: 4,
            provided: 2,
            ..
        })
    ));

    // Non-finite value
    let mut nan_spec = stale.clone();
    nan_spec.coordinate_revision = caps.coordinate_revision.clone();
    nan_spec.targets[0].op = LatentEditOp::AddVector {
        vector: vec![0.0, f32::NAN, 0.0, 0.0],
        scale: 1.0,
    };
    assert!(matches!(
        validate_and_compile_plan(&nan_spec, &caps, 1_000),
        Err(LatentEditError::NonFiniteValue { .. })
    ));

    // Expired deadline
    let mut expired = stale.clone();
    expired.coordinate_revision = caps.coordinate_revision.clone();
    expired.expires_at_unix_ms = Some(999);
    assert!(matches!(
        validate_and_compile_plan(&expired, &caps, 1_000),
        Err(LatentEditError::ExpiredDeadline { .. })
    ));

    // Out-of-range layer
    let mut bad_layer = stale.clone();
    bad_layer.coordinate_revision = caps.coordinate_revision.clone();
    bad_layer.targets[0].stage = LatentEditStage::PostLayerResidual;
    bad_layer.targets[0].layer = Some(9);
    assert!(matches!(
        validate_and_compile_plan(&bad_layer, &caps, 1_000),
        Err(LatentEditError::UnsupportedTarget { .. })
    ));

    // Norm limit exceeded at validation time
    let mut huge_norm = stale.clone();
    huge_norm.coordinate_revision = caps.coordinate_revision.clone();
    huge_norm.targets[0].max_delta_l2_norm = Some(0.5);
    huge_norm.targets[0].op = LatentEditOp::AddVector {
        vector: vec![3.0, 4.0, 0.0, 0.0],
        scale: 1.0,
    };
    assert!(matches!(
        validate_and_compile_plan(&huge_norm, &caps, 1_000),
        Err(LatentEditError::NormLimitExceeded { .. })
    ));

    // Unqualified backend fails closed
    let mut unqual = caps.clone();
    unqual.backend = "vulkan".into();
    unqual.backend_qualified = false;
    unqual.supported = false;
    let mut valid = stale;
    valid.coordinate_revision = caps.coordinate_revision.clone();
    assert!(matches!(
        validate_and_compile_plan(&valid, &unqual, 1_000),
        Err(LatentEditError::UnsupportedBackend { .. })
    ));
}

#[test]
fn zero_edit_is_bit_exact_and_mixed_batch_preserves_unedited_row() {
    let caps = sample_caps(&Device::Cpu);
    let x = Tensor::from_vec(
        vec![
            1.0f32, 2.0, 3.0, 4.0, // row 0, pos 0
            5.0, 6.0, 7.0, 8.0, // row 0, pos 1
            -1.0, -2.0, -3.0, -4.0, // row 1, pos 0
            0.5, 1.5, 2.5, 3.5, // row 1, pos 1
        ],
        (2, 2, 4),
        &Device::Cpu,
    )
    .unwrap();

    // Zero-edit identity
    let zero_spec = LatentEditSpec {
        edit_id: Some("zero".into()),
        coordinate_revision: caps.coordinate_revision.clone(),
        expires_at_unix_ms: None,
        max_total_delta_l2_norm: None,
        targets: vec![LatentEditTargetSpec {
            stage: LatentEditStage::FinalNorm,
            layer: None,
            positions: LatentTokenPositions::All,
            op: LatentEditOp::AddVector {
                vector: vec![1.0, -2.0, 3.0, -4.0],
                scale: 0.0,
            },
            max_delta_l2_norm: None,
        }],
    };
    let zero_plan = Arc::new(validate_and_compile_plan(&zero_spec, &caps, 1_000).unwrap());
    let zero_rec = Arc::new(LatentEditReceiptBuilder::new(&zero_plan, "cpu"));
    let out_zero = apply_latent_edit_to_hidden(
        x.clone(),
        &[Some(Arc::clone(&zero_plan)), None],
        &[Some(Arc::clone(&zero_rec)), None],
        None,
        LatentEditStage::FinalNorm,
        &[0, 0],
    )
    .unwrap();
    assert_eq!(
        x.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
        out_zero.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    );
    let r_zero = zero_rec.snapshot(true);
    assert_eq!(r_zero.applied_steps, 1);
    assert_eq!(r_zero.total_positions_edited, 2);
    assert_eq!(r_zero.total_delta_l2_norm, 0.0);

    // Mixed batch: row 0 edited on Last position, row 1 unedited -> row 1 bit-exact
    let edit_spec = LatentEditSpec {
        edit_id: Some("steer".into()),
        coordinate_revision: caps.coordinate_revision.clone(),
        expires_at_unix_ms: None,
        max_total_delta_l2_norm: None,
        targets: vec![LatentEditTargetSpec {
            stage: LatentEditStage::FinalNorm,
            layer: None,
            positions: LatentTokenPositions::Last,
            op: LatentEditOp::AddVector {
                vector: vec![10.0, 0.0, 0.0, 0.0],
                scale: 0.5,
            },
            max_delta_l2_norm: None,
        }],
    };
    let edit_plan = Arc::new(validate_and_compile_plan(&edit_spec, &caps, 1_000).unwrap());
    let edit_rec = Arc::new(LatentEditReceiptBuilder::new(&edit_plan, "cpu"));
    let out = apply_latent_edit_to_hidden(
        x.clone(),
        &[Some(Arc::clone(&edit_plan)), None],
        &[Some(Arc::clone(&edit_rec)), None],
        None,
        LatentEditStage::FinalNorm,
        &[0, 0],
    )
    .unwrap();
    let v_in = x.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let v_out = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    // Row 0 pos 0 unchanged
    assert_eq!(&v_out[0..4], &v_in[0..4]);
    // Row 0 pos 1 shifted by +5.0 in dim 0
    assert_eq!(&v_out[4..8], &[10.0, 6.0, 7.0, 8.0]);
    // Row 1 completely unchanged (bit-exact)
    assert_eq!(&v_out[8..16], &v_in[8..16]);

    let receipt = edit_rec.snapshot(true);
    assert_eq!(receipt.applied_steps, 1);
    assert_eq!(receipt.total_positions_edited, 1);
    assert!((receipt.total_delta_l2_norm - 5.0).abs() < 1e-6);
    assert!(receipt.discarded_on_finish);
}

#[test]
fn scale_shift_project_out_and_clamp_norm_work_on_4d_hyper_connection_tensors() {
    let caps = sample_caps(&Device::Cpu);
    // Shape [B=1, S=1, C=2, D=4]
    let x = Tensor::from_vec(
        vec![3.0f32, 4.0, 0.0, 0.0, 6.0, 8.0, 0.0, 0.0],
        (1, 1, 2, 4),
        &Device::Cpu,
    )
    .unwrap();

    // ProjectOutDirection along [1, 0, 0, 0] removes dim 0 cleanly on both streams
    let spec = LatentEditSpec {
        edit_id: Some("proj".into()),
        coordinate_revision: caps.coordinate_revision.clone(),
        expires_at_unix_ms: None,
        max_total_delta_l2_norm: None,
        targets: vec![
            LatentEditTargetSpec {
                stage: LatentEditStage::PostLayerResidual,
                layer: Some(1),
                positions: LatentTokenPositions::All,
                op: LatentEditOp::ProjectOutDirection {
                    direction: vec![1.0, 0.0, 0.0, 0.0],
                    strength: 1.0,
                },
                max_delta_l2_norm: None,
            },
            LatentEditTargetSpec {
                stage: LatentEditStage::PostLayerResidual,
                layer: Some(1),
                positions: LatentTokenPositions::All,
                op: LatentEditOp::ClampNorm { max_norm: 5.0 },
                max_delta_l2_norm: None,
            },
        ],
    };
    let plan = Arc::new(validate_and_compile_plan(&spec, &caps, 1_000).unwrap());
    let rec = Arc::new(LatentEditReceiptBuilder::new(&plan, "cpu"));
    let out = apply_latent_edit_to_hidden(
        x,
        &[Some(Arc::clone(&plan))],
        &[Some(Arc::clone(&rec))],
        Some(1),
        LatentEditStage::PostLayerResidual,
        &[0],
    )
    .unwrap();
    let vals = out.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    // Stream 0: [3, 4, 0, 0] -> proj out dim 0 -> [0, 4, 0, 0] (norm 4 <= 5) -> [0, 4, 0, 0]
    // Stream 1: [6, 8, 0, 0] -> proj out dim 0 -> [0, 8, 0, 0] (norm 8 > 5) -> [0, 5, 0, 0]
    assert!((vals[0] - 0.0).abs() < 1e-5);
    assert!((vals[1] - 4.0).abs() < 1e-5);
    assert!((vals[4] - 0.0).abs() < 1e-5);
    assert!((vals[5] - 5.0).abs() < 1e-5);
    assert_eq!(out.dtype(), DType::F32);
    let r = rec.snapshot(true);
    assert_eq!(r.applied_steps, 2);
    assert_eq!(r.per_layer.len(), 2);
}

#[test]
fn cache_salt_tag_is_content_addressed_and_distinct_per_edit() {
    let caps = sample_caps(&Device::Cpu);
    let mk = |v: f32| {
        validate_and_compile_plan(
            &LatentEditSpec {
                edit_id: Some("same_label".into()),
                coordinate_revision: caps.coordinate_revision.clone(),
                expires_at_unix_ms: None,
                max_total_delta_l2_norm: None,
                targets: vec![LatentEditTargetSpec {
                    stage: LatentEditStage::FinalNorm,
                    layer: None,
                    positions: LatentTokenPositions::Last,
                    op: LatentEditOp::AddVector {
                        vector: vec![v, 0.0, 0.0, 0.0],
                        scale: 1.0,
                    },
                    max_delta_l2_norm: None,
                }],
            },
            &caps,
            1_000,
        )
        .unwrap()
    };
    let p1 = mk(0.25);
    let p2 = mk(0.25);
    let p3 = mk(0.50);
    assert_eq!(p1.effective_edit_id, p2.effective_edit_id);
    assert_ne!(p1.effective_edit_id, p3.effective_edit_id);
    assert_ne!(p1.cache_salt_tag(), p3.cache_salt_tag());
}
