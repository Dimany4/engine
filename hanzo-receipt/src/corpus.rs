//! The conformance corpus every reader runs: positive receipts the emitter produces, a legacy
//! receipt for the migration, and negatives that each break exactly one rule. All data is synthetic.

use crate::*;
use serde_json::{json, Value};

pub struct Case {
    pub name: &'static str,
    pub bytes: Vec<u8>,
    /// What every reader must answer: accepted, or refused with this code.
    pub intended: Result<(), Reject>,
}

fn synthetic(label: &str) -> String {
    sha256_hex(label.as_bytes())
}

fn item(id: &str, grade: Grade, ttft_us: Option<u64>, total_us: u64) -> Measured {
    Measured {
        id: id.into(),
        prompt_tokens: Some(20),
        completion_tokens: Some(40),
        cached_prompt_tokens: Some(0),
        ttft_us,
        prefill_us: ttft_us,
        decode_us: ttft_us.map(|_| total_us - 100_000),
        total_us,
        grade,
        output: format!("answer to {id}"),
    }
}

fn run(items: Vec<Measured>, items_total: u64, weights: bool) -> Run {
    Run {
        engine_version: "1.7.110".into(),
        engine_revision: Some("0123abc".into()),
        model_id: "zen7".into(),
        weights: weights.then(|| Weights {
            sha256: synthetic("synthetic-weights-v1"),
            scheme: WeightsScheme::File,
        }),
        tokenizer_sha256: weights.then(|| synthetic("synthetic-tokenizer-v1")),
        quantization: Some("Q4_K_M".into()),
        context_length: Some(4096),
        suite_id: "quick-perf".into(),
        dataset_sha256: synthetic("synthetic-dataset-v1"),
        harness_sha256: synthetic("synthetic-harness-v1"),
        items_total,
        max_tokens: 128,
        started_at: "2026-12-13T18:00:00Z".into(),
        ended_at: "2026-12-13T18:00:02Z".into(),
        items,
    }
}

fn graded() -> Run {
    run(
        vec![
            item("q0", Grade::Exact(true), Some(100_000), 500_000),
            item("q1", Grade::Regex(false), Some(120_000), 640_000),
        ],
        2,
        true,
    )
}

fn bytes(v: &Value) -> Vec<u8> {
    let mut s = canonical(v).expect("corpus values are integers");
    s.push('\n');
    s.into_bytes()
}

fn sealed(mut v: Value) -> Value {
    v["receipt_sha256"] = json!(receipt_digest(&v).expect("object"));
    v
}

fn ok(name: &'static str, v: &Value) -> Case {
    Case {
        name,
        bytes: bytes(v),
        intended: Ok(()),
    }
}

fn bad(name: &'static str, code: Reject, v: &Value) -> Case {
    Case {
        name,
        bytes: bytes(v),
        intended: Err(code),
    }
}

fn raw(name: &'static str, intended: Result<(), Reject>, text: &str) -> Case {
    Case {
        name,
        bytes: format!("{text}\n").into_bytes(),
        intended,
    }
}

const LEGACY: &str = r#"{"schema_version":"hanzo.open_science.receipt.v1","run_id":"quick-perf-synthetic","model":"zen7","provenance":{"checkpoint":"zen7","quantization":"Q4_K_M","context_length":4096,"model_sha256":"@W","tokenizer_sha256":"@T","engine_revision":"0123abc","dataset_digest":"@D","raw_digest":"@R"},"samples":[{"item_id":"q0","expected_answer":"4","decode_tok_per_sec":41.5,"ttft_ms":12,"total_ms":500,"prompt_tokens":20,"completion_tokens":40,"passed":true,"response":"4"},{"item_id":"q1","expected_answer":"5","total_ms":430,"response":"6"}]}"#;

fn legacy() -> String {
    LEGACY
        .replace("@W", &synthetic("synthetic-weights-v1"))
        .replace("@T", &synthetic("synthetic-tokenizer-v1"))
        .replace("@D", &synthetic("synthetic-dataset-v1"))
        .replace("@R", &synthetic("synthetic-legacy-raw"))
}

pub fn cases() -> Vec<Case> {
    let base = emit(&graded(), false).expect("graded run emits");
    let edit = |f: &dyn Fn(&mut Value)| {
        let mut v = base.clone();
        f(&mut v);
        v
    };
    let resealed = |f: &dyn Fn(&mut Value)| sealed(edit(f));

    let ungraded = emit(
        &run(
            vec![
                item("q0", Grade::None, None, 500_000),
                item("q1", Grade::None, Some(90_000), 450_000),
            ],
            2,
            false,
        ),
        false,
    )
    .expect("ungraded run emits");
    let partial = emit(
        &run(
            vec![
                item("q0", Grade::Exact(true), Some(100_000), 500_000),
                item("q1", Grade::None, Some(110_000), 520_000),
            ],
            3,
            true,
        ),
        false,
    )
    .expect("partial run emits");
    let outputs = emit(&graded(), true).expect("graded run emits");
    let mut tampered_output = outputs.clone();
    tampered_output["items"][0]["output"] = json!("a different answer");

    let ms_field = resealed(&|v| {
        let t = v["items"][0]["total_us"].take();
        v["items"][0].as_object_mut().unwrap().remove("total_us");
        v["items"][0]["total_ms"] = t;
    });
    let mut fraction = String::from_utf8(bytes(&edit(&|v| {
        v["items"][0]["total_us"] = json!(777_777)
    })))
    .unwrap();
    fraction = fraction.replacen("\"total_us\":777777", "\"total_us\":777777.5", 1);
    let mut padded = base.clone();
    padded["receipt_sha256"] = json!(format!("{} ", base["receipt_sha256"].as_str().unwrap()));
    let legacy_text = legacy();
    let legacy_edit = |from: &str, to: &str| legacy_text.replacen(from, to, 1);

    vec![
        ok("p-graded", &base),
        ok("p-ungraded", &ungraded),
        ok("p-partial", &partial),
        ok("p-outputs", &outputs),
        raw("p-legacy-cli-v1", Ok(()), &legacy_text),
        bad("n-not-object", Reject::NotObject, &json!([])),
        bad(
            "n-schema-unknown-version",
            Reject::SchemaUnknown,
            &edit(&|v| v["schema"] = json!("hanzo.verification-receipt/2")),
        ),
        bad(
            "n-schema-missing",
            Reject::SchemaUnknown,
            &resealed(&|v| {
                v.as_object_mut().unwrap().remove("schema");
            }),
        ),
        raw(
            "n-schema-legacy-unknown-version",
            Err(Reject::SchemaUnknown),
            &legacy_edit("receipt.v1", "receipt.v2"),
        ),
        raw(
            "n-schema-ambiguous",
            Err(Reject::SchemaUnknown),
            &legacy_edit(
                "\"model\":\"zen7\"",
                "\"model\":\"zen7\",\"schema\":\"hanzo.verification-receipt/1\"",
            ),
        ),
        bad(
            "n-digest-missing",
            Reject::FieldInvalid,
            &edit(&|v| {
                v.as_object_mut().unwrap().remove("receipt_sha256");
            }),
        ),
        bad("n-digest-whitespace", Reject::DigestInvalid, &padded),
        bad(
            "n-digest-label",
            Reject::DigestInvalid,
            &resealed(&|v| v["model"]["weights_sha256"] = json!("sha256:zen7-q4")),
        ),
        bad(
            "n-digest-uppercase",
            Reject::DigestInvalid,
            &resealed(&|v| {
                let w = v["model"]["weights_sha256"]
                    .as_str()
                    .unwrap()
                    .to_uppercase()
                    .replacen("SHA256", "sha256", 1);
                v["model"]["weights_sha256"] = json!(w);
            }),
        ),
        bad(
            "n-digest-zero-padded",
            Reject::DigestInvalid,
            &resealed(&|v| {
                v["suite"]["dataset_sha256"] =
                    json!(format!("sha256:{}{}", "ab".repeat(20), "0".repeat(24)));
            }),
        ),
        bad(
            "n-tampered-total",
            Reject::DigestMismatch,
            &edit(&|v| v["items"][0]["total_us"] = json!(500_001)),
        ),
        bad(
            "n-tampered-correct",
            Reject::DigestMismatch,
            &edit(&|v| v["items"][1]["correct"] = json!(true)),
        ),
        bad(
            "n-tampered-output",
            Reject::DigestMismatch,
            &tampered_output,
        ),
        Case {
            name: "n-unit-fraction",
            bytes: fraction.into_bytes(),
            intended: Err(Reject::FieldInvalid),
        },
        bad("n-unit-ms-field", Reject::FieldUnknown, &ms_field),
        bad(
            "n-unit-string",
            Reject::FieldInvalid,
            &resealed(&|v| v["items"][0]["total_us"] = json!("500000")),
        ),
        bad(
            "n-missing-null",
            Reject::FieldInvalid,
            &resealed(&|v| v["items"][0]["total_us"] = Value::Null),
        ),
        bad(
            "n-unknown-field",
            Reject::FieldUnknown,
            &resealed(&|v| v["extra"] = json!(1)),
        ),
        bad(
            "n-weights-scheme",
            Reject::FieldInvalid,
            &resealed(&|v| v["model"]["weights_scheme"] = Value::Null),
        ),
        bad(
            "n-sampling",
            Reject::FieldInvalid,
            &resealed(&|v| v["sampling"]["temperature"] = json!(1)),
        ),
        bad(
            "n-grade-mismatch",
            Reject::GradeMismatch,
            &resealed(&|v| v["items"][0]["grader"] = json!("none")),
        ),
        bad(
            "n-accounting-duplicate",
            Reject::Accounting,
            &resealed(&|v| v["items"][1]["id"] = json!("q0")),
        ),
        bad(
            "n-accounting-count",
            Reject::Accounting,
            &resealed(&|v| v["suite"]["items_executed"] = json!(3)),
        ),
        raw(
            "n-legacy-zero-ms",
            Err(Reject::FieldInvalid),
            &legacy_edit("\"ttft_ms\":12", "\"ttft_ms\":0"),
        ),
        raw(
            "n-legacy-float-ms",
            Err(Reject::FieldInvalid),
            &legacy_edit("\"total_ms\":500", "\"total_ms\":500.5"),
        ),
        raw(
            "n-legacy-missing-total",
            Err(Reject::FieldInvalid),
            &legacy_edit("\"total_ms\":430,", ""),
        ),
        raw(
            "n-legacy-label-digest",
            Err(Reject::DigestInvalid),
            &legacy_edit(&synthetic("synthetic-weights-v1"), "sha256:zen7-q4"),
        ),
    ]
}

/// Read a corpus file's bytes the way every reader does.
pub fn read_bytes(b: &[u8]) -> Result<Evidence, Reject> {
    read(&serde_json::from_slice(b).map_err(|_| Reject::NotObject)?)
}

/// `manifest.json`: per file its sha256 and the answer every reader must give.
pub fn manifest(cases: &[Case]) -> Vec<u8> {
    let files: Vec<Value> = cases
        .iter()
        .map(|c| {
            let mut e = json!({"file": format!("{}.json", c.name), "sha256": sha256_hex(&c.bytes)});
            match read_bytes(&c.bytes) {
                Ok(ev) => {
                    e["outcome"] = json!("accept");
                    e["origin"] = json!(ev.origin.name());
                    e["digest"] = json!(ev.digest);
                    e["grading"] = json!(ev.grading);
                    e["evidence_sha256"] = json!(ev.evidence_sha256());
                }
                Err(r) => {
                    e["outcome"] = json!("reject");
                    e["code"] = json!(r.code());
                }
            }
            e
        })
        .collect();
    bytes(&json!({"schema": SCHEMA, "files": files}))
}
