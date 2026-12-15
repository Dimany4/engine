use hanzo_receipt::{corpus, emit, sha256_hex, Grade, Measured, Reject};
use std::{fs, path::Path};

fn dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures")
}

#[test]
fn every_case_gets_its_intended_answer() {
    for c in corpus::cases() {
        let got = corpus::read_bytes(&c.bytes).map(|_| ());
        assert_eq!(got, c.intended, "{}", c.name);
    }
}

#[test]
fn committed_fixtures_are_what_the_emitter_produces() {
    let cases = corpus::cases();
    for c in &cases {
        assert_eq!(
            fs::read(dir().join(format!("{}.json", c.name))).unwrap(),
            c.bytes,
            "{}",
            c.name
        );
    }
    assert_eq!(
        fs::read(dir().join("manifest.json")).unwrap(),
        corpus::manifest(&cases)
    );
    let files = fs::read_dir(dir()).unwrap().count();
    assert_eq!(files, cases.len() + 1, "stray file in fixtures/");
}

#[test]
fn migration_scales_ms_to_us_and_keeps_missing_null() {
    let c = corpus::cases()
        .into_iter()
        .find(|c| c.name == "p-legacy-cli-v1")
        .unwrap();
    let e = corpus::read_bytes(&c.bytes).unwrap();
    assert!(!e.verified);
    assert_eq!(e.items[0].ttft_us, Some(12_000));
    assert_eq!(e.items[0].total_us, 500_000);
    assert_eq!(e.items[1].ttft_us, None);
    assert_eq!(e.items[1].correct, None);
    assert_eq!(e.grading, "partial");
}

#[test]
fn emitter_keeps_unmeasured_null_and_hashes_outputs() {
    let m = Measured {
        id: "q0".into(),
        prompt_tokens: None,
        completion_tokens: None,
        cached_prompt_tokens: None,
        ttft_us: None,
        prefill_us: None,
        decode_us: None,
        total_us: 0,
        grade: Grade::None,
        output: String::new(),
    };
    let mut one = hanzo_receipt::Run {
        engine_version: "1".into(),
        engine_revision: None,
        model_id: "m".into(),
        weights: None,
        tokenizer_sha256: None,
        quantization: None,
        context_length: None,
        suite_id: "s".into(),
        dataset_sha256: sha256_hex(b"d"),
        harness_sha256: sha256_hex(b"h"),
        items_total: 1,
        max_tokens: 1,
        started_at: "t".into(),
        ended_at: "t".into(),
        items: vec![m],
    };
    let v = emit(&one, false).unwrap();
    assert!(v["items"][0]["ttft_us"].is_null());
    assert_eq!(v["items"][0]["total_us"], 0);
    assert_eq!(v["items"][0]["output_sha256"], sha256_hex(b""));
    one.items[0].id = String::new();
    assert_eq!(emit(&one, false).unwrap_err(), Reject::FieldInvalid);
}
