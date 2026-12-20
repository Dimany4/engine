use hanzo_attest::{corpus, genesis, key_id, link, pubkey_sha256, Signer};
use serde_json::Value;
use std::{fs, path::Path};

fn dir() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures")
}

fn answer(bytes: &[u8]) -> &'static str {
    match corpus::run(bytes) {
        Ok(()) => "ok",
        Err(e) => e.code(),
    }
}

#[test]
fn every_case_gets_its_intended_answer() {
    for c in corpus::cases() {
        assert_eq!(answer(&c.bytes), c.result, "{}", c.name);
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
    assert_eq!(
        fs::read_dir(dir()).unwrap().count(),
        cases.len() + 1,
        "stray file in fixtures/"
    );
}

#[test]
fn the_committed_files_alone_give_the_intended_answers() {
    let manifest: Value =
        serde_json::from_slice(&fs::read(dir().join("manifest.json")).unwrap()).unwrap();
    for entry in manifest["cases"].as_array().unwrap() {
        let name = entry["name"].as_str().unwrap();
        let bytes = fs::read(dir().join(format!("{name}.json"))).unwrap();
        assert_eq!(answer(&bytes), entry["result"], "{name}");
    }
}

#[test]
fn canonical_vectors_hold() {
    for (input, want) in corpus::canonical_vectors() {
        assert_eq!(
            corpus::canonicalize(input).as_deref(),
            Some(want),
            "{input}"
        );
    }
}

#[test]
fn the_fixture_key_is_the_key_its_seed_names() {
    let signer = Signer::from_seed(&corpus::SEED);
    let manifest: Value =
        serde_json::from_slice(&fs::read(dir().join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["key_id"], signer.key_id());
    assert_eq!(key_id(signer.public_key()), signer.key_id());
    assert_eq!(
        manifest["pubkey_sha256"],
        pubkey_sha256(signer.public_key())
    );
}

#[test]
fn signing_is_deterministic_and_round_trips() {
    let a = corpus::cases();
    let b = corpus::cases();
    assert!(a.iter().zip(&b).all(|(x, y)| x.bytes == y.bytes));
    let ok = a.iter().find(|c| c.name == "chat-body").unwrap();
    assert_eq!(answer(&ok.bytes), "ok");
}

fn attestation(name: &str) -> Value {
    let case: Value = serde_json::from_slice(
        &corpus::cases()
            .into_iter()
            .find(|c| c.name == name)
            .unwrap()
            .bytes,
    )
    .unwrap();
    match &case["input"] {
        Value::Array(events) => events.last().unwrap()["attestation"].clone(),
        body => body["attestation"].clone(),
    }
}

#[test]
fn a_streamed_answer_digests_as_the_finished_one() {
    let digest = |name: &str| attestation(name)["msg_sha256"].clone();
    assert_eq!(digest("chat-body"), digest("chat-stream"));
    assert_eq!(
        digest("chat-body-tool-call"),
        digest("chat-stream-tool-call")
    );
    assert_eq!(digest("chat-body"), digest("response-body"));
    assert_eq!(digest("response-body"), digest("response-stream"));
}

#[test]
fn a_reboot_repeats_the_response_id_and_not_the_request_id() {
    let (before, after) = (
        attestation("chat-body"),
        attestation("chat-body-after-reboot"),
    );
    assert_eq!(before["response_id"], after["response_id"]);
    assert_eq!(before["seq"], after["seq"]);
    assert_ne!(before["boot_id"], after["boot_id"]);
    assert_ne!(before["request_id"], after["request_id"]);
}

#[test]
fn the_chain_vectors_follow_from_the_genesis() {
    let manifest: Value =
        serde_json::from_slice(&fs::read(dir().join("manifest.json")).unwrap()).unwrap();
    let chain = &manifest["chain"];
    let mut prev = chain["genesis"].as_str().unwrap().to_string();
    assert_eq!(prev, genesis(chain["boot_id"].as_str().unwrap()));
    for step in chain["links"].as_array().unwrap() {
        assert_eq!(step["prev"], prev.as_str());
        let record: Value =
            serde_json::from_str(step["record_canonical"].as_str().unwrap()).unwrap();
        prev = link(&prev, &record).unwrap();
        assert_eq!(step["rec"], prev.as_str());
    }
}
