//! The conformance corpus: every case a verifier must answer the way the case says.
//!
//! `cargo run -p hanzo-attest --example write_corpus` writes it to `fixtures/`; another repo
//! vendors that directory and runs its own verifier over it. Signing is deterministic, so the
//! committed bytes are what this module produces.
//!
//! A case file is one JSON object:
//!
//! - `public_key`: base64 ML-DSA-65 key to verify against
//! - `kind`: `body` (`input` is a finished response) or `stream` (`input` is the list of parsed
//!   `data:` payloads, `[DONE]` left out)
//! - `request`: the request text as sent, or `null` when the request is not checked
//! - `expect_base_model_sha256`, `expect_tokenizer_sha256`: what the caller read from the node
//!   before the run, or `null`
//! - `log`: what `GET /v1/learning/attest/log` answered: `{boot_id, entries}`, a segment of the
//!   boot's log that ends at the head
//! - `head`: what `GET /v1/learning/attest/head` answered
//! - `result`: `ok`, or the [`Error::code`] the verifier must answer
//!
//! A verifier answers in the order of [`crate::Error`]'s declaration: the response against its
//! record first, then the record against the log and the signed head.

use serde_json::{json, Value};

use crate::{
    canonical, decimal, entry, genesis, link, pubkey_sha256, request_sha256, sha256_hex, Adapter,
    Applied, Call, Completion, Contention, Error, Expect, Record, Signer, VERSION,
};

pub struct Case {
    pub name: &'static str,
    pub bytes: Vec<u8>,
    pub result: &'static str,
}

/// The fixture node's seed. Not a secret: it signs only these cases.
pub const SEED: [u8; 32] = {
    let mut seed = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        seed[i] = i as u8;
        i += 1;
    }
    seed
};

/// Two boots of the same node: the second starts again at `seq` 0 and answers `chatcmpl-1` again.
pub const BOOT_A: &str = "0192f7a0-5b3e-7c11-9d41-0a1b2c3d4e01";
pub const BOOT_B: &str = "0192f7a9-8d20-7a52-b0f3-5e6f7a8b9c02";

const T0: u64 = 1_700_000_000_000_000_000;
const REQUEST: &str = r#"{"model":"zen7","messages":[{"role":"user","content":"2+2?"}],"temperature":0.0,"seed":7,"max_tokens":16}"#;
const OTHER_REQUEST: &str = r#"{"model":"zen7","messages":[{"role":"user","content":"3+3?"}],"temperature":0.0,"seed":7,"max_tokens":16}"#;
const TEXT: &str = "The answer is 4.";
const REASONING: &str = "Add the two.";

fn signer() -> Signer {
    Signer::from_seed(&SEED)
}

fn other() -> Signer {
    Signer::from_seed(&[0xff; 32])
}

fn b64(signer: &Signer) -> String {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD.encode(signer.public_key())
}

fn call() -> Call {
    Call {
        name: "lookup".into(),
        arguments: r#"{"q":"zen"}"#.into(),
    }
}

fn completion(calls: bool) -> Completion {
    let mut c = Completion::default();
    if calls {
        c.push(0, None, None, [call()]);
    } else {
        c.push(0, Some(TEXT), Some(REASONING), []);
    }
    c
}

/// The record of an answer to [`REQUEST`] as entry `seq` of `boot`.
pub fn record(
    boot: &str,
    seq: u64,
    response_id: &str,
    completion: &Completion,
    finish: &str,
    adapters: Vec<Adapter>,
) -> Record {
    Record {
        v: VERSION,
        boot_id: boot.into(),
        seq,
        request_id: format!("{boot}:{seq}"),
        response_id: Some(response_id.into()),
        t_start_ns: T0 + seq * 1_000_000_000,
        t_end_ns: T0 + seq * 1_000_000_000 + 250_000_000,
        model_id: "zen7".into(),
        base_model_sha256: Some(sha256_hex(b"fixture checkpoint")),
        tokenizer_sha256: Some(sha256_hex(b"fixture tokenizer")),
        engine_build: Some("1.7.118@0123456789abcdef0123456789abcdef01234567".into()),
        req_sha256: request_sha256(REQUEST.as_bytes()).expect("fixture request is JSON"),
        msg_sha256: Some(completion.sha256()),
        in_tokens: 12,
        out_tokens: 5,
        finish_reason: finish.into(),
        applied: Applied {
            temperature: Some(decimal(0.0)),
            top_p: Some(decimal(0.95)),
            top_k: None,
            max_tokens: Some("16".into()),
            seed: Some(7),
        },
        adapters,
        host_contention: Contention {
            invalidated: false,
            detail: "cpu_cores=16 load1=0.52 mem_available_gib=98.25".into(),
        },
    }
}

fn delta_adapter() -> Vec<Adapter> {
    vec![Adapter {
        id: "zen7-coder".into(),
        sha256: Some(sha256_hex(b"fixture delta")),
    }]
}

/// An answer at `seq` 1 of `boot`, between two other answers, and the log and signed head that
/// hold it.
struct Logged {
    record: Record,
    entries: Vec<Value>,
    head: Value,
    boot: &'static str,
}

fn logged(boot: &'static str, answer: Record) -> Logged {
    let mut previous = Completion::default();
    previous.push(0, Some("before"), None, []);
    let mut next = Completion::default();
    next.push(0, Some("after"), None, []);
    let records = [
        record(boot, 0, "chatcmpl-0", &previous, "stop", vec![]),
        answer.clone(),
        record(boot, 2, "chatcmpl-2", &next, "stop", vec![]),
    ];
    let mut prev = genesis(boot);
    let mut entries = Vec::new();
    for r in &records {
        let e = entry(&prev, r).expect("fixture entry");
        prev = e["rec"].as_str().expect("entry has rec").to_string();
        entries.push(e);
    }
    let head = signer()
        .head(boot, 2, &prev, T0 + 10_000_000_000)
        .expect("fixture head");
    Logged {
        record: answer,
        entries,
        head,
        boot,
    }
}

/// Entries `from..` rewritten to chain from the entry before them, as an attacker would.
fn rechain(entries: &mut [Value], from: usize) {
    for i in from..entries.len() {
        let prev = if i == 0 {
            entries[0]["prev"].as_str().expect("prev").to_string()
        } else {
            entries[i - 1]["rec"].as_str().expect("rec").to_string()
        };
        let mut body = entries[i].as_object().expect("entry").clone();
        body.remove("prev");
        body.remove("rec");
        let rec = link(&prev, &Value::Object(body)).expect("link");
        entries[i]["prev"] = json!(prev);
        entries[i]["rec"] = json!(rec);
    }
}

fn chat_body(calls: bool, attestation: &Record) -> Value {
    let message = if calls {
        json!({"role": "assistant", "content": null, "tool_calls": [{
            "index": 0, "id": "call_1", "type": "function",
            "function": {"name": "lookup", "arguments": r#"{"q":"zen"}"#}}]})
    } else {
        json!({"role": "assistant", "content": TEXT, "reasoning_content": REASONING, "tool_calls": null})
    };
    let finish = if calls { "tool_calls" } else { "stop" };
    json!({
        "id": attestation.response_id, "object": "chat.completion", "created": 1_700_000_000u64, "model": "zen7",
        "choices": [{"index": 0, "finish_reason": finish, "message": message}],
        "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
        "attestation": attestation
    })
}

fn chunk(delta: Value, finish: Option<&str>) -> Value {
    json!({"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1_700_000_000u64, "model": "zen7",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})
}

fn chat_stream(calls: bool, attestation: &Record) -> Vec<Value> {
    let mut events = vec![chunk(json!({"role": "assistant"}), None)];
    if calls {
        events.push(chunk(
            json!({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                "function": {"name": "lookup", "arguments": r#"{"q":"zen"}"#}}]}),
            None,
        ));
        events.push(chunk(json!({}), Some("tool_calls")));
    } else {
        events.push(chunk(json!({"reasoning_content": "Add the "}), None));
        events.push(chunk(json!({"reasoning_content": "two."}), None));
        events.push(chunk(json!({"content": "The answer"}), None));
        events.push(chunk(json!({"content": " is 4."}), None));
        events.push(chunk(json!({}), Some("stop")));
    }
    events.push(json!({"attestation": attestation}));
    events
}

fn resource(calls: bool, attestation: Option<&Record>) -> Value {
    let mut output = Vec::new();
    if calls {
        output.push(
            json!({"type": "function_call", "id": "fc_1", "call_id": "call_1",
            "name": "lookup", "arguments": r#"{"q":"zen"}"#, "status": "completed"}),
        );
    } else {
        output.push(
            json!({"type": "message", "id": "msg_1", "status": "completed",
            "content": [{"type": "output_text", "text": TEXT}]}),
        );
    }
    let mut resource = json!({
        "id": "resp_1", "object": "response", "status": "completed", "model": "zen7",
        "output": output,
        "usage": {"input_tokens": 12, "output_tokens": 5, "total_tokens": 17}
    });
    if !calls {
        resource["output_text"] = json!(TEXT);
        resource["reasoning"] = json!(REASONING);
    }
    if let Some(a) = attestation {
        resource["attestation"] = json!(a);
    }
    resource
}

fn response_stream(attestation: &Record) -> Vec<Value> {
    vec![
        json!({"type": "response.created", "sequence_number": 0, "response": resource(false, None)}),
        json!({"type": "response.output_text.delta", "sequence_number": 1, "delta": TEXT}),
        json!({"type": "response.completed", "sequence_number": 2, "response": resource(false, None)}),
        json!({"attestation": attestation}),
    ]
}

struct Build {
    name: &'static str,
    intent: &'static str,
    key: Signer,
    kind: &'static str,
    input: Value,
    request: Option<&'static str>,
    base: Option<String>,
    boot: &'static str,
    entries: Vec<Value>,
    head: Value,
    result: &'static str,
}

impl Build {
    fn new(
        name: &'static str,
        intent: &'static str,
        kind: &'static str,
        input: Value,
        log: &Logged,
        result: &'static str,
    ) -> Self {
        Self {
            name,
            intent,
            key: signer(),
            kind,
            input,
            request: Some(REQUEST),
            base: None,
            boot: log.boot,
            entries: log.entries.clone(),
            head: log.head.clone(),
            result,
        }
    }

    fn case(self) -> Case {
        let value = json!({
            "name": self.name,
            "intent": self.intent,
            "public_key": b64(&self.key),
            "kind": self.kind,
            "input": self.input,
            "request": self.request,
            "expect_base_model_sha256": self.base,
            "expect_tokenizer_sha256": null,
            "log": {"boot_id": self.boot, "entries": self.entries},
            "head": self.head,
            "result": self.result,
        });
        let mut bytes = serde_json::to_vec_pretty(&value).expect("case is JSON");
        bytes.push(b'\n');
        Case {
            name: self.name,
            bytes,
            result: self.result,
        }
    }
}

pub fn cases() -> Vec<Case> {
    let text = logged(
        BOOT_A,
        record(BOOT_A, 1, "chatcmpl-1", &completion(false), "stop", vec![]),
    );
    let tools = logged(
        BOOT_A,
        record(
            BOOT_A,
            1,
            "chatcmpl-1",
            &completion(true),
            "tool_calls",
            delta_adapter(),
        ),
    );
    let resp = logged(
        BOOT_A,
        record(BOOT_A, 1, "resp_1", &completion(false), "stop", vec![]),
    );
    let rebooted = logged(
        BOOT_B,
        record(BOOT_B, 1, "chatcmpl-1", &completion(false), "stop", vec![]),
    );
    let chat = |l: &Logged| chat_body(false, &l.record);

    let mut list = vec![
        Build::new(
            "chat-body",
            "a finished chat completion",
            "body",
            chat(&text),
            &text,
            "ok",
        ),
        Build::new(
            "chat-stream",
            "the same completion streamed in pieces carries the same digest",
            "stream",
            json!(chat_stream(false, &text.record)),
            &text,
            "ok",
        ),
        Build::new(
            "chat-body-tool-call",
            "a tool call answer served through an adapter",
            "body",
            chat_body(true, &tools.record),
            &tools,
            "ok",
        ),
        Build::new(
            "chat-stream-tool-call",
            "a streamed tool call answer",
            "stream",
            json!(chat_stream(true, &tools.record)),
            &tools,
            "ok",
        ),
        Build::new(
            "response-body",
            "a finished response",
            "body",
            resource(false, Some(&resp.record)),
            &resp,
            "ok",
        ),
        Build::new(
            "response-stream",
            "a streamed response",
            "stream",
            json!(response_stream(&resp.record)),
            &resp,
            "ok",
        ),
        Build::new(
            "chat-body-after-reboot",
            "the engine restarted: the same response id, a new boot, seq counting again from 0",
            "body",
            chat(&rebooted),
            &rebooted,
            "ok",
        ),
    ];

    let mut forged = chat(&text);
    forged["choices"][0]["message"]["content"] = json!("The answer is 5.");
    list.push(Build::new(
        "chat-body-tampered-completion",
        "the answer was edited after it was attested",
        "body",
        forged,
        &text,
        "completion_mismatch",
    ));

    let mut forged = chat_body(true, &tools.record);
    forged["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] =
        json!(r#"{"q":"x"}"#);
    list.push(Build::new(
        "chat-body-tampered-tool-call",
        "a tool call's arguments were edited after they were attested",
        "body",
        forged,
        &tools,
        "completion_mismatch",
    ));

    let mut forged = chat_stream(false, &text.record);
    forged[4]["choices"][0]["delta"]["content"] = json!(" is 5.");
    list.push(Build::new(
        "chat-stream-tampered-completion",
        "a streamed piece was edited after it was attested",
        "stream",
        json!(forged),
        &text,
        "completion_mismatch",
    ));

    let mut forged = chat(&text);
    forged["attestation"]["base_model_sha256"] = json!(sha256_hex(b"another checkpoint"));
    list.push(Build::new(
        "chat-body-tampered-checkpoint",
        "the attested checkpoint digest was edited in the response; the log still holds the original",
        "body",
        forged,
        &text,
        "log_mismatch",
    ));

    let mut forged = chat(&text);
    forged["attestation"]["applied"]["seed"] = json!(8);
    list.push(Build::new(
        "chat-body-tampered-sampling",
        "an attested sampling parameter was edited in the response",
        "body",
        forged,
        &text,
        "log_mismatch",
    ));

    let mut edited = Build::new(
        "chat-body-log-entry-edited",
        "the log's entry was edited without recomputing its digest",
        "body",
        chat(&text),
        &text,
        "broken_chain",
    );
    edited.entries[1]["base_model_sha256"] = json!(sha256_hex(b"another checkpoint"));
    list.push(edited);

    let other_checkpoint = json!(sha256_hex(b"another checkpoint"));
    let mut forged = chat(&text);
    forged["attestation"]["base_model_sha256"] = other_checkpoint.clone();
    let mut rewritten = Build::new(
        "chat-body-log-rechained",
        "response and log entry edited together and every later entry re-chained; the signed head no longer matches",
        "body",
        forged,
        &text,
        "head_mismatch",
    );
    rewritten.entries[1]["base_model_sha256"] = other_checkpoint;
    rechain(&mut rewritten.entries, 1);
    list.push(rewritten);

    let mut dropped = Build::new(
        "chat-body-log-entry-dropped",
        "an entry was removed from the log segment",
        "body",
        chat(&text),
        &text,
        "broken_chain",
    );
    dropped.entries.remove(1);
    list.push(dropped);

    let mut behind = Build::new(
        "chat-body-head-behind",
        "the signed head is older than the answer, so the log does not reach it",
        "body",
        chat(&text),
        &text,
        "not_logged",
    );
    behind.entries.truncate(1);
    behind.head = signer()
        .head(
            BOOT_A,
            0,
            behind.entries[0]["rec"].as_str().expect("rec"),
            T0,
        )
        .expect("fixture head");
    list.push(behind);

    let mut wrong = Build::new(
        "chat-body-wrong-key",
        "verified against another node's key",
        "body",
        chat(&text),
        &text,
        "wrong_key",
    );
    wrong.key = other();
    list.push(wrong);

    let mut forged_head = Build::new(
        "chat-body-forged-head",
        "a head signed by another key that claims this node's key digest",
        "body",
        chat(&text),
        &text,
        "bad_signature",
    );
    forged_head.head = other()
        .head(
            BOOT_A,
            2,
            text.entries[2]["rec"].as_str().expect("rec"),
            T0 + 10_000_000_000,
        )
        .expect("fixture head");
    forged_head.head["pubkey_sha256"] = json!(pubkey_sha256(signer().public_key()));
    list.push(forged_head);

    let mut moved = Build::new(
        "chat-body-head-edited",
        "the head's position was edited after it was signed",
        "body",
        chat(&text),
        &text,
        "bad_signature",
    );
    moved.head["seq"] = json!(3);
    list.push(moved);

    let mut elsewhere = Build::new(
        "chat-body-other-boot-log",
        "an answer of one boot checked against another boot's log and head",
        "body",
        chat(&text),
        &text,
        "not_logged",
    );
    elsewhere.boot = BOOT_B;
    elsewhere.entries = rebooted.entries.clone();
    elsewhere.head = rebooted.head.clone();
    list.push(elsewhere);

    let mut pinned = Build::new(
        "chat-body-other-checkpoint",
        "the caller read a different checkpoint from the node before the run",
        "body",
        chat(&text),
        &text,
        "checkpoint_mismatch",
    );
    pinned.base = Some(sha256_hex(b"another checkpoint"));
    list.push(pinned);

    let mut asked = Build::new(
        "chat-body-other-request",
        "the caller sent a different request",
        "body",
        chat(&text),
        &text,
        "request_mismatch",
    );
    asked.request = Some(OTHER_REQUEST);
    list.push(asked);

    let mut forged = chat(&text);
    forged["id"] = json!("chatcmpl-2");
    list.push(Build::new(
        "chat-body-other-id",
        "an attestation lifted onto another response",
        "body",
        forged,
        &text,
        "id_mismatch",
    ));

    let mut forged = chat(&text);
    forged["usage"]["completion_tokens"] = json!(6);
    list.push(Build::new(
        "chat-body-other-usage",
        "the response reports other token counts than the attestation",
        "body",
        forged,
        &text,
        "usage_mismatch",
    ));

    let mut cut = chat_stream(false, &text.record);
    let sealed = cut.pop().expect("stream ends with the attestation");
    cut.insert(1, sealed);
    list.push(Build::new(
        "chat-stream-attestation-not-last",
        "the attestation is not the final event, so the stream may be cut or spliced",
        "stream",
        json!(cut),
        &text,
        "missing",
    ));

    let mut bare = chat(&text);
    bare.as_object_mut()
        .expect("body is an object")
        .remove("attestation");
    list.push(Build::new(
        "chat-body-missing",
        "the response carries no attestation",
        "body",
        bare,
        &text,
        "missing",
    ));

    list.into_iter().map(Build::case).collect()
}

/// Every pair of JSON text and its canonical form a verifier must reproduce.
pub fn canonical_vectors() -> Vec<(&'static str, &'static str)> {
    vec![
        (
            r#"{ "b": [1, 2], "a": {"y": null, "x": true} }"#,
            r#"{"a":{"x":true,"y":null},"b":[1,2]}"#,
        ),
        (
            "{\"\u{ff5e}\":1,\"\u{1f600}\":2}",
            "{\"\u{1f600}\":2,\"\u{ff5e}\":1}",
        ),
        (
            "[1.0, -0.0, 0.1, 100000.0, 0.000001]",
            "[1,0,0.1,100000,0.000001]",
        ),
        (
            "[1e21, 1.5e300, 1e-7, -2.5e-9]",
            "[1e+21,1.5e+300,1e-7,-2.5e-9]",
        ),
        (
            "[123456789012345680000, 18446744073709551615]",
            "[123456789012345680000,18446744073709551615]",
        ),
        (
            r#""a\"b\\c\n\u0001\u007f/é""#,
            "\"a\\\"b\\\\c\\n\\u0001\u{7f}/é\"",
        ),
    ]
}

/// The assistant messages a tap must digest as the engine does: what the client was sent, and the
/// `msg_sha256` of it.
fn message_vectors() -> Vec<Value> {
    let tool = Call {
        name: "lookup".into(),
        arguments: r#"{"q":"zen","n":[1.0,2]}"#.into(),
    };
    let mut text = Completion::default();
    text.push(0, Some(TEXT), Some(REASONING), []);
    let mut calls = Completion::default();
    calls.push(0, None, None, [tool]);
    let mut empty = Completion::default();
    empty.push(0, Some(""), None, []);
    let mut choices = Completion::default();
    choices.push(0, Some("a"), None, []);
    choices.push(1, Some("b"), None, []);
    [
        (json!({"content": TEXT, "reasoning_content": REASONING}), text),
        (
            json!({"content": null, "tool_calls": [{"function": {"name": "lookup", "arguments": r#"{"q":"zen","n":[1.0,2]}"#}}]}),
            calls,
        ),
        (json!({"content": ""}), empty),
        (json!([{"content": "a"}, {"content": "b"}]), choices),
    ]
    .into_iter()
    .map(|(message, c)| json!({"message": message, "msg_sha256": c.sha256()}))
    .collect()
}

/// The manifest: the key, each case's digest and result, and the vectors for each step a verifier
/// can check before it holds a signature.
pub fn manifest(cases: &[Case]) -> Vec<u8> {
    let vectors: Vec<Value> = canonical_vectors()
        .into_iter()
        .map(|(input, output)| json!({"input": input, "canonical": output}))
        .collect();
    let key = signer();
    let log = logged(
        BOOT_A,
        record(BOOT_A, 1, "chatcmpl-1", &completion(false), "stop", vec![]),
    );
    let links: Vec<Value> = log
        .entries
        .iter()
        .map(|e| {
            let mut body = e.as_object().expect("entry").clone();
            body.remove("prev");
            body.remove("rec");
            json!({"prev": e["prev"], "record_canonical": canonical(&Value::Object(body)), "rec": e["rec"]})
        })
        .collect();
    let value = json!({
        "version": VERSION,
        "seed_hex": SEED.iter().map(|b| format!("{b:02x}")).collect::<String>(),
        "public_key": b64(&key),
        "key_id": key.key_id(),
        "pubkey_sha256": pubkey_sha256(key.public_key()),
        "cases": cases.iter().map(|c| json!({
            "name": c.name,
            "sha256": sha256_hex(&c.bytes),
            "result": c.result,
        })).collect::<Vec<_>>(),
        "canonical": vectors,
        "messages": message_vectors(),
        "chain": {"boot_id": BOOT_A, "genesis": genesis(BOOT_A), "links": links},
    });
    let mut bytes = serde_json::to_vec_pretty(&value).expect("manifest is JSON");
    bytes.push(b'\n');
    bytes
}

/// Run one case file the way a verifier would: the answer it gives, or why it refuses.
pub fn run(bytes: &[u8]) -> Result<(), Error> {
    use base64::Engine as _;
    let case: Value = serde_json::from_slice(bytes).map_err(|_| Error::Malformed)?;
    let text = |key: &str| case.get(key).and_then(Value::as_str);
    let key = base64::engine::general_purpose::STANDARD
        .decode(text("public_key").ok_or(Error::Malformed)?)
        .map_err(|_| Error::Malformed)?;
    let expect = Expect {
        base_model_sha256: text("expect_base_model_sha256"),
        tokenizer_sha256: text("expect_tokenizer_sha256"),
        request: text("request").map(str::as_bytes),
    };
    let input = case.get("input").ok_or(Error::Malformed)?;
    let record = match text("kind") {
        Some("body") => crate::verify_body(input, &expect)?,
        Some("stream") => {
            let events = input.as_array().ok_or(Error::Malformed)?;
            crate::verify_stream(events, &expect)?
        }
        _ => return Err(Error::Malformed),
    };
    let entries = case
        .get("log")
        .and_then(|l| l.get("entries"))
        .and_then(Value::as_array)
        .ok_or(Error::Malformed)?;
    crate::verify_log(
        &record,
        entries,
        case.get("head").ok_or(Error::Malformed)?,
        &key,
    )
}

/// `canonical` of each vector's input, for the test that pins them.
pub fn canonicalize(text: &str) -> Option<String> {
    serde_json::from_str(text).ok().map(|v| canonical(&v))
}
