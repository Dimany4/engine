//! The attestation of engine answers: which checkpoint, on which engine build, produced these
//! bytes, and proof that no answer of the same boot is missing from the account.
//!
//! # The record
//!
//! Every chat completion and response the engine sends is one [`Record`], JSON, `v` = 1:
//!
//! | field | meaning |
//! |---|---|
//! | `boot_id` | UUID the engine chose when it started; `seq` restarts at 0 with each |
//! | `seq` | the record's position in the boot's log |
//! | `request_id` | `boot_id:seq`, unique across boots |
//! | `response_id` | the `id` of the response the client holds; `null` when no answer was sent |
//! | `t_start_ns`, `t_end_ns` | server clock, Unix nanoseconds, request accepted and answer finished |
//! | `model_id` | the model the request resolved to (an adapter id when one served it) |
//! | `base_model_sha256`, `tokenizer_sha256` | digests of the loaded files; `null` when not yet verified |
//! | `engine_build` | `<engine_version>@<git_rev>`; `null` when the build has no git revision |
//! | `req_sha256` | [`request_sha256`] of the body as received |
//! | `msg_sha256` | [`Completion::sha256`] of what the client was sent; `null` when none was |
//! | `in_tokens`, `out_tokens` | the engine's own counts |
//! | `finish_reason` | the first choice's; `aborted` when the answer never finished |
//! | `applied` | the sampling the engine ran with after its defaults ([`Applied`]) |
//! | `adapters` | `{id, sha256}` of each active delta; empty on the base model |
//! | `host_contention` | `{invalidated, detail}`: the host load snapshot at completion |
//!
//! The answer carries the record: a top-level `attestation` field of a finished chat completion or
//! response, and the final SSE event (`event: attestation`, `data: {"attestation": {...}}`) of a
//! stream, just before `[DONE]`. The `x-hanzo-seq: <boot_id>:<seq>` response header names it
//! before the answer starts.
//!
//! # The chain
//!
//! The engine appends each record to its boot's log, in `seq` order, as an [`entry`]: the record
//! plus `prev` and `rec`, where `rec = SHA-256("hanzo-attest-v1\0" ‖ prev ‖ canonical(record))`, `prev`
//! and `rec` are 32 bytes written as 64 hex digits, and the first `prev` is [`genesis`]. An answer
//! that never finished is logged as `aborted`, so no `seq` is skipped.
//!
//! A [`Head`] is the last entry's `{boot_id, seq, rec}` with a `ts_ns` and the node key's
//! `pubkey_sha256`, signed with ML-DSA-65 (FIPS 204, empty context) over
//! `"hanzo-attest-head-v1\0" ‖ canonical(head without sig_b64)`. The engine signs on request, once
//! per head, not once per answer: a signature is 3309 bytes and the chain already binds every
//! answer to the head, and shows a missing one.
//!
//! The key is the node's `identity.key` seed, the one hanzod's validator signs with; `key_id` names it.
//!
//! # Checking
//!
//! [`verify_body`] and [`verify_stream`] check that a response and its record agree. [`verify_log`]
//! checks that the record is in a log segment that ends at a head the node key signed.
//!
//! # Canonical JSON
//!
//! RFC 8785 with one deviation: an integer is written exactly, not rounded to a double. Keys sort
//! by UTF-16 code unit, no whitespace, strings escape only `"`, `\`, and control characters,
//! and a non-integer number is the shortest digits that round-trip, in ECMAScript's notation.

use base64::{engine::general_purpose::STANDARD, Engine as _};
use ml_dsa::{
    EncodedSignature, EncodedVerifyingKey, ExpandedSigningKey, MlDsa65, Seed, Signature,
    VerifyingKey,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Number, Value};
use sha2::{Digest, Sha256};
use sha3::digest::{ExtendableOutput, Update, XofReader};

pub mod corpus;

/// The `v` of a record.
pub const VERSION: u64 = 1;

const RECORD: &[u8] = b"hanzo-attest-v1\0";
const GENESIS: &[u8] = b"hanzo-attest-genesis-v1\0";
const HEAD: &[u8] = b"hanzo-attest-head-v1\0";

/// The sampling the engine ran with, after its defaults. Decimals are strings so no float is
/// hashed: a number is its [`decimal`] text. `max_tokens` is `default:<n>` when the request set
/// none and the engine's own budget of `n` applied.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Applied {
    pub temperature: Option<String>,
    pub top_p: Option<String>,
    pub top_k: Option<u64>,
    pub max_tokens: Option<String>,
    pub seed: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Adapter {
    pub id: String,
    pub sha256: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Contention {
    pub invalidated: bool,
    pub detail: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Record {
    pub v: u64,
    pub boot_id: String,
    pub seq: u64,
    pub request_id: String,
    pub response_id: Option<String>,
    pub t_start_ns: u64,
    pub t_end_ns: u64,
    pub model_id: String,
    pub base_model_sha256: Option<String>,
    pub tokenizer_sha256: Option<String>,
    pub engine_build: Option<String>,
    pub req_sha256: String,
    pub msg_sha256: Option<String>,
    pub in_tokens: u64,
    pub out_tokens: u64,
    pub finish_reason: String,
    pub applied: Applied,
    pub adapters: Vec<Adapter>,
    pub host_contention: Contention,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The response carries no attestation.
    Missing,
    /// The response, the attestation, a log entry or a head is not shaped as specified.
    Malformed,
    /// The record is not version 1.
    Schema,
    /// The attestation belongs to another response.
    IdMismatch,
    /// The answer is not the one the attestation digests.
    CompletionMismatch,
    /// The response's token counts are not the attested ones.
    UsageMismatch,
    /// The attested checkpoint is not the one the caller expected.
    CheckpointMismatch,
    /// The attested request is not the one the caller sent.
    RequestMismatch,
    /// The head names a different key than the one given.
    WrongKey,
    /// The key did not sign this head.
    BadSignature,
    /// The log's entries do not chain: a link, a digest, a boot or a position is wrong.
    BrokenChain,
    /// The log does not end at the signed head.
    HeadMismatch,
    /// The signed log has no entry for this record.
    NotLogged,
    /// The log's entry for this record is not the record the response carries.
    LogMismatch,
}

impl Error {
    /// The stable name fixtures and the command line use.
    pub fn code(self) -> &'static str {
        match self {
            Error::Missing => "missing",
            Error::Malformed => "malformed",
            Error::Schema => "schema",
            Error::IdMismatch => "id_mismatch",
            Error::CompletionMismatch => "completion_mismatch",
            Error::UsageMismatch => "usage_mismatch",
            Error::CheckpointMismatch => "checkpoint_mismatch",
            Error::RequestMismatch => "request_mismatch",
            Error::WrongKey => "wrong_key",
            Error::BadSignature => "bad_signature",
            Error::BrokenChain => "broken_chain",
            Error::HeadMismatch => "head_mismatch",
            Error::NotLogged => "not_logged",
            Error::LogMismatch => "log_mismatch",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.code())
    }
}

impl std::error::Error for Error {}

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex32(text: &str) -> Option<[u8; 32]> {
    if text.len() != 64 || !text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let mut out = [0u8; 32];
    for (i, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(out)
}

/// The canonical JSON text of `value`.
pub fn canonical(value: &Value) -> String {
    let mut out = String::new();
    put(value, &mut out);
    out
}

fn put(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&number(n)),
        Value::String(s) => text(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                put(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort_by(|a, b| a.encode_utf16().cmp(b.encode_utf16()));
            out.push('{');
            for (i, key) in keys.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                text(key, out);
                out.push(':');
                put(&map[key.as_str()], out);
            }
            out.push('}');
        }
    }
}

fn text(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c < '\u{20}' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn number(n: &Number) -> String {
    if let Some(i) = n.as_i64() {
        return i.to_string();
    }
    if let Some(u) = n.as_u64() {
        return u.to_string();
    }
    n.as_f64().map_or_else(|| n.to_string(), ecmascript)
}

/// ECMAScript `Number::toString` for a finite double.
fn ecmascript(f: f64) -> String {
    if f == 0.0 {
        return "0".to_string();
    }
    let a = f.abs();
    let digits = if (1e-6..1e21).contains(&a) {
        a.to_string()
    } else {
        let e = format!("{a:e}");
        let (mantissa, exponent) = e.split_once('e').unwrap_or((&e, "0"));
        if exponent.starts_with('-') {
            format!("{mantissa}e{exponent}")
        } else {
            format!("{mantissa}e+{exponent}")
        }
    };
    if f < 0.0 {
        format!("-{digits}")
    } else {
        digits
    }
}

/// A decimal parameter as the string a record carries: its canonical JSON number text.
pub fn decimal(f: f64) -> String {
    ecmascript(f)
}

/// The digest of a request body: its [`canonical`] JSON, not the bytes, so a proxy that
/// re-serializes the body does not change it.
pub fn request_sha256(body: &[u8]) -> Result<String, serde_json::Error> {
    let value: Value = serde_json::from_slice(body)?;
    Ok(sha256_hex(canonical(&value).as_bytes()))
}

/// One tool call an answer made.
#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct Choice {
    content: String,
    reasoning: String,
    calls: Vec<Call>,
}

impl Choice {
    /// `{content, reasoning, tool_calls}`: the text and reasoning, `null` when empty, and each
    /// call's name and arguments parsed as JSON (the string itself when they are not JSON).
    fn message(&self) -> Value {
        let text = |s: &str| {
            if s.is_empty() {
                Value::Null
            } else {
                Value::String(s.to_string())
            }
        };
        let calls: Vec<Value> = self
            .calls
            .iter()
            .map(|k| {
                let arguments = serde_json::from_str(&k.arguments)
                    .unwrap_or_else(|_| Value::String(k.arguments.clone()));
                json!({"name": k.name, "arguments": arguments})
            })
            .collect();
        json!({"content": text(&self.content), "reasoning": text(&self.reasoning), "tool_calls": calls})
    }
}

/// What the client was sent, assembled the same way from a finished body or from its stream.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Completion {
    choices: std::collections::BTreeMap<usize, Choice>,
}

impl Completion {
    /// Append what choice `index` sent: text, reasoning, and whole tool calls, in order.
    pub fn push(
        &mut self,
        index: usize,
        content: Option<&str>,
        reasoning: Option<&str>,
        calls: impl IntoIterator<Item = Call>,
    ) {
        let choice = self.choices.entry(index).or_default();
        choice.content.push_str(content.unwrap_or_default());
        choice.reasoning.push_str(reasoning.unwrap_or_default());
        choice.calls.extend(calls);
    }

    /// Digest of the assistant message: [`canonical`] of `{content, reasoning, tool_calls}`.
    /// Several choices digest as the array of their messages by index.
    pub fn sha256(&self) -> String {
        let mut messages: Vec<Value> = self.choices.values().map(Choice::message).collect();
        let digested = match messages.len() {
            0 => Choice::default().message(),
            1 => messages.remove(0),
            _ => Value::Array(messages),
        };
        sha256_hex(canonical(&digested).as_bytes())
    }
}

/// The ML-DSA-65 key records are signed under, through the heads it signs.
pub struct Signer {
    key: Box<ExpandedSigningKey<MlDsa65>>,
    public: Vec<u8>,
    id: String,
}

impl Signer {
    /// The key a 32-byte FIPS 204 seed names: the contents of hanzod's `identity.key`.
    pub fn from_seed(seed: &[u8; 32]) -> Self {
        let seed: Seed = (*seed).into();
        let key = Box::new(ExpandedSigningKey::<MlDsa65>::from_seed(&seed));
        let public = key.verifying_key().encode().to_vec();
        let id = key_id(&public);
        Self { key, public, id }
    }

    /// The ML-DSA-65 public key, FIPS 204 encoding.
    pub fn public_key(&self) -> &[u8] {
        &self.public
    }

    pub fn key_id(&self) -> &str {
        &self.id
    }

    /// The head of boot `boot_id`'s log at entry `seq` whose `rec` is `rec`, signed.
    pub fn head(&self, boot_id: &str, seq: u64, rec: &str, ts_ns: u64) -> Result<Value, Error> {
        let mut head = json!({
            "boot_id": boot_id,
            "seq": seq,
            "rec": rec,
            "ts_ns": ts_ns,
            "pubkey_sha256": pubkey_sha256(&self.public),
        });
        let signature = self
            .key
            .sign_deterministic(&head_message(&head)?, b"")
            .map_err(|_| Error::BadSignature)?;
        head["sig_b64"] = Value::String(STANDARD.encode(signature.encode()));
        Ok(head)
    }
}

/// The digest of a public key, hex: what a head names its signer by.
pub fn pubkey_sha256(public_key: &[u8]) -> String {
    sha256_hex(public_key)
}

/// The node id of an ML-DSA-65 public key: the first 20 bytes of
/// `SHAKE256(left_encode ‖ "NODE_ID_V1" ‖ left_encode ‖ 32 zero bytes ‖ left_encode ‖ 0x42 ‖
/// left_encode ‖ key)`, in hex. The same derivation lux-node's `pq::name` makes.
pub fn key_id(public_key: &[u8]) -> String {
    const DOMAIN: &[u8] = b"NODE_ID_V1";
    let mut input = Vec::with_capacity(public_key.len() + 64);
    for field in [DOMAIN, &[0u8; 32][..], &[0x42][..], public_key] {
        input.extend_from_slice(&left_encode(field.len() as u64 * 8));
        input.extend_from_slice(field);
    }
    let mut digest = [0u8; 48];
    let mut shake = sha3::Shake256::default();
    shake.update(&input);
    shake.finalize_xof().read(&mut digest);
    hex(&digest[..20])
}

/// NIST SP 800-185 §2.3.1.
fn left_encode(x: u64) -> Vec<u8> {
    if x == 0 {
        return vec![0x01, 0x00];
    }
    let be = x.to_be_bytes();
    let lead = be.iter().take(7).take_while(|&&b| b == 0).count();
    let mut out = Vec::with_capacity(9 - lead);
    out.push((8 - lead) as u8);
    out.extend_from_slice(&be[lead..]);
    out
}

/// What a head's signature covers: its domain tag and the head without its signature.
fn head_message(head: &Value) -> Result<Vec<u8>, Error> {
    let mut object = head.as_object().ok_or(Error::Malformed)?.clone();
    object.remove("sig_b64");
    let mut message = HEAD.to_vec();
    message.extend_from_slice(canonical(&Value::Object(object)).as_bytes());
    Ok(message)
}

fn verifies(public_key: &[u8], message: &[u8], signature: &[u8]) -> bool {
    let Ok(encoded) = <&EncodedVerifyingKey<MlDsa65>>::try_from(public_key) else {
        return false;
    };
    let Ok(encoded_signature) = <&EncodedSignature<MlDsa65>>::try_from(signature) else {
        return false;
    };
    let Some(signature) = Signature::<MlDsa65>::decode(encoded_signature) else {
        return false;
    };
    VerifyingKey::<MlDsa65>::decode(encoded).verify_with_context(message, b"", &signature)
}

/// The `prev` of a boot's first entry, hex: `SHA-256("hanzo-attest-genesis-v1\0" ‖ boot_id)`.
pub fn genesis(boot_id: &str) -> String {
    let mut input = GENESIS.to_vec();
    input.extend_from_slice(boot_id.as_bytes());
    sha256_hex(&input)
}

/// The `rec` that follows `prev` for `record`, both hex; `record` is the object without `prev`
/// and `rec`.
pub fn link(prev: &str, record: &Value) -> Result<String, Error> {
    let mut input = RECORD.to_vec();
    input.extend_from_slice(&unhex32(prev).ok_or(Error::Malformed)?);
    input.extend_from_slice(canonical(record).as_bytes());
    Ok(sha256_hex(&input))
}

/// `record` as a log entry after the entry whose `rec` is `prev`.
pub fn entry(prev: &str, record: &Record) -> Result<Value, Error> {
    let mut value = serde_json::to_value(record).map_err(|_| Error::Malformed)?;
    let rec = link(prev, &value)?;
    let object = value.as_object_mut().ok_or(Error::Malformed)?;
    object.insert("prev".into(), Value::String(prev.to_string()));
    object.insert("rec".into(), Value::String(rec));
    Ok(value)
}

/// What the caller already knows and wants the attestation held to.
#[derive(Clone, Copy, Debug, Default)]
pub struct Expect<'a> {
    /// The checkpoint digest read from the node's identity endpoint before the run.
    pub base_model_sha256: Option<&'a str>,
    pub tokenizer_sha256: Option<&'a str>,
    /// The request body as it was sent.
    pub request: Option<&'a [u8]>,
}

/// What the response itself shows.
struct Seen {
    id: String,
    completion: Completion,
    usage: Option<(u64, u64)>,
}

/// Check that a finished chat completion or response and its `attestation` agree.
pub fn verify_body(body: &Value, expect: &Expect) -> Result<Record, Error> {
    let attestation = body.get("attestation").ok_or(Error::Missing)?;
    let seen = match body.get("object").and_then(Value::as_str) {
        Some("chat.completion") => chat_body(body)?,
        Some("response") => response_body(body)?,
        _ => return Err(Error::Malformed),
    };
    check(attestation, expect, seen)
}

/// Check that a captured stream and its attestation agree: every `data:` payload but `[DONE]`,
/// parsed, the attestation last.
pub fn verify_stream(events: &[Value], expect: &Expect) -> Result<Record, Error> {
    let (last, answer) = events.split_last().ok_or(Error::Missing)?;
    let attestation = last.get("attestation").ok_or(Error::Missing)?;
    let responses = answer
        .first()
        .and_then(|e| e.get("type"))
        .and_then(Value::as_str)
        .is_some_and(|t| t.starts_with("response."));
    let seen = if responses {
        let done = answer
            .iter()
            .find(|e| e.get("type").and_then(Value::as_str) == Some("response.completed"))
            .and_then(|e| e.get("response"))
            .ok_or(Error::Malformed)?;
        response_body(done)?
    } else {
        chat_stream(answer)?
    };
    check(attestation, expect, seen)
}

fn check(attestation: &Value, expect: &Expect, seen: Seen) -> Result<Record, Error> {
    let record: Record =
        serde_json::from_value(attestation.clone()).map_err(|_| Error::Malformed)?;
    if record.v != VERSION {
        return Err(Error::Schema);
    }
    if record.request_id != format!("{}:{}", record.boot_id, record.seq) {
        return Err(Error::Malformed);
    }
    if record.response_id.as_deref() != Some(seen.id.as_str()) {
        return Err(Error::IdMismatch);
    }
    if record.msg_sha256.as_deref() != Some(seen.completion.sha256().as_str()) {
        return Err(Error::CompletionMismatch);
    }
    if seen
        .usage
        .is_some_and(|u| u != (record.in_tokens, record.out_tokens))
    {
        return Err(Error::UsageMismatch);
    }
    for (want, got) in [
        (expect.base_model_sha256, &record.base_model_sha256),
        (expect.tokenizer_sha256, &record.tokenizer_sha256),
    ] {
        if want.is_some() && want != got.as_deref() {
            return Err(Error::CheckpointMismatch);
        }
    }
    if let Some(request) = expect.request {
        if request_sha256(request).ok().as_deref() != Some(record.req_sha256.as_str()) {
            return Err(Error::RequestMismatch);
        }
    }
    Ok(record)
}

/// Check that `record` is in `entries`, a segment of a boot's log that ends at `head`, and that
/// the key `public_key` signed that head. Nothing in the segment before `record` need be
/// trusted: the chain from the record to the head is what holds.
pub fn verify_log(
    record: &Record,
    entries: &[Value],
    head: &Value,
    public_key: &[u8],
) -> Result<(), Error> {
    if string(head, "pubkey_sha256") != Some(pubkey_sha256(public_key).as_str()) {
        return Err(Error::WrongKey);
    }
    let signature = STANDARD
        .decode(string(head, "sig_b64").ok_or(Error::Malformed)?)
        .map_err(|_| Error::BadSignature)?;
    if !verifies(public_key, &head_message(head)?, &signature) {
        return Err(Error::BadSignature);
    }
    let boot = string(head, "boot_id").ok_or(Error::Malformed)?;
    let head_seq = head
        .get("seq")
        .and_then(Value::as_u64)
        .ok_or(Error::Malformed)?;
    let head_rec = string(head, "rec").ok_or(Error::Malformed)?;

    let first = entries.first().ok_or(Error::NotLogged)?;
    let first_seq = first
        .get("seq")
        .and_then(Value::as_u64)
        .ok_or(Error::Malformed)?;
    let mut previous: Option<&str> = None;
    for (i, e) in entries.iter().enumerate() {
        let object = e.as_object().ok_or(Error::Malformed)?;
        let prev = string(e, "prev").ok_or(Error::Malformed)?;
        let rec = string(e, "rec").ok_or(Error::Malformed)?;
        if string(e, "boot_id") != Some(boot)
            || e.get("seq").and_then(Value::as_u64) != Some(first_seq + i as u64)
        {
            return Err(Error::BrokenChain);
        }
        let expected_prev = match previous {
            Some(rec) => Some(rec.to_string()),
            None if first_seq == 0 => Some(genesis(boot)),
            None => None,
        };
        if expected_prev.is_some_and(|want| want != prev) {
            return Err(Error::BrokenChain);
        }
        let mut body = object.clone();
        body.remove("prev");
        body.remove("rec");
        if link(prev, &Value::Object(body))? != rec {
            return Err(Error::BrokenChain);
        }
        previous = Some(rec);
    }
    let last = entries.last().ok_or(Error::NotLogged)?;
    if last.get("seq").and_then(Value::as_u64) != Some(head_seq)
        || string(last, "rec") != Some(head_rec)
    {
        return Err(Error::HeadMismatch);
    }

    if record.boot_id != boot || record.seq < first_seq {
        return Err(Error::NotLogged);
    }
    let logged = entries
        .get((record.seq - first_seq) as usize)
        .ok_or(Error::NotLogged)?;
    let mut body = logged.as_object().ok_or(Error::Malformed)?.clone();
    body.remove("prev");
    body.remove("rec");
    let attested = serde_json::to_value(record).map_err(|_| Error::Malformed)?;
    if canonical(&Value::Object(body)) != canonical(&attested) {
        return Err(Error::LogMismatch);
    }
    Ok(())
}

fn string<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}

/// A call named and argued by the `name` and `arguments` of `function`.
fn call(function: &Value) -> Result<Call, Error> {
    Ok(Call {
        name: string(function, "name")
            .ok_or(Error::Malformed)?
            .to_string(),
        arguments: string(function, "arguments")
            .ok_or(Error::Malformed)?
            .to_string(),
    })
}

/// `tool_calls` of a chat message or delta: `null`, absent, or a list of whole calls.
fn chat_calls(v: &Value) -> Result<Vec<Call>, Error> {
    match v.get("tool_calls") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(calls)) => calls
            .iter()
            .map(|c| call(c.get("function").unwrap_or(&Value::Null)))
            .collect(),
        Some(_) => Err(Error::Malformed),
    }
}

fn usage(v: &Value, prompt: &str, completion: &str) -> Option<(u64, u64)> {
    let u = v.get("usage")?;
    Some((u.get(prompt)?.as_u64()?, u.get(completion)?.as_u64()?))
}

fn push_chat(completion: &mut Completion, choice: &Value, part: &str) -> Result<(), Error> {
    let index = choice
        .get("index")
        .and_then(Value::as_u64)
        .ok_or(Error::Malformed)? as usize;
    let part = choice.get(part).ok_or(Error::Malformed)?;
    completion.push(
        index,
        string(part, "content"),
        string(part, "reasoning_content"),
        chat_calls(part)?,
    );
    Ok(())
}

fn chat_body(body: &Value) -> Result<Seen, Error> {
    let mut completion = Completion::default();
    for choice in body
        .get("choices")
        .and_then(Value::as_array)
        .ok_or(Error::Malformed)?
    {
        push_chat(&mut completion, choice, "message")?;
    }
    Ok(Seen {
        id: string(body, "id").ok_or(Error::Malformed)?.to_string(),
        completion,
        usage: usage(body, "prompt_tokens", "completion_tokens"),
    })
}

fn chat_stream(events: &[Value]) -> Result<Seen, Error> {
    let mut completion = Completion::default();
    let mut id = None;
    let mut counts = None;
    for event in events {
        if id.is_none() {
            id = string(event, "id").map(str::to_string);
        }
        counts = usage(event, "prompt_tokens", "completion_tokens").or(counts);
        for choice in event
            .get("choices")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            push_chat(&mut completion, choice, "delta")?;
        }
    }
    Ok(Seen {
        id: id.ok_or(Error::Malformed)?,
        completion,
        usage: counts,
    })
}

fn response_body(resource: &Value) -> Result<Seen, Error> {
    let mut calls = Vec::new();
    for item in resource
        .get("output")
        .and_then(Value::as_array)
        .ok_or(Error::Malformed)?
    {
        if string(item, "type") == Some("function_call") {
            calls.push(call(item)?);
        }
    }
    let mut completion = Completion::default();
    completion.push(
        0,
        string(resource, "output_text"),
        string(resource, "reasoning"),
        calls,
    );
    Ok(Seen {
        id: string(resource, "id").ok_or(Error::Malformed)?.to_string(),
        completion,
        usage: usage(resource, "input_tokens", "output_tokens"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn canon(text: &str) -> String {
        canonical(&serde_json::from_str(text).unwrap())
    }

    #[test]
    fn canonical_sorts_keys_and_drops_whitespace() {
        assert_eq!(
            canon(r#"{ "b": [1, 2], "a": {"y": null, "x": true} }"#),
            r#"{"a":{"x":true,"y":null},"b":[1,2]}"#
        );
    }

    #[test]
    fn canonical_sorts_keys_by_utf16_code_unit() {
        // U+FF5E sorts after U+1F600 in UTF-8 bytes, before it in UTF-16.
        assert_eq!(
            canon("{\"\u{ff5e}\":1,\"\u{1f600}\":2}"),
            "{\"\u{1f600}\":2,\"\u{ff5e}\":1}"
        );
    }

    #[test]
    fn canonical_writes_numbers_as_ecmascript_does() {
        for (input, want) in [
            ("1.0", "1"),
            ("-0.0", "0"),
            ("0.1", "0.1"),
            ("100000.0", "100000"),
            ("1e21", "1e+21"),
            ("1.5e300", "1.5e+300"),
            ("0.000001", "0.000001"),
            ("1e-7", "1e-7"),
            ("-2.5e-9", "-2.5e-9"),
            ("123456789012345680000", "123456789012345680000"),
            ("18446744073709551615", "18446744073709551615"),
            ("-9223372036854775808", "-9223372036854775808"),
        ] {
            assert_eq!(canon(input), want, "{input}");
        }
    }

    #[test]
    fn canonical_escapes_only_what_json_requires() {
        assert_eq!(
            canon(r#""a\"b\\c\n\u0001\u007f/é""#),
            "\"a\\\"b\\\\c\\n\\u0001\u{7f}/é\""
        );
    }

    #[test]
    fn decimals_are_their_canonical_number_text() {
        assert_eq!(decimal(0.6), "0.6");
        assert_eq!(decimal(1.0), "1");
        assert_eq!(decimal(0.95), "0.95");
        assert_eq!(decimal(0.0), "0");
    }

    #[test]
    fn request_digest_ignores_layout() {
        let a = request_sha256(br#"{"model":"m","temperature":1.0}"#).unwrap();
        let b = request_sha256(b"{ \"temperature\": 1,\n  \"model\": \"m\" }").unwrap();
        assert_eq!(a, b);
        assert!(request_sha256(b"not json").is_err());
    }

    #[test]
    fn message_digest_is_the_same_streamed_or_whole() {
        let call = || Call {
            name: "f".into(),
            arguments: r#"{ "b": 1, "a": 2 }"#.into(),
        };
        let mut whole = Completion::default();
        whole.push(0, Some("Hel"), None, []);
        whole.push(0, Some("lo"), Some("hm"), [call()]);
        whole.push(1, Some("x"), None, []);
        let mut parts = Completion::default();
        parts.push(1, Some("x"), None, []);
        parts.push(0, Some("Hello"), Some("hm"), [call()]);
        assert_eq!(whole.sha256(), parts.sha256());
        let mut absent = Completion::default();
        let mut empty = Completion::default();
        absent.push(0, None, None, []);
        empty.push(0, Some(""), Some(""), []);
        assert_eq!(absent.sha256(), empty.sha256());
        assert_ne!(whole.sha256(), absent.sha256());
    }

    #[test]
    fn a_single_message_digests_as_the_object_the_tap_hashes() {
        let mut c = Completion::default();
        c.push(
            0,
            Some("hi"),
            None,
            [Call {
                name: "f".into(),
                arguments: r#"{"b":1,"a":[1.0]}"#.into(),
            }],
        );
        let object = r#"{"content":"hi","reasoning":null,"tool_calls":[{"arguments":{"a":[1],"b":1},"name":"f"}]}"#;
        assert_eq!(c.sha256(), sha256_hex(object.as_bytes()));
    }

    #[test]
    fn key_id_is_twenty_bytes_of_hex_and_follows_the_key() {
        let a = Signer::from_seed(&[1; 32]);
        let b = Signer::from_seed(&[2; 32]);
        assert_eq!(a.key_id().len(), 40);
        assert_ne!(a.key_id(), b.key_id());
        assert_eq!(a.key_id(), key_id(a.public_key()));
        assert_eq!(a.public_key().len(), 1952);
    }

    #[test]
    fn a_head_verifies_only_under_its_own_key_and_content() {
        let a = Signer::from_seed(&[1; 32]);
        let b = Signer::from_seed(&[2; 32]);
        let rec = sha256_hex(b"rec");
        let head = a.head("boot", 3, &rec, 9).unwrap();
        let entries: Vec<Value> = Vec::new();
        let record = corpus::record("boot", 3, "id", &Completion::default(), "stop", vec![]);
        // an empty segment is not a log, but the head is checked first
        assert_eq!(
            verify_log(&record, &entries, &head, b.public_key()),
            Err(Error::WrongKey)
        );
        let mut edited = head.clone();
        edited["seq"] = json!(4);
        assert_eq!(
            verify_log(&record, &entries, &edited, a.public_key()),
            Err(Error::BadSignature)
        );
        assert_eq!(
            verify_log(&record, &entries, &head, a.public_key()),
            Err(Error::NotLogged)
        );
    }

    #[test]
    fn the_first_link_starts_at_the_boots_genesis() {
        assert_ne!(genesis("a"), genesis("b"));
        assert_eq!(genesis("a").len(), 64);
        let record = corpus::record("a", 0, "id", &Completion::default(), "stop", vec![]);
        let first = entry(&genesis("a"), &record).unwrap();
        assert_eq!(first["prev"], genesis("a"));
        assert_eq!(first["seq"], 0);
        assert_eq!(entry("not hex", &record), Err(Error::Malformed));
    }
}
