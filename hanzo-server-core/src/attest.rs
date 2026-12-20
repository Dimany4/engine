//! Every chat completion and response is a record in the engine's attestation log, and carries
//! that record. `hanzo-attest` defines the record, the chain and the checks; this builds the
//! records from what the handlers hold and keeps the log.
//!
//! The signing key is the node's `identity.key`: the 32-byte ML-DSA-65 seed hanzod's validator
//! is named by. The engine does not own it. A node that sets `ENGINE_NODE_IDENTITY_KEY` (or
//! `HANZO_NODE_IDENTITY_KEY`) to that file's path attests: each boot picks a `boot_id`, appends
//! one entry per answer to `attest/<boot_id>.jsonl` beside the key file, and signs the chain's
//! head when asked (`GET /v1/learning/attest/head`). A node without a key attests nothing.
//!
//! An answer's `seq` is reserved when the engine accepts the request and its entry is chained when
//! the answer finishes, in `seq` order. A request that ends without an answer is logged as
//! `aborted`, so the log has no gap; one still running holds the head behind it.

use std::{
    collections::BTreeMap,
    convert::Infallible,
    fs::{File, OpenOptions},
    io::{BufRead, BufReader, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, MutexGuard, OnceLock, PoisonError,
    },
};

use anyhow::{anyhow, Context, Result};
use axum::{
    body::{Body, Bytes},
    extract::{rejection::JsonRejection, FromRequest, Json, Query, Request},
    http::{HeaderMap, HeaderValue, StatusCode},
    response::sse::Event,
};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use hanzo_attest::{
    canonical, decimal, genesis, pubkey_sha256, sha256_hex, Adapter, Applied, Call, Completion,
    Contention, Record, Signer, VERSION,
};
use hanzo_engine::{
    bench_stats::HostContentionSnapshot, ChatCompletionChunkResponse, ChatCompletionResponse,
    ToolCallResponse,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{learning::ResolvedProjectDispatch, types::SharedState};

static ATTESTOR: OnceLock<Option<Attestor>> = OnceLock::new();

/// The header that names an answer's record before the answer starts: `<boot_id>:<seq>`.
pub const SEQ_HEADER: &str = "x-hanzo-seq";

/// One boot's attestation: the node key, the boot id, and the log.
pub struct Attestor {
    signer: Signer,
    boot_id: String,
    log: Mutex<Log>,
}

struct Log {
    file: File,
    path: PathBuf,
    /// Byte offset of each chained entry.
    offsets: Vec<u64>,
    end: u64,
    /// `rec` of the last chained entry, or the boot's genesis.
    last: String,
    /// Sealed records waiting for the ones before them.
    pending: BTreeMap<u64, Record>,
    next: u64,
    failed: bool,
}

fn locked<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

fn now_ns() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64)
}

impl Log {
    fn seal(&mut self, record: Record) {
        if self.failed {
            return;
        }
        self.pending.insert(record.seq, record);
        while let Some(record) = self.pending.remove(&(self.offsets.len() as u64)) {
            match self.append(&record) {
                Ok(rec) => self.last = rec,
                Err(why) => {
                    tracing::error!("attestation log {}: {why:#}", self.path.display());
                    self.failed = true;
                    self.pending.clear();
                    return;
                }
            }
        }
    }

    fn append(&mut self, record: &Record) -> Result<String> {
        let entry = hanzo_attest::entry(&self.last, record).map_err(|e| anyhow!("{e}"))?;
        let rec = entry["rec"]
            .as_str()
            .ok_or_else(|| anyhow!("entry has no rec"))?
            .to_string();
        let mut line = serde_json::to_vec(&entry)?;
        line.push(b'\n');
        self.file.write_all(&line)?;
        self.offsets.push(self.end);
        self.end += line.len() as u64;
        Ok(rec)
    }
}

impl Attestor {
    /// A boot of the node `signer` names, logging into `dir`.
    pub fn open(signer: Signer, boot_id: String, dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("attestation log {}", dir.display()))?;
        let path = dir.join(format!("{boot_id}.jsonl"));
        let file = OpenOptions::new()
            .create_new(true)
            .append(true)
            .open(&path)
            .with_context(|| format!("attestation log {}", path.display()))?;
        let last = genesis(&boot_id);
        Ok(Self {
            signer,
            boot_id,
            log: Mutex::new(Log {
                file,
                path,
                offsets: Vec::new(),
                end: 0,
                last,
                pending: BTreeMap::new(),
                next: 0,
                failed: false,
            }),
        })
    }

    fn reserve(&self) -> u64 {
        let mut log = locked(&self.log);
        log.next += 1;
        log.next - 1
    }

    fn seal(&self, record: Record) {
        locked(&self.log).seal(record);
    }

    /// The signed head of the chain so far; `None` before the first entry.
    pub fn head(&self) -> Result<Option<Value>, String> {
        let (seq, rec) = {
            let log = locked(&self.log);
            if log.failed {
                return Err("the attestation log could not be written".into());
            }
            if log.offsets.is_empty() {
                return Ok(None);
            }
            (log.offsets.len() as u64 - 1, log.last.clone())
        };
        self.signer
            .head(&self.boot_id, seq, &rec, now_ns())
            .map(Some)
            .map_err(|e| e.to_string())
    }

    /// Entries `from` through `to`, inclusive (the last one when `to` is `None`).
    pub fn range(&self, from: u64, to: Option<u64>) -> Result<Vec<Value>, String> {
        let (start, count, path) = {
            let log = locked(&self.log);
            if log.failed {
                return Err("the attestation log could not be written".into());
            }
            let Some(newest) = (log.offsets.len() as u64).checked_sub(1) else {
                return Ok(Vec::new());
            };
            let to = to.map_or(newest, |t| t.min(newest));
            if from > to {
                return Ok(Vec::new());
            }
            (log.offsets[from as usize], to - from + 1, log.path.clone())
        };
        let mut file = File::open(&path).map_err(|e| e.to_string())?;
        file.seek(SeekFrom::Start(start))
            .map_err(|e| e.to_string())?;
        BufReader::new(file)
            .lines()
            .take(count as usize)
            .map(|line| {
                let line = line.map_err(|e| e.to_string())?;
                serde_json::from_str(&line).map_err(|e| e.to_string())
            })
            .collect()
    }
}

/// Read the node key, if the environment names one, and start this boot's log. Called once, when
/// the router is built: a key that cannot be read stops the server rather than silently leaving
/// answers unattested.
pub fn init() -> Result<()> {
    let attestor =
        match hanzo_engine::engine_env_var("ENGINE_NODE_IDENTITY_KEY", "HANZO_NODE_IDENTITY_KEY") {
            Ok(path) if !path.trim().is_empty() => {
                let path = Path::new(path.trim());
                let dir = path.parent().unwrap_or(Path::new(".")).join("attest");
                Some(Attestor::open(
                    read_signer(path)?,
                    uuid::Uuid::new_v4().to_string(),
                    &dir,
                )?)
            }
            _ => None,
        };
    let _ = ATTESTOR.set(attestor);
    Ok(())
}

fn read_signer(path: &Path) -> Result<Signer> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(path)
            .with_context(|| format!("node identity key {}", path.display()))?
            .permissions()
            .mode();
        if mode & 0o077 != 0 {
            return Err(anyhow!(
                "node identity key {} is readable by others (mode {:o})",
                path.display(),
                mode & 0o777
            ));
        }
    }
    let raw =
        std::fs::read(path).with_context(|| format!("node identity key {}", path.display()))?;
    let seed: [u8; 32] = raw
        .as_slice()
        .try_into()
        .map_err(|_| anyhow!("node identity key {} is not a 32-byte seed", path.display()))?;
    Ok(Signer::from_seed(&seed))
}

fn attestor() -> Option<&'static Attestor> {
    ATTESTOR.get().and_then(Option::as_ref)
}

/// The public half of the node key, as `GET /v1/learning/identity` serves it. A verifier takes the
/// key it trusts from the node's enrollment, not from this answer.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AttestKey {
    pub alg: String,
    pub key_id: String,
    /// Base64, FIPS 204 encoding.
    pub public_key: String,
    pub pubkey_sha256: String,
}

pub fn key() -> Option<AttestKey> {
    attestor().map(|a| AttestKey {
        alg: "ML-DSA-65".to_string(),
        key_id: a.signer.key_id().to_string(),
        public_key: STANDARD.encode(a.signer.public_key()),
        pubkey_sha256: pubkey_sha256(a.signer.public_key()),
    })
}

/// This boot's id, as `GET /v1/learning/identity` serves it.
pub fn boot_id() -> Option<String> {
    attestor().map(|a| a.boot_id.clone())
}

fn unavailable() -> (StatusCode, Json<Value>) {
    refusal(StatusCode::NOT_FOUND, "this node holds no attestation key")
}

fn refusal(status: StatusCode, message: &str) -> (StatusCode, Json<Value>) {
    (
        status,
        Json(json!({"error": {"message": message, "type": "attestation"}})),
    )
}

#[derive(Debug, Deserialize)]
pub struct LogQuery {
    from: Option<u64>,
    to: Option<u64>,
}

/// GET `/v1/learning/attest/log?from=&to=`: this boot's entries, digests only, no content.
pub async fn log(Query(query): Query<LogQuery>) -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let attestor = attestor().ok_or_else(unavailable)?;
    let entries =
        tokio::task::spawn_blocking(move || attestor.range(query.from.unwrap_or(0), query.to))
            .await
            .map_err(|e| refusal(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()))?
            .map_err(|why| refusal(StatusCode::INTERNAL_SERVER_ERROR, &why))?;
    Ok(Json(
        json!({"boot_id": attestor.boot_id, "entries": entries}),
    ))
}

/// GET `/v1/learning/attest/head`: the last chained entry, signed by the node key.
pub async fn head() -> Result<Json<Value>, (StatusCode, Json<Value>)> {
    let attestor = attestor().ok_or_else(unavailable)?;
    match attestor.head() {
        Ok(Some(head)) => Ok(Json(head)),
        Ok(None) => Err(refusal(
            StatusCode::NOT_FOUND,
            "no answer has been logged yet",
        )),
        Err(why) => Err(refusal(StatusCode::INTERNAL_SERVER_ERROR, &why)),
    }
}

/// What a request body was: the digest the record carries, and whether it set an output budget.
#[derive(Clone, Debug)]
pub struct Seen {
    sha256: String,
    budget: bool,
}

impl Seen {
    /// `None` when `body` is not JSON.
    fn of(body: &[u8]) -> Option<Self> {
        let value: Value = serde_json::from_slice(body).ok()?;
        let budget = ["max_tokens", "max_completion_tokens", "max_output_tokens"]
            .iter()
            .any(|k| value.get(k).is_some_and(|v| !v.is_null()));
        Some(Self {
            sha256: sha256_hex(canonical(&value).as_bytes()),
            budget,
        })
    }
}

/// A JSON body as `Json` reads it, and what was received.
pub struct Received<T> {
    pub body: Result<Json<T>, JsonRejection>,
    /// `None` when the body is not JSON.
    pub seen: Option<Seen>,
}

impl<T, S> FromRequest<S> for Received<T>
where
    T: DeserializeOwned,
    S: Send + Sync,
{
    type Rejection = Infallible;

    async fn from_request(request: Request, state: &S) -> Result<Self, Infallible> {
        let headers = request.headers().clone();
        let bytes = match Bytes::from_request(request, state).await {
            Ok(bytes) => bytes,
            Err(rejection) => {
                return Ok(Self {
                    body: Err(rejection.into()),
                    seen: None,
                })
            }
        };
        let seen = Seen::of(&bytes);
        let mut again = Request::new(Body::from(bytes));
        *again.headers_mut() = headers;
        Ok(Self {
            body: Json::<T>::from_request(again, state).await,
            seen,
        })
    }
}

/// The sampling the engine will run `request` with, after its defaults.
pub fn applied(request: &hanzo_engine::Request, seen: &Option<Seen>) -> Option<Applied> {
    let hanzo_engine::Request::Normal(normal) = request else {
        return None;
    };
    let params = &normal.sampling_params;
    let sent = seen.as_ref().is_some_and(|s| s.budget);
    Some(Applied {
        temperature: params.temperature.map(decimal),
        top_p: params.top_p.map(decimal),
        top_k: params.top_k.map(|k| k as u64),
        max_tokens: params.max_len.map(|n| {
            if sent {
                n.to_string()
            } else {
                format!("default:{n}")
            }
        }),
        seed: params.seed,
    })
}

/// The checkpoint and build a request is served by.
pub(crate) struct Served {
    pub model_id: String,
    pub base_model_sha256: Option<String>,
    pub tokenizer_sha256: Option<String>,
    pub engine_build: Option<String>,
}

/// An answer's reserved place in the log. The last holder to let go without finishing it logs the
/// answer as aborted.
#[derive(Clone)]
pub struct Pending(Arc<Slot>);

struct Slot {
    attestor: &'static Attestor,
    /// The record as it stands before the answer: aborted, until it is finished.
    record: Record,
    done: AtomicBool,
}

impl Drop for Slot {
    fn drop(&mut self) {
        if !self.done.swap(true, Ordering::SeqCst) {
            self.attestor.seal(self.record.clone());
        }
    }
}

impl std::fmt::Debug for Pending {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("Pending")
            .field(&self.0.record.request_id)
            .finish()
    }
}

fn contention() -> Contention {
    let snapshot = HostContentionSnapshot::capture();
    let show = |v: Option<f64>| v.map_or("n/a".to_string(), |v| format!("{v:.2}"));
    let mut detail = format!(
        "cpu_cores={} load1={} load1_per_core={} mem_available_gib={}",
        snapshot.cpu_cores,
        show(snapshot.load1),
        show(snapshot.load1_per_core),
        show(snapshot.mem_available_gib),
    );
    for warning in &snapshot.warnings {
        detail.push_str("; ");
        detail.push_str(warning);
    }
    Contention {
        invalidated: snapshot.contention_detected,
        detail,
    }
}

impl Pending {
    /// Reserve the answer's place. `None` on a node without a key, for a request that was not
    /// JSON or not a generation, or one naming a model the engine does not know: those answers
    /// carry no attestation.
    pub(crate) fn begin(
        state: &SharedState,
        seen: &Option<Seen>,
        dispatch: &ResolvedProjectDispatch,
        applied: Option<Applied>,
    ) -> Option<Self> {
        let attestor = attestor()?;
        let (seen, applied) = (seen.as_ref()?, applied?);
        let identity = match state.served_identity(dispatch.effective_model_id.as_deref()) {
            Ok(identity) => identity,
            Err(why) => {
                tracing::warn!("no attestation: {why}");
                return None;
            }
        };
        let served = Served {
            engine_build: identity
                .git_rev
                .map(|rev| format!("{}@{rev}", identity.engine_version)),
            model_id: dispatch
                .effective_model_id
                .clone()
                .unwrap_or(identity.model_id),
            base_model_sha256: identity.base_model_sha256,
            tokenizer_sha256: identity.tokenizer_sha256,
        };
        let adapters = dispatch
            .active_delta_sku
            .iter()
            .map(|id| Adapter {
                id: id.clone(),
                sha256: dispatch.active_delta_sha256.clone(),
            })
            .collect();
        Some(Self::open(
            attestor,
            served,
            &seen.sha256,
            applied,
            adapters,
        ))
    }

    fn open(
        attestor: &'static Attestor,
        served: Served,
        req_sha256: &str,
        applied: Applied,
        adapters: Vec<Adapter>,
    ) -> Self {
        let seq = attestor.reserve();
        let now = now_ns();
        Self(Arc::new(Slot {
            attestor,
            record: Record {
                v: VERSION,
                boot_id: attestor.boot_id.clone(),
                seq,
                request_id: format!("{}:{seq}", attestor.boot_id),
                response_id: None,
                t_start_ns: now,
                t_end_ns: now,
                model_id: served.model_id,
                base_model_sha256: served.base_model_sha256,
                tokenizer_sha256: served.tokenizer_sha256,
                engine_build: served.engine_build,
                req_sha256: req_sha256.to_string(),
                msg_sha256: None,
                in_tokens: 0,
                out_tokens: 0,
                finish_reason: "aborted".to_string(),
                applied,
                adapters,
                host_contention: contention(),
            },
            done: AtomicBool::new(false),
        }))
    }

    /// Name the record in the response headers, before the answer starts.
    pub fn stamp(&self, headers: &mut HeaderMap) {
        if let Ok(value) = HeaderValue::from_str(&self.0.record.request_id) {
            headers.insert(SEQ_HEADER, value);
        }
    }

    /// The record of a finished chat completion.
    pub fn chat(self, response: &ChatCompletionResponse) -> Option<Value> {
        let mut completion = Completion::default();
        for choice in &response.choices {
            push(
                &mut completion,
                choice.index,
                choice.message.content.as_deref(),
                choice.message.reasoning_content.as_deref(),
                choice.message.tool_calls.as_deref(),
            );
        }
        self.finish(
            &response.id,
            &completion,
            counts(&response.usage),
            first_finish(response),
        )
    }

    /// The record of a finished response `id`: the client reads one answer, so every choice of the
    /// engine's completion is one.
    pub fn response(self, id: &str, response: &ChatCompletionResponse) -> Option<Value> {
        let mut completion = Completion::default();
        for choice in &response.choices {
            push(
                &mut completion,
                0,
                choice.message.content.as_deref(),
                choice.message.reasoning_content.as_deref(),
                choice.message.tool_calls.as_deref(),
            );
        }
        self.finish(
            id,
            &completion,
            counts(&response.usage),
            first_finish(response),
        )
    }

    /// Start recording a stream. `id` is the response id when the caller already knows it, and
    /// the first chunk's otherwise; `merged` folds every choice into one, as a response does.
    pub fn assemble(self, id: Option<String>, merged: bool) -> Assembly {
        Assembly {
            pending: self,
            id,
            merged,
            completion: Completion::default(),
            usage: None,
            finish_reason: None,
            finished: false,
        }
    }

    /// Chain the answer. `None` when it was already chained.
    fn finish(
        self,
        response_id: &str,
        completion: &Completion,
        usage: (u64, u64),
        finish_reason: &str,
    ) -> Option<Value> {
        if self.0.done.swap(true, Ordering::SeqCst) {
            return None;
        }
        let mut record = self.0.record.clone();
        record.response_id = Some(response_id.to_string());
        record.t_end_ns = now_ns();
        record.msg_sha256 = Some(completion.sha256());
        record.in_tokens = usage.0;
        record.out_tokens = usage.1;
        record.finish_reason = finish_reason.to_string();
        record.host_contention = contention();
        let value = serde_json::to_value(&record).ok();
        self.0.attestor.seal(record);
        value
    }
}

fn first_finish(response: &ChatCompletionResponse) -> &str {
    response
        .choices
        .first()
        .map_or("stop", |c| c.finish_reason.as_str())
}

fn counts(usage: &hanzo_engine::Usage) -> (u64, u64) {
    (usage.prompt_tokens as u64, usage.completion_tokens as u64)
}

fn push(
    completion: &mut Completion,
    index: usize,
    content: Option<&str>,
    reasoning: Option<&str>,
    calls: Option<&[ToolCallResponse]>,
) {
    completion.push(
        index,
        content,
        reasoning,
        calls.unwrap_or_default().iter().map(|c| Call {
            name: c.function.name.clone(),
            arguments: c.function.arguments.clone(),
        }),
    );
}

/// The record of a stream, built from the chunks as they are sent.
pub struct Assembly {
    pending: Pending,
    id: Option<String>,
    merged: bool,
    completion: Completion,
    usage: Option<(u64, u64)>,
    finish_reason: Option<String>,
    finished: bool,
}

impl Assembly {
    /// One chunk as the client receives it.
    pub fn chunk(&mut self, chunk: &ChatCompletionChunkResponse) {
        if self.id.is_none() {
            self.id = Some(chunk.id.clone());
        }
        for choice in &chunk.choices {
            push(
                &mut self.completion,
                if self.merged { 0 } else { choice.index },
                choice.delta.content.as_deref(),
                choice.delta.reasoning_content.as_deref(),
                choice.delta.tool_calls.as_deref(),
            );
            if choice.index == 0 && choice.finish_reason.is_some() {
                self.finish_reason = choice.finish_reason.clone();
            }
        }
        if let Some(usage) = &chunk.usage {
            self.usage = Some(counts(usage));
        }
        if !chunk.choices.is_empty() {
            self.finished = chunk.choices.iter().all(|c| c.finish_reason.is_some());
        }
    }

    /// A finished answer that arrives whole where chunks were expected.
    pub fn whole(&mut self, response: &ChatCompletionResponse) {
        if self.id.is_none() {
            self.id = Some(response.id.clone());
        }
        for choice in &response.choices {
            push(
                &mut self.completion,
                if self.merged { 0 } else { choice.index },
                choice.message.content.as_deref(),
                choice.message.reasoning_content.as_deref(),
                choice.message.tool_calls.as_deref(),
            );
        }
        self.usage = Some(counts(&response.usage));
        self.finish_reason = Some(first_finish(response).to_string());
        self.finished = true;
    }

    /// The record, once every choice has finished and the engine has reported its counts. A
    /// stream that has not is logged as aborted when it is dropped.
    pub fn seal(self) -> Option<Value> {
        if !self.finished {
            return None;
        }
        self.pending.finish(
            &self.id?,
            &self.completion,
            self.usage?,
            self.finish_reason.as_deref()?,
        )
    }
}

/// The final event of a stream: `event: attestation`, `data: {"attestation": {...}}`.
pub fn event(attestation: Value) -> Result<Event, axum::Error> {
    Event::default()
        .event("attestation")
        .json_data(json!({ "attestation": attestation }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_attest::{verify_body, verify_log, verify_stream, Error, Expect};

    const SEED: [u8; 32] = [9; 32];

    /// A boot of the test node logging into `dir`, kept for the life of the process as the real
    /// one is.
    fn boot(dir: &tempfile::TempDir, id: &str) -> &'static Attestor {
        Box::leak(Box::new(
            Attestor::open(Signer::from_seed(&SEED), id.to_string(), dir.path()).unwrap(),
        ))
    }

    fn pending(attestor: &'static Attestor) -> Pending {
        Pending::open(
            attestor,
            Served {
                model_id: "m".into(),
                base_model_sha256: Some("a".repeat(64)),
                tokenizer_sha256: Some("b".repeat(64)),
                engine_build: Some(format!("1.0.0@{}", "c".repeat(40))),
            },
            &hanzo_attest::request_sha256(br#"{"model":"m"}"#).unwrap(),
            Applied {
                temperature: Some("0".into()),
                top_p: None,
                top_k: None,
                max_tokens: Some("default:8".into()),
                seed: Some(1),
            },
            vec![],
        )
    }

    fn usage() -> hanzo_engine::Usage {
        hanzo_engine::Usage {
            prompt_tokens: 3,
            completion_tokens: 2,
            total_tokens: 5,
            ..Default::default()
        }
    }

    fn call() -> ToolCallResponse {
        ToolCallResponse {
            index: 0,
            id: "call_1".into(),
            tp: hanzo_engine::ToolCallType::Function,
            function: hanzo_llm_mcp::CalledFunction {
                name: "lookup".into(),
                arguments: r#"{"q":"zen"}"#.into(),
            },
        }
    }

    fn message(
        content: Option<&str>,
        calls: Option<Vec<ToolCallResponse>>,
    ) -> hanzo_engine::ResponseMessage {
        hanzo_engine::ResponseMessage {
            content: content.map(str::to_string),
            role: "assistant".into(),
            tool_calls: calls,
            reasoning_content: Some("think".into()),
        }
    }

    fn whole(calls: bool) -> ChatCompletionResponse {
        ChatCompletionResponse {
            id: "chatcmpl-9".into(),
            choices: vec![hanzo_engine::Choice {
                finish_reason: "stop".into(),
                index: 0,
                message: if calls {
                    message(None, Some(vec![call()]))
                } else {
                    message(Some("Hello there"), None)
                },
                logprobs: None,
            }],
            created: 1,
            model: "m".into(),
            system_fingerprint: "local".into(),
            object: "chat.completion".into(),
            usage: usage(),
            agentic_tool_calls: None,
            files: None,
            session_id: None,
        }
    }

    fn chunk(
        content: Option<&str>,
        reasoning: Option<&str>,
        calls: Option<Vec<ToolCallResponse>>,
        finish: Option<&str>,
        usage: Option<hanzo_engine::Usage>,
    ) -> ChatCompletionChunkResponse {
        ChatCompletionChunkResponse {
            id: "chatcmpl-9".into(),
            choices: vec![hanzo_engine::ChunkChoice {
                finish_reason: finish.map(str::to_string),
                index: 0,
                delta: hanzo_engine::Delta {
                    content: content.map(str::to_string),
                    role: "assistant".into(),
                    tool_calls: calls,
                    reasoning_content: reasoning.map(str::to_string),
                },
                logprobs: None,
            }],
            created: 1,
            model: "m".into(),
            system_fingerprint: "local".into(),
            object: "chat.completion.chunk".into(),
            usage,
            session_id: None,
        }
    }

    /// What the client reads of a finished body: the engine's JSON with the attestation on it.
    fn body(response: &ChatCompletionResponse, attestation: Value) -> Value {
        let mut body = crate::shape::body(response, &response.usage);
        body["attestation"] = attestation;
        body
    }

    /// Check `record` against everything the node would serve: the log so far and its signed head.
    fn in_the_log(attestor: &Attestor, record: &Record) -> Result<(), Error> {
        let entries = attestor.range(0, None).unwrap();
        let head = attestor.head().unwrap().unwrap();
        verify_log(record, &entries, &head, attestor.signer.public_key())
    }

    #[test]
    fn a_finished_chat_completion_is_in_the_signed_log() {
        let dir = tempfile::tempdir().unwrap();
        let node = boot(&dir, "boot-a");
        let response = whole(false);
        let sealed = pending(node).chat(&response).unwrap();
        let record = verify_body(&body(&response, sealed), &Expect::default()).unwrap();
        assert_eq!(record.request_id, "boot-a:0");
        assert_eq!(record.response_id.as_deref(), Some("chatcmpl-9"));
        assert_eq!((record.in_tokens, record.out_tokens), (3, 2));
        assert_eq!(
            record.engine_build.as_deref().map(|b| &b[..6]),
            Some("1.0.0@")
        );
        in_the_log(node, &record).unwrap();
        assert_eq!(node.head().unwrap().unwrap()["seq"], 0);
    }

    #[test]
    fn a_streamed_answer_logs_the_same_digest_as_the_finished_one() {
        for with_calls in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let node = boot(&dir, "boot-a");
            let finished = whole(with_calls);
            let sealed_whole = pending(node).chat(&finished).unwrap();

            let mut stream = pending(node).assemble(None, false);
            let events: Vec<ChatCompletionChunkResponse> = if with_calls {
                vec![
                    chunk(None, Some("th"), None, None, None),
                    chunk(None, Some("ink"), Some(vec![call()]), None, None),
                    chunk(None, None, None, Some("stop"), Some(usage())),
                ]
            } else {
                vec![
                    chunk(Some("Hello"), Some("think"), None, None, None),
                    chunk(Some(" there"), None, None, None, None),
                    chunk(None, None, None, Some("stop"), Some(usage())),
                ]
            };
            for e in &events {
                stream.chunk(e);
            }
            let sealed_stream = stream.seal().unwrap();
            assert_eq!(sealed_stream["msg_sha256"], sealed_whole["msg_sha256"]);
            assert_eq!(sealed_stream["seq"], 1);

            let mut wire: Vec<Value> = events
                .iter()
                .map(|e| serde_json::to_value(e).unwrap())
                .collect();
            wire.push(json!({ "attestation": sealed_stream }));
            let record = verify_stream(&wire, &Expect::default()).unwrap();
            in_the_log(node, &record).unwrap();
        }
    }

    #[test]
    fn an_answer_that_never_finished_is_logged_as_aborted_and_leaves_no_gap() {
        let dir = tempfile::tempdir().unwrap();
        let node = boot(&dir, "boot-a");
        let mut stream = pending(node).assemble(None, false);
        stream.chunk(&chunk(Some("Hel"), None, None, None, None));
        assert!(stream.seal().is_none());
        let mut uncounted = pending(node).assemble(None, false);
        uncounted.chunk(&chunk(Some("Hi"), None, None, Some("stop"), None));
        assert!(uncounted.seal().is_none());
        drop(pending(node));

        let response = whole(false);
        let sealed = pending(node).chat(&response).unwrap();
        let entries = node.range(0, None).unwrap();
        assert_eq!(entries.len(), 4);
        for (seq, entry) in entries.iter().take(3).enumerate() {
            assert_eq!(entry["seq"], seq as u64);
            assert_eq!(entry["finish_reason"], "aborted");
            assert_eq!(entry["msg_sha256"], Value::Null);
            assert_eq!(entry["response_id"], Value::Null);
        }
        let record = verify_body(&body(&response, sealed), &Expect::default()).unwrap();
        in_the_log(node, &record).unwrap();
    }

    #[test]
    fn answers_that_finish_out_of_order_are_chained_in_seq_order() {
        let dir = tempfile::tempdir().unwrap();
        let node = boot(&dir, "boot-a");
        let (first, second) = (pending(node), pending(node));
        let response = whole(false);
        let later = second.chat(&response).unwrap();
        assert!(node.head().unwrap().is_none(), "seq 1 waits for seq 0");
        assert!(node.range(0, None).unwrap().is_empty());
        let earlier = first.chat(&response).unwrap();
        let entries = node.range(0, None).unwrap();
        assert_eq!(
            entries.iter().map(|e| e["seq"].clone()).collect::<Vec<_>>(),
            [json!(0), json!(1)]
        );
        for sealed in [earlier, later] {
            let record = verify_body(&body(&response, sealed), &Expect::default()).unwrap();
            in_the_log(node, &record).unwrap();
        }
        assert_eq!(node.range(1, Some(1)).unwrap().len(), 1);
        assert!(node.range(5, None).unwrap().is_empty());
    }

    #[test]
    fn a_tampered_answer_fails_against_its_record() {
        let dir = tempfile::tempdir().unwrap();
        let node = boot(&dir, "boot-a");
        let response = whole(false);
        let mut forged = body(&response, pending(node).chat(&response).unwrap());
        forged["choices"][0]["message"]["content"] = json!("Goodbye");
        assert_eq!(
            verify_body(&forged, &Expect::default()).unwrap_err(),
            Error::CompletionMismatch
        );
    }

    #[test]
    fn a_record_checked_against_another_boots_log_is_not_in_it() {
        let dir = tempfile::tempdir().unwrap();
        let (a, b) = (boot(&dir, "boot-a"), boot(&dir, "boot-b"));
        let response = whole(false);
        let in_a = pending(a).chat(&response).unwrap();
        let in_b = pending(b).chat(&response).unwrap();
        assert_eq!(in_a["response_id"], in_b["response_id"]);
        assert_eq!(in_a["seq"], in_b["seq"]);
        assert_ne!(in_a["request_id"], in_b["request_id"]);
        let record = verify_body(&body(&response, in_a), &Expect::default()).unwrap();
        in_the_log(a, &record).unwrap();
        assert_eq!(in_the_log(b, &record).unwrap_err(), Error::NotLogged);
    }

    #[test]
    fn a_response_logs_the_one_answer_its_client_reads() {
        let dir = tempfile::tempdir().unwrap();
        let node = boot(&dir, "boot-a");
        let mut two = whole(false);
        two.choices.push(hanzo_engine::Choice {
            finish_reason: "stop".into(),
            index: 1,
            message: message(Some("!"), None),
            logprobs: None,
        });
        let sealed = pending(node).response("resp_1", &two).unwrap();
        let resource = json!({
            "id": "resp_1", "object": "response", "status": "completed",
            "output": [], "output_text": "Hello there!", "reasoning": "thinkthink",
            "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
            "attestation": sealed,
        });
        let record = verify_body(&resource, &Expect::default()).unwrap();
        in_the_log(node, &record).unwrap();
    }

    #[test]
    fn the_request_names_its_record_in_the_seq_header() {
        let dir = tempfile::tempdir().unwrap();
        let node = boot(&dir, "boot-a");
        let mut headers = HeaderMap::new();
        pending(node).stamp(&mut headers);
        assert_eq!(headers[SEQ_HEADER], "boot-a:0");
    }

    #[test]
    fn a_key_others_can_read_is_refused_and_a_short_seed_is_not_a_key() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("identity.key");
        std::fs::write(&path, [7u8; 32]).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        assert!(read_signer(&path)
            .err()
            .unwrap()
            .to_string()
            .contains("readable by others"));
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        assert_eq!(
            read_signer(&path).unwrap().key_id(),
            Signer::from_seed(&[7; 32]).key_id()
        );
        std::fs::write(&path, [7u8; 31]).unwrap();
        assert!(read_signer(&path)
            .err()
            .unwrap()
            .to_string()
            .contains("32-byte seed"));
    }
}
