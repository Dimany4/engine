//! Native in-process Kai decisions runtime (`POST /v1/decisions`, `POST /v1/ai/decisions`).
//!
//! Public `hanzoai/engine` builds have zero compile-time dependency on Kai runtime crates.
//! Instead, when Kai is configured (`[kai]` in `from-config` TOML, `--kai-models` /
//! `--kai-models-dir`, or `HANZO_KAI_MODELS` / `HANZO_KAI_MODELS_DIR`), the server dynamically
//! loads `libkai.so` / `libkai.dylib` / `kai.dll` in-process over a stable C ABI.
//!
//! That keeps Kai checkpoints (`kai`, `kai-1`, `kai-2`, `zkai-2`) in the same address space and
//! GPU context as `hanzo-engine` on a single HTTP listener (no external `kai-cuda` sidecar
//! process), while default public builds remain 100% open-source and green.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::{Extension, Json};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Expected `kai_runtime_abi_version()` from `libkai`.
pub const KAI_RUNTIME_ABI_VERSION: u32 = 1;

/// Maximum length of an inbound `X-Request-Id` adopted verbatim.
const MAX_REQUEST_ID_LEN: usize = 128;

/// Configuration for the optional in-process Kai decisions runtime.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct KaiConfig {
    /// Explicit Kai model specs (e.g. `["kai=/data/models/kai-2", "kai-1=/data/models/kai-1"]`,
    /// `["kai"]`, or a directory containing checkpoints).
    #[serde(default)]
    pub models: Vec<String>,

    /// Directory containing either a single Kai checkpoint (`kai.json` / `rl_agent_config.json`)
    /// or named checkpoint subdirectories (`kai/`, `kai-2/`, `kai-1/`, `zkai-2/`).
    #[serde(default)]
    pub models_dir: Option<PathBuf>,

    /// Device name passed to `libkai` (`gpu`, `cuda`, `metal`, `rocm`, `vulkan`, `cpu`).
    #[serde(default)]
    pub device: Option<String>,

    /// Optional explicit path to `libkai.so` / `libkai.dylib` / `kai.dll`.
    #[serde(default)]
    pub library: Option<PathBuf>,

    /// Optional context reach override in tokens.
    #[serde(default)]
    pub reach: Option<usize>,

    /// Optional maximum queued requests per checkpoint worker before 429 refusal.
    #[serde(default)]
    pub queue: Option<usize>,

    /// Optional queue deadline in milliseconds before 529 refusal.
    #[serde(default)]
    pub deadline_ms: Option<u64>,

    /// Optional org capabilities store directory or S3 URL (`KAI_CAPABILITIES`).
    #[serde(default)]
    pub capabilities: Option<String>,

    /// Optional Zen7 OpenAI-compatible inference URL for `zkai-2` causal escalation.
    /// Defaults to this server's own loopback URL when unset.
    #[serde(default)]
    pub zen7_url: Option<String>,

    /// Optional Zen7 served model ID for `zkai-2` causal escalation.
    #[serde(default)]
    pub zen7_model: Option<String>,
}

impl KaiConfig {
    /// Returns `true` when Kai models or a models directory are configured.
    pub fn is_enabled(&self) -> bool {
        !self.models.is_empty() || self.models_dir.is_some()
    }

    /// Fill unset fields from standard environment variables:
    /// - `HANZO_KAI_MODELS` (comma-separated model specs)
    /// - `HANZO_KAI_MODELS_DIR`
    /// - `HANZO_KAI_DEVICE`
    /// - `HANZO_KAI_LIB`
    /// - `HANZO_KAI_REACH`
    /// - `HANZO_KAI_QUEUE`
    /// - `HANZO_KAI_DEADLINE_MS`
    /// - `KAI_CAPABILITIES`
    /// - `HANZO_ZEN7_URL`
    /// - `HANZO_ZEN7_MODEL`
    pub fn with_env_fallbacks(mut self) -> Self {
        if self.models.is_empty() {
            if let Some(raw) = non_empty_env("HANZO_KAI_MODELS") {
                self.models = raw
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect();
            }
        }
        if self.models_dir.is_none() {
            self.models_dir = non_empty_env("HANZO_KAI_MODELS_DIR").map(PathBuf::from);
        }
        if self.device.is_none() {
            self.device = non_empty_env("HANZO_KAI_DEVICE");
        }
        if self.library.is_none() {
            self.library = non_empty_env("HANZO_KAI_LIB").map(PathBuf::from);
        }
        if self.reach.is_none() {
            self.reach = non_empty_env("HANZO_KAI_REACH").and_then(|s| s.parse().ok());
        }
        if self.queue.is_none() {
            self.queue = non_empty_env("HANZO_KAI_QUEUE").and_then(|s| s.parse().ok());
        }
        if self.deadline_ms.is_none() {
            self.deadline_ms = non_empty_env("HANZO_KAI_DEADLINE_MS").and_then(|s| s.parse().ok());
        }
        if self.capabilities.is_none() {
            self.capabilities = non_empty_env("KAI_CAPABILITIES");
        }
        if self.zen7_url.is_none() {
            self.zen7_url = non_empty_env("HANZO_ZEN7_URL");
        }
        if self.zen7_model.is_none() {
            self.zen7_model = non_empty_env("HANZO_ZEN7_MODEL");
        }
        self
    }

    /// Fill `device`, `zen7_url`, and `zen7_model` defaults from the hosting server when unset.
    pub fn with_server_defaults(
        mut self,
        cpu: bool,
        port: u16,
        default_zen7_model: Option<String>,
    ) -> Self {
        if self.device.is_none() {
            self.device = Some(if cpu { "cpu" } else { "gpu" }.to_string());
        }
        if self.zen7_url.is_none() {
            self.zen7_url = Some(format!("http://127.0.0.1:{port}"));
        }
        if self.zen7_model.is_none() {
            self.zen7_model = default_zen7_model;
        }
        self
    }

    /// Expand `models` and `models_dir` into the exact model spec list passed to `libkai`.
    pub fn resolve_model_specs(&self) -> Result<Vec<String>> {
        let mut specs = Vec::new();
        for spec in &self.models {
            let trimmed = spec.trim();
            if trimmed.is_empty() {
                continue;
            }
            if !trimmed.contains('=') {
                let p = Path::new(trimmed);
                if p.is_dir() && !is_checkpoint_dir(p) {
                    specs.extend(discover_checkpoints_in_dir(p)?);
                    continue;
                }
            }
            specs.push(trimmed.to_string());
        }
        if let Some(dir) = &self.models_dir {
            if !dir.is_dir() {
                anyhow::bail!(
                    "Kai models_dir does not exist or is not a directory: {}",
                    dir.display()
                );
            }
            if is_checkpoint_dir(dir) {
                specs.push(format!("kai={}", dir.display()));
            } else {
                specs.extend(discover_checkpoints_in_dir(dir)?);
            }
        }
        Ok(specs)
    }
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn is_checkpoint_dir(dir: &Path) -> bool {
    dir.join("kai.json").is_file() || dir.join("rl_agent_config.json").is_file()
}

fn discover_checkpoints_in_dir(dir: &Path) -> Result<Vec<String>> {
    let mut children: Vec<(String, PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() && is_checkpoint_dir(&path) {
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                children.push((name.to_string(), path));
            }
        }
    }
    if children.is_empty() {
        anyhow::bail!(
            "No Kai checkpoints (kai.json or rl_agent_config.json) found under {}",
            dir.display()
        );
    }
    children.sort_by(|a, b| a.0.cmp(&b.0));

    let has_explicit_kai = children.iter().any(|(name, _)| name == "kai");
    let mut specs = Vec::with_capacity(children.len());
    for (name, path) in children {
        let id = match name.as_str() {
            "kai" => "kai",
            "kai-2" | "kai2" if !has_explicit_kai => "kai",
            "kai-2" | "kai2" => "kai-2",
            "kai-1" | "kai1" => "kai-1",
            "zkai-2" | "zkai" | "zkai2" => "zkai-2",
            other => other,
        };
        specs.push(format!("{id}={}", path.display()));
    }
    Ok(specs)
}

/// Platform shared library filename for `libkai`.
pub const fn libkai_filename() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "libkai.dylib"
    }
    #[cfg(target_os = "windows")]
    {
        "kai.dll"
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        "libkai.so"
    }
}

/// Candidate filesystem paths checked when locating `libkai` automatically.
pub fn libkai_search_paths(explicit: Option<&Path>) -> Vec<PathBuf> {
    if let Some(path) = explicit {
        return vec![path.to_path_buf()];
    }
    let name = libkai_filename();
    let mut paths = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            paths.push(dir.join(name));
            if let Some(parent) = dir.parent() {
                paths.push(parent.join("lib").join(name));
            }
        }
    }
    if let Some(home) = dirs::home_dir() {
        paths.push(home.join(".hanzo").join("lib").join(name));
    }
    #[cfg(unix)]
    {
        paths.push(PathBuf::from("/usr/local/lib").join(name));
        paths.push(PathBuf::from("/usr/lib").join(name));
    }
    // Fallback to OS dynamic loader search path (`LD_LIBRARY_PATH` / `DYLD_LIBRARY_PATH` / `PATH`).
    paths.push(PathBuf::from(name));
    paths
}

/// Model descriptor returned by `libkai`'s `kai_runtime_models` C ABI.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct KaiModelDescriptor {
    pub id: String,
    #[serde(default)]
    pub created: Option<u64>,
    #[serde(default)]
    pub owned_by: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub backbone: Option<String>,
}

/// Decoded HTTP response envelope returned by `kai_runtime_decide_http`.
#[derive(Debug, Clone, Deserialize)]
struct KaiHttpEnvelope {
    status: u16,
    body: Value,
    #[serde(default)]
    retry_after_ms: Option<u64>,
}

/// Axum extension carrying the optional in-process Kai decisions runtime.
#[derive(Clone, Default)]
pub struct KaiExtension(pub Option<KaiRuntime>);

/// Handle to an in-process Kai decisions runtime loaded from `libkai`.
#[derive(Clone)]
pub struct KaiRuntime {
    #[cfg(feature = "kai")]
    inner: Arc<ffi::KaiRuntimeInner>,
    #[cfg(feature = "kai")]
    local_backbone: bool,
    #[cfg(not(feature = "kai"))]
    _private: (),
}

impl KaiRuntime {
    /// Load `libkai` and initialize an in-process Kai runtime for `config`.
    ///
    /// Blocks while checkpoints are loaded onto the target device; call from
    /// `tokio::task::spawn_blocking` inside an async context.
    #[cfg(feature = "kai")]
    pub fn load(config: &KaiConfig) -> Result<Self> {
        Ok(Self {
            inner: Arc::new(ffi::KaiRuntimeInner::open(config)?),
            local_backbone: config.zen7_url.as_deref().is_some_and(|url| {
                url.strip_prefix("http://127.0.0.1:")
                    .and_then(|p| p.parse::<u16>().ok())
                    .is_some_and(|p| p != 0)
            }) && matches!(
                config.zen7_model.as_deref(),
                Some("zen7" | "zen7-coder")
            ),
        })
    }

    /// Unavailable when compiled without the `kai` Cargo feature.
    #[cfg(not(feature = "kai"))]
    pub fn load(_config: &KaiConfig) -> Result<Self> {
        anyhow::bail!(
            "Kai decisions runtime requires building hanzo-server-core with `--features kai`"
        );
    }

    /// Served Kai model descriptors (`kai`, `kai-1`, `kai-2`, `zkai-2`, ...).
    pub fn models(&self) -> &[KaiModelDescriptor] {
        #[cfg(feature = "kai")]
        {
            &self.inner.models
        }
        #[cfg(not(feature = "kai"))]
        {
            &[]
        }
    }

    /// Path of the loaded `libkai` shared library.
    pub fn library_path(&self) -> &Path {
        #[cfg(feature = "kai")]
        {
            &self.inner.library_path
        }
        #[cfg(not(feature = "kai"))]
        {
            Path::new("")
        }
    }

    #[cfg(feature = "kai")]
    pub(crate) fn supports_enso(&self, model: &str) -> bool {
        self.local_backbone && self.models().iter().any(|m| m.id == model)
    }

    // Only the latest user task goes to an explicitly configured local decision
    // head. No history, tool results, tenant headers or caller-provided URL.
    #[cfg(feature = "kai")]
    pub(crate) async fn enso_task(&self, model: &str, text: &str) -> Option<hanzo_router::Task> {
        if !self.supports_enso(model) {
            return None;
        }
        let body = json!({"model":model,"state":text,"questions":{"route":{"type":"choice",
            "instructions":"Does this task require software engineering?",
            "criteria":{"coding":"Programming, debugging, tests, or code review","general":"Other tasks"}}}});
        let result = self
            .decide_http(
                &HeaderMap::new(),
                Bytes::from(serde_json::to_vec(&body).ok()?),
            )
            .await
            .ok()?;
        if !(200..300).contains(&result.status) {
            return None;
        }
        match result.body.pointer("/answers/route/choice")?.as_str()? {
            "coding" => Some(hanzo_router::Task::Code),
            "general" => Some(hanzo_router::Task::General),
            _ => None,
        }
    }

    /// Execute one HTTP `/v1/decisions` request on Tokio's blocking pool.
    #[cfg(feature = "kai")]
    async fn decide_http(&self, headers: &HeaderMap, body: Bytes) -> Result<KaiHttpEnvelope> {
        let inner = self.inner.clone();
        let content_encoding = header_string(headers, "content-encoding");
        let org_id = header_string(headers, "x-org-id");
        let capabilities = header_string(headers, "x-org-capabilities");
        let capture = header_string(headers, "x-capture");

        tokio::task::spawn_blocking(move || {
            inner.decide_http(
                &body,
                content_encoding.as_deref(),
                org_id.as_deref(),
                capabilities.as_deref(),
                capture.as_deref(),
            )
        })
        .await
        .map_err(|e| anyhow::anyhow!("Kai decision worker panicked: {e}"))?
    }
}

#[cfg(feature = "kai")]
fn header_string(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .map(|v| String::from_utf8_lossy(v.as_bytes()).into_owned())
}

/// Adopt a safe inbound `X-Request-Id` (1..=128 printable ASCII chars) or mint `req_<32 hex>`.
fn request_id(inbound: Option<&HeaderValue>) -> String {
    inbound
        .map(HeaderValue::as_bytes)
        .filter(|b| {
            (1..=MAX_REQUEST_ID_LEN).contains(&b.len()) && b.iter().all(|c| c.is_ascii_graphic())
        })
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .unwrap_or_else(|| format!("req_{}", uuid::Uuid::new_v4().simple()))
}

fn json_response(
    status: StatusCode,
    body: &Value,
    rid: &str,
    retry_after_ms: Option<u64>,
) -> Response {
    let mut res = (status, Json(body)).into_response();
    if let Ok(val) = HeaderValue::from_str(rid) {
        res.headers_mut().insert("x-request-id", val);
    }
    if let Some(ms) = retry_after_ms {
        res.headers_mut().insert(
            header::RETRY_AFTER,
            HeaderValue::from(ms.div_ceil(1000).max(1)),
        );
        res.headers_mut()
            .insert("retry-after-ms", HeaderValue::from(ms));
    }
    res
}

/// `POST /v1/decisions` and `POST /v1/ai/decisions`.
pub async fn decisions(
    Extension(kai): Extension<KaiExtension>,
    headers: HeaderMap,
    body: std::result::Result<Bytes, BytesRejection>,
) -> Response {
    let rid = request_id(headers.get("x-request-id"));

    let Some(runtime) = kai.0 else {
        let message = if cfg!(feature = "kai") {
            "Kai decisions runtime is not loaded. Configure [kai] in your server TOML, pass --kai-models / --kai-models-dir, or set HANZO_KAI_MODELS / HANZO_KAI_MODELS_DIR with libkai installed."
        } else {
            "Kai decisions runtime is not enabled in this build. Rebuild with `--features kai` and install libkai."
        };
        return json_response(
            StatusCode::NOT_IMPLEMENTED,
            &json!({
                "error": {
                    "code": 501,
                    "message": message,
                }
            }),
            &rid,
            None,
        );
    };

    let raw = match body {
        Ok(b) => b,
        Err(e) => {
            let (status, code, msg) = if e.status() == StatusCode::PAYLOAD_TOO_LARGE {
                (
                    StatusCode::PAYLOAD_TOO_LARGE,
                    json!("request_too_long"),
                    format!("body exceeds limit: {}", e.body_text()),
                )
            } else {
                (
                    StatusCode::BAD_REQUEST,
                    json!(400),
                    format!("body: {}", e.body_text()),
                )
            };
            return json_response(
                status,
                &json!({
                    "error": {
                        "code": code,
                        "message": msg,
                    }
                }),
                &rid,
                None,
            );
        }
    };

    #[cfg(feature = "kai")]
    match runtime.decide_http(&headers, raw).await {
        Ok(env) => {
            let status = StatusCode::from_u16(env.status).unwrap_or(StatusCode::BAD_GATEWAY);
            json_response(status, &env.body, &rid, env.retry_after_ms)
        }
        Err(e) => {
            tracing::error!("kai decisions error ({rid}): {e:#}");
            json_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &json!({
                    "error": {
                        "code": 500,
                        "message": format!("kai runtime error: {e}"),
                    }
                }),
                &rid,
                None,
            )
        }
    }

    #[cfg(not(feature = "kai"))]
    {
        let _ = (runtime, raw);
        json_response(
            StatusCode::NOT_IMPLEMENTED,
            &json!({
                "error": {
                    "code": 501,
                    "message": "Kai decisions runtime requires building with `--features kai`.",
                }
            }),
            &rid,
            None,
        )
    }
}

#[cfg(feature = "kai")]
mod ffi {
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::path::PathBuf;

    use anyhow::{anyhow, Context, Result};
    use libloading::Library;
    use serde::Serialize;

    use super::{
        libkai_search_paths, KaiConfig, KaiHttpEnvelope, KaiModelDescriptor,
        KAI_RUNTIME_ABI_VERSION,
    };

    type FnAbiVersion = unsafe extern "C" fn() -> u32;
    type FnRuntimeOpen = unsafe extern "C" fn(*const c_char) -> *mut c_void;
    type FnRuntimeModels = unsafe extern "C" fn(*mut c_void) -> *mut c_char;
    type FnRuntimeDecideHttp = unsafe extern "C" fn(
        *mut c_void,
        *const u8,
        usize,
        *const c_char,
        *const c_char,
        *const c_char,
        *const c_char,
    ) -> *mut c_char;
    type FnRuntimeClose = unsafe extern "C" fn(*mut c_void);
    type FnError = unsafe extern "C" fn() -> *mut c_char;
    type FnFree = unsafe extern "C" fn(*mut c_char);

    #[derive(Serialize)]
    struct OpenPayload<'a> {
        models: Vec<String>,
        device: &'a str,
        #[serde(skip_serializing_if = "Option::is_none")]
        reach: Option<usize>,
        #[serde(skip_serializing_if = "Option::is_none")]
        queue: Option<usize>,
        #[serde(skip_serializing_if = "Option::is_none")]
        deadline_ms: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        capabilities: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        zen7_url: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        zen7_model: Option<&'a str>,
    }

    pub(super) struct KaiRuntimeInner {
        handle: *mut c_void,
        pub(super) models: Vec<KaiModelDescriptor>,
        pub(super) library_path: PathBuf,
        fn_decide_http: FnRuntimeDecideHttp,
        fn_close: FnRuntimeClose,
        fn_error: FnError,
        fn_free: FnFree,
        // Keep the dynamic library loaded until after `Drop` closes `handle`.
        _lib: Library,
    }

    // SAFETY: `libkai`'s runtime handle wraps `Arc<kai::registry::Registry>` and a multi-threaded
    // `tokio::runtime::Runtime`; concurrent `kai_runtime_decide_http` calls are explicitly
    // documented as thread-safe, and `kai_runtime_close` only runs once in `Drop` when the last
    // `Arc<KaiRuntimeInner>` reference is dropped.
    unsafe impl Send for KaiRuntimeInner {}
    unsafe impl Sync for KaiRuntimeInner {}

    impl Drop for KaiRuntimeInner {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                // SAFETY: `handle` came from `kai_runtime_open`, no calls are in flight because
                // this is the final `Arc` drop, and `_lib` is still alive during `Drop::drop`.
                unsafe { (self.fn_close)(self.handle) };
                self.handle = std::ptr::null_mut();
            }
        }
    }

    impl KaiRuntimeInner {
        pub(super) fn open(config: &KaiConfig) -> Result<Self> {
            let models = config.resolve_model_specs()?;
            let (lib, library_path) = load_library(config.library.as_deref())?;

            // SAFETY: Symbols follow the versioned `libkai` C ABI. Function pointers remain valid
            // for the lifetime of `_lib`, which is owned by `KaiRuntimeInner` and dropped last.
            let (fn_abi_version, fn_open, fn_models, fn_decide_http, fn_close, fn_error, fn_free) = unsafe {
                let abi: FnAbiVersion = *lib
                    .get::<FnAbiVersion>(b"kai_runtime_abi_version\0")
                    .context("libkai is missing symbol `kai_runtime_abi_version` (install a libkai build supporting runtime ABI v1)")?;
                let open: FnRuntimeOpen = *lib
                    .get::<FnRuntimeOpen>(b"kai_runtime_open\0")
                    .context("libkai is missing symbol `kai_runtime_open`")?;
                let models_fn: FnRuntimeModels = *lib
                    .get::<FnRuntimeModels>(b"kai_runtime_models\0")
                    .context("libkai is missing symbol `kai_runtime_models`")?;
                let decide: FnRuntimeDecideHttp = *lib
                    .get::<FnRuntimeDecideHttp>(b"kai_runtime_decide_http\0")
                    .context("libkai is missing symbol `kai_runtime_decide_http`")?;
                let close: FnRuntimeClose = *lib
                    .get::<FnRuntimeClose>(b"kai_runtime_close\0")
                    .context("libkai is missing symbol `kai_runtime_close`")?;
                let err: FnError = *lib
                    .get::<FnError>(b"kai_error\0")
                    .context("libkai is missing symbol `kai_error`")?;
                let free: FnFree = *lib
                    .get::<FnFree>(b"kai_free\0")
                    .context("libkai is missing symbol `kai_free`")?;
                (abi, open, models_fn, decide, close, err, free)
            };

            let abi = unsafe { fn_abi_version() };
            if abi != KAI_RUNTIME_ABI_VERSION {
                anyhow::bail!(
                    "libkai ABI mismatch at {}: expected version {KAI_RUNTIME_ABI_VERSION}, got {abi}",
                    library_path.display()
                );
            }

            let payload = OpenPayload {
                models,
                device: config.device.as_deref().unwrap_or("gpu"),
                reach: config.reach,
                queue: config.queue,
                deadline_ms: config.deadline_ms,
                capabilities: config.capabilities.as_deref(),
                zen7_url: config.zen7_url.as_deref(),
                zen7_model: config.zen7_model.as_deref(),
            };
            let payload_json = CString::new(serde_json::to_string(&payload)?)?;

            let handle = unsafe { fn_open(payload_json.as_ptr()) };
            if handle.is_null() {
                let err = take_error(fn_error, fn_free)
                    .unwrap_or_else(|| "unknown error in kai_runtime_open".to_string());
                anyhow::bail!("kai_runtime_open failed: {err}");
            }

            let models_ptr = unsafe { fn_models(handle) };
            if models_ptr.is_null() {
                let err = take_error(fn_error, fn_free)
                    .unwrap_or_else(|| "unknown error in kai_runtime_models".to_string());
                unsafe { fn_close(handle) };
                anyhow::bail!("kai_runtime_models failed: {err}");
            }
            let models_json = take_string(models_ptr, fn_free);
            let model_descriptors: Vec<KaiModelDescriptor> = match models_json
                .and_then(|s| serde_json::from_str(&s).map_err(anyhow::Error::from))
            {
                Ok(v) => v,
                Err(e) => {
                    unsafe { fn_close(handle) };
                    return Err(e.context("invalid JSON returned by kai_runtime_models"));
                }
            };

            Ok(Self {
                handle,
                models: model_descriptors,
                library_path,
                fn_decide_http,
                fn_close,
                fn_error,
                fn_free,
                _lib: lib,
            })
        }

        pub(super) fn decide_http(
            &self,
            body: &[u8],
            content_encoding: Option<&str>,
            org_id: Option<&str>,
            capabilities: Option<&str>,
            capture: Option<&str>,
        ) -> Result<KaiHttpEnvelope> {
            let c_enc = opt_cstring(content_encoding)?;
            let c_org = opt_cstring(org_id)?;
            let c_cap = opt_cstring(capabilities)?;
            let c_capture = opt_cstring(capture)?;

            let out = unsafe {
                (self.fn_decide_http)(
                    self.handle,
                    body.as_ptr(),
                    body.len(),
                    c_enc.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                    c_org.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                    c_cap.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                    c_capture.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
                )
            };
            if out.is_null() {
                let err = take_error(self.fn_error, self.fn_free)
                    .unwrap_or_else(|| "unknown error in kai_runtime_decide_http".to_string());
                return Err(anyhow!(err));
            }
            let json = take_string(out, self.fn_free)?;
            serde_json::from_str(&json)
                .context("invalid JSON envelope returned by kai_runtime_decide_http")
        }
    }

    fn opt_cstring(s: Option<&str>) -> Result<Option<CString>> {
        match s {
            None => Ok(None),
            Some(v) => {
                Ok(Some(CString::new(v).map_err(|_| {
                    anyhow!("header contains interior NUL byte")
                })?))
            }
        }
    }

    fn take_string(ptr: *mut c_char, fn_free: FnFree) -> Result<String> {
        let res = unsafe { CStr::from_ptr(ptr) }
            .to_str()
            .map(str::to_string)
            .map_err(anyhow::Error::from);
        unsafe { fn_free(ptr) };
        res
    }

    fn take_error(fn_error: FnError, fn_free: FnFree) -> Option<String> {
        let ptr = unsafe { fn_error() };
        if ptr.is_null() {
            return None;
        }
        take_string(ptr, fn_free).ok()
    }

    fn load_library(explicit: Option<&std::path::Path>) -> Result<(Library, PathBuf)> {
        let candidates = libkai_search_paths(explicit);
        let mut errors = Vec::new();
        for candidate in &candidates {
            // Skip nonexistent absolute paths so the error summary stays concise.
            if candidate.is_absolute() && !candidate.exists() && explicit.is_none() {
                continue;
            }
            // SAFETY: Loading the user/operator-installed `libkai` shared library.
            match unsafe { Library::new(candidate) } {
                Ok(lib) => return Ok((lib, candidate.clone())),
                Err(e) => errors.push(format!("{}: {e}", candidate.display())),
            }
        }
        anyhow::bail!(
            "Failed to load `{}` (searched: {}). Install `libkai` into `~/.hanzo/lib/` or set `HANZO_KAI_LIB` / `[kai].library`. Errors: {}",
            super::libkai_filename(),
            candidates
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>()
                .join(", "),
            errors.join("; ")
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::routing::post;
    use axum::Router;

    #[test]
    fn request_id_adopts_valid_and_mints_invalid() {
        let ok = HeaderValue::from_static("req_abc-123.XYZ");
        assert_eq!(request_id(Some(&ok)), "req_abc-123.XYZ");

        let empty = HeaderValue::from_static("");
        assert!(request_id(Some(&empty)).starts_with("req_"));
        assert_eq!(request_id(Some(&empty)).len(), 36);

        let with_space = HeaderValue::from_static("bad id");
        assert!(request_id(Some(&with_space)).starts_with("req_"));

        let too_long = HeaderValue::from_str(&"a".repeat(MAX_REQUEST_ID_LEN + 1)).unwrap();
        assert!(request_id(Some(&too_long)).starts_with("req_"));

        assert!(request_id(None).starts_with("req_"));
    }

    #[test]
    fn models_dir_discovers_single_and_multi_checkpoints() {
        let tmp = tempfile::tempdir().unwrap();

        // Multi-checkpoint directory (`kai-2/` + `kai-1/` -> primary `kai` + `kai-1`).
        let kai2 = tmp.path().join("kai-2");
        let kai1 = tmp.path().join("kai-1");
        std::fs::create_dir_all(&kai2).unwrap();
        std::fs::create_dir_all(&kai1).unwrap();
        std::fs::write(kai2.join("kai.json"), "{}").unwrap();
        std::fs::write(kai1.join("kai.json"), "{}").unwrap();

        let cfg = KaiConfig {
            models_dir: Some(tmp.path().to_path_buf()),
            ..Default::default()
        };
        let specs = cfg.resolve_model_specs().unwrap();
        assert_eq!(specs.len(), 2);
        assert!(specs.contains(&format!("kai={}", kai2.display())));
        assert!(specs.contains(&format!("kai-1={}", kai1.display())));

        // Single checkpoint directory directly.
        let single_cfg = KaiConfig {
            models_dir: Some(kai2.clone()),
            ..Default::default()
        };
        assert_eq!(
            single_cfg.resolve_model_specs().unwrap(),
            vec![format!("kai={}", kai2.display())]
        );
    }

    #[test]
    fn explicit_model_specs_pass_through() {
        let cfg = KaiConfig {
            models: vec![
                "kai=/models/kai-2".to_string(),
                "kai-1=/models/kai-1".to_string(),
            ],
            ..Default::default()
        };
        assert!(cfg.is_enabled());
        assert_eq!(
            cfg.resolve_model_specs().unwrap(),
            vec!["kai=/models/kai-2", "kai-1=/models/kai-1"]
        );
    }

    #[tokio::test]
    async fn decisions_routes_return_501_when_kai_not_loaded() {
        let app = Router::new()
            .route("/v1/decisions", post(decisions))
            .route("/v1/ai/decisions", post(decisions))
            .layer(Extension(KaiExtension::default()));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        for path in ["/v1/decisions", "/v1/ai/decisions"] {
            let resp = client
                .post(format!("http://{addr}{path}"))
                .header("x-request-id", "test-req-501")
                .json(&json!({"model": "kai", "state": "hello", "questions": {}}))
                .send()
                .await
                .unwrap();
            assert_eq!(resp.status(), StatusCode::NOT_IMPLEMENTED);
            assert_eq!(
                resp.headers()
                    .get("x-request-id")
                    .and_then(|v| v.to_str().ok()),
                Some("test-req-501")
            );
            let body: Value = resp.json().await.unwrap();
            assert_eq!(body["error"]["code"], json!(501));
            assert!(body["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .contains("Kai"));
        }

        server.abort();
    }

    /// End-to-end test loading a real `libkai` shared library when `HANZO_TEST_LIBKAI` is set.
    #[cfg(feature = "kai")]
    #[tokio::test]
    async fn live_libkai_roundtrip_over_http_when_env_set() {
        let Ok(lib_path) = std::env::var("HANZO_TEST_LIBKAI") else {
            return;
        };
        let cfg = KaiConfig {
            models: Vec::new(),
            device: Some("cpu".to_string()),
            library: Some(PathBuf::from(lib_path)),
            ..Default::default()
        };
        let rt = KaiRuntime::load(&cfg).expect("libkai must open cleanly with empty models");
        assert!(rt.models().is_empty());

        let app = Router::new()
            .route("/v1/decisions", post(decisions))
            .route("/v1/ai/decisions", post(decisions))
            .layer(Extension(KaiExtension(Some(rt))));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        for path in ["/v1/decisions", "/v1/ai/decisions"] {
            let resp = client
                .post(format!("http://{addr}{path}"))
                .header("x-request-id", "live-libkai-test")
                .json(&json!({
                    "model": "kai",
                    "state": "The sky is blue.",
                    "questions": {
                        "blue": {"type": "noul", "instructions": "Is the sky blue?"}
                    }
                }))
                .send()
                .await
                .unwrap();
            // Empty registry cleanly returns 503 Unavailable ("this server runs ...") from libkai!
            assert_eq!(resp.status(), StatusCode::SERVICE_UNAVAILABLE);
            assert_eq!(
                resp.headers()
                    .get("x-request-id")
                    .and_then(|v| v.to_str().ok()),
                Some("live-libkai-test")
            );
            let body: Value = resp.json().await.unwrap();
            assert_eq!(body["error"]["code"], json!(503));
        }

        server.abort();
    }
}
