//! Named SwitchLinear MoE LoRA adapter registry and lazy LRU pool for Zen 7 multi-SKU serving.
//!
//! `zen7`, `zen7-coder`, and `zen7-cyber` share ~90%+ identical base weights (layers `L0..23`,
//! embeddings, vision, MTP, and the 21.7 GiB `Zen7-35B-A3B-PLE-Q8_0.gguf` table). Only the
//! `L24..39` routed-expert SwitchLinear LoRA deltas (`coder_multiteacher_l24_39_qlora` and
//! `cyber_l24_39_qlora_isis`) differ.
//!
//! This module provides:
//! - [`SwitchLinearAdapterSpec`]: declarative metadata for a named `L24..39` routed-expert LoRA.
//! - [`SwitchLinearExpertDelta`]: per-layer, per-projection (`gate_proj`, `up_proj`, `down_proj`)
//!   low-rank `(lora_a, lora_b, scale)` tensors with exact residual math
//!   `delta(x) = scale * (x @ A_e^T) @ B_e^T`.
//! - [`SwitchLinearAdapterRegistry`] & [`LazyAdapterPool`]: SKU-keyed registry (`zen7`,
//!   `zen7-coder`, `zen7-cyber`) with byte-budgeted LRU eviction and RAII [`AdapterPin`] guards
//!   so in-flight requests are never evicted while sharing one immutable resident backbone + PLE.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::File;
use std::io::Read;
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use hanzo_ml::{DType, Device, Result, Tensor};
use sha2::{Digest, Sha256};

const STREAM_CHUNK_BYTES: usize = 8 * 1024 * 1024;
const CANONICAL_META_FILES: &[&str] = &["config.json", "tokenizer.json", "tokenizer_config.json"];
const RELEASE_MANIFEST_FILENAME: &str = "zen_release_manifest.json";
const ADAPTER_MANIFEST_FILENAME: &str = "zen_adapter_manifest.json";
const ADAPTER_CONFIG_FILENAME: &str = "adapter_config.json";

/// Fail-closed lineage errors when verifying SwitchLinear adapters against a canonical base checkpoint.
#[derive(Debug, thiserror::Error)]
pub enum AdapterLineageError {
    #[error(
        "BaseMismatch for adapter '{adapter_name}' (sku='{sku}'): \
         adapter parent_base_sha256={actual_base_sha256} != loaded canonical_base_sha256={expected_base_sha256}"
    )]
    BaseMismatch {
        sku: String,
        adapter_name: String,
        expected_base_sha256: String,
        actual_base_sha256: String,
    },
    #[error(
        "MissingParentBaseSha256 for adapter '{adapter_name}' (sku='{sku}'): \
         adapter has no valid 64-hex parent_base_sha256 (fail-closed)"
    )]
    MissingParentBaseSha256 { sku: String, adapter_name: String },
    #[error(
        "MissingCanonicalBaseSha256 for sku='{sku}': \
         registry has no canonical_base_sha256 bound (fail-closed)"
    )]
    MissingCanonicalBaseSha256 { sku: String },
    #[error("Invalid lineage manifest at {}: {reason}", path.display())]
    InvalidManifest { path: PathBuf, reason: String },
    #[error("I/O error during adapter lineage verification: {0}")]
    Io(#[from] std::io::Error),
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn sha256_file_streaming(path: &Path) -> std::result::Result<String, AdapterLineageError> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Computes the deterministic `canonical_base_sha256` over a checkpoint directory's canonical
/// weight shards (`*.safetensors` excluding `adapters.safetensors`, `*.gguf`), `config.json`,
/// `tokenizer.json`, `tokenizer_config.json`, and any co-located PLE tables.
///
/// Byte-for-byte identical to `zen_release_gate.py::compute_canonical_base_sha256`.
pub fn compute_canonical_base_sha256(
    base_dir: &Path,
) -> std::result::Result<String, AdapterLineageError> {
    if !base_dir.is_dir() {
        return Err(AdapterLineageError::InvalidManifest {
            path: base_dir.to_path_buf(),
            reason: "checkpoint directory does not exist".to_string(),
        });
    }

    let mut selected: BTreeMap<String, PathBuf> = BTreeMap::new();
    for entry in std::fs::read_dir(base_dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.') || name.contains(".bak") {
            continue;
        }
        let include = CANONICAL_META_FILES.contains(&name)
            || (name.ends_with(".safetensors") && name != "adapters.safetensors")
            || name.ends_with(".gguf");
        if include {
            selected.insert(name.to_string(), path);
        }
    }

    if selected.is_empty() {
        return Err(AdapterLineageError::InvalidManifest {
            path: base_dir.to_path_buf(),
            reason: "no canonical checkpoint files (*.safetensors, *.gguf, config.json) found"
                .to_string(),
        });
    }

    let mut outer = Sha256::new();
    for (name, path) in &selected {
        let digest = sha256_file_streaming(path)?;
        outer.update(name.as_bytes());
        outer.update(b"\0");
        outer.update(digest.as_bytes());
        outer.update(b"\n");
    }
    Ok(hex::encode(outer.finalize()))
}

/// Reads `parent_base_sha256` from `zen_adapter_manifest.json` and/or `adapter_config.json`,
/// rejecting fail-closed if both exist and disagree.
pub fn read_adapter_parent_base_sha256(
    adapter_dir: &Path,
) -> std::result::Result<Option<String>, AdapterLineageError> {
    let read_field = |path: &Path| -> std::result::Result<Option<String>, AdapterLineageError> {
        if !path.is_file() {
            return Ok(None);
        }
        let raw = std::fs::read_to_string(path)?;
        let val: serde_json::Value =
            serde_json::from_str(&raw).map_err(|e| AdapterLineageError::InvalidManifest {
                path: path.to_path_buf(),
                reason: format!("invalid JSON: {e}"),
            })?;
        Ok(val
            .get("parent_base_sha256")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string()))
    };

    let am_path = adapter_dir.join(ADAPTER_MANIFEST_FILENAME);
    let cfg_path = adapter_dir.join(ADAPTER_CONFIG_FILENAME);
    let am_sha = read_field(&am_path)?;
    let cfg_sha = read_field(&cfg_path)?;

    if let (Some(a), Some(c)) = (&am_sha, &cfg_sha) {
        if a != c {
            return Err(AdapterLineageError::InvalidManifest {
                path: am_path,
                reason: format!(
                    "conflicting parent_base_sha256: {ADAPTER_MANIFEST_FILENAME}={a} vs {ADAPTER_CONFIG_FILENAME}={c}"
                ),
            });
        }
    }
    Ok(am_sha.or(cfg_sha))
}

/// Canonical routed-expert projection targeted by Zen 7 SwitchLinear QLoRA adapters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SwitchLinearProjection {
    Gate,
    Up,
    Down,
}

impl SwitchLinearProjection {
    pub fn suffix(self) -> &'static str {
        match self {
            Self::Gate => "gate_proj",
            Self::Up => "up_proj",
            Self::Down => "down_proj",
        }
    }
}

/// Declarative descriptor for a named SwitchLinear MoE LoRA adapter (e.g. `L24..=39`).
#[derive(Clone, Debug, PartialEq)]
pub struct SwitchLinearAdapterSpec {
    pub name: String,
    pub sku: String,
    pub safetensors_path: PathBuf,
    pub rank: usize,
    pub scale: f32,
    pub layers: RangeInclusive<usize>,
    pub num_experts: usize,
    /// Required canonical SHA-256 of the base checkpoint this adapter was trained/verified against.
    pub parent_base_sha256: Option<String>,
}

impl SwitchLinearAdapterSpec {
    /// Canonical `zen7-coder` (`coder_multiteacher_l24_39_qlora`, rank 16, scale 2.0, L24..=39).
    pub fn zen7_coder(path: impl Into<PathBuf>) -> Self {
        Self {
            name: "coder_multiteacher_l24_39_qlora".to_string(),
            sku: "zen7-coder".to_string(),
            safetensors_path: path.into(),
            rank: 16,
            scale: 2.0,
            layers: 24..=39,
            num_experts: 256,
            parent_base_sha256: None,
        }
    }

    /// Canonical `zen7-cyber` (`cyber_l24_39_qlora_isis`, rank 4, scale 4.0, L24..=39).
    pub fn zen7_cyber(path: impl Into<PathBuf>) -> Self {
        Self {
            name: "cyber_l24_39_qlora_isis".to_string(),
            sku: "zen7-cyber".to_string(),
            safetensors_path: path.into(),
            rank: 4,
            scale: 4.0,
            layers: 24..=39,
            num_experts: 256,
            parent_base_sha256: None,
        }
    }

    /// Binds an explicit `parent_base_sha256` to this adapter spec.
    pub fn with_parent_base_sha256(mut self, sha: impl Into<String>) -> Self {
        self.parent_base_sha256 = Some(sha.into());
        self
    }

    /// Loads `parent_base_sha256` from `zen_adapter_manifest.json` or `adapter_config.json` in `adapter_dir`.
    pub fn with_parent_base_from_dir(
        mut self,
        adapter_dir: &Path,
    ) -> std::result::Result<Self, AdapterLineageError> {
        self.parent_base_sha256 = read_adapter_parent_base_sha256(adapter_dir)?;
        Ok(self)
    }
}

/// Low-rank routed-expert delta for one `(layer_idx, projection)` SwitchLinear module.
///
/// Shapes:
/// - `lora_a`: `[num_experts, rank, in_dim]`
/// - `lora_b`: `[num_experts, out_dim, rank]`
#[derive(Clone, Debug)]
pub struct SwitchLinearExpertDelta {
    pub lora_a: Tensor,
    pub lora_b: Tensor,
    pub scale: f32,
}

impl SwitchLinearExpertDelta {
    pub fn new(lora_a: Tensor, lora_b: Tensor, scale: f32) -> Result<Self> {
        let a_dims = lora_a.dims3()?;
        let b_dims = lora_b.dims3()?;
        if a_dims.0 != b_dims.0 || a_dims.1 != b_dims.2 {
            hanzo_ml::bail!(
                "SwitchLinearExpertDelta shape mismatch: lora_a={:?} vs lora_b={:?}",
                a_dims,
                b_dims
            );
        }
        Ok(Self {
            lora_a,
            lora_b,
            scale,
        })
    }

    /// Exact resident byte footprint of `(lora_a, lora_b)` on its target device.
    pub fn resident_bytes(&self) -> usize {
        let a = self.lora_a.elem_count() * self.lora_a.dtype().size_in_bytes();
        let b = self.lora_b.elem_count() * self.lora_b.dtype().size_in_bytes();
        a.saturating_add(b)
    }

    /// Computes `scale * (x @ A_e^T) @ B_e^T` for a batch of tokens `x: [tokens, in_dim]`
    /// routed to expert `expert_idx`.
    pub fn apply_expert_delta(&self, x: &Tensor, expert_idx: usize) -> Result<Tensor> {
        let a_e = self.lora_a.get(expert_idx)?; // [rank, in_dim]
        let b_e = self.lora_b.get(expert_idx)?; // [out_dim, rank]
        let x_f = if x.dtype() != a_e.dtype() {
            x.to_dtype(a_e.dtype())?
        } else {
            x.clone()
        };
        let hidden = x_f.matmul(&a_e.t()?)?; // [tokens, rank]
        let delta = hidden.matmul(&b_e.t()?)?; // [tokens, out_dim]
        let scaled = (delta * f64::from(self.scale))?;
        if scaled.dtype() != x.dtype() {
            scaled.to_dtype(x.dtype())
        } else {
            Ok(scaled)
        }
    }
}

/// Fully materialized SwitchLinear MoE LoRA adapter covering a subset of layers (e.g. `L24..=39`).
#[derive(Clone, Debug)]
pub struct LoadedSwitchLinearAdapter {
    pub spec: SwitchLinearAdapterSpec,
    deltas: HashMap<(usize, SwitchLinearProjection), SwitchLinearExpertDelta>,
    total_bytes: usize,
}

impl LoadedSwitchLinearAdapter {
    pub fn from_deltas(
        spec: SwitchLinearAdapterSpec,
        deltas: HashMap<(usize, SwitchLinearProjection), SwitchLinearExpertDelta>,
    ) -> Self {
        let total_bytes = deltas
            .values()
            .map(SwitchLinearExpertDelta::resident_bytes)
            .fold(0usize, usize::saturating_add);
        Self {
            spec,
            deltas,
            total_bytes,
        }
    }

    /// Loads `L24..=39` SwitchLinear LoRA tensors from a `.safetensors` file onto `device`.
    ///
    /// Accepts both MLX-style (`layers.{L}.mlp.switch_mlp.{proj}.lora_a`) and HuggingFace/PEFT
    /// (`model.language_model.layers.{L}.mlp.experts.{proj}.lora_a`) tensor naming.
    pub fn load_safetensors(
        spec: SwitchLinearAdapterSpec,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let tensors = hanzo_ml::safetensors::load(&spec.safetensors_path, device)?;
        let mut deltas = HashMap::new();
        for layer in spec.layers.clone() {
            for proj in [
                SwitchLinearProjection::Gate,
                SwitchLinearProjection::Up,
                SwitchLinearProjection::Down,
            ] {
                let sfx = proj.suffix();
                let candidates = [
                    (
                        format!("layers.{layer}.mlp.switch_mlp.{sfx}.lora_a"),
                        format!("layers.{layer}.mlp.switch_mlp.{sfx}.lora_b"),
                    ),
                    (
                        format!("model.language_model.layers.{layer}.mlp.switch_mlp.{sfx}.lora_a"),
                        format!("model.language_model.layers.{layer}.mlp.switch_mlp.{sfx}.lora_b"),
                    ),
                    (
                        format!("model.language_model.layers.{layer}.mlp.experts.{sfx}.lora_a"),
                        format!("model.language_model.layers.{layer}.mlp.experts.{sfx}.lora_b"),
                    ),
                ];
                if let Some((a, b)) = candidates
                    .iter()
                    .find_map(|(ka, kb)| Some((tensors.get(ka)?, tensors.get(kb)?)))
                {
                    let delta = SwitchLinearExpertDelta::new(
                        a.to_dtype(dtype)?,
                        b.to_dtype(dtype)?,
                        spec.scale,
                    )?;
                    deltas.insert((layer, proj), delta);
                }
            }
        }
        Ok(Self::from_deltas(spec, deltas))
    }

    pub fn get(
        &self,
        layer_idx: usize,
        proj: SwitchLinearProjection,
    ) -> Option<&SwitchLinearExpertDelta> {
        self.deltas.get(&(layer_idx, proj))
    }

    pub fn resident_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn module_count(&self) -> usize {
        self.deltas.len()
    }
}

/// SKU-to-adapter registry mapping `zen7`, `zen7-coder`, `zen7-cyber` onto one shared base model,
/// with fail-closed `parent_base_sha256 == canonical_base_sha256` lineage enforcement.
#[derive(Clone, Debug, Default)]
pub struct SwitchLinearAdapterRegistry {
    specs: HashMap<String, SwitchLinearAdapterSpec>,
    canonical_base_sha256: Option<String>,
    allow_unverified: bool,
}

impl SwitchLinearAdapterRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a fail-closed registry bound to an explicit `canonical_base_sha256`.
    pub fn with_canonical_base_sha256(sha: impl Into<String>) -> Self {
        Self {
            specs: HashMap::new(),
            canonical_base_sha256: Some(sha.into()),
            allow_unverified: false,
        }
    }

    /// Computes live `canonical_base_sha256` from `base_dir` (and checks `zen_release_manifest.json`
    /// if present for tampering) to construct a fail-closed registry.
    pub fn from_base_dir(base_dir: &Path) -> std::result::Result<Self, AdapterLineageError> {
        let live_sha = compute_canonical_base_sha256(base_dir)?;
        let manifest_path = base_dir.join(RELEASE_MANIFEST_FILENAME);
        if manifest_path.is_file() {
            let raw = std::fs::read_to_string(&manifest_path)?;
            let val: serde_json::Value =
                serde_json::from_str(&raw).map_err(|e| AdapterLineageError::InvalidManifest {
                    path: manifest_path.clone(),
                    reason: format!("invalid JSON: {e}"),
                })?;
            if let Some(stamped) = val.get("canonical_base_sha256").and_then(|v| v.as_str()) {
                if stamped != live_sha {
                    return Err(AdapterLineageError::InvalidManifest {
                        path: manifest_path,
                        reason: format!(
                            "stale base manifest: stamped={stamped} != live={live_sha}"
                        ),
                    });
                }
            }
        }
        Ok(Self::with_canonical_base_sha256(live_sha))
    }

    /// DEBUG ONLY: permits bypassing fail-closed `parent_base_sha256` checks.
    pub fn with_allow_unverified(mut self, allow: bool) -> Self {
        self.allow_unverified = allow;
        self
    }

    pub fn set_canonical_base_sha256(&mut self, sha: impl Into<String>) {
        self.canonical_base_sha256 = Some(sha.into());
    }

    pub fn canonical_base_sha256(&self) -> Option<&str> {
        self.canonical_base_sha256.as_deref()
    }

    /// Verifies `spec.parent_base_sha256 == canonical_base_sha256` fail-closed.
    pub fn verify_spec(
        &self,
        spec: &SwitchLinearAdapterSpec,
    ) -> std::result::Result<(), AdapterLineageError> {
        if self.allow_unverified {
            return Ok(());
        }
        let expected = self
            .canonical_base_sha256
            .as_deref()
            .filter(|s| is_valid_sha256_hex(s))
            .ok_or_else(|| AdapterLineageError::MissingCanonicalBaseSha256 {
                sku: spec.sku.clone(),
            })?;

        let actual = match spec.parent_base_sha256.as_deref() {
            Some(s) => Some(s.to_string()),
            None => match spec.safetensors_path.parent() {
                Some(dir) if dir.is_dir() => read_adapter_parent_base_sha256(dir)?,
                _ => None,
            },
        };

        let Some(actual_sha) = actual.filter(|s| is_valid_sha256_hex(s)) else {
            return Err(AdapterLineageError::MissingParentBaseSha256 {
                sku: spec.sku.clone(),
                adapter_name: spec.name.clone(),
            });
        };

        if actual_sha != expected {
            return Err(AdapterLineageError::BaseMismatch {
                sku: spec.sku.clone(),
                adapter_name: spec.name.clone(),
                expected_base_sha256: expected.to_string(),
                actual_base_sha256: actual_sha,
            });
        }
        Ok(())
    }

    /// Registers an adapter spec only after fail-closed `parent_base_sha256` verification succeeds.
    pub fn register_verified(
        &mut self,
        spec: SwitchLinearAdapterSpec,
    ) -> std::result::Result<(), AdapterLineageError> {
        self.verify_spec(&spec)?;
        let key = normalize_sku(&spec.sku);
        self.specs.insert(key, spec);
        Ok(())
    }

    pub fn register(&mut self, spec: SwitchLinearAdapterSpec) {
        let key = normalize_sku(&spec.sku);
        self.specs.insert(key, spec);
    }

    pub fn resolve(&self, sku: &str) -> Option<&SwitchLinearAdapterSpec> {
        self.specs.get(&normalize_sku(sku))
    }

    pub fn list_skus(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.specs.keys().cloned().collect();
        keys.sort();
        keys
    }
}

fn normalize_sku(sku: &str) -> String {
    let lower = sku.trim().to_ascii_lowercase();
    lower
        .rsplit_once('/')
        .map_or(lower.as_str(), |(_, tail)| tail)
        .to_string()
}

struct ResidentEntry {
    adapter: Arc<LoadedSwitchLinearAdapter>,
    pins: usize,
}

struct PoolState {
    resident: HashMap<String, ResidentEntry>,
    lru: VecDeque<String>,
    resident_bytes: usize,
    evictions: usize,
}

/// RAII pin keeping a loaded SwitchLinear adapter resident for the duration of an in-flight request.
pub struct AdapterPin {
    key: String,
    adapter: Arc<LoadedSwitchLinearAdapter>,
    pool: Arc<Mutex<PoolState>>,
}

impl AdapterPin {
    pub fn adapter(&self) -> &LoadedSwitchLinearAdapter {
        &self.adapter
    }
}

impl Drop for AdapterPin {
    fn drop(&mut self) {
        let mut state = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = state.resident.get_mut(&self.key) {
            entry.pins = entry.pins.saturating_sub(1);
        }
    }
}

/// Byte-budgeted lazy LRU pool for SwitchLinear MoE LoRA adapters over a single resident base.
pub struct LazyAdapterPool {
    registry: SwitchLinearAdapterRegistry,
    max_resident_bytes: usize,
    state: Arc<Mutex<PoolState>>,
}

impl LazyAdapterPool {
    pub fn new(registry: SwitchLinearAdapterRegistry, max_resident_bytes: usize) -> Self {
        Self {
            registry,
            max_resident_bytes,
            state: Arc::new(Mutex::new(PoolState {
                resident: HashMap::new(),
                lru: VecDeque::new(),
                resident_bytes: 0,
                evictions: 0,
            })),
        }
    }

    /// Verifies that the adapter registered for `sku` matches the pool's `canonical_base_sha256`.
    /// Returns `Ok(())` for base SKUs (e.g. `zen7`) with no registered adapter.
    pub fn verify_adapter(&self, sku: &str) -> std::result::Result<(), AdapterLineageError> {
        let key = normalize_sku(sku);
        let Some(spec) = self.registry.resolve(&key) else {
            return Ok(());
        };
        self.registry.verify_spec(spec)
    }

    /// Acquires and pins the adapter for `sku`, enforcing fail-closed `parent_base_sha256`
    /// verification before loading lazily via `loader` and evicting unpinned LRU adapters to stay
    /// within `max_resident_bytes`.
    /// Returns `Ok(None)` for base SKUs (e.g. `zen7`) with no registered SwitchLinear adapter.
    pub fn acquire_with<F>(&self, sku: &str, loader: F) -> Result<Option<AdapterPin>>
    where
        F: FnOnce(&SwitchLinearAdapterSpec) -> Result<LoadedSwitchLinearAdapter>,
    {
        let key = normalize_sku(sku);
        let Some(spec) = self.registry.resolve(&key) else {
            return Ok(None);
        };
        self.registry
            .verify_spec(spec)
            .map_err(|e| hanzo_ml::Error::Msg(e.to_string()))?;

        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = st.resident.get_mut(&key) {
                entry.pins += 1;
                let adapter = entry.adapter.clone();
                touch_lru(&mut st.lru, &key);
                return Ok(Some(AdapterPin {
                    key,
                    adapter,
                    pool: self.state.clone(),
                }));
            }
        }

        let loaded = Arc::new(loader(spec)?);
        let need_bytes = loaded.resident_bytes();

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = st.resident.get_mut(&key) {
            entry.pins += 1;
            let adapter = entry.adapter.clone();
            touch_lru(&mut st.lru, &key);
            return Ok(Some(AdapterPin {
                key,
                adapter,
                pool: self.state.clone(),
            }));
        }

        // Evict unpinned LRU entries until the new adapter fits inside `max_resident_bytes`.
        while st.resident_bytes.saturating_add(need_bytes) > self.max_resident_bytes {
            let victim = st
                .lru
                .iter()
                .find(|k| st.resident.get(*k).is_some_and(|e| e.pins == 0))
                .cloned();
            let Some(victim_key) = victim else {
                break;
            };
            st.lru.retain(|k| k != &victim_key);
            if let Some(removed) = st.resident.remove(&victim_key) {
                st.resident_bytes = st
                    .resident_bytes
                    .saturating_sub(removed.adapter.resident_bytes());
                st.evictions += 1;
            }
        }

        st.resident_bytes = st.resident_bytes.saturating_add(need_bytes);
        st.resident.insert(
            key.clone(),
            ResidentEntry {
                adapter: loaded.clone(),
                pins: 1,
            },
        );
        touch_lru(&mut st.lru, &key);

        Ok(Some(AdapterPin {
            key,
            adapter: loaded,
            pool: self.state.clone(),
        }))
    }

    /// Convenience loader reading from each spec's `.safetensors` file on disk.
    pub fn acquire(&self, sku: &str, device: &Device, dtype: DType) -> Result<Option<AdapterPin>> {
        self.acquire_with(sku, |spec| {
            LoadedSwitchLinearAdapter::load_safetensors(spec.clone(), device, dtype)
        })
    }

    pub fn resident_bytes(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resident_bytes
    }

    pub fn eviction_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .evictions
    }

    pub fn is_resident(&self, sku: &str) -> bool {
        let key = normalize_sku(sku);
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resident
            .contains_key(&key)
    }

    pub fn has_spec_file(&self, sku: &str) -> bool {
        self.registry
            .resolve(sku)
            .is_some_and(|s| Path::new(&s.safetensors_path).is_file())
    }
}

fn touch_lru(lru: &mut VecDeque<String>, key: &str) {
    lru.retain(|k| k != key);
    lru.push_back(key.to_string());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_adapter(
        spec: SwitchLinearAdapterSpec,
        num_experts: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        fill_a: f32,
        fill_b: f32,
    ) -> Result<LoadedSwitchLinearAdapter> {
        let dev = Device::Cpu;
        let a = Tensor::full(fill_a, (num_experts, rank, in_dim), &dev)?;
        let b = Tensor::full(fill_b, (num_experts, out_dim, rank), &dev)?;
        let delta = SwitchLinearExpertDelta::new(a, b, spec.scale)?;
        let mut map = HashMap::new();
        map.insert((*spec.layers.start(), SwitchLinearProjection::Down), delta);
        Ok(LoadedSwitchLinearAdapter::from_deltas(spec, map))
    }

    #[test]
    fn switch_linear_delta_matches_exact_low_rank_formula() -> Result<()> {
        let dev = Device::Cpu;
        // 2 experts, rank=2, in_dim=3, out_dim=2, scale=2.0
        let a = Tensor::from_vec(
            vec![
                // expert 0: [[1,0,0],[0,1,0]]
                1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, // expert 1: [[0,1,0],[0,0,1]]
                0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
            ],
            (2, 2, 3),
            &dev,
        )?;
        let b = Tensor::from_vec(
            vec![
                // expert 0: [[1,1],[0,2]]
                1.0f32, 1.0, 0.0, 2.0, // expert 1: [[2,0],[1,1]]
                2.0, 0.0, 1.0, 1.0,
            ],
            (2, 2, 2),
            &dev,
        )?;
        let delta = SwitchLinearExpertDelta::new(a, b, 2.0)?;
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], (1, 3), &dev)?;

        // Expert 0: x @ A^T = [1, 2]; @ B^T = [3, 4]; * 2.0 = [6, 8]
        let y0 = delta.apply_expert_delta(&x, 0)?.to_vec2::<f32>()?;
        assert_eq!(y0, vec![vec![6.0, 8.0]]);

        // Expert 1: x @ A^T = [2, 3]; @ B^T = [4, 5]; * 2.0 = [8, 10]
        let y1 = delta.apply_expert_delta(&x, 1)?.to_vec2::<f32>()?;
        assert_eq!(y1, vec![vec![8.0, 10.0]]);
        Ok(())
    }

    #[test]
    fn lazy_adapter_pool_shares_base_and_evicts_unpinned_lru() -> Result<()> {
        let base_sha = "a".repeat(64);
        let mut reg = SwitchLinearAdapterRegistry::with_canonical_base_sha256(base_sha.clone());
        reg.register_verified(
            SwitchLinearAdapterSpec::zen7_coder("/tmp/coder.safetensors")
                .with_parent_base_sha256(base_sha.clone()),
        )
        .map_err(|e| hanzo_ml::Error::Msg(e.to_string()))?;
        reg.register_verified(
            SwitchLinearAdapterSpec::zen7_cyber("/tmp/cyber.safetensors")
                .with_parent_base_sha256(base_sha),
        )
        .map_err(|e| hanzo_ml::Error::Msg(e.to_string()))?;

        // Budget holds one adapter at a time (each synthetic adapter is 4*4*8 + 4*8*4 = 256 elems = 1024 B).
        let pool = LazyAdapterPool::new(reg, 1200);

        // Base SKU `zen7` needs no adapter (0 bytes).
        assert!(pool
            .acquire_with("zen7", |_| unreachable!("base needs no adapter"))?
            .is_none());

        // Load coder (1024 B) and release pin.
        {
            let pin = pool
                .acquire_with("zenlm/zen7-coder", |s| {
                    synthetic_adapter(s.clone(), 4, 8, 8, 4, 0.5, 0.25)
                })?
                .expect("coder adapter must load");
            assert_eq!(pin.adapter().module_count(), 1);
            assert!(pool.is_resident("zen7-coder"));
        }
        assert_eq!(pool.resident_bytes(), 1024);

        // Load cyber (1024 B) -> evicts unpinned coder so total stays <= 1200 B.
        let cyber_pin = pool
            .acquire_with("zen7-cyber", |s| {
                synthetic_adapter(s.clone(), 4, 8, 8, 4, 0.1, 0.2)
            })?
            .expect("cyber adapter must load");
        assert_eq!(pool.eviction_count(), 1);
        assert!(!pool.is_resident("zen7-coder"));
        assert!(pool.is_resident("zen7-cyber"));
        assert_eq!(pool.resident_bytes(), 1024);

        // While cyber is pinned, loading coder must NOT evict pinned cyber.
        let coder_pin = pool
            .acquire_with("zen7-coder", |s| {
                synthetic_adapter(s.clone(), 4, 8, 8, 4, 0.5, 0.25)
            })?
            .expect("coder reload while cyber pinned");
        assert!(pool.is_resident("zen7-cyber"));
        assert!(pool.is_resident("zen7-coder"));
        assert_eq!(pool.eviction_count(), 1);
        drop(cyber_pin);
        drop(coder_pin);
        Ok(())
    }

    #[test]
    fn single_byte_base_mutation_invalidates_adapter_with_base_mismatch() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let base_dir = tmp.path().join("base");
        let adapter_dir = tmp.path().join("adapter_coder");
        std::fs::create_dir_all(&base_dir).unwrap();
        std::fs::create_dir_all(&adapter_dir).unwrap();

        std::fs::write(base_dir.join("config.json"), b"{\"model_type\":\"zen7\"}").unwrap();
        std::fs::write(base_dir.join("tokenizer.json"), b"{\"version\":\"1.0\"}").unwrap();
        std::fs::write(
            base_dir.join("model-00001-of-00001.safetensors"),
            b"ZEN7_WEIGHT_SHARD_V1",
        )
        .unwrap();
        std::fs::write(
            base_dir.join("ple_overlay.safetensors"),
            b"ZEN7_PLE_TABLE_V1",
        )
        .unwrap();

        let sha_v1 = compute_canonical_base_sha256(&base_dir).expect("hash v1");
        assert_eq!(
            sha_v1, "f46f04ea934316133c8f1695270f1c9d77a0fa39f5b70fee7f8b212e9aef43d7",
            "Rust canonical_base_sha256 must match Python zen_release_gate.py byte-for-byte"
        );

        // Stamp adapter against base v1
        std::fs::write(
            adapter_dir.join("adapter_config.json"),
            serde_json::json!({
                "parent_base_sha256": sha_v1,
                "lora_parameters": {"rank": 16, "scale": 2.0}
            })
            .to_string(),
        )
        .unwrap();
        std::fs::write(adapter_dir.join("adapters.safetensors"), b"LORA_V1").unwrap();

        let spec_v1 = SwitchLinearAdapterSpec::zen7_coder(adapter_dir.join("adapters.safetensors"))
            .with_parent_base_from_dir(&adapter_dir)
            .expect("read parent_base_sha256");

        // Against base v1: accepted!
        let mut reg_v1 = SwitchLinearAdapterRegistry::from_base_dir(&base_dir).expect("reg v1");
        reg_v1
            .register_verified(spec_v1.clone())
            .expect("v1 adapter must verify against v1 base");

        // Mutate 1 single byte in the weight shard -> base v2!
        std::fs::write(
            base_dir.join("model-00001-of-00001.safetensors"),
            b"ZEN7_WEIGHT_SHARD_V2",
        )
        .unwrap();
        let sha_v2 = compute_canonical_base_sha256(&base_dir).expect("hash v2");
        assert_eq!(
            sha_v2, "0235e3bbd25603d9da8d4739e64e3fded013d7afbd25734505d275a94fe0cb86",
            "Rust v2 canonical_base_sha256 must match Python zen_release_gate.py byte-for-byte"
        );
        assert_ne!(
            sha_v1, sha_v2,
            "1-byte mutation must change canonical_base_sha256"
        );

        // Registry against base v2 MUST reject stale v1 adapter with BaseMismatch!
        let mut reg_v2 = SwitchLinearAdapterRegistry::from_base_dir(&base_dir).expect("reg v2");
        let err = reg_v2
            .register_verified(spec_v1.clone())
            .expect_err("stale adapter must be rejected");
        match err {
            AdapterLineageError::BaseMismatch {
                sku,
                expected_base_sha256,
                actual_base_sha256,
                ..
            } => {
                assert_eq!(sku, "zen7-coder");
                assert_eq!(expected_base_sha256, sha_v2);
                assert_eq!(actual_base_sha256, sha_v1);
            }
            other => panic!("expected BaseMismatch, got {other:?}"),
        }

        // Even if forced into registry via `register`, LazyAdapterPool MUST hard-refuse at acquire time!
        reg_v2.register(spec_v1);
        let pool_v2 = LazyAdapterPool::new(reg_v2, 4096);
        assert!(matches!(
            pool_v2.verify_adapter("zen7-coder"),
            Err(AdapterLineageError::BaseMismatch { .. })
        ));
        let load_err = match pool_v2.acquire_with("zen7-coder", |_| {
            unreachable!("stale adapter must NEVER reach loader")
        }) {
            Err(e) => e,
            Ok(_) => panic!("pool acquire must fail closed"),
        };
        assert!(
            load_err.to_string().contains("BaseMismatch"),
            "error should mention BaseMismatch, got: {load_err}"
        );
    }

    #[test]
    fn missing_parent_base_sha256_and_conflicting_manifests_fail_closed() {
        let base_sha = "b".repeat(64);
        let mut reg = SwitchLinearAdapterRegistry::with_canonical_base_sha256(base_sha);
        let unstamped = SwitchLinearAdapterSpec::zen7_cyber("/nonexistent/adapters.safetensors");
        let err = reg
            .register_verified(unstamped)
            .expect_err("unstamped adapter must fail closed");
        assert!(matches!(
            err,
            AdapterLineageError::MissingParentBaseSha256 { .. }
        ));

        // Conflicting zen_adapter_manifest.json vs adapter_config.json must fail closed
        let tmp = tempfile::tempdir().expect("tempdir");
        std::fs::write(
            tmp.path().join("zen_adapter_manifest.json"),
            serde_json::json!({"parent_base_sha256": "1".repeat(64)}).to_string(),
        )
        .unwrap();
        std::fs::write(
            tmp.path().join("adapter_config.json"),
            serde_json::json!({"parent_base_sha256": "2".repeat(64)}).to_string(),
        )
        .unwrap();
        let conflict = read_adapter_parent_base_sha256(tmp.path())
            .expect_err("conflicting adapter manifests must error");
        assert!(matches!(
            conflict,
            AdapterLineageError::InvalidManifest { .. }
        ));
    }
}
