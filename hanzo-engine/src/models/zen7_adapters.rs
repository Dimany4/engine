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
use std::sync::{Arc, Mutex, RwLock};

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

    // Hash shards in parallel across CPU cores while preserving exact BTreeMap order when
    // feeding the outer digest (bit-for-bit identical to sequential canonical_base_sha256).
    use rayon::prelude::*;
    let ordered: Vec<(String, PathBuf)> = selected.into_iter().collect();
    let hashed: Vec<(&str, String)> = ordered
        .par_iter()
        .map(|(name, path)| sha256_file_streaming(path).map(|digest| (name.as_str(), digest)))
        .collect::<std::result::Result<Vec<_>, _>>()?;

    let mut outer = Sha256::new();
    for (name, digest) in hashed {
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

    /// Discovers a [`SwitchLinearAdapterSpec`] directly from an adapter directory (containing
    /// `adapters.safetensors` + optional `adapter_config.json` / `zen_adapter_manifest.json`) or a
    /// direct `.safetensors` file by inspecting only the safetensors JSON header (zero tensor reads).
    pub fn from_path(sku: impl Into<String>, path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let sku = sku.into();
        let path = path.as_ref();
        let safetensors_path = resolve_switch_linear_safetensors_file(path).ok_or_else(|| {
            anyhow::anyhow!(
                "SwitchLinear adapter path '{}' does not contain adapters.safetensors or a .safetensors file",
                path.display()
            )
        })?;
        let adapter_dir = safetensors_path.parent().unwrap_or_else(|| Path::new("."));

        // Read optional adapter_config.json (MLX `lora_parameters` or PEFT `r`/`lora_alpha`).
        let mut cfg_rank: Option<usize> = None;
        let mut cfg_scale: Option<f32> = None;
        let mut cfg_name: Option<String> = None;
        let cfg_path = adapter_dir.join(ADAPTER_CONFIG_FILENAME);
        if cfg_path.is_file() {
            let raw = std::fs::read_to_string(&cfg_path)?;
            let val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
                anyhow::anyhow!("invalid adapter_config.json at {}: {e}", cfg_path.display())
            })?;
            if let Some(lp) = val.get("lora_parameters") {
                cfg_rank = lp.get("rank").and_then(|v| v.as_u64()).map(|v| v as usize);
                cfg_scale = lp.get("scale").and_then(|v| v.as_f64()).map(|v| v as f32);
            }
            if cfg_rank.is_none() {
                cfg_rank = val.get("r").and_then(|v| v.as_u64()).map(|v| v as usize);
            }
            if cfg_scale.is_none() {
                if let Some(alpha) = val.get("lora_alpha").and_then(|v| v.as_f64()) {
                    let r = cfg_rank.unwrap_or(1).max(1) as f64;
                    cfg_scale = Some((alpha / r) as f32);
                } else if let Some(s) = val.get("scale").and_then(|v| v.as_f64()) {
                    cfg_scale = Some(s as f32);
                }
            }
            cfg_name = val
                .get("adapter_name")
                .or_else(|| val.get("name"))
                .and_then(|v| v.as_str())
                .map(str::to_string);
        }

        let parent_base_sha256 = read_adapter_parent_base_sha256(adapter_dir)?;

        let shapes = read_safetensors_tensor_shapes(&safetensors_path)?;
        let mut min_layer: Option<usize> = None;
        let mut max_layer: Option<usize> = None;
        let mut discovered_experts: Option<usize> = None;
        let mut discovered_rank: Option<usize> = None;

        for (key, shape) in &shapes {
            if let Some(layer_idx) = parse_switch_linear_lora_a_layer(key) {
                min_layer = Some(min_layer.map_or(layer_idx, |m| m.min(layer_idx)));
                max_layer = Some(max_layer.map_or(layer_idx, |m| m.max(layer_idx)));
                if shape.len() == 3 {
                    discovered_experts.get_or_insert(shape[0]);
                    discovered_rank.get_or_insert(shape[1].min(shape[2]));
                }
            }
        }

        let (Some(lo), Some(hi)) = (min_layer, max_layer) else {
            anyhow::bail!(
                "No SwitchLinear routed-expert LoRA tensors (*.mlp.(switch_mlp|experts).*.lora_a) found in {}",
                safetensors_path.display()
            );
        };
        let rank = cfg_rank.or(discovered_rank).unwrap_or(16);
        let scale = cfg_scale.unwrap_or(2.0);
        let num_experts = discovered_experts.unwrap_or(256);
        let name = cfg_name.unwrap_or_else(|| {
            adapter_dir
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or(&sku)
                .to_string()
        });

        Ok(Self {
            name,
            sku,
            safetensors_path,
            rank,
            scale,
            layers: lo..=hi,
            num_experts,
            parent_base_sha256,
        })
    }
}

/// Resolves a directory or file path to its SwitchLinear `.safetensors` weights file.
pub fn resolve_switch_linear_safetensors_file(path: &Path) -> Option<PathBuf> {
    if path.is_file()
        && path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"))
    {
        return Some(path.to_path_buf());
    }
    if path.is_dir() {
        let candidate = path.join("adapters.safetensors");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Fast header-only check returning `true` when `path` is a SwitchLinear MoE LoRA adapter
/// (`adapters.safetensors` or `.safetensors` containing `switch_mlp.*.lora_a` or `experts.*.lora_a`).
pub fn is_switch_linear_adapter_path(path: &Path) -> bool {
    let Some(file) = resolve_switch_linear_safetensors_file(path) else {
        return false;
    };
    let Ok(shapes) = read_safetensors_tensor_shapes(&file) else {
        return false;
    };
    shapes
        .keys()
        .any(|k| parse_switch_linear_lora_a_layer(k).is_some())
}

fn parse_switch_linear_lora_a_layer(key: &str) -> Option<usize> {
    if !key.ends_with(".lora_a") {
        return None;
    }
    let has_moe = key.contains(".mlp.switch_mlp.") || key.contains(".mlp.experts.");
    if !has_moe {
        return None;
    }
    let after_layers = key
        .strip_prefix("layers.")
        .or_else(|| key.split_once(".layers.").map(|(_, tail)| tail))?;
    let (layer_str, _) = after_layers.split_once('.')?;
    layer_str.parse::<usize>().ok()
}

fn read_safetensors_tensor_shapes(path: &Path) -> std::io::Result<HashMap<String, Vec<usize>>> {
    let mut file = File::open(path)?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    if header_len == 0 || header_len > 64 * 1024 * 1024 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("invalid safetensors header length {header_len}"),
        ));
    }
    let mut header = vec![0u8; header_len];
    file.read_exact(&mut header)?;
    let root: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&header)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    let mut out = HashMap::with_capacity(root.len());
    for (k, v) in root {
        if k == "__metadata__" {
            continue;
        }
        if let Some(arr) = v.get("shape").and_then(|s| s.as_array()) {
            let dims: Option<Vec<usize>> =
                arr.iter().map(|d| d.as_u64().map(|n| n as usize)).collect();
            if let Some(dims) = dims {
                out.insert(k, dims);
            }
        }
    }
    Ok(out)
}

fn read_safetensors_metadata_field(path: &Path, key: &str) -> std::io::Result<Option<String>> {
    let mut file = File::open(path)?;
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf) as usize;
    if header_len == 0 || header_len > 64 * 1024 * 1024 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("invalid safetensors header length {header_len}"),
        ));
    }
    let mut header = vec![0u8; header_len];
    file.read_exact(&mut header)?;
    let root: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&header)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    Ok(root
        .get("__metadata__")
        .and_then(|m| m.get(key))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string))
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
    /// Constructs a routed-expert delta, normalizing both canonical (`lora_a: [E, rank, in_dim]`,
    /// `lora_b: [E, out_dim, rank]`) and MLX SwitchLinear (`lora_a: [E, in_dim, rank]`,
    /// `lora_b: [E, rank, out_dim]`) layouts into canonical `[E, rank, in_dim]` / `[E, out_dim, rank]`.
    pub fn new(lora_a: Tensor, lora_b: Tensor, scale: f32) -> Result<Self> {
        let a_dims = lora_a.dims3()?;
        let b_dims = lora_b.dims3()?;
        if a_dims.0 != b_dims.0 {
            hanzo_ml::bail!(
                "SwitchLinearExpertDelta expert count mismatch: lora_a={:?} vs lora_b={:?}",
                a_dims,
                b_dims
            );
        }
        let (lora_a, lora_b) =
            if a_dims.1 == b_dims.2 && a_dims.1 <= a_dims.2 && b_dims.2 <= b_dims.1 {
                (lora_a.contiguous()?, lora_b.contiguous()?)
            } else if a_dims.2 == b_dims.1 && a_dims.2 <= a_dims.1 && b_dims.1 <= b_dims.2 {
                // MLX LoRASwitchLinear stores lora_a as [E, in_dim, rank] and lora_b as [E, rank, out_dim].
                (
                    lora_a.transpose(1, 2)?.contiguous()?,
                    lora_b.transpose(1, 2)?.contiguous()?,
                )
            } else if a_dims.1 == b_dims.2 {
                (lora_a.contiguous()?, lora_b.contiguous()?)
            } else if a_dims.2 == b_dims.1 {
                (
                    lora_a.transpose(1, 2)?.contiguous()?,
                    lora_b.transpose(1, 2)?.contiguous()?,
                )
            } else if a_dims.1 == b_dims.1 && a_dims.1 <= a_dims.2 && b_dims.1 <= b_dims.2 {
                (lora_a.contiguous()?, lora_b.transpose(1, 2)?.contiguous()?)
            } else if a_dims.2 == b_dims.2 && a_dims.2 <= a_dims.1 && b_dims.2 <= b_dims.1 {
                (lora_a.transpose(1, 2)?.contiguous()?, lora_b.contiguous()?)
            } else {
                hanzo_ml::bail!(
                    "SwitchLinearExpertDelta shape mismatch: lora_a={:?} vs lora_b={:?}",
                    a_dims,
                    b_dims
                );
            };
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

    /// Vectorized routed-expert residual across `(num_tokens, topk)` with zero host sync:
    /// - `x`: `[num_tokens, in_dim]`, `[num_tokens, 1, in_dim]` (broadcast across `topk`), or
    ///   `[num_tokens, topk, in_dim]`
    /// - `ids`: `[num_tokens, topk]` (`U32` or `I32`)
    /// Returns `[num_tokens, topk, out_dim]` in `x.dtype()` on `x.device()`.
    pub fn apply_routed(&self, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
        let (num_tokens, topk) = ids.dims2()?;
        let x3 = if x.rank() == 2 {
            x.unsqueeze(1)?
        } else {
            x.clone()
        };
        let (x_t, x_k, in_dim) = x3.dims3()?;
        if x_t != num_tokens || (x_k != 1 && x_k != topk) {
            hanzo_ml::bail!(
                "SwitchLinearExpertDelta::apply_routed shape mismatch: x={:?}, ids={:?}",
                x.shape(),
                ids.shape()
            );
        }
        let m = num_tokens * topk;
        let out_dim = self.lora_b.dim(1)?;
        let out_dtype = x.dtype();
        let x_dev = x.device();
        let w_dev = self.lora_a.device();
        let w_dtype = self.lora_a.dtype();

        let flat_ids = ids.to_dtype(DType::U32)?.flatten_all()?;
        let flat_ids = if flat_ids.device().same_device(w_dev) {
            flat_ids
        } else {
            flat_ids.to_device(w_dev)?
        };
        let a_sel = self.lora_a.index_select(&flat_ids, 0)?; // [m, rank, in_dim]
        let b_sel = self.lora_b.index_select(&flat_ids, 0)?; // [m, out_dim, rank]

        let x_expanded = if x_k == 1 {
            x3.broadcast_as((num_tokens, topk, in_dim))?
                .contiguous()?
                .reshape((m, 1, in_dim))?
        } else {
            x3.contiguous()?.reshape((m, 1, in_dim))?
        };
        let x_m = if x_expanded.device().same_device(w_dev) {
            x_expanded
        } else {
            x_expanded.to_device(w_dev)?
        };
        let x_m = if x_m.dtype() == w_dtype {
            x_m
        } else {
            x_m.to_dtype(w_dtype)?
        };

        let hidden = x_m.matmul(&a_sel.transpose(1, 2)?.contiguous()?)?; // [m, 1, rank]
        let delta = hidden.matmul(&b_sel.transpose(1, 2)?.contiguous()?)?; // [m, 1, out_dim]
        let scaled = (delta * f64::from(self.scale))?.reshape((num_tokens, topk, out_dim))?;
        let scaled = if scaled.device().same_device(x_dev) {
            scaled
        } else {
            scaled.to_device(x_dev)?
        };
        if scaled.dtype() == out_dtype {
            Ok(scaled)
        } else {
            scaled.to_dtype(out_dtype)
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
                        format!("model.layers.{layer}.mlp.switch_mlp.{sfx}.lora_a"),
                        format!("model.layers.{layer}.mlp.switch_mlp.{sfx}.lora_b"),
                    ),
                    (
                        format!("model.language_model.layers.{layer}.mlp.switch_mlp.{sfx}.lora_a"),
                        format!("model.language_model.layers.{layer}.mlp.switch_mlp.{sfx}.lora_b"),
                    ),
                    (
                        format!("language_model.model.layers.{layer}.mlp.switch_mlp.{sfx}.lora_a"),
                        format!("language_model.model.layers.{layer}.mlp.switch_mlp.{sfx}.lora_b"),
                    ),
                    (
                        format!("model.language_model.layers.{layer}.mlp.experts.{sfx}.lora_a"),
                        format!("model.language_model.layers.{layer}.mlp.experts.{sfx}.lora_b"),
                    ),
                    (
                        format!("model.layers.{layer}.mlp.experts.{sfx}.lora_a"),
                        format!("model.layers.{layer}.mlp.experts.{sfx}.lora_b"),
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

    pub fn has_layer(&self, layer_idx: usize) -> bool {
        self.deltas
            .contains_key(&(layer_idx, SwitchLinearProjection::Gate))
            || self
                .deltas
                .contains_key(&(layer_idx, SwitchLinearProjection::Up))
            || self
                .deltas
                .contains_key(&(layer_idx, SwitchLinearProjection::Down))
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

/// Canonical lowercase adapter SKU key (strips any leading `org/` prefix).
pub fn normalize_adapter_sku(sku: &str) -> String {
    let lower = sku.trim().to_ascii_lowercase();
    lower
        .rsplit_once('/')
        .map_or(lower.as_str(), |(_, tail)| tail)
        .to_string()
}

fn normalize_sku(sku: &str) -> String {
    normalize_adapter_sku(sku)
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

    pub fn adapter_arc(&self) -> Arc<LoadedSwitchLinearAdapter> {
        Arc::clone(&self.adapter)
    }
}

impl Drop for AdapterPin {
    fn drop(&mut self) {
        let mut state = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = state
            .resident
            .get_mut(&self.key)
            .filter(|e| Arc::ptr_eq(&e.adapter, &self.adapter))
        {
            entry.pins = entry.pins.saturating_sub(1);
        }
    }
}

/// Byte-budgeted lazy LRU pool for SwitchLinear MoE LoRA adapters over a single resident base.
pub struct LazyAdapterPool {
    registry: RwLock<SwitchLinearAdapterRegistry>,
    max_resident_bytes: usize,
    state: Arc<Mutex<PoolState>>,
}

impl LazyAdapterPool {
    pub fn new(registry: SwitchLinearAdapterRegistry, max_resident_bytes: usize) -> Self {
        Self {
            registry: RwLock::new(registry),
            max_resident_bytes,
            state: Arc::new(Mutex::new(PoolState {
                resident: HashMap::new(),
                lru: VecDeque::new(),
                resident_bytes: 0,
                evictions: 0,
            })),
        }
    }

    /// Registers an additional verified adapter spec onto a live pool (e.g. when attaching
    /// `zen7-coder` and `zen7-cyber` onto an already-loaded `zen7` base pipeline).
    pub fn register_verified(
        &self,
        spec: SwitchLinearAdapterSpec,
    ) -> std::result::Result<(), AdapterLineageError> {
        let mut reg = self.registry.write().unwrap_or_else(|e| e.into_inner());
        let key = normalize_sku(&spec.sku);
        reg.register_verified(spec)?;
        self.invalidate_resident(&key);
        Ok(())
    }

    fn invalidate_resident(&self, key: &str) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev) = state.resident.remove(key) {
            state.resident_bytes = state
                .resident_bytes
                .saturating_sub(prev.adapter.resident_bytes());
            state.lru.retain(|k| k != key);
        }
    }

    /// Registers an adapter spec onto a live pool without re-checking lineage (used only when
    /// the registry is configured with `allow_unverified` for unstamped local dev adapters).
    pub fn register(&self, spec: SwitchLinearAdapterSpec) {
        let mut reg = self.registry.write().unwrap_or_else(|e| e.into_inner());
        let key = normalize_sku(&spec.sku);
        reg.register(spec);
        self.invalidate_resident(&key);
    }

    pub fn has_adapter(&self, sku: &str) -> bool {
        let reg = self.registry.read().unwrap_or_else(|e| e.into_inner());
        reg.resolve(sku).is_some()
    }

    pub fn list_skus(&self) -> Vec<String> {
        let reg = self.registry.read().unwrap_or_else(|e| e.into_inner());
        reg.list_skus()
    }

    /// Verifies that the adapter registered for `sku` matches the pool's `canonical_base_sha256`.
    /// Returns `Ok(())` for base SKUs (e.g. `zen7`) with no registered adapter.
    pub fn verify_adapter(&self, sku: &str) -> std::result::Result<(), AdapterLineageError> {
        let key = normalize_sku(sku);
        let reg = self.registry.read().unwrap_or_else(|e| e.into_inner());
        let Some(spec) = reg.resolve(&key) else {
            return Ok(());
        };
        reg.verify_spec(spec)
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
        let spec = {
            let reg = self.registry.read().unwrap_or_else(|e| e.into_inner());
            let Some(spec) = reg.resolve(&key).cloned() else {
                return Ok(None);
            };
            reg.verify_spec(&spec)
                .map_err(|e| hanzo_ml::Error::Msg(e.to_string()))?;
            spec
        };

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

        let loaded = Arc::new(loader(&spec)?);
        let reg = self.registry.read().unwrap_or_else(|e| e.into_inner());
        if reg.resolve(&key) != Some(&spec) {
            hanzo_ml::bail!("SwitchLinear revision changed during load");
        }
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
        let reg = self.registry.read().unwrap_or_else(|e| e.into_inner());
        reg.resolve(sku)
            .is_some_and(|s| Path::new(&s.safetensors_path).is_file())
    }
}

fn touch_lru(lru: &mut VecDeque<String>, key: &str) {
    lru.retain(|k| k != key);
    lru.push_back(key.to_string());
}

// ---------------------------------------------------------------------------
// Compressed dense behavioral / null-space residual bundles (PR #277)
// ---------------------------------------------------------------------------

/// Resolves a direct `.safetensors` file or directory (containing `compressed_delta.safetensors`
/// or a single `*.safetensors` compressed delta file) to a [`hanzo_quant::CompressedDeltaBundle`]
/// file path.
pub fn resolve_compressed_delta_safetensors_file(path: &Path) -> Option<PathBuf> {
    if path.is_file() && hanzo_quant::is_compressed_delta_safetensors(path) {
        return Some(path.to_path_buf());
    }
    if path.is_dir() {
        let preferred = path.join("compressed_delta.safetensors");
        if hanzo_quant::is_compressed_delta_safetensors(&preferred) {
            return Some(preferred);
        }
        if let Ok(entries) = std::fs::read_dir(path) {
            let mut candidates: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| hanzo_quant::is_compressed_delta_safetensors(p))
                .collect();
            candidates.sort();
            if candidates.len() == 1 {
                return candidates.into_iter().next();
            }
        }
    }
    None
}

/// Fast header-only check returning `true` when `path` is a [`hanzo_quant::CompressedDeltaBundle`]
/// `.safetensors` file or directory (zero tensor payload reads).
pub fn is_compressed_delta_adapter_path(path: &Path) -> bool {
    resolve_compressed_delta_safetensors_file(path).is_some()
}

/// Declarative descriptor for a named dense behavioral / null-space residual bundle
/// (`ΔW_i = U_{r_i} V_{r_i}^T + S_i` over `self_attn`, `linear_attn.out_proj`, and
/// `mlp.shared_expert`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompressedDeltaSpec {
    pub name: String,
    pub sku: String,
    pub safetensors_path: PathBuf,
    /// Full 64-hex SHA-256 of `safetensors_path` (used for fail-closed prefix/KV/GDN cache salt).
    pub content_sha256: String,
    /// Optional required canonical SHA-256 of the base checkpoint this bundle was compiled against.
    pub parent_base_sha256: Option<String>,
}

impl CompressedDeltaSpec {
    /// Inspects a compressed delta `.safetensors` file (or directory), computing its streaming
    /// SHA-256 content digest and optional sibling `parent_base_sha256` lineage metadata.
    pub fn from_path(sku: impl Into<String>, path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let sku = sku.into();
        let path = path.as_ref();
        let safetensors_path = resolve_compressed_delta_safetensors_file(path).ok_or_else(|| {
            anyhow::anyhow!(
                "CompressedDeltaBundle path '{}' does not contain a valid compact .safetensors bundle",
                path.display()
            )
        })?;
        let content_sha256 = sha256_file_streaming(&safetensors_path)?;
        let dir_sha = safetensors_path
            .parent()
            .filter(|d| d.is_dir())
            .map(read_adapter_parent_base_sha256)
            .transpose()?
            .flatten();
        let meta_sha = read_safetensors_metadata_field(&safetensors_path, "parent_base_sha256")?;
        if let (Some(d), Some(m)) = (&dir_sha, &meta_sha) {
            if d != m {
                anyhow::bail!(
                    "conflicting parent_base_sha256 for {}: manifest={d} vs safetensors __metadata__={m}",
                    safetensors_path.display()
                );
            }
        }
        let parent_base_sha256 = meta_sha.or(dir_sha);
        let name = safetensors_path
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(&sku)
            .to_string();
        Ok(Self {
            name,
            sku,
            safetensors_path,
            content_sha256,
            parent_base_sha256,
        })
    }

    pub fn with_parent_base_sha256(mut self, sha: impl Into<String>) -> Self {
        self.parent_base_sha256 = Some(sha.into());
        self
    }

    /// Domain-separated cryptographic cache-salt tag isolating prefix/KV/recurrent cache entries
    /// produced with this compressed delta bundle from base and other bundles.
    pub fn cache_salt_tag(&self) -> String {
        format!("delta_bundle:{}", self.content_sha256)
    }
}

struct ResidentDeltaEntry {
    bundle: Arc<hanzo_quant::CompressedDeltaBundle>,
    content_sha256: String,
    pins: usize,
    pinned_in_memory: bool,
}

struct DeltaPoolState {
    resident: HashMap<String, ResidentDeltaEntry>,
    lru: VecDeque<String>,
    resident_bytes: usize,
    evictions: usize,
}

/// RAII pin keeping a loaded [`hanzo_quant::CompressedDeltaBundle`] resident for the duration of
/// an in-flight forward pass.
pub struct CompressedDeltaPin {
    key: String,
    bundle: Arc<hanzo_quant::CompressedDeltaBundle>,
    pool: Arc<Mutex<DeltaPoolState>>,
}

impl CompressedDeltaPin {
    pub fn sku(&self) -> &str {
        &self.key
    }

    pub fn bundle(&self) -> &hanzo_quant::CompressedDeltaBundle {
        &self.bundle
    }

    pub fn bundle_arc(&self) -> Arc<hanzo_quant::CompressedDeltaBundle> {
        Arc::clone(&self.bundle)
    }
}

impl Drop for CompressedDeltaPin {
    fn drop(&mut self) {
        let mut st = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = st
            .resident
            .get_mut(&self.key)
            .filter(|e| Arc::ptr_eq(&e.bundle, &self.bundle))
        {
            entry.pins = entry.pins.saturating_sub(1);
        }
    }
}

/// Byte-budgeted lazy LRU pool for [`hanzo_quant::CompressedDeltaBundle`] dense residuals over a
/// shared Zen 7 backbone, sharing the same fail-closed lineage verification and SKU routing as
/// [`LazyAdapterPool`].
pub struct CompressedDeltaPool {
    specs: RwLock<HashMap<String, CompressedDeltaSpec>>,
    canonical_base_sha256: Option<String>,
    allow_unverified: bool,
    max_resident_bytes: usize,
    state: Arc<Mutex<DeltaPoolState>>,
}

impl CompressedDeltaPool {
    pub fn new(
        canonical_base_sha256: Option<String>,
        allow_unverified: bool,
        max_resident_bytes: usize,
    ) -> Self {
        Self {
            specs: RwLock::new(HashMap::new()),
            canonical_base_sha256,
            allow_unverified,
            max_resident_bytes,
            state: Arc::new(Mutex::new(DeltaPoolState {
                resident: HashMap::new(),
                lru: VecDeque::new(),
                resident_bytes: 0,
                evictions: 0,
            })),
        }
    }

    fn verify_spec(
        &self,
        spec: &CompressedDeltaSpec,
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
        let Some(actual) = spec
            .parent_base_sha256
            .as_deref()
            .filter(|s| is_valid_sha256_hex(s))
        else {
            return Err(AdapterLineageError::MissingParentBaseSha256 {
                sku: spec.sku.clone(),
                adapter_name: spec.name.clone(),
            });
        };
        if actual != expected {
            return Err(AdapterLineageError::BaseMismatch {
                sku: spec.sku.clone(),
                adapter_name: spec.name.clone(),
                expected_base_sha256: expected.to_string(),
                actual_base_sha256: actual.to_string(),
            });
        }
        Ok(())
    }

    /// Registers a file-backed [`CompressedDeltaSpec`] with fail-closed lineage enforcement.
    pub fn register_verified(
        &self,
        spec: CompressedDeltaSpec,
    ) -> std::result::Result<(), AdapterLineageError> {
        self.verify_spec(&spec)?;
        let key = normalize_sku(&spec.sku);
        let mut specs = self.specs.write().unwrap_or_else(|e| e.into_inner());
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev) = st.resident.remove(&key) {
            st.resident_bytes = st
                .resident_bytes
                .saturating_sub(prev.bundle.resident_bytes());
            st.lru.retain(|k| k != &key);
        }
        specs.insert(key, spec);
        Ok(())
    }

    /// Mounts an already-loaded [`hanzo_quant::CompressedDeltaBundle`] directly in memory under
    /// `sku` (replacing any prior bundle under `sku`). Returns the bundle's `content_sha256`.
    pub fn mount_in_memory(
        &self,
        sku: &str,
        bundle: Arc<hanzo_quant::CompressedDeltaBundle>,
        content_sha256: Option<String>,
    ) -> String {
        let key = normalize_sku(sku);
        let digest = content_sha256.unwrap_or_else(|| compute_in_memory_bundle_digest(&bundle));
        let bytes = bundle.resident_bytes();
        // The in-memory revision replaces, rather than shadows, a file-backed spec.
        let mut specs = self.specs.write().unwrap_or_else(|e| e.into_inner());
        specs.remove(&key);
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(prev) = st.resident.remove(&key) {
            st.resident_bytes = st
                .resident_bytes
                .saturating_sub(prev.bundle.resident_bytes());
        }
        st.resident_bytes = st.resident_bytes.saturating_add(bytes);
        st.resident.insert(
            key.clone(),
            ResidentDeltaEntry {
                bundle,
                content_sha256: digest.clone(),
                pins: 0,
                pinned_in_memory: true,
            },
        );
        touch_lru(&mut st.lru, &key);
        digest
    }

    /// Unmounts `sku` (removing both spec registration and resident buffers), restoring exact
    /// zero-delta base execution for future requests.
    pub fn unmount(&self, sku: &str) -> bool {
        let key = normalize_sku(sku);
        let mut specs = self.specs.write().unwrap_or_else(|e| e.into_inner());
        let removed_spec = specs.remove(&key).is_some();
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.lru.retain(|k| k != &key);
        let removed_res = if let Some(prev) = st.resident.remove(&key) {
            st.resident_bytes = st
                .resident_bytes
                .saturating_sub(prev.bundle.resident_bytes());
            true
        } else {
            false
        };
        removed_spec || removed_res
    }

    pub fn has_bundle(&self, sku: &str) -> bool {
        let key = normalize_sku(sku);
        if self
            .specs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&key)
        {
            return true;
        }
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resident
            .contains_key(&key)
    }

    pub fn list_skus(&self) -> Vec<String> {
        let mut keys: Vec<String> = self
            .specs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .keys()
            .cloned()
            .collect();
        for k in self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resident
            .keys()
        {
            if !keys.contains(k) {
                keys.push(k.clone());
            }
        }
        keys.sort();
        keys
    }

    /// Domain-separated cryptographic cache-salt tag (`delta_bundle:<sha256>`) for `sku`, if
    /// registered or mounted in memory.
    pub fn cache_salt_tag(&self, sku: &str) -> Option<String> {
        let key = normalize_sku(sku);
        if let Some(spec) = self
            .specs
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Some(spec.cache_salt_tag());
        }
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resident
            .get(&key)
            .map(|e| format!("delta_bundle:{}", e.content_sha256))
    }

    /// Acquires and pins the [`hanzo_quant::CompressedDeltaBundle`] for `sku` onto `device`.
    /// Returns `Ok(None)` for base SKUs with no registered/mounted bundle.
    pub fn acquire(&self, sku: &str, device: &Device) -> Result<Option<CompressedDeltaPin>> {
        let key = normalize_sku(sku);
        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = st.resident.get_mut(&key) {
                entry.pins += 1;
                let bundle = Arc::clone(&entry.bundle);
                touch_lru(&mut st.lru, &key);
                return Ok(Some(CompressedDeltaPin {
                    key,
                    bundle,
                    pool: Arc::clone(&self.state),
                }));
            }
        }

        let spec = {
            let specs = self.specs.read().unwrap_or_else(|e| e.into_inner());
            let Some(spec) = specs.get(&key).cloned() else {
                return Ok(None);
            };
            self.verify_spec(&spec)
                .map_err(|e| hanzo_ml::Error::Msg(e.to_string()))?;
            spec
        };

        let bytes = std::fs::read(&spec.safetensors_path).map_err(hanzo_ml::Error::msg)?;
        if hex::encode(Sha256::digest(&bytes)) != spec.content_sha256 {
            hanzo_ml::bail!("Compressed delta file changed since registration");
        }
        let loaded = Arc::new(hanzo_quant::CompressedDeltaBundle::from_safetensors_bytes(
            &bytes, device,
        )?);
        let need_bytes = loaded.resident_bytes();

        let specs = self.specs.read().unwrap_or_else(|e| e.into_inner());
        if specs.get(&key) != Some(&spec) {
            hanzo_ml::bail!("Compressed delta revision changed during load");
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = st.resident.get_mut(&key) {
            entry.pins += 1;
            let bundle = Arc::clone(&entry.bundle);
            touch_lru(&mut st.lru, &key);
            return Ok(Some(CompressedDeltaPin {
                key,
                bundle,
                pool: Arc::clone(&self.state),
            }));
        }

        while st.resident_bytes.saturating_add(need_bytes) > self.max_resident_bytes {
            let victim = st
                .lru
                .iter()
                .find(|k| {
                    st.resident
                        .get(*k)
                        .is_some_and(|e| e.pins == 0 && !e.pinned_in_memory)
                })
                .cloned();
            let Some(victim_key) = victim else {
                break;
            };
            st.lru.retain(|k| k != &victim_key);
            if let Some(removed) = st.resident.remove(&victim_key) {
                st.resident_bytes = st
                    .resident_bytes
                    .saturating_sub(removed.bundle.resident_bytes());
                st.evictions += 1;
            }
        }

        st.resident_bytes = st.resident_bytes.saturating_add(need_bytes);
        st.resident.insert(
            key.clone(),
            ResidentDeltaEntry {
                bundle: Arc::clone(&loaded),
                content_sha256: spec.content_sha256,
                pins: 1,
                pinned_in_memory: false,
            },
        );
        touch_lru(&mut st.lru, &key);

        Ok(Some(CompressedDeltaPin {
            key,
            bundle: loaded,
            pool: Arc::clone(&self.state),
        }))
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
}

fn compute_in_memory_bundle_digest(bundle: &hanzo_quant::CompressedDeltaBundle) -> String {
    let mut h = Sha256::new();
    h.update(b"hanzo-compressed-delta-v2\0");
    h.update((bundle.len() as u64).to_le_bytes());
    for name in bundle.module_names() {
        if let Some(m) = bundle.get(name) {
            h.update(name.as_bytes());
            h.update(b"\0");
            h.update((m.n_out as u64).to_le_bytes());
            h.update((m.k_in as u64).to_le_bytes());
            h.update((m.rank as u64).to_le_bytes());
            h.update((m.nnz as u64).to_le_bytes());
            h.update(m.low_rank.gain.to_le_bytes());
            if let Ok(u_vals) = m
                .low_rank
                .u_t
                .to_device(&Device::Cpu)
                .and_then(|t| t.flatten_all()?.to_vec1::<f32>())
            {
                for v in u_vals {
                    h.update(v.to_le_bytes());
                }
            } else {
                // A failed tensor read cannot establish equivalence to another revision.
                h.update(uuid::Uuid::new_v4().as_bytes());
            }
            if let Ok(v_vals) = m
                .low_rank
                .v
                .to_device(&Device::Cpu)
                .and_then(|t| t.flatten_all()?.to_vec1::<f32>())
            {
                for v in v_vals {
                    h.update(v.to_le_bytes());
                }
            } else {
                h.update(uuid::Uuid::new_v4().as_bytes());
            }
            if let Some(sp) = &m.sparse {
                h.update(sp.gain.to_le_bytes());
                for &rp in &sp.row_ptr {
                    h.update(rp.to_le_bytes());
                }
                for &ci in &sp.col_idx {
                    h.update(ci.to_le_bytes());
                }
                for &val in &sp.values {
                    h.update(val.to_le_bytes());
                }
            }
        }
    }
    hex::encode(h.finalize())
}

/// Ordered additive stack of zero-materialization [`hanzo_quant::CompressedDeltaBundle`] layers
/// with per-layer gains applied to a single batch row (e.g. `[(domain_expert, 1.0),
/// (project_delta, 1.0)]`). An empty stack incurs zero overhead on the frozen base backbone.
pub type RowDeltaStack = Vec<(Arc<hanzo_quant::CompressedDeltaBundle>, f32)>;

/// A captured batch has a single weight binding and recurrence path. Only
/// unpersonalized batches can share one graph. Check every row before converting
/// such a batch to the empty selection understood by the pin and forward APIs.
#[cfg(any(feature = "cuda", feature = "rocm", test))]
pub(crate) fn decode_graph_rows<'a>(
    batch: usize,
    passes: &[usize],
    adapter_skus: &'a [Option<String>],
    delta_skus: &'a [Vec<String>],
) -> std::result::Result<
    DecodeGraphRows<'a>,
    crate::models::zen7_telemetry::DecodeGraphFallbackReason,
> {
    use crate::models::zen7_telemetry::DecodeGraphFallbackReason;
    if batch == 0
        || [passes.len(), adapter_skus.len(), delta_skus.len()]
            .iter()
            .any(|&len| len != 0 && len != batch)
        || passes.windows(2).any(|w| w[0] != w[1])
    {
        return Err(DecodeGraphFallbackReason::Other);
    }
    if batch == 1 {
        return Ok((adapter_skus, delta_skus));
    }
    if adapter_skus.iter().any(Option::is_some) || delta_skus.iter().any(|row| !row.is_empty()) {
        return Err(DecodeGraphFallbackReason::AdapterOrDelta);
    }
    Ok((&[], &[]))
}

#[cfg(any(feature = "cuda", feature = "rocm", test))]
type DecodeGraphRows<'a> = (&'a [Option<String>], &'a [Vec<String>]);

/// Opt-in until GPU parity and latency qualify each backend. Read once per process.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn personalized_graphs_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("HANZO_ZEN7_PERSONALIZED_GRAPHS").as_deref() == Ok("1"))
}

/// RAII pin holding every device-resident adapter and compressed delta bundle referenced by a
/// captured CUDA/ROCm decode graph, together with a lookup hash (`sig`) and
/// monotonic model personalization generation (`gen`).
///
/// Storing this pin inside `CudaDecodeGraphEntry` / `RocmDecodeGraphEntry` guarantees that LRU
/// eviction can never free GPU weights baked into a captured graph, while bumping `gen` on mount,
/// unmount, revision update, or rollback retires stale entries before the next replay.
#[derive(Default)]
pub struct Zen7PersonalizationPin {
    _adapter_pin: Option<AdapterPin>,
    _delta_pins: Vec<CompressedDeltaPin>,
    pub personalization_sig: u64,
    pub personalization_gen: u64,
    pub is_personalized: bool,
}

impl Zen7PersonalizationPin {
    /// The compact graph key is only a lookup hint. Always compare object identity,
    /// order and revision before replaying the captured device pointers.
    pub fn same_bindings(&self, other: &Self) -> bool {
        self.personalization_gen == other.personalization_gen
            && match (&self._adapter_pin, &other._adapter_pin) {
                (Some(a), Some(b)) => Arc::ptr_eq(&a.adapter, &b.adapter),
                (None, None) => true,
                _ => false,
            }
            && self._delta_pins.len() == other._delta_pins.len()
            && self
                ._delta_pins
                .iter()
                .zip(&other._delta_pins)
                .all(|(a, b)| a.key == b.key && Arc::ptr_eq(&a.bundle, &b.bundle))
    }

    pub fn none(personalization_gen: u64) -> Self {
        Self {
            _adapter_pin: None,
            _delta_pins: Vec::new(),
            personalization_sig: 0,
            personalization_gen,
            is_personalized: false,
        }
    }

    pub fn from_pins(
        adapter_pin: Option<AdapterPin>,
        delta_pins: Vec<CompressedDeltaPin>,
        personalization_gen: u64,
    ) -> Self {
        use std::hash::{Hash, Hasher};
        let is_personalized = adapter_pin.is_some() || !delta_pins.is_empty();
        let personalization_sig = if !is_personalized {
            0
        } else {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            0x7e27_a0a9_u64.hash(&mut h);
            if let Some(ref ap) = adapter_pin {
                ap.adapter().spec.sku.hash(&mut h);
                (Arc::as_ptr(&ap.adapter) as usize).hash(&mut h);
            }
            delta_pins.len().hash(&mut h);
            for dp in &delta_pins {
                dp.sku().hash(&mut h);
                (Arc::as_ptr(&dp.bundle) as usize).hash(&mut h);
            }
            // Guarantee non-zero signature when personalized.
            h.finish().max(1)
        };
        Self {
            _adapter_pin: adapter_pin,
            _delta_pins: delta_pins,
            personalization_sig,
            personalization_gen,
            is_personalized,
        }
    }
}

/// Returns `true` if any batch row carries a [`hanzo_quant::CompressedDeltaBundle`] with a module
/// targeting `(layer_idx, target)`.
#[inline]
pub(crate) fn any_compressed_delta_target(
    deltas: &[RowDeltaStack],
    layer_idx: usize,
    target: hanzo_quant::CompressedDeltaTarget,
) -> bool {
    deltas.iter().any(|stack| {
        stack
            .iter()
            .any(|(b, gain)| *gain != 0.0 && b.get_target(layer_idx, target).is_some())
    })
}

#[inline]
fn stacks_equal(a: &RowDeltaStack, b: &RowDeltaStack) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|((ba, ga), (bb, gb))| Arc::ptr_eq(ba, bb) && ga.to_bits() == gb.to_bits())
}

/// Applies one ordered [`RowDeltaStack`] onto `y_base` accumulating all active residuals in F32
/// and rounding once back to `y_base.dtype()`, with zero dense weight materialization.
fn apply_stack_to_tensor(
    x: &Tensor,
    y_base: Tensor,
    layer_idx: usize,
    target: hanzo_quant::CompressedDeltaTarget,
    stack: &RowDeltaStack,
) -> Result<Tensor> {
    let mut matching: Vec<(&hanzo_quant::CompressedDeltaModule, f32)> = Vec::new();
    for (bundle, gain) in stack {
        if *gain == 0.0 {
            continue;
        }
        if let Some(m) = bundle.get_target(layer_idx, target) {
            matching.push((m, *gain));
        }
    }
    if matching.is_empty() {
        return Ok(y_base);
    }
    if matching.len() == 1 && matching[0].1 == 1.0 {
        return matching[0].0.apply_residual_into(x, &y_base);
    }
    let out_dtype = y_base.dtype();
    let mut acc = y_base.to_dtype(DType::F32)?;
    for (m, gain) in matching {
        let mut r = m.apply_residual(x, DType::F32)?;
        if gain != 1.0 {
            r = (r * f64::from(gain))?;
        }
        acc = (acc + r)?;
    }
    if acc.dtype() == out_dtype {
        Ok(acc)
    } else {
        acc.to_dtype(out_dtype)
    }
}

/// Applies per-batch-row [`RowDeltaStack`] residuals for `(layer_idx, target)` onto `y_base`
/// (`[batch, ..., n_out]`) using unrotated input `x` (`[batch, ..., k_in]`).
///
/// Zero overhead when `deltas` is empty or has no module for `(layer_idx, target)`.
/// Supports both uniform batches (single fused GPU call) and mixed-SKU batches (preserving bit-exact
/// base output on rows where `deltas[b]` is empty or lacks `target`).
pub(crate) fn apply_batch_compressed_delta(
    x: &Tensor,
    y_base: Tensor,
    layer_idx: usize,
    target: hanzo_quant::CompressedDeltaTarget,
    deltas: &[RowDeltaStack],
) -> Result<Tensor> {
    if !any_compressed_delta_target(deltas, layer_idx, target) {
        return Ok(y_base);
    }
    let batch = x.dim(0)?;
    if deltas.len() != batch || y_base.dim(0)? != batch {
        hanzo_ml::bail!(
            "CompressedDeltaBundle batch mismatch: {} stacks for batch size {batch}",
            deltas.len()
        );
    }
    if deltas.windows(2).all(|w| stacks_equal(&w[0], &w[1])) {
        return apply_stack_to_tensor(x, y_base, layer_idx, target, &deltas[0]);
    }
    let mut rows = Vec::with_capacity(batch);
    for (b, stack) in deltas.iter().enumerate() {
        let y_row = y_base.narrow(0, b, 1)?;
        if stack
            .iter()
            .any(|(bundle, gain)| *gain != 0.0 && bundle.get_target(layer_idx, target).is_some())
        {
            let x_row = x.narrow(0, b, 1)?;
            rows.push(apply_stack_to_tensor(
                &x_row, y_row, layer_idx, target, stack,
            )?);
        } else {
            rows.push(y_row);
        }
    }
    Tensor::cat(&rows, 0)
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
    fn decode_graph_rows_only_batch_uniform_base_requests() {
        use crate::models::zen7_telemetry::DecodeGraphFallbackReason::{AdapterOrDelta, Other};
        let adapters = [None, Some("domain".into())];
        let stacks = [vec![], vec!["project".into(), "personal".into()]];
        let (sw, delta) = decode_graph_rows(1, &[2], &adapters[1..], &stacks[1..]).unwrap();
        assert_eq!(sw, &adapters[1..]);
        assert_eq!(delta, &stacks[1..]);
        let (sw, delta) = decode_graph_rows(2, &[3, 3], &[None, None], &[vec![], vec![]])
            .map(|(sw, delta)| (sw.len(), delta.len()))
            .unwrap();
        assert_eq!((sw, delta), (0, 0));
        assert_eq!(
            decode_graph_rows(2, &[], &adapters, &[]),
            Err(AdapterOrDelta)
        );
        assert_eq!(decode_graph_rows(2, &[], &[], &stacks), Err(AdapterOrDelta));
        assert_eq!(decode_graph_rows(2, &[1, 2], &[], &[]), Err(Other));
        assert_eq!(decode_graph_rows(2, &[1], &[], &[]), Err(Other));
        assert_eq!(decode_graph_rows(2, &[], &[None], &[]), Err(Other));
        assert_eq!(decode_graph_rows(2, &[], &[], &[vec![]]), Err(Other));
        assert_eq!(decode_graph_rows(0, &[], &[], &[]), Err(Other));
    }

    #[test]
    fn stale_graph_pins_do_not_release_replacements() -> Result<()> {
        let pool = LazyAdapterPool::new(
            SwitchLinearAdapterRegistry::new().with_allow_unverified(true),
            4096,
        );
        let load =
            |s: &SwitchLinearAdapterSpec| synthetic_adapter(s.clone(), 4, 8, 8, 4, 0.5, 0.25);
        pool.register(SwitchLinearAdapterSpec::zen7_coder("v1"));
        let old = pool.acquire_with("zen7-coder", load)?.unwrap();
        pool.register(SwitchLinearAdapterSpec::zen7_coder("v2"));
        let new = pool.acquire_with("zen7-coder", load)?.unwrap();
        assert_ne!(
            old.adapter().spec.safetensors_path,
            new.adapter().spec.safetensors_path
        );
        drop(old);
        assert_eq!(pool.state.lock().unwrap().resident["zen7-coder"].pins, 1);
        drop(new);

        let pool = CompressedDeltaPool::new(None, true, 4096);
        let empty = || {
            Arc::new(hanzo_quant::CompressedDeltaBundle::from_modules(
                BTreeMap::new(),
                0,
            ))
        };
        pool.mount_in_memory("project", empty(), None);
        let old = pool.acquire("project", &Device::Cpu)?.unwrap();
        pool.mount_in_memory("project", empty(), None);
        let new = pool.acquire("project", &Device::Cpu)?.unwrap();
        let old_graph = Zen7PersonalizationPin::from_pins(None, vec![old], 1);
        let new_graph = Zen7PersonalizationPin::from_pins(None, vec![new], 1);
        assert!(!old_graph.same_bindings(&new_graph));
        drop(old_graph);
        assert_eq!(pool.state.lock().unwrap().resident["project"].pins, 1);
        drop(new_graph);
        assert_eq!(pool.state.lock().unwrap().resident["project"].pins, 0);
        Ok(())
    }

    #[test]
    fn mixed_stack_rows_preserve_base_and_reject_implicit_broadcast() -> Result<()> {
        use hanzo_quant::{
            CompressedDeltaBundle, CompressedDeltaModule, CompressedDeltaTarget, FactorEncoding,
            LowRankResidual,
        };
        let d = &Device::Cpu;
        let name = "layers.0.self_attn.o_proj".to_string();
        let make = |gain| -> Result<Arc<CompressedDeltaBundle>> {
            let module = CompressedDeltaModule {
                module_name: name.clone(),
                n_out: 1,
                k_in: 1,
                rank: 1,
                nnz: 0,
                factor_encoding: FactorEncoding::Bf16,
                low_rank: LowRankResidual::from_slices(&[1.], &[1.], 1, 1, 1, gain, d)?,
                sparse: None,
            };
            Ok(Arc::new(CompressedDeltaBundle::from_modules(
                BTreeMap::from([(name.clone(), module)]),
                0,
            )))
        };
        let a = make(1.)?;
        let b = make(-2.)?;
        assert_ne!(
            compute_in_memory_bundle_digest(&a),
            compute_in_memory_bundle_digest(&b)
        );
        let stack = vec![(a, 1.), (b, 0.25)];
        let x = Tensor::from_vec(vec![2f32, 4.], (2, 1, 1), d)?;
        let y = Tensor::from_vec(vec![5f32, 7.], (2, 1, 1), d)?;
        let target = CompressedDeltaTarget::AttnO;
        assert!(apply_batch_compressed_delta(
            &x,
            y.clone(),
            0,
            target,
            std::slice::from_ref(&stack)
        )
        .is_err());
        let z = apply_batch_compressed_delta(&x, y, 0, target, &[Vec::new(), stack])?;
        assert_eq!(z.flatten_all()?.to_vec1::<f32>()?, vec![5., 9.]);
        Ok(())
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

    #[test]
    fn switch_linear_spec_from_path_discovers_mlx_layout_and_apply_routed_parity() -> Result<()> {
        let tmp = tempfile::tempdir().expect("tempdir");
        let adapter_dir = tmp.path().join("zen7-coder");
        std::fs::create_dir_all(&adapter_dir).unwrap();
        std::fs::write(
            adapter_dir.join("adapter_config.json"),
            serde_json::json!({
                "num_layers": 16,
                "lora_parameters": {"rank": 4, "scale": 2.0}
            })
            .to_string(),
        )
        .unwrap();

        let dev = Device::Cpu;
        let num_experts = 4usize;
        let hidden = 6usize;
        let inter = 8usize;
        let rank = 4usize;
        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        for layer in 24..=25usize {
            for (proj, in_dim, out_dim) in [
                ("gate_proj", hidden, inter),
                ("up_proj", hidden, inter),
                ("down_proj", inter, hidden),
            ] {
                // MLX SwitchLinear layout: lora_a [E, in_dim, rank], lora_b [E, rank, out_dim]
                let a_vals: Vec<f32> = (0..(num_experts * in_dim * rank))
                    .map(|i| (((i * 7 + layer) % 13) as f32 - 6.0) * 0.05)
                    .collect();
                let b_vals: Vec<f32> = (0..(num_experts * rank * out_dim))
                    .map(|i| (((i * 11 + layer) % 17) as f32 - 8.0) * 0.04)
                    .collect();
                let a = Tensor::from_vec(a_vals, (num_experts, in_dim, rank), &dev)?
                    .to_dtype(DType::BF16)?;
                let b = Tensor::from_vec(b_vals, (num_experts, rank, out_dim), &dev)?
                    .to_dtype(DType::BF16)?;
                tensors.insert(
                    format!("language_model.model.layers.{layer}.mlp.switch_mlp.{proj}.lora_a"),
                    a,
                );
                tensors.insert(
                    format!("language_model.model.layers.{layer}.mlp.switch_mlp.{proj}.lora_b"),
                    b,
                );
            }
        }
        let st_path = adapter_dir.join("adapters.safetensors");
        hanzo_ml::safetensors::save(&tensors, &st_path)?;

        assert!(is_switch_linear_adapter_path(&adapter_dir));
        assert!(is_switch_linear_adapter_path(&st_path));

        let spec = SwitchLinearAdapterSpec::from_path("zen7-coder", &adapter_dir)
            .map_err(hanzo_ml::Error::msg)?;
        assert_eq!(spec.sku, "zen7-coder");
        assert_eq!(spec.layers, 24..=25);
        assert_eq!(spec.num_experts, num_experts);
        assert_eq!(spec.rank, rank);
        assert!((spec.scale - 2.0).abs() < 1e-6);

        let loaded = LoadedSwitchLinearAdapter::load_safetensors(spec, &dev, DType::F32)?;
        assert!(loaded.has_layer(24));
        assert!(loaded.has_layer(25));
        assert!(!loaded.has_layer(23));
        assert_eq!(loaded.module_count(), 6);

        // Verify vectorized apply_routed matches scalar apply_expert_delta across multiple tokens & topk.
        let delta = loaded
            .get(24, SwitchLinearProjection::Gate)
            .expect("layer 24 gate delta");
        let x = Tensor::from_vec(
            (0..(3 * hidden))
                .map(|i| (i as f32 - 8.0) * 0.15)
                .collect::<Vec<_>>(),
            (3, hidden),
            &dev,
        )?;
        let ids = Tensor::from_vec(vec![0u32, 2, 1, 3, 2, 0], (3, 2), &dev)?;
        let routed = delta.apply_routed(&x, &ids)?.to_vec3::<f32>()?;
        for (tok, row) in routed.iter().enumerate() {
            let x_tok = x.narrow(0, tok, 1)?;
            for (k, got) in row.iter().enumerate() {
                let eid = [0usize, 2, 1, 3, 2, 0][tok * 2 + k];
                let want = delta.apply_expert_delta(&x_tok, eid)?.to_vec2::<f32>()?;
                let max_err = got
                    .iter()
                    .zip(want[0].iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_err < 1e-5,
                    "apply_routed mismatch at tok={tok} k={k} eid={eid}: max_err={max_err}"
                );
            }
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn switch_linear_apply_routed_matches_cpu_on_metal() -> Result<()> {
        let Ok(metal) = Device::new_metal(0) else {
            return Ok(());
        };
        let cpu = Device::Cpu;
        let (e, rank, in_dim, out_dim) = (8usize, 4usize, 16usize, 12usize);
        let a_data: Vec<f32> = (0..(e * rank * in_dim))
            .map(|i| ((i % 19) as f32 - 9.0) * 0.05)
            .collect();
        let b_data: Vec<f32> = (0..(e * out_dim * rank))
            .map(|i| ((i % 23) as f32 - 11.0) * 0.04)
            .collect();
        let x_data: Vec<f32> = (0..(4 * in_dim))
            .map(|i| ((i % 13) as f32 - 6.0) * 0.1)
            .collect();
        let id_data = vec![0u32, 3, 7, 1, 2, 5, 4, 6];

        let d_cpu = SwitchLinearExpertDelta::new(
            Tensor::from_vec(a_data.clone(), (e, rank, in_dim), &cpu)?,
            Tensor::from_vec(b_data.clone(), (e, out_dim, rank), &cpu)?,
            2.0,
        )?;
        let d_gpu = SwitchLinearExpertDelta::new(
            Tensor::from_vec(a_data, (e, rank, in_dim), &metal)?,
            Tensor::from_vec(b_data, (e, out_dim, rank), &metal)?,
            2.0,
        )?;

        let want = d_cpu
            .apply_routed(
                &Tensor::from_vec(x_data.clone(), (4, in_dim), &cpu)?,
                &Tensor::from_vec(id_data.clone(), (4, 2), &cpu)?,
            )?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let got = d_gpu
            .apply_routed(
                &Tensor::from_vec(x_data, (4, in_dim), &metal)?,
                &Tensor::from_vec(id_data, (4, 2), &metal)?,
            )?
            .to_device(&cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let max_err = got
            .iter()
            .zip(want.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "Metal apply_routed parity error: {max_err}");
        Ok(())
    }

    #[test]
    fn parallel_canonical_base_sha256_matches_sequential_reference() {
        let dir = tempfile::tempdir().unwrap();
        let files = [
            ("config.json", b"{\"arch\":\"zen7\"}" as &[u8]),
            ("tokenizer.json", b"{\"version\":\"1.0\"}"),
            (
                "model-00001-of-00003.safetensors",
                b"shard-one-payload-0001",
            ),
            (
                "model-00002-of-00003.safetensors",
                b"shard-two-payload-0002",
            ),
            (
                "model-00003-of-00003.safetensors",
                b"shard-three-payload-0003",
            ),
            ("adapters.safetensors", b"must-be-excluded"),
        ];
        for (name, bytes) in files {
            std::fs::write(dir.path().join(name), bytes).unwrap();
        }
        let got = compute_canonical_base_sha256(dir.path()).unwrap();

        let mut expected_map = BTreeMap::new();
        for (name, bytes) in files {
            if name == "adapters.safetensors" {
                continue;
            }
            let d = hex::encode(Sha256::digest(bytes));
            expected_map.insert(name, d);
        }
        let mut outer = Sha256::new();
        for (name, d) in expected_map {
            outer.update(name.as_bytes());
            outer.update(b"\0");
            outer.update(d.as_bytes());
            outer.update(b"\n");
        }
        let want = hex::encode(outer.finalize());
        assert_eq!(got, want);
    }

    #[test]
    fn deltastack_additive_composition_equals_sum_of_residuals_and_preserves_base_row() -> Result<()>
    {
        use hanzo_quant::{
            CompressedDeltaBundle, CompressedDeltaModule, CompressedDeltaTarget, FactorEncoding,
            LowRankResidual,
        };
        let cpu = Device::Cpu;
        let (k_in, n_out, rank) = (8, 6, 2);

        let make_bundle = |u_val: f32, v_val: f32| -> Result<Arc<CompressedDeltaBundle>> {
            let u = Tensor::full(u_val, (n_out, rank), &cpu)?;
            let v = Tensor::full(v_val, (k_in, rank), &cpu)?;
            let low_rank = LowRankResidual::new(&u, &v, 1.0, &cpu)?;
            let module_name = "layers.3.mlp.shared_expert.down_proj".to_string();
            let module = CompressedDeltaModule {
                module_name: module_name.clone(),
                n_out,
                k_in,
                rank,
                nnz: 0,
                factor_encoding: FactorEncoding::Bf16,
                low_rank,
                sparse: None,
            };
            let mut mods = BTreeMap::new();
            mods.insert(module_name, module);
            Ok(Arc::new(CompressedDeltaBundle::from_modules(mods, 0)))
        };

        let b_domain = make_bundle(0.5, 0.25)?;
        let b_project = make_bundle(-0.2, 0.5)?;
        let x = Tensor::arange(0u32, (2 * 3 * k_in) as u32, &cpu)?
            .to_dtype(DType::F32)?
            .reshape((2, 3, k_in))?;
        let y_base = Tensor::full(1.5f32, (2, 3, n_out), &cpu)?;

        // Mixed batch: row 0 composes [domain(1.0), project(0.5)]; row 1 is pure base ([]).
        let deltas: Vec<RowDeltaStack> = vec![
            vec![(Arc::clone(&b_domain), 1.0), (Arc::clone(&b_project), 0.5)],
            Vec::new(),
        ];
        let y_out = apply_batch_compressed_delta(
            &x,
            y_base.clone(),
            3,
            CompressedDeltaTarget::SharedExpertDown,
            &deltas,
        )?;

        // Row 0 must equal y_base[0] + 1.0 * Δ_domain(x[0]) + 0.5 * Δ_project(x[0])
        let x0 = x.narrow(0, 0, 1)?;
        let y0_base = y_base.narrow(0, 0, 1)?;
        let d0 = b_domain
            .get_target(3, CompressedDeltaTarget::SharedExpertDown)
            .unwrap()
            .apply_residual(&x0, DType::F32)?;
        let d1 = (b_project
            .get_target(3, CompressedDeltaTarget::SharedExpertDown)
            .unwrap()
            .apply_residual(&x0, DType::F32)?
            * 0.5)?;
        let want0 = ((y0_base + d0)? + d1)?.flatten_all()?.to_vec1::<f32>()?;
        let got0 = y_out.narrow(0, 0, 1)?.flatten_all()?.to_vec1::<f32>()?;
        let max_err0 = got0
            .iter()
            .zip(want0.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err0 < 1e-4,
            "row 0 DeltaStack residual mismatch: {max_err0}"
        );

        // Row 1 must remain bit-exact base output (0.0 diff).
        let want1 = y_base.narrow(0, 1, 1)?.flatten_all()?.to_vec1::<f32>()?;
        let got1 = y_out.narrow(0, 1, 1)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(got1, want1, "empty DeltaStack row mutated base output");
        Ok(())
    }
}
