//! Merge a LoRA adapter into a quantized GGUF.
//!
//! Each adapted weight becomes `base + scale * up @ down`, quantized back to the type the GGUF
//! already stores it in, so the file keeps its size and every other byte.
//!
//! Provenance is strictly bound by SHA-256 digests in `<gguf>.base.json`:
//! - `base_model_sha256`: canonical SHA-256 over the base checkpoint's `config.json` and
//!   `model.safetensors.index.json`.
//! - `tokenizer_sha256`: canonical SHA-256 over the base checkpoint's tokenizer artifacts
//!   (`tokenizer.json` / `tokenizer.model`, plus companion tokenizer config files). Any tokenizer
//!   files or digest claims in the adapter or GGUF metadata must match bit-for-bit.
//! - Per-tensor records: exact `base_sha256`, `gguf_sha256`, `shape`, `base_dtype`, and
//!   `ggml_dtype`.
//!
//! A merge requires every adapted tensor and both base-model and tokenizer digests to match the
//! recorded manifest. An unbound GGUF or tensor is refused unless `bind` is set; binding never
//! rebinds an already-bound GGUF to a different base model or tokenizer, and accepts an unbound
//! tensor only when its error against the base is within [`BOUND`] times the quantization floor.
//! Output publication uses a unique create-new temporary file in the target directory, verifies
//! source immutability, fsyncs, and publishes with atomic no-clobber persistence.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::SystemTime,
};

use anyhow::{bail, ensure, Context, Result};
use hanzo_ml::{
    quantized::{gguf_file, QTensor},
    safetensors::MmapedSafetensors,
    DType, Device, Tensor,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

/// Most a newly bound GGUF tensor's error may exceed the error of quantizing its base weight.
const BOUND: f32 = 1.5;

/// Small absolute floor for lossless/near-lossless GGUF dtypes (F32/F16/BF16) when binding.
const LOSSLESS_FLOOR: f32 = 1e-4;

/// Current provenance manifest schema version.
const MANIFEST_VERSION: u32 = 2;

/// What adapter keys may carry before `layers.`; anything else is another part of the model.
const PREFIXES: [&str; 3] = ["base_model.model.model.", "base_model.model.", "model."];

/// Primary tokenizer files: at least one must exist in `base_dir`.
const PRIMARY_TOKENIZER_FILES: [&str; 2] = ["tokenizer.json", "tokenizer.model"];

/// All canonical tokenizer artifacts hashed into `tokenizer_sha256` (sorted order).
const TOKENIZER_FILES: [&str; 7] = [
    "added_tokens.json",
    "merges.txt",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "vocab.json",
];

/// Provenance manifest stored beside `<gguf>` as `<gguf>.base.json`.
#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Manifest {
    schema_version: u32,
    base_model_sha256: String,
    tokenizer_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    gguf_tokenizer_sha256: Option<String>,
    tensors: BTreeMap<String, Record>,
}

/// What the manifest records for one adapted tensor.
#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Record {
    base_sha256: String,
    gguf_sha256: String,
    shape: Vec<usize>,
    base_dtype: String,
    ggml_dtype: String,
}

fn manifest_path(gguf: &Path) -> PathBuf {
    let mut name = gguf.as_os_str().to_owned();
    name.push(".base.json");
    PathBuf::from(name)
}

fn sha256_bytes(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| path.display().to_string())?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn hash_named_file(hasher: &mut Sha256, label: &str, path: &Path) -> Result<()> {
    let bytes = fs::read(path).with_context(|| path.display().to_string())?;
    hasher.update(label.as_bytes());
    hasher.update([0u8]);
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(&bytes);
    Ok(())
}

/// Canonical SHA-256 over base checkpoint identity (`config.json` + `model.safetensors.index.json`).
fn base_model_digest(base_dir: &Path) -> Result<String> {
    let mut hasher = Sha256::new();
    hasher.update(b"hanzo.base_model.v1\0");
    hash_named_file(&mut hasher, "config.json", &base_dir.join("config.json"))?;
    hash_named_file(
        &mut hasher,
        "model.safetensors.index.json",
        &base_dir.join("model.safetensors.index.json"),
    )?;
    Ok(hex::encode(hasher.finalize()))
}

/// Canonical SHA-256 over the base checkpoint's tokenizer artifacts. Fails closed if no primary
/// tokenizer file (`tokenizer.json` or `tokenizer.model`) is present.
fn tokenizer_digest(base_dir: &Path) -> Result<String> {
    let has_primary = PRIMARY_TOKENIZER_FILES
        .iter()
        .any(|name| base_dir.join(name).is_file());
    ensure!(
        has_primary,
        "{} has no tokenizer.json or tokenizer.model; refusing merge without tokenizer provenance",
        base_dir.display()
    );
    let mut hasher = Sha256::new();
    hasher.update(b"hanzo.tokenizer.v1\0");
    for name in TOKENIZER_FILES {
        let path = base_dir.join(name);
        if path.is_file() {
            hash_named_file(&mut hasher, name, &path)?;
        }
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Canonical SHA-256 over GGUF embedded tokenizer vocabulary metadata, if present.
fn gguf_tokenizer_digest(content: &gguf_file::Content) -> Result<Option<String>> {
    let Some(tokens) = content.metadata.get("tokenizer.ggml.tokens") else {
        return Ok(None);
    };
    let arr = tokens
        .to_vec()
        .context("GGUF tokenizer.ggml.tokens is not an array")?;
    let mut hasher = Sha256::new();
    hasher.update(b"hanzo.gguf_tokenizer.v1\0");
    hasher.update((arr.len() as u64).to_le_bytes());
    for item in arr {
        let s = item
            .to_string()
            .context("GGUF tokenizer.ggml.tokens entry is not a string")?;
        hasher.update((s.len() as u64).to_le_bytes());
        hasher.update(s.as_bytes());
    }
    Ok(Some(hex::encode(hasher.finalize())))
}

/// Verify optional GGUF metadata provenance tags against computed base and tokenizer digests.
fn verify_gguf_metadata_digests(
    content: &gguf_file::Content,
    base_sha256: &str,
    tok_sha256: &str,
) -> Result<()> {
    if let Some(val) = content.metadata.get("hanzo.base_sha256") {
        let expected = val
            .to_string()
            .context("GGUF hanzo.base_sha256 is not a string")?;
        ensure!(
            expected == base_sha256,
            "GGUF hanzo.base_sha256 ({expected}) does not match base checkpoint ({base_sha256})"
        );
    }
    if let Some(val) = content.metadata.get("hanzo.tokenizer_sha256") {
        let expected = val
            .to_string()
            .context("GGUF hanzo.tokenizer_sha256 is not a string")?;
        ensure!(
            expected == tok_sha256,
            "GGUF hanzo.tokenizer_sha256 ({expected}) does not match base tokenizer ({tok_sha256})"
        );
    }
    Ok(())
}

/// Verify any tokenizer artifacts or explicit digest bindings present in `adapter_dir` match `base_dir`.
fn verify_adapter_provenance(
    adapter_dir: &Path,
    adapter_config: &Value,
    base_dir: &Path,
    base_sha256: &str,
    tok_sha256: &str,
) -> Result<()> {
    if let Some(expected) = adapter_config["base_model_sha256"].as_str() {
        ensure!(
            expected == base_sha256,
            "adapter base_model_sha256 ({expected}) does not match base checkpoint ({base_sha256})"
        );
    }
    if let Some(expected) = adapter_config["tokenizer_sha256"].as_str() {
        ensure!(
            expected == tok_sha256,
            "adapter tokenizer_sha256 ({expected}) does not match base tokenizer ({tok_sha256})"
        );
    }
    for name in TOKENIZER_FILES {
        let adapter_tok = adapter_dir.join(name);
        if adapter_tok.is_file() {
            let base_tok = base_dir.join(name);
            ensure!(
                base_tok.is_file(),
                "adapter contains tokenizer artifact {name} missing from base checkpoint"
            );
            let adapter_hash = sha256_file(&adapter_tok)?;
            let base_hash = sha256_file(&base_tok)?;
            ensure!(
                adapter_hash == base_hash,
                "adapter tokenizer artifact {name} ({adapter_hash}) does not match base ({base_hash})"
            );
        }
    }
    Ok(())
}

fn weight_digest(weight: &Tensor) -> Result<String> {
    let vals = weight.flatten_all()?.to_vec1::<f32>()?;
    ensure!(
        vals.iter().all(|v| v.is_finite()),
        "weight contains non-finite values"
    );
    let mut hasher = Sha256::new();
    for v in vals {
        hasher.update(v.to_le_bytes());
    }
    Ok(hex::encode(hasher.finalize()))
}

fn ensure_float_dtype(dtype: DType, label: &str) -> Result<()> {
    ensure!(
        matches!(dtype, DType::F32 | DType::F16 | DType::BF16),
        "{label} has unsupported dtype {dtype:?}; expected F32, F16, or BF16"
    );
    Ok(())
}

fn ensure_all_finite(tensor: &Tensor, label: &str) -> Result<()> {
    let vals = tensor.flatten_all()?.to_vec1::<f32>()?;
    ensure!(
        vals.iter().all(|v| v.is_finite()),
        "{label} contains NaN or Inf"
    );
    Ok(())
}

#[derive(Debug)]
pub struct MergeReport {
    pub tensors: usize,
    /// Tensors newly recorded in the manifest by this merge.
    pub bound: usize,
    /// SHA-256 digest over `adapter_config.json` and the adapter weights file.
    pub adapter_digest: String,
    pub base_model_sha256: String,
    pub tokenizer_sha256: String,
}

/// The LoRA factors of one module: `up` is `[out, r]`, `down` is `[r, in]`.
#[derive(Default)]
struct Factors {
    up: Option<Tensor>,
    down: Option<Tensor>,
}

/// A safetensors checkpoint with an index.
struct Base {
    dir: PathBuf,
    map: Map<String, Value>,
    shards: HashMap<String, MmapedSafetensors>,
}

impl Base {
    fn open(dir: &Path) -> Result<Self> {
        let mut index = json(&dir.join("model.safetensors.index.json"))?;
        let Value::Object(map) = index["weight_map"].take() else {
            bail!("{}: index has no weight_map", dir.display());
        };
        Ok(Self {
            dir: dir.to_path_buf(),
            map,
            shards: HashMap::new(),
        })
    }

    /// llama.cpp tiles linear attention's value heads where the checkpoint groups them by key
    /// head, so `out_proj` has its input columns in this order in the GGUF.
    fn tiled_value_heads(&self) -> Result<Tensor> {
        let config = json(&self.dir.join("config.json"))?;
        let text = config.get("text_config").unwrap_or(&config);
        let field = |name: &str| {
            text[name]
                .as_u64()
                .map(|n| n as u32)
                .with_context(|| format!("config.json has no {name}"))
        };
        let keys = field("linear_num_key_heads")?;
        ensure!(keys > 0, "config.json linear_num_key_heads must be > 0");
        let values = field("linear_num_value_heads")?;
        ensure!(
            values > 0 && values % keys == 0,
            "config.json linear_num_value_heads ({values}) must be a positive multiple of linear_num_key_heads ({keys})"
        );
        let per_key = values / keys;
        let dim = field("linear_value_head_dim")?;
        ensure!(dim > 0, "config.json linear_value_head_dim must be > 0");
        let order: Vec<u32> = (0..per_key)
            .flat_map(|v| {
                (0..keys).flat_map(move |k| (0..dim).map(move |d| (k * per_key + v) * dim + d))
            })
            .collect();
        let len = order.len();
        Ok(Tensor::from_vec(order, len, &Device::Cpu)?)
    }

    fn weight(&mut self, module: &str) -> Result<(Tensor, DType)> {
        let suffix = format!(".{module}.weight");
        let mut keys = self.map.keys().filter(|k| k.ends_with(&suffix));
        let (Some(key), None) = (keys.next(), keys.next()) else {
            bail!("the base needs exactly one weight ending {suffix}");
        };
        let shard = self.map[key].as_str().context("shard name")?.to_string();
        if !self.shards.contains_key(&shard) {
            let file = unsafe { MmapedSafetensors::new(self.dir.join(&shard))? };
            self.shards.insert(shard.clone(), file);
        }
        let raw = self.shards[&shard].load(key, &Device::Cpu)?;
        let raw_dtype = raw.dtype();
        ensure_float_dtype(raw_dtype, key)?;
        ensure!(
            raw.rank() == 2,
            "base tensor {key} must be 2D, got {:?}",
            raw.shape()
        );
        Ok((raw.to_dtype(DType::F32)?, raw_dtype))
    }
}

fn json(path: &Path) -> Result<Value> {
    let text = fs::read_to_string(path).with_context(|| path.display().to_string())?;
    Ok(serde_json::from_str(&text)?)
}

/// Refuse adapter options that change the merge arithmetic and are not implemented.
fn supported(config: &Value) -> Result<()> {
    for flag in ["use_rslora", "use_dora", "fan_in_fan_out"] {
        ensure!(
            config[flag] != Value::Bool(true),
            "{flag} adapters are not supported"
        );
    }
    for table in ["rank_pattern", "alpha_pattern"] {
        ensure!(
            config[table].as_object().is_none_or(Map::is_empty),
            "per-module {table} is not supported"
        );
    }
    if let Some(save_mods) = config["modules_to_save"].as_array() {
        ensure!(
            save_mods.is_empty(),
            "modules_to_save adapters are not supported"
        );
    }
    if let Some(kind) = config["fine_tune_type"].as_str() {
        ensure!(kind == "lora", "{kind} adapters are not supported");
    }
    if let Some(bias) = config["bias"].as_str() {
        ensure!(bias == "none", "bias adapters are not supported");
    }
    Ok(())
}

/// The weights must cover exactly the targets and layers the config declares.
fn declared(config: &Value, modules: &BTreeMap<String, Factors>) -> Result<()> {
    let (mut layers, mut parts) = (BTreeSet::new(), BTreeSet::new());
    for module in modules.keys() {
        let (layer, part) = module
            .strip_prefix("layers.")
            .and_then(|rest| rest.split_once('.'))
            .with_context(|| format!("unexpected module {module}"))?;
        layers.insert(layer.parse::<u64>()?);
        parts.insert(part);
    }
    if let Some(want) = config["lora_parameters"]["keys"].as_array() {
        let want: BTreeSet<&str> = want.iter().filter_map(Value::as_str).collect();
        ensure!(
            parts == want,
            "the adapter declares targets {want:?} and holds {parts:?}"
        );
    }
    if let Some(want) = config["layers"].as_array() {
        let want: BTreeSet<u64> = want.iter().filter_map(Value::as_u64).collect();
        ensure!(
            layers == want,
            "the adapter declares layers {want:?} and holds {layers:?}"
        );
    }
    if let Some(want) = config["target_modules"].as_array() {
        let want: Vec<&str> = want.iter().filter_map(Value::as_str).collect();
        let is = |part: &str, target: &str| part == target || part.ends_with(&format!(".{target}"));
        ensure!(
            parts.iter().all(|p| want.iter().any(|t| is(p, t)))
                && want.iter().all(|t| parts.iter().any(|p| is(p, t))),
            "the adapter declares targets {want:?} and holds {parts:?}"
        );
    }
    Ok(())
}

type LoadedAdapter = (BTreeMap<String, Factors>, usize, f64, Value, String);

/// Factors by module (`layers.24.self_attn.q_proj`), expected rank, scale, parsed config, and
/// SHA-256 adapter digest, from a PEFT directory (`lora_A` is `[r, in]`) or an MLX one
/// (`lora_a` is `[in, r]`).
fn adapter(dir: &Path) -> Result<LoadedAdapter> {
    let config_path = dir.join("adapter_config.json");
    let config_bytes = fs::read(&config_path).with_context(|| config_path.display().to_string())?;
    let config: Value = serde_json::from_slice(&config_bytes)?;
    supported(&config)?;
    let (rank, scale, is_mlx_config) = match config["lora_parameters"]["scale"].as_f64() {
        Some(scale) => {
            let rank = config["lora_parameters"]["rank"]
                .as_u64()
                .context("MLX adapter has no lora_parameters.rank")?
                as usize;
            (rank, scale, true)
        }
        None => {
            let rank = config["r"].as_u64().context("adapter has no rank")? as usize;
            let alpha = config["lora_alpha"]
                .as_f64()
                .context("adapter has no alpha")?;
            (rank, alpha / (rank as f64), false)
        }
    };
    ensure!(rank > 0, "adapter rank must be > 0");
    ensure!(
        scale.is_finite() && scale != 0.0,
        "adapter scale must be finite and non-zero, got {scale}"
    );

    let mut found = [
        ("adapter_model.safetensors", false),
        ("adapters.safetensors", true),
    ]
    .into_iter()
    .map(|(name, mlx)| (dir.join(name), mlx))
    .filter(|(path, _)| path.exists());
    let (Some((file, is_mlx_file)), None) = (found.next(), found.next()) else {
        bail!("{} needs exactly one adapter weights file", dir.display());
    };
    ensure!(
        is_mlx_config == is_mlx_file,
        "adapter config layout does not match weights file {}",
        file.display()
    );
    let mut adapter_hasher = Sha256::new();
    adapter_hasher.update(b"hanzo.adapter.v1\0");
    adapter_hasher.update((config_bytes.len() as u64).to_le_bytes());
    adapter_hasher.update(&config_bytes);
    let mut weights_file = File::open(&file).with_context(|| file.display().to_string())?;
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = weights_file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        adapter_hasher.update(&buf[..n]);
    }
    let adapter_digest = hex::encode(adapter_hasher.finalize());
    let weights = unsafe { MmapedSafetensors::new(file)? };

    let mut modules: BTreeMap<String, Factors> = BTreeMap::new();
    for (key, _) in weights.tensors() {
        let name = PREFIXES
            .iter()
            .find_map(|prefix| key.strip_prefix(prefix))
            .unwrap_or(&key);
        let (module, factor) = name
            .split_once(".lora_")
            .filter(|(module, _)| module.starts_with("layers."))
            .with_context(|| format!("unexpected adapter key {key}"))?;
        let raw = weights.load(&key, &Device::Cpu)?;
        ensure_float_dtype(raw.dtype(), &key)?;
        ensure!(
            raw.rank() == 2,
            "adapter tensor {key} must be 2D, got {:?}",
            raw.shape()
        );
        let tensor = raw.to_dtype(DType::F32)?;
        ensure_all_finite(&tensor, &key)?;
        let slot = modules.entry(module.to_string()).or_default();
        let (side, tensor) = match (is_mlx_file, factor) {
            (false, "A.weight") => (&mut slot.down, tensor),
            (false, "B.weight") => (&mut slot.up, tensor),
            (true, "a") => (&mut slot.down, tensor.t()?.contiguous()?),
            (true, "b") => (&mut slot.up, tensor.t()?.contiguous()?),
            _ => bail!("unexpected adapter key {key}"),
        };
        ensure!(
            side.replace(tensor).is_none(),
            "{module} has two {factor} factors"
        );
    }
    ensure!(!modules.is_empty(), "the adapter is empty");
    declared(&config, &modules)?;
    Ok((modules, rank, scale, config, adapter_digest))
}

/// The name llama.cpp's converter gives a Qwen MoE decoder module.
fn gguf_name(module: &str) -> Result<String> {
    let (layer, part) = module
        .strip_prefix("layers.")
        .and_then(|rest| rest.split_once('.'))
        .with_context(|| format!("unexpected module {module}"))?;
    let part = match part {
        "self_attn.q_proj" => "attn_q",
        "self_attn.k_proj" => "attn_k",
        "self_attn.v_proj" => "attn_v",
        "self_attn.o_proj" => "attn_output",
        "linear_attn.out_proj" => "ssm_out",
        "mlp.shared_expert.gate_proj" => "ffn_gate_shexp",
        "mlp.shared_expert.up_proj" => "ffn_up_shexp",
        "mlp.shared_expert.down_proj" => "ffn_down_shexp",
        _ if part.contains("experts")
            || part.contains("switch_mlp")
            || part.contains("block_sparse_moe")
            || part == "mlp.gate" =>
        {
            bail!("{module}: routed experts are stacked in the GGUF, which is not supported")
        }
        _ => bail!("no GGUF name for module {module}"),
    };
    Ok(format!("blk.{layer}.{part}.weight"))
}

fn relative_error(a: &Tensor, b: &Tensor) -> Result<f32> {
    let error = (a - b)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
    let norm = b.sqr()?.sum_all()?.to_scalar::<f32>()?;
    Ok((error / norm.max(1e-30)).sqrt())
}

#[derive(Debug, PartialEq, Eq)]
struct FileIdentity {
    len: u64,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
}

fn file_identity(path: &Path) -> Result<FileIdentity> {
    let meta = fs::symlink_metadata(path).with_context(|| path.display().to_string())?;
    ensure!(
        !meta.file_type().is_symlink(),
        "{} is a symlink; refusing symlinked GGUF input",
        path.display()
    );
    ensure!(meta.is_file(), "{} is not a regular file", path.display());
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(FileIdentity {
            len: meta.len(),
            modified: meta.modified().ok(),
            dev: meta.dev(),
            ino: meta.ino(),
        })
    }
    #[cfg(not(unix))]
    {
        Ok(FileIdentity {
            len: meta.len(),
            modified: meta.modified().ok(),
        })
    }
}

fn validate_paths(gguf: &Path, out: &Path) -> Result<(PathBuf, FileIdentity)> {
    // symlink_metadata catches existing files, hardlinks, AND dangling symlinks at `out`.
    ensure!(
        fs::symlink_metadata(out).is_err(),
        "{} exists (or is a symlink)",
        out.display()
    );
    let source_id = file_identity(gguf)?;
    let out_name = out
        .file_name()
        .with_context(|| format!("{} has no filename", out.display()))?;
    let out_dir = out
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let out_dir_canon = fs::canonicalize(out_dir).with_context(|| out_dir.display().to_string())?;
    let gguf_canon = fs::canonicalize(gguf).with_context(|| gguf.display().to_string())?;
    ensure!(
        out_dir_canon.join(out_name) != gguf_canon,
        "output {} aliases input {}",
        out.display(),
        gguf.display()
    );
    Ok((out_dir.to_path_buf(), source_id))
}

fn copy_and_hash(src: &mut File, dst: &mut File) -> Result<(u64, String)> {
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total = 0u64;
    loop {
        let n = src.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        dst.write_all(&buf[..n])?;
        total += n as u64;
    }
    Ok((total, hex::encode(hasher.finalize())))
}

fn sync_dir(dir: &Path) {
    #[cfg(unix)]
    if let Ok(d) = File::open(dir) {
        let _ = d.sync_all();
    }
    #[cfg(not(unix))]
    let _ = dir;
}

/// Write `gguf` with `adapter_dir` merged in to `out`. `base_dir` is the checkpoint `gguf` came from;
/// `bind` records tensors the manifest does not yet hold.
pub fn merge(
    gguf: &Path,
    base_dir: &Path,
    adapter_dir: &Path,
    out: &Path,
    bind: bool,
) -> Result<MergeReport> {
    let (out_dir, source_id_before) = validate_paths(gguf, out)?;
    let base_sha256 = base_model_digest(base_dir)?;
    let tok_sha256 = tokenizer_digest(base_dir)?;

    let (modules, expected_rank, scale, adapter_config, adapter_digest) = adapter(adapter_dir)?;
    verify_adapter_provenance(
        adapter_dir,
        &adapter_config,
        base_dir,
        &base_sha256,
        &tok_sha256,
    )?;

    let mut base = Base::open(base_dir)?;

    // All work is on a private copy in `out_dir`, so the bytes checked are the bytes published even
    // if the source changes meanwhile. The tempfile is removed automatically unless every check passes.
    let mut target = tempfile::Builder::new()
        .prefix(".merge-")
        .tempfile_in(&out_dir)?;
    let file = target.as_file_mut();
    let mut src_file = File::open(gguf).with_context(|| gguf.display().to_string())?;
    let (file_len, source_sha256_before) = copy_and_hash(&mut src_file, file)?;
    drop(src_file);
    file.rewind()?;
    let content = gguf_file::Content::read(file)?;

    verify_gguf_metadata_digests(&content, &base_sha256, &tok_sha256)?;
    let gguf_tok_sha256 = gguf_tokenizer_digest(&content)?;

    let manifest_file = manifest_path(gguf);
    let mut manifest = if manifest_file.exists() {
        let loaded: Manifest = serde_json::from_value(json(&manifest_file)?)
            .with_context(|| format!("invalid manifest {}", manifest_file.display()))?;
        ensure!(
            loaded.schema_version == MANIFEST_VERSION,
            "{}: unsupported manifest schema_version {} (expected {MANIFEST_VERSION})",
            manifest_file.display(),
            loaded.schema_version
        );
        ensure!(
            loaded.base_model_sha256 == base_sha256,
            "base model digest ({base_sha256}) does not match recorded manifest ({})",
            loaded.base_model_sha256
        );
        ensure!(
            loaded.tokenizer_sha256 == tok_sha256,
            "tokenizer digest ({tok_sha256}) does not match recorded manifest ({})",
            loaded.tokenizer_sha256
        );
        ensure!(
            loaded.gguf_tokenizer_sha256 == gguf_tok_sha256,
            "GGUF embedded tokenizer digest does not match recorded manifest"
        );
        loaded
    } else {
        ensure!(
            bind,
            "{} has no recorded base/tokenizer manifest; verify the checkpoint and pass --bind",
            manifest_file.display()
        );
        Manifest {
            schema_version: MANIFEST_VERSION,
            base_model_sha256: base_sha256.clone(),
            tokenizer_sha256: tok_sha256.clone(),
            gguf_tokenizer_sha256: gguf_tok_sha256.clone(),
            tensors: BTreeMap::new(),
        }
    };

    let mut bound = 0usize;
    let mut patches: Vec<(u64, Vec<u8>)> = Vec::with_capacity(modules.len());
    for (module, factors) in &modules {
        let name = gguf_name(module)?;
        let info = content
            .tensor_infos
            .get(&name)
            .with_context(|| format!("{name} is not in the GGUF"))?;
        let (Some(up), Some(down)) = (&factors.up, &factors.down) else {
            bail!("{module} is missing a LoRA factor");
        };
        let (mut weight, base_dtype) = base.weight(module)?;
        let (w_out, w_in) = weight.dims2()?;
        let (up_out, up_r) = up.dims2()?;
        let (down_r, down_in) = down.dims2()?;
        ensure!(
            up_r == expected_rank && down_r == expected_rank,
            "{module} LoRA rank ({up_r}, {down_r}) != adapter config rank {expected_rank}"
        );
        ensure!(
            up_out == w_out && down_in == w_in,
            "{module} LoRA shapes ({up_out}x{up_r}, {down_r}x{down_in}) != base shape ({w_out}x{w_in})"
        );

        let mut down = down.clone();
        if module.ends_with("linear_attn.out_proj") {
            let order = base.tiled_value_heads()?;
            ensure!(
                order.elem_count() == w_in,
                "{module}: linear_attn head tiling length {} != input dim {w_in}",
                order.elem_count()
            );
            weight = weight.index_select(&order, 1)?.contiguous()?;
            down = down.index_select(&order, 1)?.contiguous()?;
        }
        let current = content.tensor(file, &name, &Device::Cpu)?;
        ensure!(
            current.shape() == weight.shape(),
            "{name} is {:?} in the GGUF and {:?} in the base",
            current.shape(),
            weight.shape()
        );
        let current_bytes = current.data()?;
        let seen = Record {
            base_sha256: weight_digest(&weight)?,
            gguf_sha256: sha256_bytes(&current_bytes),
            shape: weight.dims().to_vec(),
            base_dtype: format!("{base_dtype:?}"),
            ggml_dtype: format!("{:?}", info.ggml_dtype),
        };
        match manifest.tensors.get(&name) {
            Some(recorded) => ensure!(
                *recorded == seen,
                "{name} does not match its recorded base: the checkpoint or the GGUF changed"
            ),
            None => {
                ensure!(
                    bind,
                    "{name} has no recorded base in {}; check the checkpoint and pass --bind",
                    manifest_file.display()
                );
                let dense = current.dequantize(&Device::Cpu)?;
                let own = QTensor::quantize(&weight, info.ggml_dtype)?.dequantize(&Device::Cpu)?;
                let (found, floor) = (
                    relative_error(&dense, &weight)?,
                    relative_error(&own, &weight)?,
                );
                let limit = (floor * BOUND).max(LOSSLESS_FLOOR);
                ensure!(
                    found <= limit,
                    "{name} does not match the base: error {found:.4}, quantizing the base gives {floor:.4}"
                );
                manifest.tensors.insert(name.clone(), seen);
                bound += 1;
            }
        }

        let merged = (weight + (up.matmul(&down)? * scale)?)?;
        ensure_all_finite(&merged, &name)?;
        let quantized = QTensor::quantize(&merged, info.ggml_dtype)?;
        let bytes = quantized.data()?;
        ensure!(
            bytes.len() == current_bytes.len(),
            "{name} changed size when quantized"
        );
        let offset = content
            .tensor_data_offset
            .checked_add(info.offset)
            .context("tensor offset overflow")?;
        let end = offset
            .checked_add(bytes.len() as u64)
            .context("tensor end offset overflow")?;
        ensure!(
            end <= file_len,
            "{name} patch range [{offset}, {end}) exceeds GGUF size {file_len}"
        );
        patches.push((offset, bytes.into_owned()));
    }

    // Verify all patch byte ranges are strictly non-overlapping before writing any bytes.
    patches.sort_by_key(|(offset, _)| *offset);
    for pair in patches.windows(2) {
        let prev_end = pair[0].0 + pair[0].1.len() as u64;
        ensure!(
            prev_end <= pair[1].0,
            "overlapping GGUF tensor patch ranges: {prev_end} > {}",
            pair[1].0
        );
    }

    for (at, bytes) in &patches {
        file.seek(SeekFrom::Start(*at))?;
        file.write_all(bytes)?;
    }
    file.sync_all()?;

    // Source immutability check before atomic no-clobber publication.
    let source_id_after = file_identity(gguf)?;
    let source_sha256_after = sha256_file(gguf)?;
    ensure!(
        source_id_after == source_id_before && source_sha256_after == source_sha256_before,
        "source GGUF {} changed while merging; aborting publication",
        gguf.display()
    );

    target.persist_noclobber(out).map_err(|e| e.error)?;
    sync_dir(&out_dir);

    if bound > 0 {
        let manifest_dir = manifest_file
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let mut record = tempfile::Builder::new()
            .prefix(".base-")
            .tempfile_in(manifest_dir)?;
        record.write_all(&serde_json::to_vec_pretty(&manifest)?)?;
        record.as_file().sync_all()?;
        record.persist(&manifest_file).map_err(|e| e.error)?;
        sync_dir(manifest_dir);
    }

    Ok(MergeReport {
        tensors: modules.len(),
        bound,
        adapter_digest,
        base_model_sha256: base_sha256,
        tokenizer_sha256: tok_sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::quantized::GgmlDType;

    const OUT: usize = 32;
    const IN: usize = 64;
    const RANK: usize = 4;

    fn random(shape: (usize, usize), std: f32) -> Tensor {
        Tensor::randn(0f32, std, shape, &Device::Cpu).unwrap()
    }

    fn save(path: &Path, tensors: &[(&str, &Tensor)]) {
        let map: HashMap<&str, Tensor> = tensors.iter().map(|(k, t)| (*k, (*t).clone())).collect();
        hanzo_ml::safetensors::save(&map, path).unwrap();
    }

    /// Two key heads with two value heads each, 16 wide: grouped [0 1 2 3] is tiled [0 2 1 3].
    fn tile(t: &Tensor) -> Tensor {
        let blocks = [0, 2, 1, 3].map(|b| t.narrow(1, b * 16, 16).unwrap());
        Tensor::cat(&blocks, 1).unwrap().contiguous().unwrap()
    }

    /// A base checkpoint (including tokenizer artifacts), its Q8_0 GGUF, and an MLX or PEFT
    /// adapter for one attention module; returns the weight the merged GGUF should hold.
    fn fixture(dir: &Path, mlx: bool, linear: bool) -> Tensor {
        let (hf, gguf) = if linear {
            ("linear_attn.out_proj", "blk.0.ssm_out.weight")
        } else {
            ("self_attn.q_proj", "blk.0.attn_q.weight")
        };
        let key = format!("model.layers.0.{hf}");
        let stored = |t: &Tensor| if linear { tile(t) } else { t.clone() };
        let weight = random((OUT, IN), 1.0);
        let other = random((OUT, IN), 1.0);
        fs::write(
            dir.join("model.safetensors.index.json"),
            format!(r#"{{"weight_map":{{"{key}.weight":"w.safetensors"}}}}"#),
        )
        .unwrap();
        fs::write(
            dir.join("config.json"),
            r#"{"text_config":{"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_value_head_dim":16}}"#,
        )
        .unwrap();
        fs::write(
            dir.join("tokenizer.json"),
            r#"{"version":"1.0","model":{"vocab":{"<bos>":0,"<eos>":1,"hello":2}}}"#,
        )
        .unwrap();
        fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"bos_token":"<bos>","eos_token":"<eos>"}"#,
        )
        .unwrap();
        save(
            &dir.join("w.safetensors"),
            &[(&format!("{key}.weight"), &weight)],
        );

        let q = QTensor::quantize(&stored(&weight), GgmlDType::Q8_0).unwrap();
        let untouched = QTensor::quantize(&other, GgmlDType::Q8_0).unwrap();
        let mut file = File::create(dir.join("in.gguf")).unwrap();
        gguf_file::write(&mut file, &[], &[(gguf, &q), ("other.weight", &untouched)]).unwrap();

        let down = random((RANK, IN), 0.5);
        let up = random((OUT, RANK), 0.5);
        let scale = 2.0;
        if mlx {
            fs::write(
                dir.join("adapter_config.json"),
                r#"{"lora_parameters":{"rank":4,"scale":2.0}}"#,
            )
            .unwrap();
            let a = down.t().unwrap().contiguous().unwrap();
            let b = up.t().unwrap().contiguous().unwrap();
            save(
                &dir.join("adapters.safetensors"),
                &[
                    (&format!("{key}.lora_a"), &a),
                    (&format!("{key}.lora_b"), &b),
                ],
            );
        } else {
            fs::write(dir.join("adapter_config.json"), r#"{"r":4,"lora_alpha":8}"#).unwrap();
            save(
                &dir.join("adapter_model.safetensors"),
                &[
                    (&format!("base_model.model.{key}.lora_A.weight"), &down),
                    (&format!("base_model.model.{key}.lora_B.weight"), &up),
                ],
            );
        }
        stored(&(weight + (up.matmul(&down).unwrap() * scale).unwrap()).unwrap())
    }

    fn read(path: &Path, name: &str) -> QTensor {
        let mut file = File::open(path).unwrap();
        let content = gguf_file::Content::read(&mut file).unwrap();
        content.tensor(&mut file, name, &Device::Cpu).unwrap()
    }

    #[test]
    fn merges_mlx_and_peft_adapters() {
        for (mlx, linear) in [(true, false), (false, false), (true, true), (false, true)] {
            let dir = tempfile::tempdir().unwrap();
            let expected = fixture(dir.path(), mlx, linear);
            let (input, out) = (dir.path().join("in.gguf"), dir.path().join("out.gguf"));
            let report = merge(&input, dir.path(), dir.path(), &out, true).unwrap();
            assert_eq!((report.tensors, report.bound), (1, 1));
            assert_eq!(report.base_model_sha256.len(), 64);
            assert_eq!(report.tokenizer_sha256.len(), 64);

            let name = if linear {
                "blk.0.ssm_out.weight"
            } else {
                "blk.0.attn_q.weight"
            };
            let merged = read(&out, name).dequantize(&Device::Cpu).unwrap();
            assert!(relative_error(&merged, &expected).unwrap() < 0.02);
            assert_eq!(
                read(&out, "other.weight").data().unwrap(),
                read(&input, "other.weight").data().unwrap()
            );
            assert_eq!(
                fs::metadata(&out).unwrap().len(),
                fs::metadata(&input).unwrap().len()
            );
        }
    }

    #[test]
    fn names_each_attention_kind() {
        let name = |module| gguf_name(module).unwrap();
        assert_eq!(
            name("layers.24.linear_attn.out_proj"),
            "blk.24.ssm_out.weight"
        );
        assert_eq!(
            name("layers.27.self_attn.o_proj"),
            "blk.27.attn_output.weight"
        );
    }

    #[test]
    fn refuses_another_base() {
        let dir = tempfile::tempdir().unwrap();
        fixture(dir.path(), true, false);
        save(
            &dir.path().join("w.safetensors"),
            &[(
                "model.layers.0.self_attn.q_proj.weight",
                &random((OUT, IN), 1.0),
            )],
        );
        let out = dir.path().join("out.gguf");
        let error = merge(
            &dir.path().join("in.gguf"),
            dir.path(),
            dir.path(),
            &out,
            true,
        )
        .unwrap_err();
        assert!(error.to_string().contains("does not match"), "{error}");
        assert!(!out.exists());
    }

    #[test]
    fn binds_base_model_and_tokenizer_digests_strictly() {
        let dir = tempfile::tempdir().unwrap();
        fixture(dir.path(), false, false);
        let input = dir.path().join("in.gguf");

        // Missing tokenizer in base dir must fail closed.
        let tok_path = dir.path().join("tokenizer.json");
        let tok_backup = fs::read(&tok_path).unwrap();
        fs::remove_file(&tok_path).unwrap();
        let err = merge(
            &input,
            dir.path(),
            dir.path(),
            &dir.path().join("no_tok.gguf"),
            true,
        )
        .unwrap_err();
        assert!(err.to_string().contains("tokenizer"), "{err}");
        fs::write(&tok_path, &tok_backup).unwrap();

        // Adapter directory with a different tokenizer.json must be refused.
        let adapter_dir = tempfile::tempdir().unwrap();
        fs::copy(
            dir.path().join("adapter_config.json"),
            adapter_dir.path().join("adapter_config.json"),
        )
        .unwrap();
        fs::copy(
            dir.path().join("adapter_model.safetensors"),
            adapter_dir.path().join("adapter_model.safetensors"),
        )
        .unwrap();
        fs::write(
            adapter_dir.path().join("tokenizer.json"),
            r#"{"version":"1.0","model":{"vocab":{"<bos>":0,"<eos>":1,"tampered":2}}}"#,
        )
        .unwrap();
        let err = merge(
            &input,
            dir.path(),
            adapter_dir.path(),
            &dir.path().join("bad_adapter_tok.gguf"),
            true,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("tokenizer artifact"),
            "unexpected error: {err}"
        );

        // Bind once with authentic base + tokenizer.
        let rep = merge(
            &input,
            dir.path(),
            dir.path(),
            &dir.path().join("bound.gguf"),
            true,
        )
        .unwrap();
        assert_eq!(rep.bound, 1);

        // Mutating tokenizer.json in base must fail even with bind=true!
        fs::write(
            &tok_path,
            r#"{"version":"1.0","model":{"vocab":{"<bos>":0,"<eos>":1,"changed":2}}}"#,
        )
        .unwrap();
        let err = merge(
            &input,
            dir.path(),
            dir.path(),
            &dir.path().join("mutated_tok.gguf"),
            true,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("tokenizer digest"),
            "expected tokenizer digest mismatch, got: {err}"
        );
        fs::write(&tok_path, &tok_backup).unwrap();

        // Mutating config.json in base must fail even with bind=true!
        let cfg_path = dir.path().join("config.json");
        let cfg_backup = fs::read(&cfg_path).unwrap();
        fs::write(
            &cfg_path,
            r#"{"text_config":{"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_value_head_dim":16,"extra":1}}"#,
        )
        .unwrap();
        let err = merge(
            &input,
            dir.path(),
            dir.path(),
            &dir.path().join("mutated_cfg.gguf"),
            true,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("base model digest"),
            "expected base model digest mismatch, got: {err}"
        );
        fs::write(&cfg_path, &cfg_backup).unwrap();
    }

    #[test]
    fn unbound_gguf_is_refused_then_bound_then_pinned() {
        let dir = tempfile::tempdir().unwrap();
        fixture(dir.path(), false, false);
        let input = dir.path().join("in.gguf");
        let run =
            |name: &str, bind| merge(&input, dir.path(), dir.path(), &dir.path().join(name), bind);

        let error = run("a.gguf", false).unwrap_err();
        assert!(error.to_string().contains("--bind"), "{error}");
        assert!(!dir.path().join("a.gguf").exists());

        assert_eq!(run("b.gguf", true).unwrap().bound, 1);
        assert_eq!(run("c.gguf", false).unwrap().bound, 0);

        // The same shapes under different weights: the recorded hash refuses them.
        save(
            &dir.path().join("w.safetensors"),
            &[(
                "model.layers.0.self_attn.q_proj.weight",
                &random((OUT, IN), 1.0),
            )],
        );
        let error = run("d.gguf", false).unwrap_err();
        assert!(error.to_string().contains("recorded base"), "{error}");
        assert!(!dir.path().join("d.gguf").exists());
    }

    #[test]
    fn rejects_alias_symlink_hardlink_and_same_stem_collisions() {
        let dir = tempfile::tempdir().unwrap();
        fixture(dir.path(), false, false);
        let input = dir.path().join("in.gguf");

        // Same-path input/output alias.
        let err = merge(&input, dir.path(), dir.path(), &input, true).unwrap_err();
        assert!(err.to_string().contains("exists"), "{err}");

        // Existing hardlink to input cannot be clobbered.
        let hl = dir.path().join("hardlink.gguf");
        fs::hard_link(&input, &hl).unwrap();
        let err = merge(&input, dir.path(), dir.path(), &hl, true).unwrap_err();
        assert!(err.to_string().contains("exists"), "{err}");

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            // Dangling symlink at `out` must be rejected (even though `out.exists()` is false).
            let dangling = dir.path().join("dangling.gguf");
            symlink(dir.path().join("does-not-exist.gguf"), &dangling).unwrap();
            let err = merge(&input, dir.path(), dir.path(), &dangling, true).unwrap_err();
            assert!(err.to_string().contains("symlink"), "{err}");

            // Symlinked input GGUF must be rejected.
            let link_in = dir.path().join("link_in.gguf");
            symlink(&input, &link_in).unwrap();
            let err = merge(
                &link_in,
                dir.path(),
                dir.path(),
                &dir.path().join("out_from_link.gguf"),
                true,
            )
            .unwrap_err();
            assert!(err.to_string().contains("symlink"), "{err}");
        }

        // Same-stem outputs in the same directory (e.g. model.gguf and model.bin) never collide.
        let out_a = dir.path().join("same_stem.gguf");
        let out_b = dir.path().join("same_stem.bin");
        // Bind first so both threads verify against the recorded manifest cleanly.
        merge(
            &input,
            dir.path(),
            dir.path(),
            &dir.path().join("seed.gguf"),
            true,
        )
        .unwrap();
        std::thread::scope(|s| {
            let a = s.spawn(|| merge(&input, dir.path(), dir.path(), &out_a, false));
            let b = s.spawn(|| merge(&input, dir.path(), dir.path(), &out_b, false));
            a.join().unwrap().unwrap();
            b.join().unwrap().unwrap();
        });
        assert_eq!(fs::read(&out_a).unwrap(), fs::read(&out_b).unwrap());

        // Cross-directory output persists manifest cleanly beside `gguf` (no EXDEV).
        let other_dir = tempfile::tempdir().unwrap();
        let cross_out = other_dir.path().join("cross.gguf");
        merge(&input, dir.path(), dir.path(), &cross_out, false).unwrap();
        assert!(cross_out.exists());
    }

    #[test]
    fn output_is_never_replaced_and_leaves_no_partial_file() {
        let dir = tempfile::tempdir().unwrap();
        fixture(dir.path(), false, false);
        let out = dir.path().join("out.gguf");
        fs::write(&out, b"keep").unwrap();
        let error = merge(
            &dir.path().join("in.gguf"),
            dir.path(),
            dir.path(),
            &out,
            true,
        )
        .unwrap_err();
        assert!(error.to_string().contains("exists"), "{error}");
        assert_eq!(fs::read(&out).unwrap(), b"keep");

        fs::remove_file(&out).unwrap();
        merge(
            &dir.path().join("in.gguf"),
            dir.path(),
            dir.path(),
            &out,
            true,
        )
        .unwrap();
        let stray = fs::read_dir(dir.path())
            .unwrap()
            .filter_map(|e| e.ok())
            .any(|e| {
                let n = e.file_name().to_string_lossy().into_owned();
                n.starts_with(".merge-") || n.starts_with(".base-")
            });
        assert!(!stray);
    }

    #[test]
    fn refuses_ambiguous_and_unsupported_adapters() {
        let dir = tempfile::tempdir().unwrap();
        fixture(dir.path(), true, false);
        let factor = random((IN, RANK), 0.5);
        save(
            &dir.path().join("adapters.safetensors"),
            &[
                ("model.layers.0.self_attn.q_proj.lora_a", &factor),
                ("layers.0.self_attn.q_proj.lora_a", &factor),
            ],
        );
        let refusal = |dir: &Path| {
            let out = dir.join("out.gguf");
            let error = merge(&dir.join("in.gguf"), dir, dir, &out, true).unwrap_err();
            assert!(!out.exists());
            format!("{error:#}")
        };
        assert!(refusal(dir.path()).contains("two a factors"));

        for (config, expected) in [
            (r#"{"r":4,"lora_alpha":8,"use_rslora":true}"#, "use_rslora"),
            (r#"{"r":4,"lora_alpha":8,"use_dora":true}"#, "use_dora"),
            (
                r#"{"r":4,"lora_alpha":8,"modules_to_save":["embed_tokens"]}"#,
                "modules_to_save",
            ),
            (
                r#"{"r":4,"lora_alpha":8,"alpha_pattern":{"q_proj":16}}"#,
                "alpha_pattern",
            ),
            (
                r#"{"r":4,"lora_alpha":8,"target_modules":["q_proj","v_proj"]}"#,
                "declares targets",
            ),
            (
                r#"{"r":4,"lora_alpha":8,"layers":[0,1]}"#,
                "declares layers",
            ),
            (r#"{"r":8,"lora_alpha":16}"#, "LoRA rank"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            fixture(dir.path(), false, false);
            fs::write(dir.path().join("adapter_config.json"), config).unwrap();
            let error = refusal(dir.path());
            assert!(error.contains(expected), "{config}: {error}");
        }

        let routed = gguf_name("layers.0.mlp.experts.3.up_proj").unwrap_err();
        assert!(routed.to_string().contains("routed experts"), "{routed}");
        let switch = gguf_name("layers.0.mlp.switch_mlp.up_proj").unwrap_err();
        assert!(switch.to_string().contains("routed experts"), "{switch}");
    }

    #[test]
    fn only_the_adapted_bytes_change_and_one_of_many_merges_publishes() {
        let dir = tempfile::tempdir().unwrap();
        fixture(dir.path(), true, false);
        let (input, out) = (dir.path().join("in.gguf"), dir.path().join("out.gguf"));
        let published = std::thread::scope(|s| {
            let runs: Vec<_> = (0..4)
                .map(|_| s.spawn(|| merge(&input, dir.path(), dir.path(), &out, true).is_ok()))
                .collect();
            runs.into_iter()
                .map(|run| run.join().unwrap())
                .filter(|ok| *ok)
                .count()
        });
        assert_eq!(published, 1);

        let name = "blk.0.attn_q.weight";
        let mut file = File::open(&input).unwrap();
        let content = gguf_file::Content::read(&mut file).unwrap();
        let start = (content.tensor_data_offset + content.tensor_infos[name].offset) as usize;
        let end = start + read(&input, name).data().unwrap().len();
        let (before, after) = (fs::read(&input).unwrap(), fs::read(&out).unwrap());
        assert_eq!(before.len(), after.len());
        assert_eq!(before[..start], after[..start]);
        assert_eq!(before[end..], after[end..]);
        assert_ne!(before[start..end], after[start..end]);
    }
}
