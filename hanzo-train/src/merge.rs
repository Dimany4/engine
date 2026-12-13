//! Merge a LoRA adapter into a quantized GGUF.
//!
//! Each adapted weight becomes `base + scale * up @ down`, quantized back to the type the GGUF
//! already stores it in, so the file keeps its size and every other byte.
//!
//! The base is identified by hash. `<gguf>.base.json` records, per tensor, the blake3 of the base
//! weight and of the GGUF's bytes. A merge needs every adapted tensor to match its record. A tensor
//! with no record is refused unless `bind` is set; binding accepts the GGUF's copy only when its
//! error against the base is within [`BOUND`] times what quantizing that base gives, which a
//! different checkpoint misses by far. The output is written to a temporary file in its directory
//! and renamed into place without replacing anything.

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::{self, File},
    io::{Seek, SeekFrom, Write},
    path::{Path, PathBuf},
};

use anyhow::{bail, ensure, Context, Result};
use hanzo_ml::{
    quantized::{gguf_file, QTensor},
    safetensors::MmapedSafetensors,
    DType, Device, Tensor,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Most a bound GGUF tensor's error may exceed the error of quantizing its base weight.
const BOUND: f32 = 1.5;

/// What adapter keys may carry before `layers.`; anything else is another part of the model.
const PREFIXES: [&str; 3] = ["base_model.model.model.", "base_model.model.", "model."];

/// What the manifest records for one tensor.
#[derive(Serialize, Deserialize, PartialEq)]
struct Record {
    base: String,
    gguf: String,
}

fn manifest_path(gguf: &Path) -> PathBuf {
    let mut name = gguf.as_os_str().to_owned();
    name.push(".base.json");
    PathBuf::from(name)
}

fn digest(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

fn weight_digest(weight: &Tensor) -> Result<String> {
    let bytes: Vec<u8> = weight
        .flatten_all()?
        .to_vec1::<f32>()?
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    Ok(digest(&bytes))
}

#[derive(Debug)]
pub struct MergeReport {
    pub tensors: usize,
    /// Tensors newly recorded in the manifest by this merge.
    pub bound: usize,
    /// blake3 digest over `adapter_config.json` and the adapter weights file.
    pub adapter_digest: String,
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
        let per_key = field("linear_num_value_heads")? / keys;
        let dim = field("linear_value_head_dim")?;
        let order: Vec<u32> = (0..per_key)
            .flat_map(|v| {
                (0..keys).flat_map(move |k| (0..dim).map(move |d| (k * per_key + v) * dim + d))
            })
            .collect();
        let len = order.len();
        Ok(Tensor::from_vec(order, len, &Device::Cpu)?)
    }

    fn weight(&mut self, module: &str) -> Result<Tensor> {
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
        Ok(self.shards[&shard]
            .load(key, &Device::Cpu)?
            .to_dtype(DType::F32)?)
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

/// Factors by module (`layers.24.self_attn.q_proj`), their scale, and adapter content digest,
/// from a PEFT directory (`lora_A` is `[r, in]`) or an MLX one (`lora_a` is `[in, r]`).
fn adapter(dir: &Path) -> Result<(BTreeMap<String, Factors>, f64, String)> {
    let config_path = dir.join("adapter_config.json");
    let config_bytes = fs::read(&config_path).with_context(|| config_path.display().to_string())?;
    let config: Value = serde_json::from_slice(&config_bytes)?;
    supported(&config)?;
    let scale = match config["lora_parameters"]["scale"].as_f64() {
        Some(scale) => scale,
        None => {
            let rank = config["r"].as_f64().context("adapter has no rank")?;
            let alpha = config["lora_alpha"]
                .as_f64()
                .context("adapter has no alpha")?;
            alpha / rank
        }
    };
    let mut found = ["adapter_model.safetensors", "adapters.safetensors"]
        .iter()
        .map(|name| dir.join(name))
        .filter(|path| path.exists());
    let (Some(file), None) = (found.next(), found.next()) else {
        bail!("{} needs exactly one adapter weights file", dir.display());
    };
    let mut hasher = blake3::Hasher::new();
    hasher.update(&config_bytes);
    std::io::copy(&mut File::open(&file)?, &mut hasher)?;
    let adapter_digest = hasher.finalize().to_hex().to_string();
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
        let tensor = weights.load(&key, &Device::Cpu)?.to_dtype(DType::F32)?;
        let slot = modules.entry(module.to_string()).or_default();
        let (side, tensor) = match factor {
            "A.weight" => (&mut slot.down, tensor),
            "B.weight" => (&mut slot.up, tensor),
            "a" => (&mut slot.down, tensor.t()?.contiguous()?),
            "b" => (&mut slot.up, tensor.t()?.contiguous()?),
            _ => bail!("unexpected adapter key {key}"),
        };
        ensure!(
            side.replace(tensor).is_none(),
            "{module} has two {factor} factors"
        );
    }
    ensure!(!modules.is_empty(), "the adapter is empty");
    declared(&config, &modules)?;
    Ok((modules, scale, adapter_digest))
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
        _ if part.contains("experts") || part.contains("switch_mlp") => {
            bail!("{module}: routed experts are stacked in the GGUF, which is not supported")
        }
        _ => bail!("no GGUF name for module {module}"),
    };
    Ok(format!("blk.{layer}.{part}.weight"))
}

fn relative_error(a: &Tensor, b: &Tensor) -> Result<f32> {
    let error = (a - b)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
    let norm = b.sqr()?.sum_all()?.to_scalar::<f32>()?;
    Ok((error / norm).sqrt())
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
    // Reject any existing path at `out`, including dangling symlinks (which `Path::exists` misses).
    ensure!(
        fs::symlink_metadata(out).is_err(),
        "{} exists",
        out.display()
    );
    let manifest_file = manifest_path(gguf);
    let mut manifest: BTreeMap<String, Record> = if manifest_file.exists() {
        serde_json::from_value(json(&manifest_file)?)?
    } else {
        BTreeMap::new()
    };
    let (modules, scale, adapter_digest) = adapter(adapter_dir)?;
    let mut base = Base::open(base_dir)?;
    // All work is on a private copy, so the bytes checked are the bytes published even if the
    // source changes meanwhile. It is removed unless every weight passes.
    let dir = out
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let mut target = tempfile::Builder::new()
        .prefix(".merge-")
        .tempfile_in(dir)?;
    let file = target.as_file_mut();
    std::io::copy(
        &mut File::open(gguf).with_context(|| gguf.display().to_string())?,
        file,
    )?;
    file.rewind()?;
    let content = gguf_file::Content::read(file)?;

    let mut bound = 0usize;
    for (module, factors) in &modules {
        let name = gguf_name(module)?;
        let info = content
            .tensor_infos
            .get(&name)
            .with_context(|| format!("{name} is not in the GGUF"))?;
        let (Some(up), Some(down)) = (&factors.up, &factors.down) else {
            bail!("{module} is missing a LoRA factor");
        };
        let mut weight = base.weight(module)?;
        let mut down = down.clone();
        if module.ends_with("linear_attn.out_proj") {
            let order = base.tiled_value_heads()?;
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
        let seen = Record {
            base: weight_digest(&weight)?,
            gguf: digest(&current.data()?),
        };
        match manifest.get(&name) {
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
                ensure!(
                    found <= floor * BOUND,
                    "{name} does not match the base: error {found:.4}, quantizing the base gives {floor:.4}"
                );
                manifest.insert(name.clone(), seen);
                bound += 1;
            }
        }

        let merged = (weight + (up.matmul(&down)? * scale)?)?;
        let quantized = QTensor::quantize(&merged, info.ggml_dtype)?;
        let bytes = quantized.data()?;
        ensure!(
            bytes.len() == current.data()?.len(),
            "{name} changed size when quantized"
        );
        file.seek(SeekFrom::Start(content.tensor_data_offset + info.offset))?;
        file.write_all(&bytes)?;
    }
    file.sync_all()?;
    target.persist_noclobber(out).map_err(|e| e.error)?;
    if bound > 0 {
        let mut record = tempfile::Builder::new().prefix(".base-").tempfile_in(dir)?;
        record.write_all(&serde_json::to_vec_pretty(&manifest)?)?;
        record.as_file().sync_all()?;
        record.persist(&manifest_file).map_err(|e| e.error)?;
    }
    Ok(MergeReport {
        tensors: modules.len(),
        bound,
        adapter_digest,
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

    /// A base checkpoint, its Q8_0 GGUF and an MLX or PEFT adapter for one attention module;
    /// returns the weight the merged GGUF should hold.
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
            .any(|e| e.file_name().to_string_lossy().starts_with(".merge-"));
        assert!(!stray);

        #[cfg(unix)]
        {
            let link = dir.path().join("dangling.gguf");
            std::os::unix::fs::symlink(dir.path().join("missing-target.gguf"), &link).unwrap();
            let err = merge(
                &dir.path().join("in.gguf"),
                dir.path(),
                dir.path(),
                &link,
                true,
            )
            .unwrap_err();
            assert!(err.to_string().contains("exists"), "{err}");
        }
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
        ] {
            let dir = tempfile::tempdir().unwrap();
            fixture(dir.path(), false, false);
            fs::write(dir.path().join("adapter_config.json"), config).unwrap();
            let error = refusal(dir.path());
            assert!(error.contains(expected), "{config}: {error}");
        }

        let routed = gguf_name("layers.0.mlp.experts.3.up_proj").unwrap_err();
        assert!(routed.to_string().contains("routed experts"), "{routed}");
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
