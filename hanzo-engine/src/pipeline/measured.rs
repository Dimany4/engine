//! What a loaded model is, measured from the files its loader opened.
//!
//! A loader names every file it reads (`ModelPaths`). Each is opened once, hashed from that open
//! file, and pinned (`hanzo_quant::pinned`): the loader's reads of the same path return the file
//! that was hashed, and are refused if it has been modified since. A model that is serving has an
//! identity before the pipeline is handed back. No digest is declared, configured, or taken from
//! a directory shared with another model.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use anyhow::{anyhow, bail, Context, Result};
use hanzo_quant::pinned::Pinned;
use hanzo_quant::IsqType;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{AdapterPaths, MetadataMixin, ModelPaths, QuantizationConfigShim};
use crate::models::zen7_adapters::{fold_canonical, is_canonical_meta, sha256_reader};
use crate::topology::Topology;

/// What a file is to the model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Weights,
    Config,
    Tokenizer,
    Template,
    Processor,
    Adapter,
}

/// The configs a loader parses, whose measured bytes are kept so it parses what was hashed.
const PARSED: &[&str] = &["config.json", "hf_quant_config.json"];
const PARSED_LIMIT: u64 = 16 << 20;

/// One file the loader opened, or one setting it was configured with (no path, no pin).
#[derive(Clone, Debug)]
pub struct Opened {
    pub role: Role,
    path: PathBuf,
    pub name: String,
    pub sha256: String,
    pinned: Option<Arc<Pinned>>,
    /// The bytes of a parsed config, as hashed.
    text: Option<Arc<Vec<u8>>>,
    /// Measured for a model that serves beside this one (a draft model), not part of this one.
    companion: bool,
}

impl Opened {
    /// A configuration value the loader applied that no file holds, measured as its bytes.
    fn setting(role: Role, name: impl Into<String>, bytes: &[u8]) -> Self {
        Self {
            role,
            path: PathBuf::new(),
            name: name.into(),
            sha256: hex::encode(Sha256::digest(bytes)),
            pinned: None,
            text: None,
            companion: false,
        }
    }

    fn is_file(&self) -> bool {
        self.pinned.is_some()
    }
}

/// Open each of `files` once and hash it from that open file, in parallel. A file that changes
/// while it is read is refused. A file that is not there fails the call when `needed`, else is
/// skipped.
fn hash_files(files: Vec<(Role, PathBuf, bool)>) -> Result<Vec<Opened>> {
    let mut seen = BTreeSet::new();
    let mut present = Vec::new();
    for (role, path, needed) in files {
        if !seen.insert(path.clone()) {
            continue;
        }
        if path.is_file() {
            present.push((role, path));
        } else if needed {
            bail!("the loader names {} and it is not a file", path.display());
        }
    }
    present.sort();
    present
        .into_par_iter()
        .map(|(role, path)| {
            let pinned =
                Pinned::open(&path).with_context(|| format!("opening {}", path.display()))?;
            if role == Role::Weights && pinned.is_held() {
                bail!(
                    "{} is on a network or FUSE filesystem, where weights that are mapped can \
                     change between reads; copy it to a local disk",
                    path.display()
                );
            }
            let mut file = pinned
                .reader()
                .with_context(|| format!("reading {}", path.display()))?;
            let name = path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let (sha256, text) = if PARSED.contains(&name.as_str()) {
                let mut bytes = Vec::new();
                file.by_ref()
                    .take(PARSED_LIMIT + 1)
                    .read_to_end(&mut bytes)?;
                if bytes.len() as u64 > PARSED_LIMIT {
                    bail!("{} is larger than {PARSED_LIMIT} bytes", path.display());
                }
                (hex::encode(Sha256::digest(&bytes)), Some(Arc::new(bytes)))
            } else {
                (
                    sha256_reader(&mut file)
                        .with_context(|| format!("hashing {}", path.display()))?,
                    None,
                )
            };
            pinned
                .check()
                .with_context(|| format!("{} changed while it was hashed", path.display()))?;
            pinned.set_digest(
                hex::decode(&sha256)?
                    .try_into()
                    .map_err(|_| anyhow!("sha256 is not 32 bytes"))?,
            );
            Ok(Opened {
                role,
                path,
                name,
                sha256,
                pinned: Some(pinned),
                text,
                companion: false,
            })
        })
        .collect()
}

/// Whether a measured file is part of the checkpoint digest adapter manifests pin.
fn in_base(f: &Opened) -> bool {
    f.is_file()
        && !f.companion
        && (f.role == Role::Weights || (f.role != Role::Adapter && is_canonical_meta(&f.name)))
}

/// What a pipeline was configured with besides the files its paths name.
#[derive(Default)]
pub struct Settings<'a> {
    pub imatrix: Option<&'a Path>,
    pub calibration_file: Option<&'a Path>,
    pub matformer_config: Option<&'a Path>,
    pub matformer_slice: Option<&'a str>,
    /// The adapters attached at load time, as resolved to their weights files.
    pub adapters: &'a [PathBuf],
    /// The layers a SwitchLinear adapter is applied to, when narrowed from the adapter's own.
    pub switch_linear_layers: &'a [RangeInclusive<usize>],
    /// The `.jinja` file the chat template is read from, when one is named.
    pub jinja_explicit: Option<&'a str>,
    /// The chat template given to the pipeline: a `.json` file, else the template itself.
    pub chat_template: Option<&'a str>,
}

/// An adapter's weights file, with the manifest and config beside it. The weights are required.
fn adapter_wants(weights: &Path) -> Vec<(Role, PathBuf, bool)> {
    let mut want = vec![(Role::Adapter, weights.to_path_buf(), true)];
    if let Some(dir) = weights.parent() {
        for name in ["zen_adapter_manifest.json", "adapter_config.json"] {
            want.push((Role::Adapter, dir.join(name), false));
        }
    }
    want
}

/// The adapter files of one registered SKU: the weights file and the manifest and config beside
/// it. The weights file is required.
pub fn adapter_files(weights: &Path) -> Result<Vec<Opened>> {
    hash_files(adapter_wants(weights))
}

/// The digest of `weights` among measured adapter `files`.
pub fn adapter_digest(files: &[Opened], weights: &Path) -> Option<String> {
    files
        .iter()
        .find(|f| f.path == weights)
        .map(|f| f.sha256.clone())
}

/// The files of one directory a draft model loads: its weights, config and tokenizer.
pub fn measure_dir(dir: &Path) -> Result<Vec<Opened>> {
    let mut want = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let path = entry?.path();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or_default();
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if matches!(ext, "safetensors" | "gguf" | "uqff") {
            want.push((Role::Weights, path, true));
        } else if name == "tokenizer.json" {
            want.push((Role::Tokenizer, path, true));
        } else if matches!(
            name,
            "config.json" | "tokenizer_config.json" | "generation_config.json"
        ) {
            want.push((Role::Config, path, true));
        }
    }
    if !want.iter().any(|(role, ..)| *role == Role::Weights) {
        bail!("{} holds no weights", dir.display());
    }
    hash_files(want)
}

/// The weights at `path`: one file, or every weights file of a directory with its config and
/// tokenizer.
pub fn measure_path(path: &Path) -> Result<Vec<Opened>> {
    if path.is_dir() {
        measure_dir(path)
    } else {
        hash_files(vec![(Role::Weights, path.to_path_buf(), true)])
    }
}

/// The files of one loaded model and the quantization it serves with.
pub struct Measured {
    files: RwLock<Vec<Opened>>,
    /// Files a loader may read that were not there when it was measured; they must still not be.
    absent: Vec<PathBuf>,
    /// The weights were precomputed quantized shards (UQFF).
    uqff: bool,
    /// The in-situ quantization type, replaced by every requantization that succeeds.
    isq: RwLock<Option<String>>,
    /// The layers a topology file quantizes on its own.
    topology: Option<String>,
    /// The recipe a checkpoint quantized before it was loaded carries in its config.
    recipe: Option<String>,
    /// Adapters mounted after load, by SKU: what changes the answer without being the model.
    mounted: RwLock<BTreeMap<String, Vec<(String, String)>>>,
}

/// The per-layer quantization a topology sets, `None` when it sets none.
fn describe(topology: Option<&Topology>) -> Option<String> {
    let t = topology?;
    let mut parts: Vec<String> = Vec::new();
    for (i, layer) in t.layers.iter().enumerate() {
        if let Some(isq) = layer.as_ref().and_then(|l| l.isq) {
            parts.push(format!("{i}={isq:?}"));
        }
    }
    for (re, layer) in &t.patterns {
        if let Some(isq) = layer.isq {
            parts.push(format!("/{}/={isq:?}", re.as_str()));
        }
    }
    (!parts.is_empty()).then(|| parts.join(","))
}

/// The recipe of a checkpoint quantized before it was loaded, from its config with the sibling
/// `hf_quant_config.json` merged in: the method, the algorithm, the widths, and a digest of the
/// whole `quantization_config` so two recipes never read alike.
fn recipe_of(config: &str) -> Option<String> {
    let root: serde_json::Value = serde_json::from_str(config).ok()?;
    let q = ["quantization_config", "quantization"]
        .iter()
        .find_map(|k| root.get(*k).filter(|v| v.is_object()))?;
    let field = |k: &str| {
        q.get(k).map(|v| match v.as_str() {
            Some(s) => s.to_string(),
            None => v.to_string(),
        })
    };
    let mut label: Vec<String> = ["quant_method", "quant_algo", "bits", "group_size"]
        .iter()
        .filter_map(|k| field(*k).map(|v| format!("{k}={v}")))
        .collect();
    label.push(format!(
        "sha256={}",
        &hex::encode(Sha256::digest(q.to_string().as_bytes()))[..16]
    ));
    Some(label.join(","))
}

/// The LoRA and X-LoRA settings that shape the output and live in memory, not in a file: rank,
/// alpha, targets, and for X-LoRA the order and the classifier's shape.
fn adapter_settings(adapters: &AdapterPaths) -> Vec<Opened> {
    let json = |v: &serde_json::Value| v.to_string().into_bytes();
    let mut out = Vec::new();
    match adapters {
        AdapterPaths::Lora(list) => {
            for (i, a) in list.iter().enumerate() {
                let name = format!("lora/{i}/config");
                let bytes = serde_json::to_vec(&a.lora_config).unwrap_or_default();
                out.push(Opened::setting(Role::Adapter, name, &bytes));
            }
        }
        AdapterPaths::XLora {
            adapter_configs,
            xlora_order,
            xlora_config,
            lora_preload_adapter_info: preload,
            ..
        } => {
            for ((a, b), c) in adapter_configs.iter().flatten() {
                out.push(Opened::setting(
                    Role::Adapter,
                    format!("xlora/{a}/{b}/config"),
                    c.describe().as_bytes(),
                ));
            }
            for (name, (_, c)) in preload.iter().flatten().collect::<BTreeMap<_, _>>() {
                out.push(Opened::setting(
                    Role::Adapter,
                    format!("xlora/preload/{name}/config"),
                    c.describe().as_bytes(),
                ));
            }
            if let Some(o) = xlora_order {
                let layers: BTreeMap<_, _> = o.layers.iter().flatten().collect();
                let v = serde_json::json!({
                    "order": o.adapters, "layers": layers, "base_model_id": o.base_model_id,
                });
                out.push(Opened::setting(Role::Adapter, "xlora/order", &json(&v)));
            }
            if let Some(c) = xlora_config {
                let v = serde_json::json!({
                    "hidden_size": c.hidden_size, "base_model_id": c.base_model_id,
                    "layerwise_scalings": c.layerwise_scalings,
                    "enable_relu_and_dropout": c.enable_relu_and_dropout,
                    "xlora_depth": c.xlora_depth, "xlora_size": c.xlora_size,
                    "xlora_dropout_p": c.xlora_dropout_p, "enable_softmax": c.enable_softmax,
                    "softmax_temperature": c.softmax_temperature,
                    "scaling_pass_value": c.scaling_pass_value,
                });
                out.push(Opened::setting(Role::Adapter, "xlora/config", &json(&v)));
            }
        }
        AdapterPaths::None => {}
    }
    out
}

impl Measured {
    /// Hash the files `paths` names, the UQFF shards the loader reads in place of weights, the
    /// `hf_quant_config.json` beside `config.json` that the loader merges into it, the adapters
    /// attached at load, and the loop sidecar a Zen checkpoint loads from its directory. A file a
    /// loader needs and that is not there fails the load; an optional one that is not there was
    /// not opened and is not listed.
    pub fn of(
        paths: &dyn ModelPaths,
        uqff: &[PathBuf],
        isq: Option<IsqType>,
        topology: Option<&Topology>,
        settings: Settings<'_>,
    ) -> Result<Arc<Self>> {
        let weights: Vec<PathBuf> = paths
            .get_weight_filenames()
            .iter()
            .chain(uqff)
            .cloned()
            .collect();
        if weights.is_empty() {
            bail!("the loader opened no weights");
        }
        let dir = paths
            .get_weight_filenames()
            .first()
            .and_then(|p| p.parent());
        let config = paths.get_config_filename().clone();

        // The files the sidecar discovery reads are pinned before it reads them, so it names
        // the sidecar from the bytes that were hashed.
        let mut first: Vec<(Role, PathBuf, bool)> = Vec::new();
        if let Some(dir) = dir {
            first.push((Role::Adapter, dir.join("zen7_loop.json"), false));
            if dir.join("config.json") != config {
                first.push((Role::Adapter, dir.join("config.json"), false));
            }
        }
        if config.is_file() {
            if let Some(quant) = config.parent().map(|d| d.join("hf_quant_config.json")) {
                first.push((Role::Config, quant, false));
            }
        }
        first.push((Role::Config, config.clone(), false));
        let mut absent: Vec<PathBuf> = first
            .iter()
            .filter(|(_, p, _)| !p.is_file())
            .map(|(_, p, _)| p.clone())
            .collect();
        let mut files = hash_files(first)?;

        let mut want: Vec<(Role, PathBuf, bool)> = Vec::new();
        for p in &weights {
            want.push((Role::Weights, p.clone(), true));
        }
        if let Some(dir) = dir {
            for p in crate::models::zen7_loop::sidecar_files(dir) {
                want.push((Role::Adapter, p, false));
            }
            // The index that says which shard owns a tensor named in two.
            want.push((
                Role::Config,
                dir.join("model.safetensors.index.json"),
                false,
            ));
        }
        want.push((
            Role::Tokenizer,
            paths.get_tokenizer_filename().clone(),
            false,
        ));
        let optional = |role, p: Option<&PathBuf>, want: &mut Vec<(Role, PathBuf, bool)>| {
            if let Some(p) = p {
                want.push((role, p.clone(), false));
            }
        };
        optional(Role::Config, paths.get_gen_conf_filename(), &mut want);
        optional(
            Role::Template,
            paths.get_template_filename().as_ref(),
            &mut want,
        );
        optional(
            Role::Template,
            paths.get_chat_template_explicit().as_ref(),
            &mut want,
        );
        optional(
            Role::Processor,
            paths.get_preprocessor_config().as_ref(),
            &mut want,
        );
        optional(
            Role::Processor,
            paths.get_processor_config().as_ref(),
            &mut want,
        );
        // A `.jinja` template takes its special tokens from the `tokenizer_config.json` beside it,
        // and from a `tokenizer.json` when that has none.
        let jinja = |p: &Path| p.extension().is_some_and(|e| e == "jinja");
        for template in [
            paths.get_template_filename().as_ref(),
            settings.jinja_explicit.map(PathBuf::from).as_ref(),
        ]
        .into_iter()
        .flatten()
        .filter(|p| jinja(p))
        {
            if let Some(beside) = template.parent() {
                want.push((Role::Template, beside.join("tokenizer_config.json"), false));
                want.push((Role::Template, beside.join("tokenizer.json"), false));
            }
        }
        if let Some(explicit) = settings.jinja_explicit {
            want.push((Role::Template, PathBuf::from(explicit), true));
        }
        if let Some(t) = settings.chat_template.filter(|t| t.ends_with(".json")) {
            want.push((Role::Template, PathBuf::from(t), true));
        }
        match paths.get_adapter_paths() {
            AdapterPaths::Lora(list) => {
                for a in list {
                    want.push((Role::Adapter, a.adapter_path.clone(), true));
                }
            }
            AdapterPaths::XLora {
                adapter_safetensors,
                classifier_path,
                lora_preload_adapter_info,
                ..
            } => {
                for (_, p) in adapter_safetensors.iter().flatten() {
                    want.push((Role::Adapter, p.clone(), true));
                }
                for (path, _) in lora_preload_adapter_info.iter().flat_map(|m| m.values()) {
                    want.push((Role::Adapter, path.clone(), false));
                }
                optional(Role::Adapter, classifier_path.as_ref(), &mut want);
            }
            AdapterPaths::None => {}
        }
        for weights in settings.adapters {
            want.extend(adapter_wants(weights));
        }

        for p in [
            settings.imatrix,
            settings.calibration_file,
            settings.matformer_config,
        ]
        .into_iter()
        .flatten()
        {
            want.push((Role::Config, p.to_path_buf(), true));
        }

        want.retain(|(_, p, _)| !files.iter().any(|f| f.path == *p));
        absent.extend(
            want.iter()
                .filter(|(_, p, needed)| !needed && !p.is_file())
                .map(|(_, p, _)| p.clone()),
        );
        files.extend(hash_files(want)?);
        // The checkpoint digest folds files by name, so two of them under one name would be one.
        let mut folded = BTreeSet::new();
        for f in files.iter().filter(|f| in_base(f)) {
            if !folded.insert(f.name.as_str()) {
                bail!("two files of the checkpoint are named {}", f.name);
            }
        }
        if let Some(slice) = settings.matformer_slice {
            files.push(Opened::setting(
                Role::Config,
                "matformer_slice",
                slice.as_bytes(),
            ));
        }
        if !settings.switch_linear_layers.is_empty() {
            files.push(Opened::setting(
                Role::Config,
                "switch_linear_layers",
                format!("{:?}", settings.switch_linear_layers).as_bytes(),
            ));
        }
        files.extend(adapter_settings(paths.get_adapter_paths()));
        if let Some(t) = settings.chat_template.filter(|t| !t.ends_with(".json")) {
            files.push(Opened::setting(
                Role::Template,
                "chat_template",
                t.as_bytes(),
            ));
        }
        // What a loader reads by the path, in a library that takes no open file: after the load
        // it can be checked, and during it cannot, so a run says so.
        let mut by_path: Vec<(String, String)> = Vec::new();
        for f in files.iter().filter(|f| f.role == Role::Weights) {
            if matches!(
                f.path.extension().and_then(|e| e.to_str()),
                Some("pth" | "pt" | "bin")
            ) {
                by_path.push((
                    format!("pickle/{}", f.name),
                    "read by the pickle reader, by path".to_string(),
                ));
            }
        }
        if let Some(imatrix) = settings
            .imatrix
            .filter(|p| p.extension().is_none_or(|e| e != "cimatrix"))
        {
            by_path.push((
                "imatrix".to_string(),
                format!(
                    "{} read by the GGUF imatrix reader, by path",
                    imatrix.display()
                ),
            ));
        }
        let measured = Self {
            files: RwLock::new(files),
            absent,
            uqff: !uqff.is_empty(),
            isq: RwLock::new(isq.map(|t| format!("{t:?}"))),
            topology: describe(topology),
            recipe: None,
            mounted: RwLock::new(BTreeMap::new()),
        };
        let recipe = match measured.config_text(&config) {
            Ok(merged) => recipe_of(&merged),
            Err(_) => None,
        };
        for (label, description) in by_path {
            measured.attach_unmeasured(&label, &description);
        }
        Ok(Arc::new(Self { recipe, ..measured }))
    }

    /// Every file and setting measured, in the order they were measured.
    pub fn files(&self) -> Vec<Opened> {
        self.files.read().expect("files lock").clone()
    }

    /// `config` as the loader parses it: the bytes that were hashed, with the sibling
    /// `hf_quant_config.json` recipe merged in when `config` carries none of its own.
    pub fn config_text(&self, config: &Path) -> Result<String> {
        let files = self.files.read().expect("files lock");
        let text = |p: &Path| -> Result<Option<String>> {
            files
                .iter()
                .find(|f| f.path == p)
                .and_then(|f| f.text.as_ref())
                .map(|b| String::from_utf8(b.to_vec()).map_err(|e| anyhow!("{}: {e}", p.display())))
                .transpose()
        };
        let raw = text(config)?
            .ok_or_else(|| anyhow!("{} was not measured as a parsed config", config.display()))?;
        let hf = match config.parent() {
            Some(dir) => text(dir.join("hf_quant_config.json").as_path())?,
            None => None,
        };
        QuantizationConfigShim::merge_hf_quant_config(raw, hf.as_deref())
    }

    /// Whether `path` was measured by this load: a loader must not read a file it did not hash.
    pub fn require(&self, path: &Path) -> Result<()> {
        let files = self.files.read().expect("files lock");
        files
            .iter()
            .any(|f| f.is_file() && f.path == path)
            .then_some(())
            .ok_or_else(|| anyhow!("{} was loaded and not measured", path.display()))
    }

    /// Whether every file is the one that was hashed, and no file a loader may read has appeared
    /// that was not there. The loader reads through the pinned files, which are refused once
    /// modified; what a library reads by path is caught here, once the load is done.
    pub fn unchanged(&self) -> Result<()> {
        let files = self.files.read().expect("files lock");
        for f in files.iter() {
            if let Some(pinned) = &f.pinned {
                pinned.check()?;
            }
        }
        if let Some(p) = self.absent.iter().find(|p| p.exists()) {
            bail!(
                "{} appeared after the model was measured without it",
                p.display()
            );
        }
        Ok(())
    }

    fn of_role(&self, role: Role) -> Vec<Opened> {
        self.files
            .read()
            .expect("files lock")
            .iter()
            .filter(|f| f.role == role && !f.companion)
            .cloned()
            .collect()
    }

    /// `canonical_base_sha256` over the files the loader opened that make up the checkpoint: the
    /// digest adapter manifests pin, the same fold the directory scan computes. Every weight file
    /// counts, whatever its extension, with `config.json` and the tokenizer files. The rest of
    /// what the loader read is in `config_sha256` and `artifacts`.
    pub fn base_sha256(&self) -> String {
        let named: Vec<(String, String)> = self
            .files
            .read()
            .expect("files lock")
            .iter()
            .filter(|f| in_base(f))
            .map(|f| (f.name.clone(), f.sha256.clone()))
            .collect();
        fold_canonical(&named)
    }

    /// The digest of the weights alone: the bytes of one file, or the digest of the manifest
    /// `"<hex>  <file name>\n"` of several, in path order. The scheme is `file` or
    /// `sharded-manifest`.
    pub fn weights_sha256(&self) -> (String, &'static str) {
        let weights = self.of_role(Role::Weights);
        if let [only] = &weights[..] {
            return (only.sha256.clone(), "file");
        }
        let mut manifest = String::new();
        for w in weights {
            manifest.push_str(&format!("{}  {}\n", w.sha256, w.name));
        }
        (
            hex::encode(Sha256::digest(manifest.as_bytes())),
            "sharded-manifest",
        )
    }

    /// The digest of the tokenizer file; `None` when the loader opened none, because the tokenizer
    /// is inside the weights file.
    pub fn tokenizer_sha256(&self) -> Option<String> {
        self.of_role(Role::Tokenizer)
            .into_iter()
            .next()
            .map(|f| f.sha256)
    }

    /// The digest of the config files (`config.json`, `hf_quant_config.json`,
    /// `generation_config.json`) and the settings the loader applied, as `"<hex>  <file name>\n"`
    /// lines in name order; `None` when the loader opened none.
    pub fn config_sha256(&self) -> Option<String> {
        let mut config = self.of_role(Role::Config);
        if config.is_empty() {
            return None;
        }
        config.sort_by(|a, b| a.name.cmp(&b.name));
        let manifest: String = config
            .iter()
            .map(|f| format!("{}  {}\n", f.sha256, f.name))
            .collect();
        Some(hex::encode(Sha256::digest(manifest.as_bytes())))
    }

    /// A setting the loader applied that no file holds (the dtype it loaded with, the scope of an
    /// in-situ quantization), measured like a config file.
    pub fn applied(&self, name: &str, value: &str) {
        let mut files = self.files.write().expect("files lock");
        files.retain(|f| f.is_file() || f.companion || f.name != name);
        files.push(Opened::setting(Role::Config, name, value.as_bytes()));
    }

    /// Measured files of a model that serves beside this one, under `label` (a draft model).
    pub fn attach(&self, label: &str, measured: Vec<Opened>) {
        let mut files = self.files.write().expect("files lock");
        for mut f in measured {
            f.name = format!("{label}/{}", f.name);
            f.companion = true;
            files.retain(|e| !(e.companion && e.name == f.name));
            files.push(f);
        }
    }

    /// Measure what a speculative decoder drafts with, before it is loaded, and record it beside
    /// this model: a run that used the drafter ran those weights too. A drafter that names no
    /// file this load can hash is recorded as unmeasured.
    pub fn attach_drafter(&self, config: &crate::speculative::SpeculativeConfig) -> Result<()> {
        use crate::speculative::SpeculativeConfig as C;
        match config {
            C::Off | C::PromptLookup { .. } => {}
            C::Dspark { path, .. } | C::Dflash { path, .. } => {
                self.attach("draft", measure_dir(Path::new(path))?);
            }
            C::DraftModel { draft, .. } => {
                let draft = draft
                    .try_lock()
                    .map_err(|_| anyhow!("draft pipeline is not exclusively owned"))?;
                match draft.measured() {
                    Some(m) => self.attach("draft", m.files()),
                    None => self.attach_unmeasured(
                        "draft",
                        "the draft pipeline does not measure its files",
                    ),
                }
            }
            C::Mtp(mtp) if mtp.model != "self" => {
                let path = Path::new(&mtp.model);
                if path.exists() {
                    self.attach("mtp", measure_path(path)?);
                } else {
                    self.attach_unmeasured("mtp", &mtp.model);
                }
            }
            C::Mtp(_) => {}
        }
        Ok(())
    }

    /// A model that serves beside this one and cannot be hashed (its weights are not files),
    /// recorded as unmeasured with what is known of it. A run that used it says so.
    pub fn attach_unmeasured(&self, label: &str, description: &str) {
        let mut setting = Opened::setting(
            Role::Config,
            format!("unmeasured/{label}"),
            description.as_bytes(),
        );
        setting.companion = true;
        let mut files = self.files.write().expect("files lock");
        files.retain(|e| e.name != setting.name);
        files.push(setting);
    }

    /// The labels of what serves beside this model and was not measured.
    pub fn unmeasured(&self) -> Vec<String> {
        self.files
            .read()
            .expect("files lock")
            .iter()
            .filter_map(|f| f.name.strip_prefix("unmeasured/").map(str::to_string))
            .collect()
    }

    /// What serves beside this model and was not measured, named as a run record's
    /// `runtime_state` names it (`unmeasured:<label>`), sorted.
    pub fn runtime_state(&self) -> Vec<String> {
        let mut state: Vec<String> = self
            .unmeasured()
            .iter()
            .map(|l| crate::run_record::unmeasured_state(l))
            .collect();
        state.sort();
        state
    }

    /// An adapter mounted after load, by SKU.
    pub fn mount(&self, sku: &str, files: &[Opened]) {
        let named = files
            .iter()
            .map(|f| (f.name.clone(), f.sha256.clone()))
            .collect();
        self.mounted
            .write()
            .expect("mounted lock")
            .insert(sku.to_string(), named);
    }

    /// An adapter unmounted.
    pub fn unmount(&self, sku: &str) {
        self.mounted.write().expect("mounted lock").remove(sku);
    }

    /// The digest of every adapter mounted now, by SKU and file; `None` when none is.
    pub fn mounted_sha256(&self) -> Option<String> {
        let mounted = self.mounted.read().expect("mounted lock");
        if mounted.is_empty() {
            return None;
        }
        let mut h = Sha256::new();
        h.update(b"hanzo/mounted/v1");
        for (sku, files) in mounted.iter() {
            for (name, sha) in files {
                h.update(format!("{sku}\0{name}\0{sha}\n").as_bytes());
            }
        }
        Some(hex::encode(h.finalize()))
    }

    /// One digest of everything measured about the model and the quantization it serves with: a
    /// run record that names it names the model that ran.
    pub fn identity_sha256(&self) -> String {
        let mut lines: Vec<String> = self
            .files()
            .iter()
            .map(|f| format!("{:?}\0{}\0{}", f.role, f.name, f.sha256))
            .collect();
        lines.sort();
        let mut h = Sha256::new();
        h.update(b"hanzo/identity/v1");
        h.update((lines.len() as u64).to_le_bytes());
        for l in &lines {
            h.update((l.len() as u64).to_le_bytes());
            h.update(l.as_bytes());
        }
        h.update(self.quantization().unwrap_or_default().as_bytes());
        hex::encode(h.finalize())
    }

    /// The in-situ quantization the model serves with: the type it loaded with or was last
    /// requantized to, the layers a topology quantizes on its own, and the recipe of a checkpoint
    /// quantized before it was loaded. `None` when none was applied; `UQFF` when the weights are
    /// precomputed quantized shards.
    pub fn quantization(&self) -> Option<String> {
        let isq = self.isq.read().expect("isq lock").clone();
        let parts: Vec<String> = [
            self.uqff.then(|| "UQFF".to_string()),
            isq,
            self.topology.as_ref().map(|t| format!("topology {t}")),
            self.recipe.as_ref().map(|r| format!("checkpoint {r}")),
        ]
        .into_iter()
        .flatten()
        .collect();
        (!parts.is_empty()).then(|| parts.join("; "))
    }

    /// A requantization has begun. Until it succeeds the weights are neither the old type nor
    /// the new one, and a failure leaves them in an unknown mix: say so, do not report the old type.
    pub fn requantizing(&self) {
        *self.isq.write().expect("isq lock") = Some("requantizing".to_string());
    }

    /// Record a requantization that succeeded.
    pub fn requantized(&self, isq: IsqType) {
        *self.isq.write().expect("isq lock") = Some(format!("{isq:?}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::LocalModelPaths;

    fn write(dir: &std::path::Path, name: &str, bytes: &[u8]) -> PathBuf {
        let p = dir.join(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }

    fn sha(bytes: &[u8]) -> String {
        hex::encode(Sha256::digest(bytes))
    }

    /// A checkpoint of two shards in `dir`, opened by a loader that names every file.
    fn checkpoint(dir: &std::path::Path) -> Box<dyn ModelPaths> {
        Box::new(LocalModelPaths::new(
            write(dir, "tokenizer.json", b"tok"),
            write(dir, "config.json", b"cfg"),
            write(dir, "tokenizer_config.json", b"tcfg"),
            vec![
                write(dir, "model-00002.safetensors", b"w2"),
                write(dir, "model-00001.safetensors", b"w1"),
            ],
            AdapterPaths::None,
            Some(write(dir, "generation_config.json", b"gen")),
            None,
            None,
            None,
        ))
    }

    #[test]
    fn every_file_the_loader_opened_is_hashed_and_nothing_else() {
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "unrelated.safetensors", b"never opened");
        let m = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        let files = m.files();
        let mut names: Vec<&str> = files.iter().map(|f| f.name.as_str()).collect();
        names.sort();
        assert_eq!(
            names,
            [
                "config.json",
                "generation_config.json",
                "model-00001.safetensors",
                "model-00002.safetensors",
                "tokenizer.json",
                "tokenizer_config.json"
            ]
        );
        let w = files
            .iter()
            .find(|f| f.name == "model-00001.safetensors")
            .unwrap();
        assert_eq!(w.sha256, sha(b"w1"));
    }

    #[test]
    fn the_base_digest_is_the_canonical_fold_of_what_a_directory_scan_finds() {
        let dir = tempfile::tempdir().unwrap();
        let m = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        let scanned =
            crate::models::zen7_adapters::compute_canonical_base_sha256(dir.path()).unwrap();
        assert_eq!(m.base_sha256(), scanned);
    }

    #[test]
    fn the_weights_digest_is_the_file_or_the_manifest_of_the_shards() {
        let dir = tempfile::tempdir().unwrap();
        let m = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        let manifest = format!(
            "{}  model-00001.safetensors\n{}  model-00002.safetensors\n",
            sha(b"w1"),
            sha(b"w2")
        );
        assert_eq!(
            m.weights_sha256(),
            (sha(manifest.as_bytes()), "sharded-manifest")
        );

        let one = tempfile::tempdir().unwrap();
        let paths = LocalModelPaths::new(
            write(one.path(), "tokenizer.json", b"tok"),
            write(one.path(), "config.json", b"cfg"),
            write(one.path(), "tokenizer_config.json", b"tcfg"),
            vec![write(one.path(), "model.safetensors", b"w")],
            AdapterPaths::None,
            None,
            None,
            None,
            None,
        );
        let m = Measured::of(&paths, &[], None, None, Default::default()).unwrap();
        assert_eq!(m.weights_sha256(), (sha(b"w"), "file"));
    }

    #[test]
    fn two_models_do_not_share_a_digest_unless_their_files_are_the_same() {
        let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let ma = Measured::of(
            checkpoint(a.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        let mb = Measured::of(
            checkpoint(b.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        assert_eq!(
            ma.base_sha256(),
            mb.base_sha256(),
            "same bytes, same digest"
        );
        write(b.path(), "model-00001.safetensors", b"changed");
        let mb = Measured::of(
            checkpoint_at(b.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        assert_ne!(ma.base_sha256(), mb.base_sha256());
        assert_ne!(ma.weights_sha256(), mb.weights_sha256());
        assert_eq!(ma.tokenizer_sha256(), mb.tokenizer_sha256());
    }

    /// The same layout, with the files already written.
    fn checkpoint_at(dir: &std::path::Path) -> Box<dyn ModelPaths> {
        Box::new(LocalModelPaths::new(
            dir.join("tokenizer.json"),
            dir.join("config.json"),
            dir.join("tokenizer_config.json"),
            vec![
                dir.join("model-00002.safetensors"),
                dir.join("model-00001.safetensors"),
            ],
            AdapterPaths::None,
            Some(dir.join("generation_config.json")),
            None,
            None,
            None,
        ))
    }

    #[test]
    fn a_sibling_quant_config_and_a_template_override_are_measured() {
        let dir = tempfile::tempdir().unwrap();
        let base = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        write(
            dir.path(),
            "hf_quant_config.json",
            b"{\"quant_algo\":\"NVFP4\"}",
        );
        let with_quant = Measured::of(
            checkpoint_at(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        assert!(with_quant
            .files()
            .iter()
            .any(|f| f.name == "hf_quant_config.json"));
        assert_ne!(base.config_sha256(), with_quant.config_sha256());
        assert_eq!(
            base.weights_sha256(),
            with_quant.weights_sha256(),
            "a recipe moves the config digest, not the weights"
        );

        let paths = LocalModelPaths::new(
            dir.path().join("tokenizer.json"),
            dir.path().join("config.json"),
            dir.path().join("tokenizer_config.json"),
            vec![dir.path().join("model-00001.safetensors")],
            AdapterPaths::None,
            None,
            None,
            None,
            Some(write(dir.path(), "override.jinja", b"{{ x }}")),
        );
        let overridden = Measured::of(&paths, &[], None, None, Default::default()).unwrap();
        assert!(overridden
            .files()
            .iter()
            .any(|f| f.name == "override.jinja" && f.role == Role::Template));
    }

    #[test]
    fn a_needed_file_that_is_missing_fails_the_load_and_an_optional_one_is_not_listed() {
        let dir = tempfile::tempdir().unwrap();
        let paths = LocalModelPaths::new(
            dir.path().join("tokenizer.json"),
            dir.path().join("config.json"),
            dir.path().join("tokenizer_config.json"),
            vec![dir.path().join("model.safetensors")],
            AdapterPaths::None,
            None,
            None,
            None,
            None,
        );
        assert!(
            Measured::of(&paths, &[], None, None, Default::default()).is_err(),
            "no weights file"
        );
        write(dir.path(), "model.safetensors", b"w");
        let m = Measured::of(&paths, &[], None, None, Default::default()).unwrap();
        assert_eq!(
            m.files().len(),
            1,
            "no config, tokenizer or template was opened"
        );
        assert_eq!(m.tokenizer_sha256(), None);
        assert_eq!(m.config_sha256(), None);

        let empty = LocalModelPaths::new(
            dir.path().join("tokenizer.json"),
            dir.path().join("config.json"),
            dir.path().join("tokenizer_config.json"),
            vec![],
            AdapterPaths::None,
            None,
            None,
            None,
            None,
        );
        assert!(
            Measured::of(&empty, &[], None, None, Default::default()).is_err(),
            "a load with no weights"
        );
    }

    #[test]
    fn uqff_shards_count_as_weights() {
        let dir = tempfile::tempdir().unwrap();
        let m = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[write(dir.path(), "model-q4k.uqff", b"q")],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        assert!(m
            .files()
            .iter()
            .any(|f| f.name == "model-q4k.uqff" && f.role == Role::Weights));
        assert_eq!(m.quantization().as_deref(), Some("UQFF"));
        let plain = Measured::of(
            checkpoint_at(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        assert_ne!(
            m.base_sha256(),
            plain.base_sha256(),
            "the quantized shards are the checkpoint"
        );
    }

    /// A pickle checkpoint: weights under names no extension filter knows.
    fn pickle(dir: &std::path::Path, name: &str, bytes: &[u8]) -> Box<dyn ModelPaths> {
        Box::new(LocalModelPaths::new(
            write(dir, "tokenizer.json", b"tok"),
            write(dir, "config.json", b"cfg"),
            write(dir, "tokenizer_config.json", b"tcfg"),
            vec![write(dir, name, bytes)],
            AdapterPaths::None,
            None,
            None,
            None,
            None,
        ))
    }

    #[test]
    fn every_weight_file_the_loader_opened_is_in_the_base_digest_whatever_its_extension() {
        for name in [
            "pytorch_model.bin",
            "model.pt",
            "consolidated.pth",
            "weights.dat",
        ] {
            let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
            let ma = Measured::of(
                pickle(a.path(), name, b"one").as_ref(),
                &[],
                None,
                None,
                Default::default(),
            )
            .unwrap();
            let mb = Measured::of(
                pickle(b.path(), name, b"two").as_ref(),
                &[],
                None,
                None,
                Default::default(),
            )
            .unwrap();
            assert_ne!(ma.base_sha256(), mb.base_sha256(), "{name}");
            assert_eq!(ma.weights_sha256().0, sha(b"one"), "{name}");
        }
    }

    #[test]
    fn the_base_digest_is_the_directory_scan_a_recipe_beside_the_config_moves_the_config_digest_only(
    ) {
        let dir = tempfile::tempdir().unwrap();
        let plain = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        write(
            dir.path(),
            "hf_quant_config.json",
            b"{\"quant_algo\":\"NVFP4\"}",
        );
        let quantized = Measured::of(
            checkpoint_at(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        // Adapter manifests pin the scan's digest, which names no recipe file.
        let scanned =
            crate::models::zen7_adapters::compute_canonical_base_sha256(dir.path()).unwrap();
        assert_eq!(plain.base_sha256(), scanned);
        assert_eq!(quantized.base_sha256(), scanned);
        assert_ne!(plain.config_sha256(), quantized.config_sha256());
    }

    #[test]
    fn a_file_replaced_after_it_was_measured_is_caught() {
        let dir = tempfile::tempdir().unwrap();
        let m = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        m.unchanged().unwrap();
        write(
            dir.path(),
            "model-00001.safetensors",
            b"swapped in after the hash",
        );
        let err = m.unchanged().unwrap_err().to_string();
        assert!(err.contains("model-00001.safetensors"), "{err}");
    }

    #[test]
    fn the_settings_a_loader_applies_move_the_config_digest_and_not_the_checkpoint() {
        let dir = tempfile::tempdir().unwrap();
        let imatrix = write(dir.path(), "imatrix.dat", b"calibration one");
        let matformer = write(dir.path(), "matformer.json", b"{}");
        let of = |slice: Option<&str>, imatrix: Option<&std::path::Path>| {
            Measured::of(
                checkpoint_at_or_new(dir.path()).as_ref(),
                &[],
                None,
                None,
                Settings {
                    imatrix,
                    matformer_config: Some(matformer.as_path()),
                    matformer_slice: slice,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let plain = Measured::of(
            checkpoint_at_or_new(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        let sliced = of(Some("2b"), None);
        let other_slice = of(Some("4b"), None);
        let with_imatrix = of(Some("2b"), Some(imatrix.as_path()));
        for m in [&sliced, &other_slice, &with_imatrix] {
            assert_eq!(m.base_sha256(), plain.base_sha256());
            assert_ne!(m.config_sha256(), plain.config_sha256());
        }
        assert_ne!(sliced.config_sha256(), other_slice.config_sha256());
        assert_ne!(sliced.config_sha256(), with_imatrix.config_sha256());
        assert!(sliced.files().iter().any(|f| f.name == "matformer_slice"));
        write(dir.path(), "imatrix.dat", b"calibration two");
        assert_ne!(
            with_imatrix.config_sha256(),
            of(Some("2b"), Some(imatrix.as_path())).config_sha256()
        );
    }

    fn checkpoint_at_or_new(dir: &std::path::Path) -> Box<dyn ModelPaths> {
        if dir.join("model-00001.safetensors").exists() {
            checkpoint_at(dir)
        } else {
            checkpoint(dir)
        }
    }

    #[test]
    fn a_registered_adapter_is_its_weights_and_the_manifest_beside_them() {
        let dir = tempfile::tempdir().unwrap();
        let weights = write(dir.path(), "adapter.safetensors", b"delta");
        let bare = adapter_files(&weights).unwrap();
        assert_eq!(bare.len(), 1);
        assert_eq!(bare[0].role, Role::Adapter);
        assert_eq!(bare[0].sha256, sha(b"delta"));
        write(
            dir.path(),
            "zen_adapter_manifest.json",
            b"{\"parent_base_sha256\":\"x\"}",
        );
        let with_manifest = adapter_files(&weights).unwrap();
        assert_eq!(with_manifest.len(), 2);
        assert!(adapter_files(&dir.path().join("missing.safetensors")).is_err());
    }

    #[test]
    fn quantization_is_the_type_it_loaded_with_and_the_last_one_it_was_requantized_to() {
        let dir = tempfile::tempdir().unwrap();
        let plain = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        assert_eq!(plain.quantization(), None);
        let q = Measured::of(
            checkpoint_at(dir.path()).as_ref(),
            &[],
            Some(IsqType::Q4K),
            None,
            Default::default(),
        )
        .unwrap();
        assert_eq!(q.quantization().as_deref(), Some("Q4K"));
        q.requantizing();
        assert_eq!(
            q.quantization().as_deref(),
            Some("requantizing"),
            "never the old type mid-flight"
        );
        q.requantized(IsqType::Q8_0);
        assert_eq!(q.quantization().as_deref(), Some("Q8_0"));
    }

    #[test]
    fn two_checkpoint_files_under_one_name_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let elsewhere = dir.path().join("elsewhere");
        std::fs::create_dir_all(&elsewhere).unwrap();
        let twin = write(
            &elsewhere,
            "model-00001.safetensors",
            b"another shard, same name",
        );
        let err = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[twin],
            None,
            None,
            Default::default(),
        )
        .err()
        .expect("refused");
        assert!(
            err.to_string().contains("named model-00001.safetensors"),
            "{err}"
        );
    }

    #[test]
    fn a_topology_that_quantizes_layers_is_part_of_the_quantization() {
        let dir = tempfile::tempdir().unwrap();
        let topology = Topology::from_str("0-2:\n  isq: Q4K\n2-3:\n  isq: Q6K\n").unwrap();
        let m = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[],
            None,
            Some(&topology),
            Default::default(),
        )
        .unwrap();
        assert_eq!(
            m.quantization().as_deref(),
            Some("topology 0=Q4K,1=Q4K,2=Q6K")
        );
        m.requantized(IsqType::Q8_0);
        assert_eq!(
            m.quantization().as_deref(),
            Some("Q8_0; topology 0=Q4K,1=Q4K,2=Q6K")
        );
    }

    fn settle() {
        std::thread::sleep(std::time::Duration::from_millis(30));
    }

    #[test]
    fn a_same_length_rewrite_with_the_modification_time_restored_is_caught() {
        use std::io::Write;
        let dir = tempfile::tempdir().unwrap();
        let m = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        m.unchanged().unwrap();
        let weights = dir.path().join("model-00001.safetensors");
        let mtime = std::fs::metadata(&weights).unwrap().modified().unwrap();
        settle();
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .open(&weights)
            .unwrap();
        f.write_all(b"XX").unwrap();
        f.set_modified(mtime).unwrap();
        drop(f);
        assert_eq!(
            std::fs::read(&weights).unwrap().len(),
            2,
            "same length as before"
        );
        let err = m.unchanged().unwrap_err().to_string();
        assert!(err.contains("model-00001.safetensors"), "{err}");
    }

    #[test]
    fn a_loader_that_opens_a_measured_path_is_never_handed_swapped_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let m = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        let weights = dir.path().join("model-00001.safetensors");
        std::fs::rename(&weights, dir.path().join("aside")).unwrap();
        std::fs::write(&weights, b"zz").unwrap();
        // The path now names another file: the measured file is what the loader is given, or the
        // open is refused, and the check names the swap.
        if let Ok(bytes) = hanzo_quant::pinned::read(&weights) {
            assert_eq!(bytes, b"w1");
        }
        assert!(m.unchanged().is_err());
    }

    /// Rewrite `path` in place with the same length and its modification time restored.
    fn rewrite_in_place(path: &std::path::Path, bytes: &[u8]) {
        use std::io::Write;
        let mtime = std::fs::metadata(path).unwrap().modified().unwrap();
        settle();
        let mut f = std::fs::OpenOptions::new().write(true).open(path).unwrap();
        f.write_all(bytes).unwrap();
        f.set_modified(mtime).unwrap();
    }

    #[test]
    fn a_second_load_after_an_in_place_rewrite_is_another_model_shared_under_another_key() {
        let dir = tempfile::tempdir().unwrap();
        let weights = dir.path().join("model-00001.safetensors");
        let first = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        let key = hanzo_quant::pinned::pin(&weights).unwrap().resident();
        let identity = first.identity_sha256();
        rewrite_in_place(&weights, b"XX");
        assert!(first.unchanged().is_err(), "the first load is refused");
        let second = Measured::of(
            checkpoint_at(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        assert_ne!(second.identity_sha256(), identity);
        let rewritten = second
            .files()
            .into_iter()
            .find(|f| f.name == "model-00001.safetensors")
            .unwrap();
        assert_eq!(rewritten.sha256, sha(b"XX"));
        let rekeyed = hanzo_quant::pinned::pin(&weights).unwrap().resident();
        assert_ne!(
            rekeyed, key,
            "weights resident for the old bytes are never handed to the new"
        );
        assert_eq!(
            rekeyed.size, key.size,
            "the length did not move: only the bytes did"
        );
        second.unchanged().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_directory_swapped_to_other_bytes_and_back_is_never_read_as_the_other_bytes() {
        let root = tempfile::tempdir().unwrap();
        let (a, b) = (root.path().join("a"), root.path().join("b"));
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        // Two checkpoints of the same names and lengths; the loader is given the link.
        for (d, w) in [(&a, b"w1"), (&b, b"zz")] {
            write(d, "model-00001.safetensors", w);
            write(d, "model-00002.safetensors", b"w2");
            write(d, "tokenizer.json", b"tok");
            write(d, "config.json", b"cfg");
            write(d, "tokenizer_config.json", b"tcfg");
        }
        let link = root.path().join("model");
        std::os::unix::fs::symlink(&a, &link).unwrap();
        let m = Measured::of(
            checkpoint_at(&link).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        let weights = link.join("model-00001.safetensors");

        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&b, &link).unwrap();
        assert_eq!(
            hanzo_quant::pinned::read(&weights).unwrap(),
            b"w1",
            "while it names the other"
        );
        assert!(m.unchanged().is_err(), "and the swap is named");

        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&a, &link).unwrap();
        assert_eq!(
            hanzo_quant::pinned::read(&weights).unwrap(),
            b"w1",
            "after it names the first again"
        );
        m.unchanged().unwrap();
    }

    #[test]
    fn the_sidecar_is_named_by_the_config_that_was_hashed() {
        let dir = tempfile::tempdir().unwrap();
        let _ = checkpoint(dir.path());
        write(dir.path(), "loop_a.safetensors", b"loop a");
        write(dir.path(), "loop_b.safetensors", b"loop b");
        let named =
            |weights: &str| format!("{{\"zen7_loop\": {{\"weights_file\": \"{weights}\"}}}}");
        let config = write(
            dir.path(),
            "config.json",
            named("loop_a.safetensors").as_bytes(),
        );
        let m = Measured::of(
            checkpoint_at(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        let files = m.files();
        assert!(files.iter().any(|f| f.name == "loop_a.safetensors"));
        assert!(!files.iter().any(|f| f.name == "loop_b.safetensors"));
        let sidecar = crate::models::zen7_loop::sidecar_files(dir.path());
        assert!(
            sidecar.iter().any(|p| p.ends_with("loop_a.safetensors")),
            "{sidecar:?}"
        );

        // Another config replaces the measured one after it was hashed: the loader is not
        // pointed at the weights it names, and the swap is named.
        let other = write(
            dir.path(),
            "config.next",
            named("loop_b.safetensors").as_bytes(),
        );
        std::fs::rename(&other, &config).unwrap();
        let sidecar = crate::models::zen7_loop::sidecar_files(dir.path());
        assert!(
            !sidecar.iter().any(|p| p.ends_with("loop_b.safetensors")),
            "{sidecar:?}"
        );
        assert!(m.unchanged().is_err());
    }

    #[test]
    fn the_index_that_picks_a_duplicated_tensors_owner_is_measured() {
        let dir = tempfile::tempdir().unwrap();
        let plain = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        assert!(!plain
            .files()
            .iter()
            .any(|f| f.name == "model.safetensors.index.json"));
        let index = write(
            dir.path(),
            "model.safetensors.index.json",
            b"{\"weight_map\":{\"t\":\"model-00001.safetensors\"}}",
        );
        let m = Measured::of(
            checkpoint_at(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        let measured = m
            .files()
            .into_iter()
            .find(|f| f.name == "model.safetensors.index.json")
            .unwrap();
        assert_eq!(measured.sha256, sha(&std::fs::read(&index).unwrap()));
        assert_ne!(m.config_sha256(), plain.config_sha256());
        // The checkpoint digest a directory scan computes does not name it.
        assert_eq!(m.base_sha256(), plain.base_sha256());
    }

    #[test]
    fn a_file_the_loader_may_read_that_appears_after_the_model_was_measured_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let m = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        m.unchanged().unwrap();
        write(dir.path(), "model.safetensors.index.json", b"{}");
        let err = m.unchanged().unwrap_err().to_string();
        assert!(err.contains("model.safetensors.index.json"), "{err}");
    }

    #[test]
    fn a_jinja_template_is_measured_with_the_tokenizer_config_beside_it() {
        let dir = tempfile::tempdir().unwrap();
        let jinja = |dir: &std::path::Path| -> Box<dyn ModelPaths> {
            Box::new(LocalModelPaths::new(
                write(dir, "tokenizer.json", b"tok"),
                write(dir, "config.json", b"cfg"),
                write(dir, "chat_template.jinja", b"{{ x }}"),
                vec![write(dir, "model.safetensors", b"w")],
                AdapterPaths::None,
                None,
                None,
                None,
                None,
            ))
        };
        let before = Measured::of(
            jinja(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        assert!(!before
            .files()
            .iter()
            .any(|f| f.name == "tokenizer_config.json"));
        // Its special tokens come from the config beside it: that file is part of the model.
        write(
            dir.path(),
            "tokenizer_config.json",
            b"{\"bos_token\":\"<s>\"}",
        );
        let after = Measured::of(
            jinja(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        let measured = after
            .files()
            .into_iter()
            .find(|f| f.name == "tokenizer_config.json")
            .unwrap();
        assert_eq!(measured.sha256, sha(b"{\"bos_token\":\"<s>\"}"));
        assert_ne!(after.base_sha256(), before.base_sha256());
        assert_eq!(
            after.base_sha256(),
            crate::models::zen7_adapters::compute_canonical_base_sha256(dir.path()).unwrap()
        );
        assert_ne!(after.identity_sha256(), before.identity_sha256());
    }

    #[test]
    fn the_templates_a_pipeline_is_given_are_measured() {
        let dir = tempfile::tempdir().unwrap();
        let of = |settings: Settings<'_>| {
            Measured::of(checkpoint(dir.path()).as_ref(), &[], None, None, settings).unwrap()
        };
        let plain = of(Settings::default());
        let jinja = write(dir.path(), "override.jinja", b"{{ a }}");
        let named = write(dir.path(), "template.json", b"{\"chat_template\":\"x\"}");
        let with_jinja = of(Settings {
            jinja_explicit: jinja.to_str(),
            ..Default::default()
        });
        let with_file = of(Settings {
            chat_template: named.to_str(),
            ..Default::default()
        });
        let literal = of(Settings {
            chat_template: Some("{{ literal }}"),
            ..Default::default()
        });
        for m in [&with_jinja, &with_file, &literal] {
            assert_ne!(m.identity_sha256(), plain.identity_sha256());
        }
        assert!(with_jinja
            .files()
            .iter()
            .any(|f| f.name == "override.jinja" && f.sha256 == sha(b"{{ a }}")));
        assert!(with_file.files().iter().any(|f| f.name == "template.json"));
        assert!(literal
            .files()
            .iter()
            .any(|f| f.name == "chat_template" && f.sha256 == sha(b"{{ literal }}")));
        // A named file that is not there fails the load, like any file the loader needs.
        let missing = dir.path().join("none.jinja");
        let err = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[],
            None,
            None,
            Settings {
                jinja_explicit: missing.to_str(),
                ..Default::default()
            },
        );
        assert!(err.is_err());
    }

    #[test]
    fn what_a_library_reads_by_path_is_named_unmeasured() {
        let dir = tempfile::tempdir().unwrap();
        let pickle = Measured::of(
            pickle(dir.path(), "model.bin", b"w").as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        assert_eq!(pickle.unmeasured(), ["pickle/model.bin"]);
        assert_eq!(
            pickle.runtime_state(),
            ["unmeasured:pickle/model.bin"],
            "an identity names it as a run record does"
        );
        let safe = tempfile::tempdir().unwrap();
        let imatrix = write(safe.path(), "data.imatrix", b"i");
        let collected = write(safe.path(), "data.cimatrix", b"c");
        let of = |imatrix: &std::path::Path| {
            Measured::of(
                checkpoint(safe.path()).as_ref(),
                &[],
                None,
                None,
                Settings {
                    imatrix: Some(imatrix),
                    ..Default::default()
                },
            )
            .unwrap()
        };
        assert_eq!(of(&imatrix).unmeasured(), ["imatrix"]);
        assert!(
            of(&collected).unmeasured().is_empty(),
            "a collected imatrix is read through the pinned file"
        );
        assert!(of(&collected).runtime_state().is_empty());
        assert!(Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default()
        )
        .unwrap()
        .unmeasured()
        .is_empty());
    }

    #[test]
    fn the_config_a_loader_parses_is_the_one_that_was_hashed() {
        let dir = tempfile::tempdir().unwrap();
        checkpoint(dir.path());
        write(
            dir.path(),
            "hf_quant_config.json",
            b"{\"producer\":{\"name\":\"modelopt\"},\"quantization\":{\"quant_algo\":\"NVFP4\"}}",
        );
        let config = write(dir.path(), "config.json", b"{\"hidden_size\":8}");
        let m = Measured::of(
            checkpoint_at(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        // The files change after they were hashed; what the loader parses does not.
        std::fs::write(&config, b"{\"hidden_size\":9999}").unwrap();
        let text = m.config_text(&config).unwrap();
        assert!(text.contains("\"hidden_size\":8"), "{text}");
        assert!(
            text.contains("NVFP4") && text.contains("\"quant_method\":\"modelopt\""),
            "{text}"
        );
        assert!(m.config_text(&dir.path().join("elsewhere.json")).is_err());
    }

    #[test]
    fn two_recipes_over_the_same_checkpoint_are_two_quantizations() {
        let recipe = |algo: &str| {
            let dir = tempfile::tempdir().unwrap();
            checkpoint(dir.path());
            write(dir.path(), "config.json", b"{}");
            write(
                dir.path(),
                "hf_quant_config.json",
                format!("{{\"producer\":{{\"name\":\"modelopt\"}},\"quantization\":{{\"quant_algo\":\"{algo}\"}}}}").as_bytes(),
            );
            let m = Measured::of(
                checkpoint_at(dir.path()).as_ref(),
                &[],
                None,
                None,
                Default::default(),
            )
            .unwrap();
            (m.base_sha256(), m.quantization())
        };
        let (base_a, a) = recipe("NVFP4");
        let (base_b, b) = recipe("FP8");
        assert_eq!(
            base_a, base_b,
            "the checkpoint digest adapter manifests pin is unchanged"
        );
        assert_ne!(a, b);
        assert!(a.unwrap().contains("quant_algo=NVFP4"));
    }

    #[test]
    fn the_adapters_attached_at_load_and_their_layers_are_measured() {
        let dir = tempfile::tempdir().unwrap();
        let adapter_dir = dir.path().join("adapter");
        std::fs::create_dir_all(&adapter_dir).unwrap();
        let weights = write(&adapter_dir, "adapters.safetensors", b"delta");
        write(&adapter_dir, "adapter_config.json", b"{\"r\":4}");
        let adapters = [weights.clone()];
        let layers = [24..=31usize];
        let of = |adapters: &[PathBuf], layers: &[RangeInclusive<usize>]| {
            Measured::of(
                checkpoint_at_or_new(dir.path()).as_ref(),
                &[],
                None,
                None,
                Settings {
                    adapters,
                    switch_linear_layers: layers,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let plain = of(&[], &[]);
        let with = of(&adapters, &layers);
        let names: Vec<String> = with.files().iter().map(|f| f.name.clone()).collect();
        assert!(
            names.contains(&"adapters.safetensors".to_string()),
            "{names:?}"
        );
        assert!(
            names.contains(&"adapter_config.json".to_string()),
            "{names:?}"
        );
        assert!(
            names.contains(&"switch_linear_layers".to_string()),
            "{names:?}"
        );
        assert_eq!(
            with.base_sha256(),
            plain.base_sha256(),
            "an adapter is not the checkpoint"
        );
        assert_ne!(with.identity_sha256(), plain.identity_sha256());
        assert_ne!(
            with.config_sha256(),
            plain.config_sha256(),
            "the layers are a setting"
        );
        with.require(&weights).unwrap();
        assert!(plain.require(&weights).is_err(), "loaded and not measured");
        assert_eq!(adapter_digest(&with.files(), &weights), Some(sha(b"delta")));
        let other = of(&adapters, &[0..=3usize]);
        assert_ne!(other.config_sha256(), with.config_sha256());
    }

    #[test]
    fn the_loop_sidecar_beside_the_weights_is_measured() {
        let dir = tempfile::tempdir().unwrap();
        let plain = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        write(dir.path(), "zen7_loop_weights.safetensors", b"loop");
        write(
            dir.path(),
            "zen7_loop.json",
            b"{\"weights_file\":\"custom_loop.safetensors\"}",
        );
        write(dir.path(), "custom_loop.safetensors", b"custom");
        let with = Measured::of(
            checkpoint_at(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        let names: Vec<String> = with.files().iter().map(|f| f.name.clone()).collect();
        for n in [
            "zen7_loop_weights.safetensors",
            "zen7_loop.json",
            "custom_loop.safetensors",
        ] {
            assert!(names.contains(&n.to_string()), "{n} in {names:?}");
        }
        assert_eq!(with.base_sha256(), plain.base_sha256());
        assert_ne!(with.identity_sha256(), plain.identity_sha256());
    }

    #[test]
    fn what_serves_beside_the_model_is_in_its_identity_and_never_its_checkpoint() {
        let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let m = Measured::of(
            checkpoint(a.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        let (base, weights, identity) = (m.base_sha256(), m.weights_sha256(), m.identity_sha256());
        write(b.path(), "model.safetensors", b"draft weights");
        write(b.path(), "config.json", b"{}");
        m.attach("draft", measure_dir(b.path()).unwrap());
        assert_eq!(m.base_sha256(), base);
        assert_eq!(m.weights_sha256(), weights);
        assert_ne!(m.identity_sha256(), identity);
        assert!(m
            .files()
            .iter()
            .any(|f| f.name == "draft/model.safetensors"));
        assert!(m.unmeasured().is_empty());
        m.unchanged().unwrap();

        let before = m.identity_sha256();
        m.attach_unmeasured("anymoe", "experts: a, b");
        assert_eq!(m.unmeasured(), ["anymoe"]);
        assert_ne!(m.identity_sha256(), before);
        assert_eq!(m.base_sha256(), base);
        assert!(measure_dir(a.path().join("nowhere").as_path()).is_err());
    }

    #[test]
    fn the_dtype_a_model_loaded_with_is_part_of_its_identity() {
        let dir = tempfile::tempdir().unwrap();
        let m = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        let before = (m.identity_sha256(), m.config_sha256());
        m.applied("dtype", "BF16");
        let bf16 = (m.identity_sha256(), m.config_sha256());
        m.applied("dtype", "F16");
        let f16 = (m.identity_sha256(), m.config_sha256());
        assert!(before != bf16 && bf16 != f16 && before != f16);
        assert_eq!(
            m.files().iter().filter(|f| f.name == "dtype").count(),
            1,
            "a setting is replaced, not repeated"
        );
    }

    #[test]
    fn the_adapters_mounted_after_load_are_a_digest_that_follows_them() {
        let dir = tempfile::tempdir().unwrap();
        let m = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[],
            None,
            None,
            Default::default(),
        )
        .unwrap();
        assert_eq!(m.mounted_sha256(), None);
        let a = measured_adapter_files(dir.path(), "a.safetensors", b"a");
        let b = measured_adapter_files(dir.path(), "b.safetensors", b"b");
        m.mount("zen7-a", &a);
        let one = m.mounted_sha256().unwrap();
        m.mount("zen7-b", &b);
        let two = m.mounted_sha256().unwrap();
        assert_ne!(one, two);
        m.unmount("zen7-b");
        assert_eq!(m.mounted_sha256().unwrap(), one);
        m.unmount("zen7-a");
        assert_eq!(m.mounted_sha256(), None);
    }

    fn measured_adapter_files(dir: &std::path::Path, name: &str, bytes: &[u8]) -> Vec<Opened> {
        adapter_files(&write(dir, name, bytes)).unwrap()
    }
}
