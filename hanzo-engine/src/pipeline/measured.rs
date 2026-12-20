//! What a loaded model is, measured from the files its loader opened.
//!
//! A loader names every file it reads (`ModelPaths`). Each is hashed once at load, before the
//! pipeline is handed back, so a model that is serving has an identity. No digest is declared,
//! configured, or taken from a directory shared with another model.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::UNIX_EPOCH;

use anyhow::{bail, Context, Result};
use hanzo_quant::IsqType;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{AdapterPaths, ModelPaths};
use crate::models::zen7_adapters::{fold_canonical, is_canonical_meta, sha256_file_streaming};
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

/// What a file looked like when it was hashed: a change after that means the loader may have read
/// other bytes than the ones measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stamp {
    len: u64,
    mtime_ns: u128,
    inode: u64,
}

fn stamp(path: &Path) -> std::io::Result<Stamp> {
    let meta = std::fs::metadata(path)?;
    let mtime_ns = meta
        .modified()?
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    #[cfg(unix)]
    let inode = std::os::unix::fs::MetadataExt::ino(&meta);
    #[cfg(not(unix))]
    let inode = 0;
    Ok(Stamp { len: meta.len(), mtime_ns, inode })
}

/// One file the loader opened, or one setting it was configured with (no path, no stamp).
#[derive(Clone, Debug)]
pub struct Opened {
    pub role: Role,
    path: PathBuf,
    pub name: String,
    pub sha256: String,
    stamp: Option<Stamp>,
}

impl Opened {
    /// A configuration value the loader applied that no file holds, measured as its bytes.
    fn setting(role: Role, name: impl Into<String>, bytes: &[u8]) -> Self {
        Self {
            role,
            path: PathBuf::new(),
            name: name.into(),
            sha256: hex::encode(Sha256::digest(bytes)),
            stamp: None,
        }
    }

    fn is_file(&self) -> bool {
        self.stamp.is_some()
    }
}

/// Hash `files` in parallel, each stamped before and after so a file that changes while it is
/// read is refused. A file that is not there fails the call when `needed`, else is skipped.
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
            let before = stamp(&path).with_context(|| format!("reading {}", path.display()))?;
            let sha256 = sha256_file_streaming(&path)
                .with_context(|| format!("hashing {}", path.display()))?;
            if stamp(&path)? != before {
                bail!("{} changed while it was hashed", path.display());
            }
            Ok(Opened {
                name: path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                role,
                path,
                sha256,
                stamp: Some(before),
            })
        })
        .collect()
}

/// Whether a measured file is part of the checkpoint digest adapter manifests pin.
fn in_base(f: &Opened) -> bool {
    f.is_file()
        && (f.role == Role::Weights
            || (matches!(f.role, Role::Config | Role::Tokenizer) && is_canonical_meta(&f.name)))
}

/// What a pipeline was configured with besides the files its paths name.
#[derive(Default)]
pub struct Settings<'a> {
    pub imatrix: Option<&'a Path>,
    pub calibration_file: Option<&'a Path>,
    pub matformer_config: Option<&'a Path>,
    pub matformer_slice: Option<&'a str>,
}

/// The adapter files of one registered SKU: the weights file and the manifest and config beside
/// it. The weights file is required.
pub fn adapter_files(weights: &Path) -> Result<Vec<Opened>> {
    let mut want = vec![(Role::Adapter, weights.to_path_buf(), true)];
    if let Some(dir) = weights.parent() {
        for name in ["zen_adapter_manifest.json", "adapter_config.json"] {
            want.push((Role::Adapter, dir.join(name), false));
        }
    }
    hash_files(want)
}

/// The files of one loaded model and the quantization it serves with.
pub struct Measured {
    files: Vec<Opened>,
    /// The weights were precomputed quantized shards (UQFF).
    uqff: bool,
    /// The in-situ quantization type, replaced by every requantization that succeeds.
    isq: RwLock<Option<String>>,
    /// The layers a topology file quantizes on its own.
    topology: Option<String>,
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
    /// Hash the files `paths` names, the UQFF shards the loader reads in place of weights, and
    /// the `hf_quant_config.json` beside `config.json` that the loader merges into it. A file a
    /// loader needs and that is not there fails the load; an optional one that is not there was
    /// not opened and is not listed.
    pub fn of(
        paths: &dyn ModelPaths,
        uqff: &[PathBuf],
        isq: Option<IsqType>,
        topology: Option<&Topology>,
        settings: Settings<'_>,
    ) -> Result<Arc<Self>> {
        let mut want: Vec<(Role, PathBuf, bool)> = Vec::new();
        for p in paths.get_weight_filenames().iter().chain(uqff) {
            want.push((Role::Weights, p.clone(), true));
        }
        if want.is_empty() {
            bail!("the loader opened no weights");
        }
        let config = paths.get_config_filename().clone();
        if config.is_file() {
            if let Some(quant) = config.parent().map(|d| d.join("hf_quant_config.json")) {
                want.push((Role::Config, quant, false));
            }
        }
        want.push((Role::Config, config, false));
        want.push((Role::Tokenizer, paths.get_tokenizer_filename().clone(), false));
        let optional = |role, p: Option<&PathBuf>, want: &mut Vec<(Role, PathBuf, bool)>| {
            if let Some(p) = p {
                want.push((role, p.clone(), false));
            }
        };
        optional(Role::Config, paths.get_gen_conf_filename(), &mut want);
        optional(Role::Template, paths.get_template_filename().as_ref(), &mut want);
        optional(Role::Template, paths.get_chat_template_explicit().as_ref(), &mut want);
        optional(Role::Processor, paths.get_preprocessor_config().as_ref(), &mut want);
        optional(Role::Processor, paths.get_processor_config().as_ref(), &mut want);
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

        for p in [settings.imatrix, settings.calibration_file, settings.matformer_config]
            .into_iter()
            .flatten()
        {
            want.push((Role::Config, p.to_path_buf(), true));
        }

        let mut files = hash_files(want)?;
        // The checkpoint digest folds files by name, so two of them under one name would be one.
        let mut folded = BTreeSet::new();
        for f in files.iter().filter(|f| in_base(f)) {
            if !folded.insert(f.name.as_str()) {
                bail!("two files of the checkpoint are named {}", f.name);
            }
        }
        if let Some(slice) = settings.matformer_slice {
            files.push(Opened::setting(Role::Config, "matformer_slice", slice.as_bytes()));
        }
        files.extend(adapter_settings(paths.get_adapter_paths()));
        Ok(Arc::new(Self {
            files,
            uqff: !uqff.is_empty(),
            isq: RwLock::new(isq.map(|t| format!("{t:?}"))),
            topology: describe(topology),
        }))
    }

    pub fn files(&self) -> &[Opened] {
        &self.files
    }

    /// Whether every file is the one that was hashed. The loader reads the files after they are
    /// hashed, so a file replaced or rewritten in between is caught here, once the load is done.
    pub fn unchanged(&self) -> Result<()> {
        for f in self.files.iter().filter(|f| f.is_file()) {
            if Some(stamp(&f.path)?) != f.stamp {
                bail!("{} changed after it was measured", f.path.display());
            }
        }
        Ok(())
    }

    fn of_role(&self, role: Role) -> impl Iterator<Item = &Opened> {
        self.files.iter().filter(move |f| f.role == role)
    }

    /// `canonical_base_sha256` over the files the loader opened that make up the checkpoint: the
    /// digest adapter manifests pin, the same fold the directory scan computes. Every weight file
    /// counts, whatever its extension, with `config.json` and the tokenizer files. The rest of
    /// what the loader read is in `config_sha256` and `artifacts`.
    pub fn base_sha256(&self) -> String {
        let named: Vec<(String, String)> = self
            .files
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
        let weights: Vec<&Opened> = self.of_role(Role::Weights).collect();
        if let [only] = weights[..] {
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
        self.of_role(Role::Tokenizer).next().map(|f| f.sha256.clone())
    }

    /// The digest of the config files (`config.json`, `hf_quant_config.json`,
    /// `generation_config.json`) as `"<hex>  <file name>\n"` lines in name order; `None` when the
    /// loader opened none.
    pub fn config_sha256(&self) -> Option<String> {
        let mut config: Vec<&Opened> = self.of_role(Role::Config).collect();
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

    /// The in-situ quantization the model serves with: the type it loaded with or was last
    /// requantized to, and the layers a topology quantizes on its own. `None` when none was
    /// applied; `UQFF` when the weights are precomputed quantized shards. A checkpoint quantized
    /// before it was loaded says so in its config files.
    pub fn quantization(&self) -> Option<String> {
        let isq = self.isq.read().expect("isq lock").clone();
        let parts: Vec<String> = [
            self.uqff.then(|| "UQFF".to_string()),
            isq,
            self.topology.as_ref().map(|t| format!("topology {t}")),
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
        let m = Measured::of(checkpoint(dir.path()).as_ref(), &[], None, None, Default::default()).unwrap();
        let names: Vec<&str> = m.files().iter().map(|f| f.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "model-00001.safetensors",
                "model-00002.safetensors",
                "config.json",
                "generation_config.json",
                "tokenizer.json",
                "tokenizer_config.json"
            ]
        );
        let w = m.files().iter().find(|f| f.name == "model-00001.safetensors").unwrap();
        assert_eq!(w.sha256, sha(b"w1"));
    }

    #[test]
    fn the_base_digest_is_the_canonical_fold_of_what_a_directory_scan_finds() {
        let dir = tempfile::tempdir().unwrap();
        let m = Measured::of(checkpoint(dir.path()).as_ref(), &[], None, None, Default::default()).unwrap();
        let scanned =
            crate::models::zen7_adapters::compute_canonical_base_sha256(dir.path()).unwrap();
        assert_eq!(m.base_sha256(), scanned);
    }

    #[test]
    fn the_weights_digest_is_the_file_or_the_manifest_of_the_shards() {
        let dir = tempfile::tempdir().unwrap();
        let m = Measured::of(checkpoint(dir.path()).as_ref(), &[], None, None, Default::default()).unwrap();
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
        let ma = Measured::of(checkpoint(a.path()).as_ref(), &[], None, None, Default::default()).unwrap();
        let mb = Measured::of(checkpoint(b.path()).as_ref(), &[], None, None, Default::default()).unwrap();
        assert_eq!(ma.base_sha256(), mb.base_sha256(), "same bytes, same digest");
        write(b.path(), "model-00001.safetensors", b"changed");
        let mb = Measured::of(checkpoint_at(b.path()).as_ref(), &[], None, None, Default::default()).unwrap();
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
            vec![dir.join("model-00002.safetensors"), dir.join("model-00001.safetensors")],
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
        let base = Measured::of(checkpoint(dir.path()).as_ref(), &[], None, None, Default::default()).unwrap();
        write(dir.path(), "hf_quant_config.json", b"{\"quant_algo\":\"NVFP4\"}");
        let with_quant = Measured::of(checkpoint_at(dir.path()).as_ref(), &[], None, None, Default::default()).unwrap();
        assert!(with_quant.files().iter().any(|f| f.name == "hf_quant_config.json"));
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
        assert!(overridden.files().iter().any(|f| f.name == "override.jinja" && f.role == Role::Template));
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
        assert!(Measured::of(&paths, &[], None, None, Default::default()).is_err(), "no weights file");
        write(dir.path(), "model.safetensors", b"w");
        let m = Measured::of(&paths, &[], None, None, Default::default()).unwrap();
        assert_eq!(m.files().len(), 1, "no config, tokenizer or template was opened");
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
        assert!(Measured::of(&empty, &[], None, None, Default::default()).is_err(), "a load with no weights");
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
        assert!(m.files().iter().any(|f| f.name == "model-q4k.uqff" && f.role == Role::Weights));
        assert_eq!(m.quantization().as_deref(), Some("UQFF"));
        let plain = Measured::of(checkpoint_at(dir.path()).as_ref(), &[], None, None, Default::default()).unwrap();
        assert_ne!(m.base_sha256(), plain.base_sha256(), "the quantized shards are the checkpoint");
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
        for name in ["pytorch_model.bin", "model.pt", "consolidated.pth", "weights.dat"] {
            let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
            let ma = Measured::of(pickle(a.path(), name, b"one").as_ref(), &[], None, None, Default::default()).unwrap();
            let mb = Measured::of(pickle(b.path(), name, b"two").as_ref(), &[], None, None, Default::default()).unwrap();
            assert_ne!(ma.base_sha256(), mb.base_sha256(), "{name}");
            assert_eq!(ma.weights_sha256().0, sha(b"one"), "{name}");
        }
    }

    #[test]
    fn the_base_digest_is_the_directory_scan_a_recipe_beside_the_config_moves_the_config_digest_only() {
        let dir = tempfile::tempdir().unwrap();
        let plain = Measured::of(checkpoint(dir.path()).as_ref(), &[], None, None, Default::default()).unwrap();
        write(dir.path(), "hf_quant_config.json", b"{\"quant_algo\":\"NVFP4\"}");
        let quantized = Measured::of(checkpoint_at(dir.path()).as_ref(), &[], None, None, Default::default()).unwrap();
        // Adapter manifests pin the scan's digest, which names no recipe file.
        let scanned = crate::models::zen7_adapters::compute_canonical_base_sha256(dir.path()).unwrap();
        assert_eq!(plain.base_sha256(), scanned);
        assert_eq!(quantized.base_sha256(), scanned);
        assert_ne!(plain.config_sha256(), quantized.config_sha256());
    }

    #[test]
    fn a_file_replaced_after_it_was_measured_is_caught() {
        let dir = tempfile::tempdir().unwrap();
        let m = Measured::of(checkpoint(dir.path()).as_ref(), &[], None, None, Default::default()).unwrap();
        m.unchanged().unwrap();
        write(dir.path(), "model-00001.safetensors", b"swapped in after the hash");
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
                Settings { imatrix, matformer_config: Some(matformer.as_path()), matformer_slice: slice, ..Default::default() },
            )
            .unwrap()
        };
        let plain = Measured::of(checkpoint_at_or_new(dir.path()).as_ref(), &[], None, None, Default::default()).unwrap();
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
        assert_ne!(with_imatrix.config_sha256(), of(Some("2b"), Some(imatrix.as_path())).config_sha256());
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
        write(dir.path(), "zen_adapter_manifest.json", b"{\"parent_base_sha256\":\"x\"}");
        let with_manifest = adapter_files(&weights).unwrap();
        assert_eq!(with_manifest.len(), 2);
        assert!(adapter_files(&dir.path().join("missing.safetensors")).is_err());
    }

    #[test]
    fn quantization_is_the_type_it_loaded_with_and_the_last_one_it_was_requantized_to() {
        let dir = tempfile::tempdir().unwrap();
        let plain = Measured::of(checkpoint(dir.path()).as_ref(), &[], None, None, Default::default()).unwrap();
        assert_eq!(plain.quantization(), None);
        let q = Measured::of(checkpoint_at(dir.path()).as_ref(), &[], Some(IsqType::Q4K), None, Default::default()).unwrap();
        assert_eq!(q.quantization().as_deref(), Some("Q4K"));
        q.requantizing();
        assert_eq!(q.quantization().as_deref(), Some("requantizing"), "never the old type mid-flight");
        q.requantized(IsqType::Q8_0);
        assert_eq!(q.quantization().as_deref(), Some("Q8_0"));
    }

    #[test]
    fn two_checkpoint_files_under_one_name_are_refused() {
        let dir = tempfile::tempdir().unwrap();
        let elsewhere = dir.path().join("elsewhere");
        std::fs::create_dir_all(&elsewhere).unwrap();
        let twin = write(&elsewhere, "model-00001.safetensors", b"another shard, same name");
        let err = Measured::of(checkpoint(dir.path()).as_ref(), &[twin], None, None, Default::default())
            .err()
            .expect("refused");
        assert!(err.to_string().contains("named model-00001.safetensors"), "{err}");
    }

    #[test]
    fn a_topology_that_quantizes_layers_is_part_of_the_quantization() {
        let dir = tempfile::tempdir().unwrap();
        let topology = Topology::from_str("0-2:\n  isq: Q4K\n2-3:\n  isq: Q6K\n").unwrap();
        let m = Measured::of(checkpoint(dir.path()).as_ref(), &[], None, Some(&topology), Default::default()).unwrap();
        assert_eq!(m.quantization().as_deref(), Some("topology 0=Q4K,1=Q4K,2=Q6K"));
        m.requantized(IsqType::Q8_0);
        assert_eq!(
            m.quantization().as_deref(),
            Some("Q8_0; topology 0=Q4K,1=Q4K,2=Q6K")
        );
    }
}
