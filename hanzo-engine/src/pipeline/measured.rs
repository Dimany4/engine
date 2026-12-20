//! What a loaded model is, measured from the files its loader opened.
//!
//! A loader names every file it reads (`ModelPaths`). Each is hashed once at load, before the
//! pipeline is handed back, so a model that is serving has an identity. No digest is declared,
//! configured, or taken from a directory shared with another model.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use anyhow::{bail, Context, Result};
use hanzo_quant::IsqType;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{AdapterPaths, ModelPaths};
use crate::models::zen7_adapters::{fold_canonical, sha256_file_streaming};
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

/// One file the loader opened.
#[derive(Clone, Debug)]
pub struct Opened {
    pub role: Role,
    pub path: PathBuf,
    pub name: String,
    pub sha256: String,
}

/// The files of one loaded model and the quantization it serves with.
pub struct Measured {
    files: Vec<Opened>,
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
                ..
            } => {
                for (_, p) in adapter_safetensors.iter().flatten() {
                    want.push((Role::Adapter, p.clone(), true));
                }
                optional(Role::Adapter, classifier_path.as_ref(), &mut want);
            }
            AdapterPaths::None => {}
        }

        let mut seen = BTreeSet::new();
        want.retain(|(_, p, _)| seen.insert(p.clone()));
        let mut present = Vec::new();
        for (role, path, needed) in want {
            if path.is_file() {
                present.push((role, path));
            } else if needed {
                bail!("the loader names {} and it is not a file", path.display());
            }
        }
        present.sort();
        let digests = present
            .par_iter()
            .map(|(_, p)| {
                sha256_file_streaming(p).with_context(|| format!("hashing {}", p.display()))
            })
            .collect::<Result<Vec<_>>>()?;
        let files = present
            .into_iter()
            .zip(digests)
            .map(|((role, path), sha256)| Opened {
                name: path
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_default(),
                role,
                path,
                sha256,
            })
            .collect();
        Ok(Arc::new(Self {
            files,
            isq: RwLock::new(isq.map(|t| format!("{t:?}"))),
            topology: describe(topology),
        }))
    }

    pub fn files(&self) -> &[Opened] {
        &self.files
    }

    fn of_role(&self, role: Role) -> impl Iterator<Item = &Opened> {
        self.files.iter().filter(move |f| f.role == role)
    }

    /// `canonical_base_sha256` over the canonical files the loader opened: the digest adapter
    /// manifests pin, the weights and the files that say how to read them.
    pub fn base_sha256(&self) -> String {
        let named: Vec<(String, String)> = self
            .files
            .iter()
            .filter(|f| f.role != Role::Adapter)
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
    /// applied. A checkpoint quantized before it was loaded says so in its config files.
    pub fn quantization(&self) -> Option<String> {
        let isq = self.isq.read().expect("isq lock").clone();
        match (isq, &self.topology) {
            (None, None) => None,
            (Some(i), None) => Some(i),
            (None, Some(t)) => Some(format!("topology {t}")),
            (Some(i), Some(t)) => Some(format!("{i}; topology {t}")),
        }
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
        let m = Measured::of(checkpoint(dir.path()).as_ref(), &[], None, None).unwrap();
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
        let m = Measured::of(checkpoint(dir.path()).as_ref(), &[], None, None).unwrap();
        let scanned =
            crate::models::zen7_adapters::compute_canonical_base_sha256(dir.path()).unwrap();
        assert_eq!(m.base_sha256(), scanned);
    }

    #[test]
    fn the_weights_digest_is_the_file_or_the_manifest_of_the_shards() {
        let dir = tempfile::tempdir().unwrap();
        let m = Measured::of(checkpoint(dir.path()).as_ref(), &[], None, None).unwrap();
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
        let m = Measured::of(&paths, &[], None, None).unwrap();
        assert_eq!(m.weights_sha256(), (sha(b"w"), "file"));
    }

    #[test]
    fn two_models_do_not_share_a_digest_unless_their_files_are_the_same() {
        let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let ma = Measured::of(checkpoint(a.path()).as_ref(), &[], None, None).unwrap();
        let mb = Measured::of(checkpoint(b.path()).as_ref(), &[], None, None).unwrap();
        assert_eq!(ma.base_sha256(), mb.base_sha256(), "same bytes, same digest");
        write(b.path(), "model-00001.safetensors", b"changed");
        let mb = Measured::of(checkpoint_at(b.path()).as_ref(), &[], None, None).unwrap();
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
        let base = Measured::of(checkpoint(dir.path()).as_ref(), &[], None, None).unwrap();
        write(dir.path(), "hf_quant_config.json", b"{\"quant_algo\":\"NVFP4\"}");
        let with_quant = Measured::of(checkpoint_at(dir.path()).as_ref(), &[], None, None).unwrap();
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
        let overridden = Measured::of(&paths, &[], None, None).unwrap();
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
        assert!(Measured::of(&paths, &[], None, None).is_err(), "no weights file");
        write(dir.path(), "model.safetensors", b"w");
        let m = Measured::of(&paths, &[], None, None).unwrap();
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
        assert!(Measured::of(&empty, &[], None, None).is_err(), "a load with no weights");
    }

    #[test]
    fn uqff_shards_count_as_weights() {
        let dir = tempfile::tempdir().unwrap();
        let m = Measured::of(
            checkpoint(dir.path()).as_ref(),
            &[write(dir.path(), "model-q4k.uqff", b"q")],
            None,
            None,
        )
        .unwrap();
        assert!(m.files().iter().any(|f| f.name == "model-q4k.uqff" && f.role == Role::Weights));
    }

    #[test]
    fn quantization_is_the_type_it_loaded_with_and_the_last_one_it_was_requantized_to() {
        let dir = tempfile::tempdir().unwrap();
        let plain = Measured::of(checkpoint(dir.path()).as_ref(), &[], None, None).unwrap();
        assert_eq!(plain.quantization(), None);
        let q = Measured::of(checkpoint_at(dir.path()).as_ref(), &[], Some(IsqType::Q4K), None).unwrap();
        assert_eq!(q.quantization().as_deref(), Some("Q4K"));
        q.requantized(IsqType::Q8_0);
        assert_eq!(q.quantization().as_deref(), Some("Q8_0"));
    }

    #[test]
    fn a_topology_that_quantizes_layers_is_part_of_the_quantization() {
        let dir = tempfile::tempdir().unwrap();
        let topology = Topology::from_str("0-2:\n  isq: Q4K\n2-3:\n  isq: Q6K\n").unwrap();
        let m = Measured::of(checkpoint(dir.path()).as_ref(), &[], None, Some(&topology)).unwrap();
        assert_eq!(m.quantization().as_deref(), Some("topology 0=Q4K,1=Q4K,2=Q6K"));
        m.requantized(IsqType::Q8_0);
        assert_eq!(
            m.quantization().as_deref(),
            Some("Q8_0; topology 0=Q4K,1=Q4K,2=Q6K")
        );
    }
}
