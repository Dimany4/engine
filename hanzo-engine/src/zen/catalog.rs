use std::collections::HashSet;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use super::ZenError;

/// Licences a pin may carry; anything else is refused when the catalog is read.
pub const ALLOWED_LICENSES: &[&str] = &["apache-2.0", "mit"];

/// Files every Apache-2.0 pin must ship beside its weights (section 4(d) makes NOTICE a duty).
const APACHE_COMPANIONS: &[&str] = &["LICENSE", "NOTICE"];

const CATALOG_VERSION: u32 = 1;

static EMBEDDED: OnceLock<Result<Catalog, String>> = OnceLock::new();

/// One file of a pinned release: where it sits in the repo, its exact size and SHA-256.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PinnedFile {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

/// Activation gate for a pinned catalog artifact.
///
/// Defaults to [`PinActivation::Active`] so existing published catalog pins remain unchanged.
/// [`PinActivation::Candidate`] and [`PinActivation::Restricted`] pins are never auto-selected
/// by [`super::select`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PinActivation {
    #[default]
    Active,
    Candidate,
    Restricted,
}

impl PinActivation {
    pub fn is_auto_selectable(self) -> bool {
        matches!(self, Self::Active)
    }
}

/// A tested Zen model at one commit: the weights, their licence files, and what it needs to run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ZenPin {
    pub id: String,
    /// Optional canonical model identity separated from execution format (e.g. `zen7`, `zen7-mini`).
    #[serde(default)]
    pub canonical_model: Option<String>,
    /// Optional representation format label (e.g. `pq2`, `ptq1`, `gguf`, `nvfp4`, `fp8`).
    #[serde(default)]
    pub format: Option<String>,
    /// Activation policy controlling whether automatic selection may pick this pin.
    #[serde(default)]
    pub activation: PinActivation,
    pub repo: String,
    pub revision: String,
    pub license: String,
    pub params: String,
    /// Higher is preferred when several pins fit the machine.
    pub rank: u32,
    /// Memory the model needs to load and answer: measured peak resident set plus headroom.
    pub memory_bytes: u64,
    pub weights: PinnedFile,
    pub files: Vec<PinnedFile>,
}

impl ZenPin {
    pub fn all_files(&self) -> impl Iterator<Item = &PinnedFile> {
        std::iter::once(&self.weights).chain(self.files.iter())
    }

    pub fn total_bytes(&self) -> u64 {
        self.all_files().map(|f| f.size).sum()
    }

    /// Canonical model identity, falling back to `self.id` for legacy single-format pins.
    pub fn canonical_id(&self) -> &str {
        self.canonical_model.as_deref().unwrap_or(self.id.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Catalog {
    pub version: u32,
    pub pins: Vec<ZenPin>,
}

impl Catalog {
    /// The catalog compiled into this binary: the only source of digests the engine trusts.
    pub fn embedded() -> Result<&'static Catalog, ZenError> {
        EMBEDDED
            .get_or_init(|| Catalog::parse(include_str!("catalog.json")).map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|e| ZenError::Catalog(e.clone()))
    }

    pub fn parse(json: &str) -> Result<Catalog, ZenError> {
        let catalog: Catalog =
            serde_json::from_str(json).map_err(|e| ZenError::Catalog(e.to_string()))?;
        catalog.validate()?;
        Ok(catalog)
    }

    pub fn get(&self, id: &str) -> Result<&ZenPin, ZenError> {
        self.pins
            .iter()
            .find(|p| p.id == id)
            .ok_or_else(|| ZenError::UnknownModel {
                id: id.to_string(),
                known: self.pins.iter().map(|p| p.id.clone()).collect(),
            })
    }

    fn validate(&self) -> Result<(), ZenError> {
        let bad = |msg: String| Err(ZenError::Catalog(msg));
        if self.version != CATALOG_VERSION {
            return bad(format!(
                "catalog version {} is not {CATALOG_VERSION}",
                self.version
            ));
        }
        if self.pins.is_empty() {
            return bad("catalog has no pins".into());
        }
        let mut ids = HashSet::new();
        for pin in &self.pins {
            if !ids.insert(pin.id.as_str()) {
                return bad(format!("duplicate pin `{}`", pin.id));
            }
            if !is_safe_name(&pin.id) {
                return bad(format!("pin id `{}` must be [a-z0-9.-]", pin.id));
            }
            let mut parts = pin.repo.split('/');
            let repo_ok = matches!(
                (parts.next(), parts.next(), parts.next()),
                (Some(org), Some(name), None) if is_safe_repo_part(org) && is_safe_repo_part(name)
            );
            if !repo_ok {
                return bad(format!(
                    "pin `{}` repo `{}` is not org/name",
                    pin.id, pin.repo
                ));
            }
            if !is_lower_hex(&pin.revision, 40) {
                return bad(format!(
                    "pin `{}` revision must be a 40-hex commit, got `{}`",
                    pin.id, pin.revision
                ));
            }
            if !ALLOWED_LICENSES.contains(&pin.license.as_str()) {
                return bad(format!(
                    "pin `{}` licence `{}` is not one of {ALLOWED_LICENSES:?}",
                    pin.id, pin.license
                ));
            }
            if pin.memory_bytes == 0 {
                return bad(format!("pin `{}` has no memory requirement", pin.id));
            }
            if !pin.weights.path.ends_with(".gguf") {
                return bad(format!("pin `{}` weights must be a .gguf file", pin.id));
            }
            let mut paths = HashSet::new();
            for file in pin.all_files() {
                if !is_safe_path(&file.path) {
                    return bad(format!(
                        "pin `{}` file path `{}` is unsafe",
                        pin.id, file.path
                    ));
                }
                if !paths.insert(file.path.as_str()) {
                    return bad(format!("pin `{}` lists `{}` twice", pin.id, file.path));
                }
                if !is_lower_hex(&file.sha256, 64) {
                    return bad(format!(
                        "pin `{}` file `{}` sha256 must be 64 lowercase hex",
                        pin.id, file.path
                    ));
                }
                if file.size == 0 {
                    return bad(format!("pin `{}` file `{}` has size 0", pin.id, file.path));
                }
            }
            if pin.license == "apache-2.0" {
                for required in APACHE_COMPANIONS {
                    if !paths.contains(required) {
                        return bad(format!(
                            "Apache-2.0 pin `{}` must ship `{required}`",
                            pin.id
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

fn is_lower_hex(s: &str, len: usize) -> bool {
    s.len() == len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_safe_name(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'.')
        && !s.starts_with('.')
}

fn is_safe_repo_part(s: &str) -> bool {
    !s.is_empty()
        && s != "."
        && s != ".."
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

/// A repo-relative path with no traversal, absolute root, drive or backslash.
pub(crate) fn is_safe_path(s: &str) -> bool {
    !s.is_empty()
        && !s.starts_with('/')
        && !s.contains('\\')
        && !s.contains(':')
        && s.split('/').all(|c| !c.is_empty() && c != "." && c != "..")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid() -> serde_json::Value {
        serde_json::json!({
            "version": 1,
            "pins": [{
                "id": "zen-test-1b",
                "repo": "zenlm/zen-test",
                "revision": "0123456789abcdef0123456789abcdef01234567",
                "license": "apache-2.0",
                "params": "1B",
                "rank": 1,
                "memory_bytes": 1024,
                "weights": {"path": "w.gguf", "size": 3, "sha256": "a".repeat(64)},
                "files": [
                    {"path": "LICENSE", "size": 1, "sha256": "b".repeat(64)},
                    {"path": "NOTICE", "size": 1, "sha256": "c".repeat(64)}
                ]
            }]
        })
    }

    fn parse(v: &serde_json::Value) -> Result<Catalog, ZenError> {
        Catalog::parse(&v.to_string())
    }

    #[test]
    fn embedded_catalog_is_valid() {
        let catalog = Catalog::embedded().expect("embedded catalog must validate");
        for pin in &catalog.pins {
            assert!(
                pin.repo.starts_with("zenlm/"),
                "{} is not a Zen release",
                pin.id
            );
        }
    }

    #[test]
    fn accepts_a_well_formed_pin() {
        let catalog = parse(&valid()).unwrap();
        assert_eq!(catalog.get("zen-test-1b").unwrap().total_bytes(), 5);
    }

    #[test]
    fn refuses_a_licence_outside_the_allow_list() {
        let mut v = valid();
        v["pins"][0]["license"] = "other".into();
        assert!(parse(&v).unwrap_err().to_string().contains("licence"));
    }

    #[test]
    fn refuses_an_apache_pin_without_notice() {
        let mut v = valid();
        v["pins"][0]["files"].as_array_mut().unwrap().pop();
        assert!(parse(&v).unwrap_err().to_string().contains("NOTICE"));
    }

    #[test]
    fn refuses_a_branch_name_as_revision() {
        let mut v = valid();
        v["pins"][0]["revision"] = "main".into();
        assert!(parse(&v).unwrap_err().to_string().contains("revision"));
    }

    #[test]
    fn refuses_malformed_digests_and_traversal() {
        let mut v = valid();
        v["pins"][0]["weights"]["sha256"] = "A".repeat(64).into();
        assert!(parse(&v).is_err());
        let mut v = valid();
        v["pins"][0]["files"][0]["path"] = "../LICENSE".into();
        assert!(parse(&v).unwrap_err().to_string().contains("unsafe"));
    }

    #[test]
    fn refuses_unknown_fields() {
        let mut v = valid();
        v["pins"][0]["url"] = "https://example.com".into();
        assert!(parse(&v).is_err());
    }

    #[test]
    fn unknown_id_lists_the_known_ones() {
        let catalog = parse(&valid()).unwrap();
        let err = catalog.get("nope").unwrap_err().to_string();
        assert!(err.contains("zen-test-1b"), "{err}");
    }
}
