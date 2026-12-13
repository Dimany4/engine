//! Pinned Zen models in the shared Hugging Face cache, verified by sha256 and loaded offline.

mod bundle;
mod catalog;
mod select;
mod state;
mod store;

use std::path::PathBuf;

pub use bundle::{export_bundle, import_bundle, BundleManifest, BUNDLE_FORMAT, BUNDLE_MANIFEST};
pub use catalog::{Catalog, PinActivation, PinnedFile, ZenPin, ALLOWED_LICENSES};
pub use select::{select, Hardware};
pub use state::{default_state_path, ZenState};
pub use store::{disk_free_bytes, ModelStore, VerifiedModel, DISK_HEADROOM_BYTES};

/// The `-m` prefix that names a pinned Zen model instead of a Hugging Face repo or a path.
pub const ZEN_MODEL_PREFIX: &str = "zen:";

/// `-m zen:auto` loads the active pin.
pub const ZEN_AUTO: &str = "auto";

/// Resolve `auto` (the active pin) or a pin id to its freshly verified snapshot, after checking the
/// machine has the memory for it, and switch this process's hub access to local-only. A missing or
/// corrupt model is an error, never a download and never a remote model.
pub fn resolve_local(
    name: &str,
    cpu_only: bool,
) -> Result<(&'static ZenPin, VerifiedModel), ZenError> {
    crate::force_hf_hub_offline();
    let state = ZenState::load(&default_state_path()?)?;
    let hw = Hardware::from_system(&crate::collect_system_info(), cpu_only);
    resolve_in(
        Catalog::embedded()?,
        &ModelStore::shared()?,
        &state,
        &hw,
        name,
    )
}

fn resolve_in<'c>(
    catalog: &'c Catalog,
    store: &ModelStore,
    state: &ZenState,
    hw: &Hardware,
    name: &str,
) -> Result<(&'c ZenPin, VerifiedModel), ZenError> {
    let pin = if name == ZEN_AUTO {
        catalog.get(state.active()?)?
    } else {
        catalog.get(name)?
    };
    hw.fits(pin)?;
    let model = store.prepare_load(pin)?;
    Ok((pin, model))
}

#[derive(Debug, thiserror::Error)]
pub enum ZenError {
    #[error("Zen catalog is invalid: {0}")]
    Catalog(String),

    #[error("no pinned Zen model `{id}`; the catalog has: {}", known.join(", "))]
    UnknownModel { id: String, known: Vec<String> },

    #[error(
        "no pinned Zen model fits this machine: the smallest, `{smallest}`, needs {} and {} is available",
        gib(*needed), gib(*budget)
    )]
    NoFit {
        smallest: String,
        needed: u64,
        budget: u64,
    },

    #[error(
        "`{id}` needs {} of memory and this machine has {} available",
        gib(*needed), gib(*budget)
    )]
    InsufficientMemory {
        id: String,
        needed: u64,
        budget: u64,
    },

    #[error(
        "not enough disk for `{id}` in {}: {} needed, {} free",
        dir.display(), gib(*needed), gib(*free)
    )]
    InsufficientDisk {
        id: String,
        dir: PathBuf,
        needed: u64,
        free: u64,
    },

    #[error("`{id}` is not installed: {} is missing. Run `hanzo-engine zen pull {id}` or `hanzo-engine zen import <bundle>`", path.display())]
    Missing { id: String, path: PathBuf },

    #[error(
        "`{id}` failed verification: {} has sha256 {actual} ({actual_size} bytes), the pin is {expected} ({expected_size} bytes)",
        path.display()
    )]
    Corrupt {
        id: String,
        path: PathBuf,
        expected: String,
        actual: String,
        expected_size: u64,
        actual_size: u64,
    },

    #[error("could not download `{file}` of `{id}`: {message}")]
    Download {
        id: String,
        file: String,
        message: String,
    },

    #[error("could not start the download client: {0}")]
    Client(String),

    #[error("bundle {}: {message}", dir.display())]
    Bundle { dir: PathBuf, message: String },

    #[error("the Zen state file {} is unreadable ({message}); delete it to reset the active model", path.display())]
    State { path: PathBuf, message: String },

    #[error("no Zen model is active. Run `hanzo-engine zen pull` first")]
    NoneActive,

    #[error("there is no previous Zen model to roll back to")]
    NoPrevious,

    #[error("cannot resolve {0}")]
    NoDirectory(&'static str),

    #[error("{context}: {source}")]
    Io {
        context: String,
        #[source]
        source: std::io::Error,
    },
}

pub(crate) fn io_err(context: impl Into<String>) -> impl FnOnce(std::io::Error) -> ZenError {
    let context = context.into();
    move |source| ZenError::Io { context, source }
}

/// An advisory lock file; hold `.write()` on it for as long as the guarded state may change.
pub fn lock_file(path: &std::path::Path) -> Result<fd_lock::RwLock<std::fs::File>, ZenError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .map_err(io_err(format!("creating {}", parent.display())))?;
    }
    std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(path)
        .map(fd_lock::RwLock::new)
        .map_err(io_err(format!("opening {}", path.display())))
}

#[allow(clippy::cast_precision_loss)] // two decimals of GiB, far inside f64's 52 bits
pub fn gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
}

#[cfg(test)]
mod tests {
    use super::store::tests::{installed, pin, WEIGHTS};
    use super::*;

    fn catalog() -> Catalog {
        Catalog {
            version: 1,
            pins: vec![pin()],
        }
    }

    const ROOMY: Hardware = Hardware {
        memory_budget_bytes: u64::MAX,
    };

    fn active() -> ZenState {
        let mut state = ZenState::default();
        state.activate("zen-test-1b");
        state
    }

    #[test]
    fn auto_resolves_the_active_pin_to_its_verified_snapshot() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        installed(&store, &pin());
        let catalog = catalog();
        let (got, model) = resolve_in(&catalog, &store, &active(), &ROOMY, ZEN_AUTO).unwrap();
        assert_eq!(got.id, "zen-test-1b");
        assert_eq!(std::fs::read(model.weights).unwrap(), WEIGHTS);
    }

    #[test]
    fn auto_without_an_active_pin_is_an_error() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let catalog = catalog();
        let err = resolve_in(&catalog, &store, &ZenState::default(), &ROOMY, ZEN_AUTO);
        assert!(matches!(err, Err(ZenError::NoneActive)));
    }

    #[test]
    fn a_missing_or_corrupt_pin_fails_closed() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        let catalog = catalog();
        let missing = resolve_in(&catalog, &store, &active(), &ROOMY, "zen-test-1b");
        assert!(matches!(missing, Err(ZenError::Missing { .. })));
        installed(&store, &pin());
        std::fs::write(
            store.snapshot_dir(&pin()).join("NOTICE"),
            b"Zen test NOTICX",
        )
        .unwrap();
        let corrupt = resolve_in(&catalog, &store, &active(), &ROOMY, "zen-test-1b");
        assert!(matches!(corrupt, Err(ZenError::Corrupt { .. })));
    }

    #[test]
    fn a_pin_too_big_for_the_machine_is_refused_before_loading() {
        let root = tempfile::tempdir().unwrap();
        let store = ModelStore::new(root.path());
        installed(&store, &pin());
        let catalog = catalog();
        let tiny = Hardware {
            memory_budget_bytes: 0,
        };
        let err = resolve_in(&catalog, &store, &active(), &tiny, "zen-test-1b");
        assert!(matches!(err, Err(ZenError::InsufficientMemory { .. })));
    }
}
