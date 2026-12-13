//! Zen 7 programmable intelligence runtime over the immutable Qwen4 / Zen 6-class backbone.
//!
//! Architecture separation:
//! - **Immutable foundation:** shared Qwen4/Zen7 reasoning weights, original 2-gram PLE tables
//!   (`rows < QWEN4_THREE_GRAM_ROW_START = 80_000_960`), hyper-connections, GDN, QSA/LSA, and MTP.
//! - **Programmable latent memory (EngramEdit + MoDE):** independently writable, versioned,
//!   INT4-compressible sparse 3-gram overlays (`rows >= 80_000_960`) mounted per request via
//!   [`ModeServingSession`] and [`crate::memory::SparseMemoryOverlay`] with atomic
//!   [`crate::kv_cache::CacheProvenance::overlay_rev`] isolation.
//! - **Capability composition:** a single resident Zen 7 backbone serves `zen7`, `zen7-coder`,
//!   `zen7-cyber`, and `zen7-science` by routing and composing specialized memory banks without
//!   conventional SFT, RL, or full checkpoint rebaking.

pub use crate::memory::{
    MemoryBank, OverlaySelection, OverlaySnapshot, RequestMemoryScope, RowQuant,
    SparseMemoryOverlay as EngineSparseMemoryOverlay,
};
pub use crate::models::ngram::ModeServingSession;
pub use crate::models::quantized_zen6::ModelWeights as Zen7ModelWeights;
#[allow(unused_imports)]
pub(crate) use crate::models::zen6::{Config as Zen7Config, TextConfig as Zen7TextConfig};
pub use crate::models::zen7_adapters::{
    compute_canonical_base_sha256, read_adapter_parent_base_sha256, AdapterLineageError,
    AdapterPin, LazyAdapterPool, LoadedSwitchLinearAdapter, SwitchLinearAdapterRegistry,
    SwitchLinearAdapterSpec, SwitchLinearExpertDelta, SwitchLinearProjection,
};
pub use hanzo_ml::ple_ngram::{
    Int4Group64Row, ModeBankRegistry, ModeMemoryBank, ModeNamespace, ModeVerificationReport,
    SparseMemoryOverlay, QWEN4_THREE_GRAM_ROW_START,
};

use crate::kv_cache::CacheProvenance;
use hanzo_ml::Result;

/// Canonical Zen 7 capability profiles served over one immutable shared Qwen4/Zen7 backbone
/// by mounting specialized MoDE sparse 3-gram memory banks per request.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Zen7Profile {
    /// General reasoning + Hanzo identity + platform bank (`zen7`, `zen7-35b-a3b`).
    General,
    /// Compact PQ2_0/PTQ1_0 Zen 7 Mini sharing the base `Zen7-35B-A3B-PLE-Q8_0.gguf` inode (`zen7-mini`).
    Mini,
    /// Software engineering + repositories + Hanzo DSL / GPU kernel bank (`zen7-coder`).
    Coder,
    /// Defensive cybersecurity + auditing + authorization boundaries (`zen7-cyber`).
    Cyber,
    /// Scientific research, math, and kernel experimentation (`zen7-science`).
    Science,
    /// Custom capability profile routed directly by bank name.
    Custom(String),
}

impl Zen7Profile {
    /// Resolve a Zen 7 model/SKU identifier to its canonical capability profile.
    pub fn from_sku(sku: &str) -> Self {
        let lower = sku.trim().to_ascii_lowercase();
        let norm = lower
            .rsplit_once('/')
            .map_or(lower.as_str(), |(_, tail)| tail);
        match norm {
            "zen7" | "zen7-35b-a3b" | "zen7-base" | "zen7-general" => Self::General,
            "zen7-mini" | "zen7-mini-35b-a3b" => Self::Mini,
            "zen7-coder" | "zen7-code" | "zen7-kernel" => Self::Coder,
            "zen7-cyber" | "zen7-security" => Self::Cyber,
            "zen7-science" | "zen7-research" => Self::Science,
            other => Self::Custom(other.to_string()),
        }
    }

    /// Profile routing key consumed by [`ModeBankRegistry::route`].
    pub fn profile_key(&self) -> &str {
        match self {
            Self::General => "zen7",
            Self::Mini => "zen7-mini",
            Self::Coder => "zen7-coder",
            Self::Cyber => "zen7-cyber",
            Self::Science => "zen7-science",
            Self::Custom(name) => name.as_str(),
        }
    }

    /// Ordered public MoDE memory banks composed for this profile over the shared backbone.
    pub fn default_public_banks(&self) -> Vec<&str> {
        match self {
            Self::General | Self::Mini => vec!["identity", "general", "hanzo"],
            Self::Coder => vec!["identity", "hanzo", "coder", "kernel"],
            Self::Cyber => vec!["identity", "hanzo", "coder", "cyber"],
            Self::Science => vec!["identity", "general", "science", "kernel"],
            Self::Custom(name) => vec![name.as_str()],
        }
    }

    /// Bind an incoming request onto `session`, enforcing private-namespace authorization and
    /// returning a revision-stamped [`CacheProvenance`] for atomic hybrid KV+GDN+Conv1D isolation.
    pub fn bind_session(
        &self,
        session: &mut ModeServingSession,
        authorized_private_ns: &[&str],
        base_provenance: &CacheProvenance,
    ) -> Result<(CacheProvenance, ModeVerificationReport)> {
        session.bind_request(self.profile_key(), authorized_private_ns, base_provenance)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::{DType, Device};

    #[test]
    fn zen7_profiles_route_and_isolate_over_shared_backbone() -> Result<()> {
        assert_eq!(Zen7Profile::from_sku("zen7"), Zen7Profile::General);
        assert_eq!(
            Zen7Profile::from_sku("zenlm/zen7-coder"),
            Zen7Profile::Coder
        );
        assert_eq!(Zen7Profile::from_sku("zen7-cyber"), Zen7Profile::Cyber);
        assert_eq!(Zen7Profile::from_sku("zen7-science"), Zen7Profile::Science);
        assert_eq!(
            Zen7Profile::Coder.default_public_banks(),
            vec!["identity", "hanzo", "coder", "kernel"]
        );

        let dev = Device::Cpu;
        let width = 16usize;
        let mut session = ModeServingSession::new(width, DType::F32, &dev);

        let mut hanzo =
            ModeMemoryBank::new("hanzo", ModeNamespace::Public, width, DType::F32, true)?;
        // 2-gram protection must reject rows < QWEN4_THREE_GRAM_ROW_START
        assert!(hanzo.write(&[(100, vec![1.0; width])]).is_err());
        hanzo.write_int4(&[(QWEN4_THREE_GRAM_ROW_START + 1, vec![2.0; width])], 8)?;

        let mut kernel =
            ModeMemoryBank::new("kernel", ModeNamespace::Public, width, DType::F32, true)?;
        kernel.write_int4(&[(QWEN4_THREE_GRAM_ROW_START + 2, vec![3.0; width])], 8)?;

        session.registry_mut().load(hanzo)?;
        session.registry_mut().load(kernel)?;

        let base = CacheProvenance::new(Some("org-hanzo"), "zen7-35b-a3b", None);
        let (prov_gen, rep_gen) = Zen7Profile::General.bind_session(&mut session, &[], &base)?;
        let (prov_coder, rep_coder) = Zen7Profile::Coder.bind_session(&mut session, &[], &base)?;

        assert_eq!(rep_gen.total_rows, 1);
        assert_eq!(rep_coder.total_rows, 2);
        assert_eq!(prov_gen.overlay_rev, Some(1));
        assert_eq!(prov_coder.overlay_rev, Some(2));
        assert_ne!(prov_gen.isolation_digest(), prov_coder.isolation_digest());

        let unmounted = session.unmount(&base);
        assert_eq!(unmounted.overlay_rev, None);
        assert_eq!(unmounted.isolation_digest(), base.isolation_digest());
        Ok(())
    }
}
