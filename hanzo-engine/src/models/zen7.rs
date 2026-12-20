//! Zen 7 programmable intelligence runtime over the immutable Zen 6-class backbone.
//!
//! Architecture separation:
//! - **Immutable foundation:** shared Zen 7 reasoning weights, original 2-gram PLE tables
//!   (`rows < THREE_GRAM_ROW_START = 80_000_960`), hyper-connections, GDN, QSA/LSA, and MTP.
//! - **Programmable latent memory (EngramEdit + MoDE):** independently writable, versioned,
//!   INT4-compressible sparse 3-gram overlays (`rows >= 80_000_960`) mounted per request via
//!   [`ModeServingSession`] and [`crate::memory::SparseMemoryOverlay`] with atomic
//!   [`crate::kv_cache::CacheProvenance::overlay_rev`] isolation.
//! - **Capability composition:** a single resident Zen 7 backbone serves `zen7`, `zen7-coder`,
//!   `zen7-cyber`, and `zen7-science` by routing and composing specialized memory banks without
//!   conventional SFT, RL, or full checkpoint rebaking.

/// First row of the PLE table that belongs to the 3-gram overlay; rows below it are the immutable
/// 2-gram table.
pub const THREE_GRAM_ROW_START: u32 = crate::legacy::THREE_GRAM_ROW_START;
pub use crate::memory::{
    MemoryBank, OverlaySelection, OverlaySnapshot, RequestMemoryScope, RowQuant,
    SparseMemoryOverlay as EngineSparseMemoryOverlay,
};
pub use crate::models::ngram::ModeServingSession;
pub use crate::models::quantized_zen6::ModelWeights as Zen7ModelWeights;
#[allow(unused_imports)]
pub(crate) use crate::models::zen6::{Config as Zen7Config, TextConfig as Zen7TextConfig};
pub use crate::models::zen7_adapters::{
    compute_canonical_base_sha256, is_compressed_delta_adapter_path, is_switch_linear_adapter_path,
    read_adapter_parent_base_sha256, resolve_compressed_delta_safetensors_file,
    resolve_switch_linear_safetensors_file, AdapterLineageError, AdapterPin, CompressedDeltaPin,
    CompressedDeltaPool, CompressedDeltaSpec, LazyAdapterPool, LoadedSwitchLinearAdapter,
    SwitchLinearAdapterRegistry, SwitchLinearAdapterSpec, SwitchLinearExpertDelta,
    SwitchLinearProjection,
};
pub use hanzo_quant::{
    CompressedDeltaBundle, CompressedDeltaModule, CompressedDeltaTarget, FactorEncoding,
};
pub use hanzo_ml::ple_ngram::{
    Int4Group64Row, ModeBankRegistry, ModeMemoryBank, ModeNamespace, ModeVerificationReport,
    SparseMemoryOverlay,
};

use crate::kv_cache::{
    estimate_zen7_kv_bytes, CacheProvenance, UnlimitedQsaConfig, UnlimitedQsaMemoryEstimate,
    Zen7ArchDims,
};
use hanzo_ml::{DType, Result};

/// Execution / quantization representation of a Zen 7 model artifact.
///
/// Kept strictly orthogonal to [`Zen7Profile`] so format-suffixed aliases such as
/// `zen7-nvfp4`, `zen7-coder-nvfp4`, `zen7-cyber-nvfp4`, or `zen7-mini-pq2` always route
/// to their canonical capability profile and MoDE memory banks rather than falling through
/// to a custom profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Zen7ExecutionFormat {
    /// Enso / runtime selects the best qualified representation for the active hardware.
    Auto,
    /// MLX interchange checkpoint, loaded by the native runtime.
    Mlx,
    /// Unquantized BF16 safetensors checkpoint.
    Bf16,
    /// Blackwell native 4-bit FP4 (`-nvfp4`).
    Nvfp4,
    /// FP8 checkpoint (`-fp8`).
    Fp8,
    /// Standard GGUF quantized checkpoint (`-gguf`, `-q4`, `-q4_k_m`, `-q8`, `-q8_0`).
    Gguf,
    /// 2.125 bpw PQ2_0 packed ternary/2-bit GGUF (`-pq2`, `-pq2_0`).
    Pq2,
    /// 1.75 bpw PTQ1_0 packed base-3 ternary GGUF (`-ptq1`, `-ptq1_0`).
    Ptq1,
    /// Mixed-precision / ultra-hybrid quantized checkpoint (`-mixed`, `-mixed-precision`, `-ultra-hybrid`).
    MixedPrecision,
}

impl Zen7ExecutionFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Mlx => "mlx",
            Self::Bf16 => "bf16",
            Self::Nvfp4 => "nvfp4",
            Self::Fp8 => "fp8",
            Self::Gguf => "gguf",
            Self::Pq2 => "pq2",
            Self::Ptq1 => "ptq1",
            Self::MixedPrecision => "mixed-precision",
        }
    }
}

/// Qualification / production routing gate for a resolved Zen 7 `(profile, format)` pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Zen7ActivationPolicy {
    /// Qualified for default production traffic routing.
    Active,
    /// Registered candidate for evaluation or explicit opt-in selection; not auto-routed.
    Candidate,
    /// Private/restricted pending defensive capability and safety evaluation across every representation.
    RestrictedSafetyGated,
}

impl Zen7ActivationPolicy {
    /// Returns `true` only when this `(profile, format)` is cleared for production auto-routing.
    pub fn is_production_routable(self) -> bool {
        matches!(self, Self::Active)
    }

    /// Returns `true` when safety gating restricts deployment (e.g. `zen7-cyber*`).
    pub fn is_restricted(self) -> bool {
        matches!(self, Self::RestrictedSafetyGated)
    }
}

/// Canonical Zen 7 capability profiles served over one immutable shared Zen 7 backbone
/// by mounting specialized MoDE sparse 3-gram memory banks per request.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Zen7Profile {
    /// General reasoning + Hanzo identity + platform bank (`zen7`, `zen7-35b-a3b`).
    General,
    /// Software engineering + repositories + Hanzo DSL / GPU kernel bank (`zen7-coder`).
    Coder,
    /// Defensive cybersecurity + auditing + authorization boundaries (`zen7-cyber`).
    Cyber,
    /// Compressed Zen 7 Mini variant (`zen7-mini`, PQ2/PTQ1/mixed-precision) composing General banks.
    Mini,
    /// Scientific research, math, and kernel experimentation (`zen7-science`).
    Science,
    /// Custom capability profile routed directly by bank name.
    Custom(String),
}

/// Full resolution separating canonical capability identity, execution format, and activation gate.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Zen7ModelResolution {
    pub profile: Zen7Profile,
    pub format: Zen7ExecutionFormat,
    pub activation: Zen7ActivationPolicy,
}

impl Zen7ModelResolution {
    /// Parse a Zen 7 model/SKU identifier (with optional `org/` prefix, parameter size tag,
    /// and execution format suffix) into its canonical capability profile, execution format,
    /// and activation gate.
    pub fn resolve_sku(sku: &str) -> Self {
        let lower = sku.trim().to_ascii_lowercase();
        let norm = lower
            .rsplit_once('/')
            .map_or(lower.as_str(), |(_, tail)| tail);
        let (stem_after_fmt, format) = strip_execution_format_suffix(norm);
        let canonical_stem = strip_size_suffix(stem_after_fmt);

        let profile = match canonical_stem {
            "zen7" | "zen7-base" | "zen7-general" => Zen7Profile::General,
            "zen7-coder" | "zen7-code" | "zen7-kernel" => Zen7Profile::Coder,
            "zen7-cyber" | "zen7-security" => Zen7Profile::Cyber,
            "zen7-mini" => Zen7Profile::Mini,
            "zen7-science" | "zen7-research" => Zen7Profile::Science,
            other => Zen7Profile::Custom(other.to_string()),
        };

        let activation = match (&profile, format) {
            // Cyber safety gate is enforced across EVERY representation (GGUF, FP8, NVFP4, ...).
            (Zen7Profile::Cyber, _) => Zen7ActivationPolicy::RestrictedSafetyGated,
            // Only the qualified standard Zen 7 baseline is active for automatic production routing.
            (Zen7Profile::General, Zen7ExecutionFormat::Auto | Zen7ExecutionFormat::Gguf) => {
                Zen7ActivationPolicy::Active
            }
            // Coder, Mini, Science, Custom, and unqualified NVFP4/FP8/PQ2/PTQ1/mixed representations
            // remain Candidate until representation-specific qualification passes.
            _ => Zen7ActivationPolicy::Candidate,
        };

        Self {
            profile,
            format,
            activation,
        }
    }
}

fn strip_execution_format_suffix(s: &str) -> (&str, Zen7ExecutionFormat) {
    const FORMAT_SUFFIXES: &[(&str, Zen7ExecutionFormat)] = &[
        ("-mixed-precision", Zen7ExecutionFormat::MixedPrecision),
        ("-ultra-hybrid", Zen7ExecutionFormat::MixedPrecision),
        ("-mixed", Zen7ExecutionFormat::MixedPrecision),
        ("-mlx-2bit", Zen7ExecutionFormat::Mlx),
        ("-mlx-3bit", Zen7ExecutionFormat::Mlx),
        ("-mlx-4bit", Zen7ExecutionFormat::Mlx),
        ("-mlx-6bit", Zen7ExecutionFormat::Mlx),
        ("-mlx-8bit", Zen7ExecutionFormat::Mlx),
        ("-mlx", Zen7ExecutionFormat::Mlx),
        ("-bf16", Zen7ExecutionFormat::Bf16),
        ("-nvfp4", Zen7ExecutionFormat::Nvfp4),
        ("-fp8", Zen7ExecutionFormat::Fp8),
        ("-q4_k_m", Zen7ExecutionFormat::Gguf),
        ("-q4-k-m", Zen7ExecutionFormat::Gguf),
        ("-q8_0", Zen7ExecutionFormat::Gguf),
        ("-q8-0", Zen7ExecutionFormat::Gguf),
        ("-gguf", Zen7ExecutionFormat::Gguf),
        ("-q4", Zen7ExecutionFormat::Gguf),
        ("-q8", Zen7ExecutionFormat::Gguf),
        ("-pq2_0", Zen7ExecutionFormat::Pq2),
        ("-pq2-0", Zen7ExecutionFormat::Pq2),
        ("-pq2", Zen7ExecutionFormat::Pq2),
        ("-ptq1_0", Zen7ExecutionFormat::Ptq1),
        ("-ptq1-0", Zen7ExecutionFormat::Ptq1),
        ("-ptq1", Zen7ExecutionFormat::Ptq1),
    ];
    for &(suffix, fmt) in FORMAT_SUFFIXES {
        if let Some(stem) = s.strip_suffix(suffix) {
            if !stem.is_empty() {
                return (stem, fmt);
            }
        }
    }
    (s, Zen7ExecutionFormat::Auto)
}

fn strip_size_suffix(s: &str) -> &str {
    s.strip_suffix("-35b-a3b")
        .filter(|stem| !stem.is_empty())
        .unwrap_or(s)
}

impl Zen7Profile {
    /// Resolve a Zen 7 model/SKU identifier to its canonical capability profile.
    ///
    /// Format suffixes (`-nvfp4`, `-fp8`, `-gguf`, `-pq2`, `-ptq1`, `-mixed`, `-35b-a3b`)
    /// are stripped before profile matching so execution format never alters bank routing.
    pub fn from_sku(sku: &str) -> Self {
        Zen7ModelResolution::resolve_sku(sku).profile
    }

    /// Resolve both canonical capability profile, execution format, and activation policy.
    pub fn resolve_sku(sku: &str) -> Zen7ModelResolution {
        Zen7ModelResolution::resolve_sku(sku)
    }

    /// Canonical model identifier independent of quantization or runtime format.
    pub fn canonical_id(&self) -> &str {
        match self {
            Self::General => "zen7",
            Self::Coder => "zen7-coder",
            Self::Cyber => "zen7-cyber",
            Self::Mini => "zen7-mini",
            Self::Science => "zen7-science",
            Self::Custom(name) => name.as_str(),
        }
    }

    /// Profile routing key consumed by [`ModeBankRegistry::route`].
    pub fn profile_key(&self) -> &str {
        match self {
            // Mini shares the canonical General capability memory banks over compressed weights.
            Self::General | Self::Mini => "zen7",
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

    /// Return the recommended opt-in [`UnlimitedQsaConfig`] for this Zen 7 profile's 10
    /// full-attention layers (`sink_tokens=16`, `window_size=8192`, `landmark_budget=1024`,
    /// `block_size=64`, `top_k_landmarks=64`, `rope_reindex=true`, `rotary_dim=64`).
    pub fn default_unlimited_qsa_config(&self) -> UnlimitedQsaConfig {
        UnlimitedQsaConfig::zen7_default()
    }

    /// Estimate constant `O(1)` Unlimited QSA-SW vs linear `O(N)` KV memory across Zen 7's
    /// 40-layer hybrid architecture (30 GDN recurrent + 10 QSA full-attention layers).
    pub fn estimate_unlimited_qsa_memory(
        &self,
        total_tokens: usize,
        kv_dtype: DType,
        cfg: &UnlimitedQsaConfig,
    ) -> UnlimitedQsaMemoryEstimate {
        let dims = Zen7ArchDims::default();
        estimate_zen7_kv_bytes(
            dims.kv_layers,
            dims.kv_heads,
            dims.kv_head_dim,
            total_tokens,
            kv_dtype,
            cfg,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::{DType, Device};

    #[test]
    fn zen7_format_suffixes_resolve_to_canonical_profile_and_activation_gate() {
        // Canonical profiles
        let g = Zen7Profile::resolve_sku("zen7");
        assert_eq!(g.profile, Zen7Profile::General);
        assert_eq!(g.format, Zen7ExecutionFormat::Auto);
        assert!(g.activation.is_production_routable());

        // Format-suffixed aliases MUST NOT fall through to Zen7Profile::Custom
        let g_nvfp4 = Zen7Profile::resolve_sku("zen7-nvfp4");
        assert_eq!(g_nvfp4.profile, Zen7Profile::General);
        assert_eq!(g_nvfp4.format, Zen7ExecutionFormat::Nvfp4);
        assert_eq!(g_nvfp4.activation, Zen7ActivationPolicy::Candidate);
        assert!(!g_nvfp4.activation.is_production_routable());

        let coder_nvfp4 = Zen7Profile::resolve_sku("zenlm/zen7-coder-35b-a3b-nvfp4");
        assert_eq!(coder_nvfp4.profile, Zen7Profile::Coder);
        assert_eq!(coder_nvfp4.format, Zen7ExecutionFormat::Nvfp4);
        assert_eq!(coder_nvfp4.activation, Zen7ActivationPolicy::Candidate);

        // Cyber restriction is enforced across EVERY representation
        for sku in [
            "zen7-cyber",
            "zen7-cyber-gguf",
            "zen7-cyber-fp8",
            "zen7-cyber-nvfp4",
            "zenlm/zen7-cyber-35b-a3b-nvfp4",
        ] {
            let res = Zen7Profile::resolve_sku(sku);
            assert_eq!(res.profile, Zen7Profile::Cyber, "sku={sku}");
            assert_eq!(
                res.activation,
                Zen7ActivationPolicy::RestrictedSafetyGated,
                "sku={sku}"
            );
            assert!(res.activation.is_restricted(), "sku={sku}");
            assert!(!res.activation.is_production_routable(), "sku={sku}");
        }

        // Zen 7 Mini representations resolve to Mini (General capability banks), all Candidate
        for (sku, expected_fmt) in [
            ("zen7-mini", Zen7ExecutionFormat::Auto),
            ("zen7-mini-35b-a3b", Zen7ExecutionFormat::Auto),
            ("zen7-mini-pq2", Zen7ExecutionFormat::Pq2),
            ("zen7-mini-pq2_0", Zen7ExecutionFormat::Pq2),
            ("zen7-mini-ptq1", Zen7ExecutionFormat::Ptq1),
            ("zen7-mini-ptq1_0", Zen7ExecutionFormat::Ptq1),
            ("zen7-mini-mixed", Zen7ExecutionFormat::MixedPrecision),
            ("zen7-mini-nvfp4", Zen7ExecutionFormat::Nvfp4),
        ] {
            let res = Zen7Profile::resolve_sku(sku);
            assert_eq!(res.profile, Zen7Profile::Mini, "sku={sku}");
            assert_eq!(res.format, expected_fmt, "sku={sku}");
            assert_eq!(res.activation, Zen7ActivationPolicy::Candidate, "sku={sku}");
            assert_eq!(res.profile.canonical_id(), "zen7-mini");
            assert_eq!(res.profile.profile_key(), "zen7");
            assert_eq!(
                res.profile.default_public_banks(),
                vec!["identity", "general", "hanzo"]
            );
        }

        // Direct from_sku matches resolved profile
        assert_eq!(Zen7Profile::from_sku("zen7-nvfp4"), Zen7Profile::General);
        assert_eq!(
            Zen7Profile::from_sku("zen7-coder-nvfp4"),
            Zen7Profile::Coder
        );
        assert_eq!(
            Zen7Profile::from_sku("zen7-cyber-nvfp4"),
            Zen7Profile::Cyber
        );
        assert_eq!(Zen7Profile::from_sku("zen7-mini-pq2"), Zen7Profile::Mini);
    }

    #[test]
    fn published_zen7_checkpoint_aliases_preserve_profile_and_gate() {
        for (stem, profile) in [
            ("zen7", Zen7Profile::General),
            ("zen7-coder", Zen7Profile::Coder),
            ("zen7-mini", Zen7Profile::Mini),
            ("zen7-cyber", Zen7Profile::Cyber),
        ] {
            for (suffix, format) in [
                ("mlx-2bit", Zen7ExecutionFormat::Mlx),
                ("mlx-3bit", Zen7ExecutionFormat::Mlx),
                ("mlx-4bit", Zen7ExecutionFormat::Mlx),
                ("mlx-6bit", Zen7ExecutionFormat::Mlx),
                ("mlx-8bit", Zen7ExecutionFormat::Mlx),
                ("bf16", Zen7ExecutionFormat::Bf16),
            ] {
                let sku = format!("zenlm/{stem}-35b-a3b-{suffix}");
                let res = Zen7Profile::resolve_sku(&sku);
                assert_eq!(res.profile, profile, "sku={sku}");
                assert_eq!(res.format, format, "sku={sku}");
                assert_eq!(
                    res.activation.is_restricted(),
                    profile == Zen7Profile::Cyber
                );
                assert!(!res.activation.is_production_routable(), "sku={sku}");
                assert_eq!(res.profile.profile_key(), profile.profile_key());
            }
        }
    }

    #[test]
    fn zen7_profiles_route_and_isolate_over_shared_backbone() -> Result<()> {
        assert_eq!(Zen7Profile::from_sku("zen7"), Zen7Profile::General);
        assert_eq!(
            Zen7Profile::from_sku("zenlm/zen7-coder"),
            Zen7Profile::Coder
        );
        assert_eq!(Zen7Profile::from_sku("zen7-cyber"), Zen7Profile::Cyber);
        assert_eq!(Zen7Profile::from_sku("zen7-science"), Zen7Profile::Science);
        assert_eq!(Zen7Profile::from_sku("zen7-mini"), Zen7Profile::Mini);
        assert_eq!(
            Zen7Profile::Coder.default_public_banks(),
            vec!["identity", "hanzo", "coder", "kernel"]
        );

        let dev = Device::Cpu;
        let width = 16usize;
        let mut session = ModeServingSession::new(width, DType::F32, &dev);

        let mut hanzo =
            ModeMemoryBank::new("hanzo", ModeNamespace::Public, width, DType::F32, true)?;
        // 2-gram protection must reject rows < THREE_GRAM_ROW_START
        assert!(hanzo.write(&[(100, vec![1.0; width])]).is_err());
        hanzo.write_int4(&[(THREE_GRAM_ROW_START + 1, vec![2.0; width])], 8)?;

        let mut kernel =
            ModeMemoryBank::new("kernel", ModeNamespace::Public, width, DType::F32, true)?;
        kernel.write_int4(&[(THREE_GRAM_ROW_START + 2, vec![3.0; width])], 8)?;

        session.registry_mut().load(hanzo)?;
        session.registry_mut().load(kernel)?;

        let base = CacheProvenance::new(Some("org-hanzo"), "zen7-35b-a3b", None);
        let (prov_gen, rep_gen) = Zen7Profile::General.bind_session(&mut session, &[], &base)?;
        let (prov_mini, rep_mini) = Zen7Profile::Mini.bind_session(&mut session, &[], &base)?;
        let (prov_coder, rep_coder) = Zen7Profile::Coder.bind_session(&mut session, &[], &base)?;

        assert_eq!(rep_gen.total_rows, 1);
        assert_eq!(rep_mini.total_rows, 1);
        assert_eq!(rep_coder.total_rows, 2);
        assert_eq!(prov_gen.overlay_rev, Some(1));
        assert_eq!(prov_mini.overlay_rev, Some(2));
        assert_eq!(prov_coder.overlay_rev, Some(3));
        assert_ne!(prov_gen.isolation_digest(), prov_coder.isolation_digest());

        let unmounted = session.unmount(&base);
        assert_eq!(unmounted.overlay_rev, None);
        assert_eq!(unmounted.isolation_digest(), base.isolation_digest());
        Ok(())
    }

    #[test]
    fn zen7_profile_unlimited_qsa_defaults_and_1m_memory_budget() {
        let cfg = Zen7Profile::General.default_unlimited_qsa_config();
        assert!(cfg.validate().is_ok());
        assert!(cfg.rope_reindex);
        assert_eq!(cfg.rotary_dim, 64);
        assert_eq!(cfg.window_size, 8_192);

        let est_1m =
            Zen7Profile::General.estimate_unlimited_qsa_memory(1_048_576, DType::BF16, &cfg);
        let est_10m =
            Zen7Profile::General.estimate_unlimited_qsa_memory(10_485_760, DType::BF16, &cfg);
        assert_eq!(est_1m.attention_layers, 10);
        assert_eq!(est_1m.linear_kv_bytes, 20 * 1024 * 1024 * 1024);
        assert_eq!(
            est_1m.total_hybrid_constant_bytes(),
            est_10m.total_hybrid_constant_bytes()
        );
        assert!(est_1m.total_hybrid_constant_bytes() < 512 * 1024 * 1024);
    }
}
