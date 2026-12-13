//! Zen SKU -> HF repo -> arch registry (complete Zen 1 through Zen 7 family).
//!
//! When a client sends any Zen SKU (`zen7`, `zen7-coder`, `zen6`, `zen5-pro`,
//! `zen4-max`, `zen3-vl`, `zen2-coder`, `zen1-nano`, ...) over `/v1/messages` or
//! `/v1/chat/completions`, the engine looks up that SKU here to decide which
//! Hugging Face repo to fetch and which native backend arch to load.
//!
//! All seven ZenLM generations (Zen 1 through Zen 7) now map to compiled,
//! in-tree `hanzo-engine` loaders across text, multimodal vision/omni, speech
//! ASR/TTS/music, and embeddings:
//!   - `Supported(NormalLoaderType)` — text & embedding models (`qwen2`,
//!     `qwen3`, `qwen3moe`, `qwen3next`, `glm4moelite`, `glm4moe`, `deepseekv3`,
//!     `deepseekv4`, `llama`, `mixtral`, `zen6`, `zen7`).
//!   - `SupportedVision(MultimodalLoaderType)` — vision/omni models (`qwen2vl`,
//!     `qwen2_5vl`, `qwen3-vl`, `qwen3-omni`, `qwen3_5`, `qwen3_5moe`).
//!   - `SupportedAudio(AsrLoaderType | SpeechLoaderType)` — audio/speech models
//!     (`qwen3-asr`, `qwen3-tts`, `ace_step`).
//!   - `Unsupported(name)` — reserved for future unported architectures (501).

use std::collections::HashMap;
use std::sync::OnceLock;

/// Backend modality. Matches the gateway/pricing modality taxonomy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Modality {
    Text,
    Vision,
    Audio,
    Embedding,
}

/// Which arch loads this SKU, and via which loader family.
///
/// Each `Supported*` carries the loader name string the engine accepts:
/// `Supported` = `NormalLoaderType` (text), `SupportedVision` =
/// `MultimodalLoaderType`, `SupportedAudio` = ASR/TTS/Music speech loader.
/// `Unsupported` carries a placeholder so handlers can produce a 501.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArchKind {
    Supported(&'static str),
    SupportedVision(&'static str),
    SupportedAudio(&'static str),
    Unsupported(&'static str),
}

impl ArchKind {
    pub fn name(&self) -> &'static str {
        match self {
            ArchKind::Supported(n)
            | ArchKind::SupportedVision(n)
            | ArchKind::SupportedAudio(n)
            | ArchKind::Unsupported(n) => n,
        }
    }

    /// True if the engine can load this arch (via any loader family).
    pub fn is_supported(&self) -> bool {
        !matches!(self, ArchKind::Unsupported(_))
    }
}

/// Qualification / production routing gate for a registered Zen SKU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationStatus {
    /// Qualified for default production traffic routing.
    Active,
    /// Registered for evaluation or explicit deterministic format selection; not auto-routed.
    Candidate,
    /// Private / safety-restricted pending defensive capability and safety evaluation across every representation.
    Restricted,
}

impl ActivationStatus {
    /// True only when this entry may receive automatic production traffic.
    pub fn is_production_routable(self) -> bool {
        matches!(self, Self::Active)
    }

    /// True when safety gating restricts deployment (e.g. `zen7-cyber` across every representation).
    pub fn is_restricted(self) -> bool {
        matches!(self, Self::Restricted)
    }
}

/// A single Zen SKU entry.
#[derive(Debug, Clone)]
pub struct ZenSku {
    /// User-facing SKU name or explicit format alias (e.g. `zen7`, `zen7-nvfp4`, `zen7-mini-pq2`).
    pub sku: &'static str,
    /// Canonical model identity separated from execution format (e.g. `zen7`, `zen7-coder`, `zen7-mini`).
    pub canonical_model: &'static str,
    /// Available or pinned execution representations (`nvfp4`, `fp8`, `gguf`, `pq2`, `ptq1`, `mixed-precision`).
    pub representations: &'static [&'static str],
    /// Qualification / safety activation gate controlling production routing.
    pub activation: ActivationStatus,
    /// Hugging Face repo id (e.g. `zenlm/zen7-35b-a3b`).
    pub hf_repo: &'static str,
    /// Backend arch.
    pub arch: ArchKind,
    /// Quant variant when applicable (`IQ2_XXS`, `Q4_K_M`, `PQ2_0`, `PTQ1_0`, `NVFP4`, ...), else `None`.
    pub quant: Option<&'static str>,
    pub modality: Modality,
}

impl ZenSku {
    pub fn is_production_routable(&self) -> bool {
        self.activation.is_production_routable()
    }

    pub fn is_restricted(&self) -> bool {
        self.activation.is_restricted()
    }
}

/// Canonical Zen SKU table spanning all seven generations (Zen 1 through Zen 7).
fn zen_sku_table() -> &'static [ZenSku] {
    &[
        // ---- Zen 7 ladder (Programmable Qwen4 + EngramEdit + MoDE) ---------
        // Canonical model IDs separate capability identity from execution format;
        // explicit format-suffixed aliases enable deterministic selection while
        // keeping unqualified candidates and safety-restricted Cyber models out
        // of default production routing.
        ZenSku {
            sku: "zen7",
            canonical_model: "zen7",
            representations: &["nvfp4", "fp8", "gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen7",
            arch: ArchKind::Supported("zen7"),
            quant: Some("Q4_K_M"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen7-35b-a3b",
            canonical_model: "zen7",
            representations: &["nvfp4", "fp8", "gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen7-35b-a3b",
            arch: ArchKind::Supported("zen7"),
            quant: Some("Q4_K_M"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen7-gguf",
            canonical_model: "zen7",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen7-35b-a3b",
            arch: ArchKind::Supported("zen7"),
            quant: Some("Q4_K_M"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen7-nvfp4",
            canonical_model: "zen7",
            representations: &["nvfp4"],
            activation: ActivationStatus::Candidate,
            hf_repo: "zenlm/zen7-35b-a3b-nvfp4",
            arch: ArchKind::Supported("zen7"),
            quant: Some("NVFP4"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen7-fp8",
            canonical_model: "zen7",
            representations: &["fp8"],
            activation: ActivationStatus::Candidate,
            hf_repo: "zenlm/zen7-35b-a3b-fp8",
            arch: ArchKind::Supported("zen7"),
            quant: Some("FP8"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen7-coder",
            canonical_model: "zen7-coder",
            representations: &["nvfp4", "fp8", "gguf"],
            activation: ActivationStatus::Candidate,
            hf_repo: "zenlm/zen7-coder",
            arch: ArchKind::Supported("zen7"),
            quant: Some("Q4_K_M"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen7-coder-gguf",
            canonical_model: "zen7-coder",
            representations: &["gguf"],
            activation: ActivationStatus::Candidate,
            hf_repo: "zenlm/zen7-coder",
            arch: ArchKind::Supported("zen7"),
            quant: Some("Q4_K_M"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen7-coder-nvfp4",
            canonical_model: "zen7-coder",
            representations: &["nvfp4"],
            activation: ActivationStatus::Candidate,
            hf_repo: "zenlm/zen7-coder-35b-a3b-nvfp4",
            arch: ArchKind::Supported("zen7"),
            quant: Some("NVFP4"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen7-coder-fp8",
            canonical_model: "zen7-coder",
            representations: &["fp8"],
            activation: ActivationStatus::Candidate,
            hf_repo: "zenlm/zen7-coder-35b-a3b-fp8",
            arch: ArchKind::Supported("zen7"),
            quant: Some("FP8"),
            modality: Modality::Text,
        },
        // Zen 7 Cyber: safety restriction enforced across EVERY representation.
        ZenSku {
            sku: "zen7-cyber",
            canonical_model: "zen7-cyber",
            representations: &["nvfp4", "fp8", "gguf"],
            activation: ActivationStatus::Restricted,
            hf_repo: "zenlm/zen7-cyber",
            arch: ArchKind::Supported("zen7"),
            quant: Some("Q4_K_M"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen7-cyber-gguf",
            canonical_model: "zen7-cyber",
            representations: &["gguf"],
            activation: ActivationStatus::Restricted,
            hf_repo: "zenlm/zen7-cyber",
            arch: ArchKind::Supported("zen7"),
            quant: Some("Q4_K_M"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen7-cyber-nvfp4",
            canonical_model: "zen7-cyber",
            representations: &["nvfp4"],
            activation: ActivationStatus::Restricted,
            hf_repo: "zenlm/zen7-cyber-35b-a3b-nvfp4",
            arch: ArchKind::Supported("zen7"),
            quant: Some("NVFP4"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen7-cyber-fp8",
            canonical_model: "zen7-cyber",
            representations: &["fp8"],
            activation: ActivationStatus::Restricted,
            hf_repo: "zenlm/zen7-cyber-35b-a3b-fp8",
            arch: ArchKind::Supported("zen7"),
            quant: Some("FP8"),
            modality: Modality::Text,
        },
        // Zen 7 Mini: compressed ternary/2-bit primary representations (PQ2/PTQ1/mixed-precision);
        // `zen7-mini-nvfp4` is registered solely as an experimental comparison control.
        ZenSku {
            sku: "zen7-mini",
            canonical_model: "zen7-mini",
            representations: &["pq2", "ptq1", "mixed-precision"],
            activation: ActivationStatus::Candidate,
            hf_repo: "zenlm/zen7-mini-35b-a3b",
            arch: ArchKind::Supported("zen7"),
            quant: Some("PQ2_0"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen7-mini-35b-a3b",
            canonical_model: "zen7-mini",
            representations: &["pq2", "ptq1", "mixed-precision"],
            activation: ActivationStatus::Candidate,
            hf_repo: "zenlm/zen7-mini-35b-a3b",
            arch: ArchKind::Supported("zen7"),
            quant: Some("PQ2_0"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen7-mini-pq2",
            canonical_model: "zen7-mini",
            representations: &["pq2"],
            activation: ActivationStatus::Candidate,
            hf_repo: "zenlm/zen7-mini-35b-a3b-gguf",
            arch: ArchKind::Supported("zen7"),
            quant: Some("PQ2_0"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen7-mini-ptq1",
            canonical_model: "zen7-mini",
            representations: &["ptq1"],
            activation: ActivationStatus::Candidate,
            hf_repo: "zenlm/zen7-mini-35b-a3b-gguf",
            arch: ArchKind::Supported("zen7"),
            quant: Some("PTQ1_0"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen7-mini-mixed",
            canonical_model: "zen7-mini",
            representations: &["mixed-precision"],
            activation: ActivationStatus::Candidate,
            hf_repo: "zenlm/zen7-mini-35b-a3b-gguf",
            arch: ArchKind::Supported("zen7"),
            quant: Some("PQ2_0"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen7-mini-nvfp4",
            canonical_model: "zen7-mini",
            representations: &["nvfp4"],
            activation: ActivationStatus::Candidate,
            hf_repo: "zenlm/zen7-mini-35b-a3b-nvfp4",
            arch: ArchKind::Supported("zen7"),
            quant: Some("NVFP4"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen7-science",
            canonical_model: "zen7-science",
            representations: &["nvfp4", "fp8", "gguf"],
            activation: ActivationStatus::Candidate,
            hf_repo: "zenlm/zen7-science",
            arch: ArchKind::Supported("zen7"),
            quant: Some("Q4_K_M"),
            modality: Modality::Text,
        },
        // ---- Zen 6 ladder (LSA / Qwen4 PLE + Qwen3.5 Bonsai-2) -------------
        ZenSku {
            sku: "zen6",
            canonical_model: "zen6",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen6",
            arch: ArchKind::Supported("zen6"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen6-coder",
            canonical_model: "zen6-coder",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen6-coder",
            arch: ArchKind::Supported("zen6"),
            quant: None,
            modality: Modality::Text,
        },
        // zen6-nano*: Bonsai-2 Small (Qwen3.5 hybrid GDN + MRoPE VL) 2-bit MLX
        // Hadamard weights served natively on Metal/CUDA/CPU via Qwen3_5Loader.
        ZenSku {
            sku: "zen6-nano",
            canonical_model: "zen6-nano",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen6-nano",
            arch: ArchKind::SupportedVision("qwen3_5"),
            quant: None,
            modality: Modality::Vision,
        },
        ZenSku {
            sku: "zen6-nano-2B",
            canonical_model: "zen6-nano-2B",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen6-nano-2b",
            arch: ArchKind::SupportedVision("qwen3_5"),
            quant: None,
            modality: Modality::Vision,
        },
        ZenSku {
            sku: "zen6-nano-4B",
            canonical_model: "zen6-nano-4B",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen6-nano-4b",
            arch: ArchKind::SupportedVision("qwen3_5"),
            quant: None,
            modality: Modality::Vision,
        },
        ZenSku {
            sku: "zen6-flash",
            canonical_model: "zen6-flash",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen6-flash",
            arch: ArchKind::SupportedVision("qwen3_5moe"),
            quant: None,
            modality: Modality::Vision,
        },
        // ---- Zen 5 ladder (MoDE: Qwen3-MoE + DeepSeek-V4 + Qwen3-VL/Omni) --
        ZenSku {
            sku: "zen5-nano-0.8B",
            canonical_model: "zen5-nano-0.8B",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-5-nano-0.8B-gguf",
            arch: ArchKind::SupportedVision("qwen3-vl"),
            quant: None,
            modality: Modality::Vision,
        },
        ZenSku {
            sku: "zen5-nano-2B",
            canonical_model: "zen5-nano-2B",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-5-nano-2B-gguf",
            arch: ArchKind::SupportedVision("qwen3-vl"),
            quant: None,
            modality: Modality::Vision,
        },
        ZenSku {
            sku: "zen5-nano-4B",
            canonical_model: "zen5-nano-4B",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-5-nano-4B-gguf",
            arch: ArchKind::SupportedVision("qwen3-vl"),
            quant: None,
            modality: Modality::Vision,
        },
        ZenSku {
            sku: "zen5-nano-9B",
            canonical_model: "zen5-nano-9B",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-5-nano-9B-gguf",
            arch: ArchKind::SupportedVision("qwen3-vl"),
            quant: None,
            modality: Modality::Vision,
        },
        ZenSku {
            sku: "zen5-flash",
            canonical_model: "zen5-flash",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-5-flash-gguf",
            arch: ArchKind::Supported("qwen3"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen5-mini",
            canonical_model: "zen5-mini",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-5-mini-gguf",
            arch: ArchKind::Supported("qwen3moe"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen5",
            canonical_model: "zen5",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-5-gguf",
            arch: ArchKind::Supported("qwen3moe"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen5-coder",
            canonical_model: "zen5-coder",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-5-coder-gguf",
            arch: ArchKind::Supported("qwen3moe"),
            quant: None,
            modality: Modality::Text,
        },
        // Zen 5 Pro/Max/Ultra ride on native DeepSeek-V4 (`models::zen5` / `deepseek4` / `quantized_deepseek4`).
        ZenSku {
            sku: "zen5-pro",
            canonical_model: "zen5-pro",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-5-pro-gguf",
            arch: ArchKind::Supported("deepseekv4"),
            quant: Some("IQ2_XXS"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen5-max",
            canonical_model: "zen5-max",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-5-max-gguf",
            arch: ArchKind::Supported("deepseekv4"),
            quant: Some("Q4_K_M"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen5-ultra",
            canonical_model: "zen5-ultra",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-5-ultra-gguf",
            arch: ArchKind::Supported("deepseekv4"),
            quant: Some("Q4_K_M"),
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen5-omni",
            canonical_model: "zen5-omni",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen5-omni",
            arch: ArchKind::SupportedVision("qwen3-omni"),
            quant: None,
            modality: Modality::Vision,
        },
        ZenSku {
            sku: "zen5-embedding-0.6B",
            canonical_model: "zen5-embedding-0.6B",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-embedding-0.6B-GGUF",
            arch: ArchKind::Supported("qwen3"),
            quant: None,
            modality: Modality::Embedding,
        },
        ZenSku {
            sku: "zen5-embedding-4B",
            canonical_model: "zen5-embedding-4B",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-embedding-4B",
            arch: ArchKind::Supported("qwen3"),
            quant: None,
            modality: Modality::Embedding,
        },
        ZenSku {
            sku: "zen5-embedding-8B",
            canonical_model: "zen5-embedding-8B",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-embedding-8B-GGUF",
            arch: ArchKind::Supported("qwen3"),
            quant: None,
            modality: Modality::Embedding,
        },
        // ---- Zen 4 ladder (Historic full lineup — all backbones native!) ---
        ZenSku {
            sku: "zen4-mini",
            canonical_model: "zen4-mini",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen4-mini",
            arch: ArchKind::Supported("qwen3"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen4",
            canonical_model: "zen4",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen4",
            arch: ArchKind::Supported("qwen3"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen4.1",
            canonical_model: "zen4.1",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen4.1",
            arch: ArchKind::Supported("qwen3moe"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen4-pro",
            canonical_model: "zen4-pro",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen4-pro",
            arch: ArchKind::Supported("qwen3"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen4-max",
            canonical_model: "zen4-max",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen4-max",
            arch: ArchKind::Supported("qwen3moe"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen4-pro-max",
            canonical_model: "zen4-pro-max",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen4-pro-max",
            arch: ArchKind::Supported("qwen3next"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen4-coder-flash",
            canonical_model: "zen4-coder-flash",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen4-coder-flash",
            arch: ArchKind::Supported("glm4moelite"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen4-coder",
            canonical_model: "zen4-coder",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen4-coder",
            arch: ArchKind::Supported("qwen3next"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen4-coder-pro",
            canonical_model: "zen4-coder-pro",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen4-coder-pro",
            arch: ArchKind::Supported("qwen3moe"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen4-thinking",
            canonical_model: "zen4-thinking",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen4-thinking",
            arch: ArchKind::Supported("qwen3moe"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen4-ultra",
            canonical_model: "zen4-ultra",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen4-ultra",
            arch: ArchKind::Supported("deepseekv3"),
            quant: None,
            modality: Modality::Text,
        },
        // ---- Zen 3 family (multimodal, audio ASR/TTS/music, specialty) -----
        ZenSku {
            sku: "zen3",
            canonical_model: "zen3",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen3",
            arch: ArchKind::Supported("qwen3"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen3-eco",
            canonical_model: "zen3-eco",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen3-eco",
            arch: ArchKind::Supported("qwen3"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen3-coder",
            canonical_model: "zen3-coder",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen3-coder",
            arch: ArchKind::Supported("qwen3moe"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen3-scribe",
            canonical_model: "zen3-scribe",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-scribe",
            arch: ArchKind::Supported("qwen3"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen3-translator",
            canonical_model: "zen3-translator",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-translator",
            arch: ArchKind::Supported("qwen3"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen3-omni",
            canonical_model: "zen3-omni",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-omni",
            arch: ArchKind::SupportedVision("qwen3-omni"),
            quant: None,
            modality: Modality::Vision,
        },
        ZenSku {
            sku: "zen3-vl",
            canonical_model: "zen3-vl",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen3-vl",
            arch: ArchKind::SupportedVision("qwen3-vl"),
            quant: None,
            modality: Modality::Vision,
        },
        ZenSku {
            sku: "zen3-vl-2B",
            canonical_model: "zen3-vl-2B",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-vl-2b",
            arch: ArchKind::SupportedVision("qwen3-vl"),
            quant: None,
            modality: Modality::Vision,
        },
        ZenSku {
            sku: "zen3-vl-8B",
            canonical_model: "zen3-vl-8B",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-vl-8b-instruct",
            arch: ArchKind::SupportedVision("qwen3-vl"),
            quant: None,
            modality: Modality::Vision,
        },
        ZenSku {
            sku: "zen3-vl-32B",
            canonical_model: "zen3-vl-32B",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-vl-30b-instruct",
            arch: ArchKind::SupportedVision("qwen3-vl"),
            quant: None,
            modality: Modality::Vision,
        },
        ZenSku {
            sku: "zen3-vl-235B-A22B",
            canonical_model: "zen3-vl-235B-A22B",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-vl-235b-a22b",
            arch: ArchKind::SupportedVision("qwen3-vl"),
            quant: None,
            modality: Modality::Vision,
        },
        ZenSku {
            sku: "zen3-nano",
            canonical_model: "zen3-nano",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-nano-0.6b",
            arch: ArchKind::Supported("llama"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen3-guard",
            canonical_model: "zen3-guard",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-guard",
            arch: ArchKind::Supported("mixtral"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen3-asr",
            canonical_model: "zen3-asr",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-asr-1.7b",
            arch: ArchKind::SupportedAudio("qwen3-asr"),
            quant: None,
            modality: Modality::Audio,
        },
        ZenSku {
            sku: "zen3-asr-0.6B",
            canonical_model: "zen3-asr-0.6B",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-asr-0.6b",
            arch: ArchKind::SupportedAudio("qwen3-asr"),
            quant: None,
            modality: Modality::Audio,
        },
        ZenSku {
            sku: "zen3-asr-aligner",
            canonical_model: "zen3-asr-aligner",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-asr-aligner-0.6b",
            arch: ArchKind::SupportedAudio("qwen3-asr"),
            quant: None,
            modality: Modality::Audio,
        },
        // Zen 3 TTS: `speech_models/qwen3_tts` (`SpeechLoaderType::Qwen3Tts`) is natively in tree.
        ZenSku {
            sku: "zen3-tts",
            canonical_model: "zen3-tts",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-tts-1.7b",
            arch: ArchKind::SupportedAudio("qwen3-tts"),
            quant: None,
            modality: Modality::Audio,
        },
        ZenSku {
            sku: "zen3-tts-0.6B",
            canonical_model: "zen3-tts-0.6B",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-tts-0.6b",
            arch: ArchKind::SupportedAudio("qwen3-tts"),
            quant: None,
            modality: Modality::Audio,
        },
        ZenSku {
            sku: "zen3-tts-voice-design",
            canonical_model: "zen3-tts-voice-design",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-tts-voicedesign-1.7b",
            arch: ArchKind::SupportedAudio("qwen3-tts"),
            quant: None,
            modality: Modality::Audio,
        },
        ZenSku {
            sku: "zen3-tts-custom-voice",
            canonical_model: "zen3-tts-custom-voice",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-tts-customvoice-1.7b",
            arch: ArchKind::SupportedAudio("qwen3-tts"),
            quant: None,
            modality: Modality::Audio,
        },
        ZenSku {
            sku: "zen-musician",
            canonical_model: "zen-musician",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-musician",
            arch: ArchKind::SupportedAudio("ace_step"),
            quant: None,
            modality: Modality::Audio,
        },
        ZenSku {
            sku: "zen3-embedding",
            canonical_model: "zen3-embedding",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-embedding",
            arch: ArchKind::Supported("qwen3"),
            quant: None,
            modality: Modality::Embedding,
        },
        ZenSku {
            sku: "zen3-reranker",
            canonical_model: "zen3-reranker",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-reranker-4B",
            arch: ArchKind::Supported("qwen3"),
            quant: None,
            modality: Modality::Embedding,
        },
        // ---- Zen 2 family (Historic Qwen2.5 / Qwen2.5-VL generation) -------
        ZenSku {
            sku: "zen2-nano",
            canonical_model: "zen2-nano",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen2-nano",
            arch: ArchKind::Supported("qwen2"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen2-mini",
            canonical_model: "zen2-mini",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen2-mini",
            arch: ArchKind::Supported("qwen2"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen2",
            canonical_model: "zen2",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen2",
            arch: ArchKind::Supported("qwen2"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen2-pro",
            canonical_model: "zen2-pro",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen2-pro",
            arch: ArchKind::Supported("qwen2"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen2-coder",
            canonical_model: "zen2-coder",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen2-coder",
            arch: ArchKind::Supported("qwen2"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen2-vl",
            canonical_model: "zen2-vl",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen2-vl",
            arch: ArchKind::SupportedVision("qwen2_5vl"),
            quant: None,
            modality: Modality::Vision,
        },
        // ---- Zen 1 & Foundation family (Historic Qwen2 / Qwen2-VL lineup) --
        ZenSku {
            sku: "zen1",
            canonical_model: "zen1",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-eco-4b-instruct",
            arch: ArchKind::Supported("qwen2"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen1-nano",
            canonical_model: "zen1-nano",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-nano-0.6b-instruct",
            arch: ArchKind::Supported("qwen2"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen-nano",
            canonical_model: "zen-nano",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-nano-0.6b",
            arch: ArchKind::Supported("qwen2"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen1-eco",
            canonical_model: "zen1-eco",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-eco-4b-instruct",
            arch: ArchKind::Supported("qwen2"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen-eco",
            canonical_model: "zen-eco",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-eco-4b-instruct",
            arch: ArchKind::Supported("qwen2"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen-pro",
            canonical_model: "zen-pro",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-pro",
            arch: ArchKind::Supported("qwen2"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen1-coder",
            canonical_model: "zen1-coder",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-coder-480b-instruct",
            arch: ArchKind::Supported("qwen3moe"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen-coder",
            canonical_model: "zen-coder",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-coder",
            arch: ArchKind::Supported("qwen3moe"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen-coder-flash",
            canonical_model: "zen-coder-flash",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-coder-flash",
            arch: ArchKind::Supported("glm4moelite"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen1-next",
            canonical_model: "zen1-next",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-next-80b-instruct",
            arch: ArchKind::Supported("qwen3next"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen-next",
            canonical_model: "zen-next",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-next",
            arch: ArchKind::Supported("qwen3next"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen1-max",
            canonical_model: "zen1-max",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-max",
            arch: ArchKind::Supported("deepseekv3"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen-max",
            canonical_model: "zen-max",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-max",
            arch: ArchKind::Supported("deepseekv3"),
            quant: None,
            modality: Modality::Text,
        },
        ZenSku {
            sku: "zen1-vl",
            canonical_model: "zen1-vl",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-vl-4b-instruct",
            arch: ArchKind::SupportedVision("qwen2vl"),
            quant: None,
            modality: Modality::Vision,
        },
        ZenSku {
            sku: "zen-reranker",
            canonical_model: "zen-reranker",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-reranker-8B",
            arch: ArchKind::Supported("qwen3"),
            quant: None,
            modality: Modality::Embedding,
        },
        ZenSku {
            sku: "zen-embedding-0.6B",
            canonical_model: "zen-embedding-0.6B",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-embedding-0.6B",
            arch: ArchKind::Supported("qwen3"),
            quant: None,
            modality: Modality::Embedding,
        },
        ZenSku {
            sku: "zen-embedding-4B",
            canonical_model: "zen-embedding-4B",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-embedding-4B",
            arch: ArchKind::Supported("qwen3"),
            quant: None,
            modality: Modality::Embedding,
        },
        ZenSku {
            sku: "zen-embedding-8B",
            canonical_model: "zen-embedding-8B",
            representations: &["gguf"],
            activation: ActivationStatus::Active,
            hf_repo: "zenlm/zen-embedding-8B",
            arch: ArchKind::Supported("qwen3"),
            quant: None,
            modality: Modality::Embedding,
        },
    ]
}

/// SKU -> entry index. Built on first lookup.
fn index() -> &'static HashMap<&'static str, usize> {
    static IDX: OnceLock<HashMap<&'static str, usize>> = OnceLock::new();
    IDX.get_or_init(|| {
        zen_sku_table()
            .iter()
            .enumerate()
            .map(|(i, e)| (e.sku, i))
            .collect()
    })
}

/// Look up an SKU. Case-sensitive — the canonical case matches `zenCatalog`.
pub fn lookup(sku: &str) -> Option<&'static ZenSku> {
    index().get(sku).map(|&i| &zen_sku_table()[i])
}

/// Iterate every registered SKU.
pub fn all() -> &'static [ZenSku] {
    zen_sku_table()
}

/// Iterate only SKUs cleared for automatic production routing (`ActivationStatus::Active`).
pub fn production_routable() -> impl Iterator<Item = &'static ZenSku> {
    zen_sku_table()
        .iter()
        .filter(|entry| entry.is_production_routable())
}

/// Return all registered SKU entries (canonical and format-suffixed) belonging to `canonical_model`.
pub fn representations_for(canonical_model: &str) -> Vec<&'static ZenSku> {
    zen_sku_table()
        .iter()
        .filter(|entry| entry.canonical_model == canonical_model)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skus_are_unique() {
        let table = zen_sku_table();
        let mut seen = std::collections::HashSet::new();
        for e in table {
            assert!(seen.insert(e.sku), "duplicate SKU `{}`", e.sku);
        }
    }

    #[test]
    fn all_zen_generations_1_through_7_resolve_and_are_supported() {
        for sku in [
            // Zen 1 & foundation
            "zen1",
            "zen1-nano",
            "zen-nano",
            "zen-eco",
            "zen-coder",
            "zen-next",
            "zen-max",
            "zen1-vl",
            // Zen 2
            "zen2",
            "zen2-mini",
            "zen2-pro",
            "zen2-coder",
            "zen2-vl",
            // Zen 3
            "zen3",
            "zen3-vl",
            "zen3-omni",
            "zen3-asr",
            "zen3-tts",
            "zen3-nano",
            "zen3-guard",
            "zen-musician",
            // Zen 4
            "zen4-mini",
            "zen4",
            "zen4-pro",
            "zen4-max",
            "zen4-pro-max",
            "zen4-coder-flash",
            "zen4-coder",
            "zen4-ultra",
            // Zen 5
            "zen5-flash",
            "zen5-mini",
            "zen5",
            "zen5-coder",
            "zen5-pro",
            "zen5-max",
            "zen5-ultra",
            "zen5-omni",
            "zen5-embedding-8B",
            // Zen 6
            "zen6",
            "zen6-coder",
            "zen6-nano",
            "zen6-flash",
            // Zen 7 canonical + format aliases
            "zen7",
            "zen7-35b-a3b",
            "zen7-gguf",
            "zen7-nvfp4",
            "zen7-fp8",
            "zen7-coder",
            "zen7-coder-gguf",
            "zen7-coder-nvfp4",
            "zen7-coder-fp8",
            "zen7-cyber",
            "zen7-cyber-gguf",
            "zen7-cyber-nvfp4",
            "zen7-cyber-fp8",
            "zen7-mini",
            "zen7-mini-35b-a3b",
            "zen7-mini-pq2",
            "zen7-mini-ptq1",
            "zen7-mini-mixed",
            "zen7-mini-nvfp4",
            "zen7-science",
        ] {
            let entry = lookup(sku).unwrap_or_else(|| panic!("missing SKU `{sku}`"));
            assert!(
                entry.arch.is_supported(),
                "SKU `{sku}` should be natively supported, got {:?}",
                entry.arch
            );
        }
    }

    #[test]
    fn zen7_separates_identity_from_format_and_enforces_activation_gates() {
        // Working standard Zen 7 baseline remains active.
        for sku in ["zen7", "zen7-35b-a3b", "zen7-gguf"] {
            let entry = lookup(sku).unwrap();
            assert_eq!(entry.canonical_model, "zen7");
            assert!(entry.is_production_routable(), "sku={sku}");
            assert!(!entry.is_restricted(), "sku={sku}");
        }

        // Candidate representations must not be auto-routed production traffic.
        for (sku, canonical) in [
            ("zen7-nvfp4", "zen7"),
            ("zen7-fp8", "zen7"),
            ("zen7-coder", "zen7-coder"),
            ("zen7-coder-nvfp4", "zen7-coder"),
            ("zen7-mini", "zen7-mini"),
            ("zen7-mini-pq2", "zen7-mini"),
            ("zen7-mini-ptq1", "zen7-mini"),
            ("zen7-mini-mixed", "zen7-mini"),
            ("zen7-mini-nvfp4", "zen7-mini"),
            ("zen7-science", "zen7-science"),
        ] {
            let entry = lookup(sku).unwrap_or_else(|| panic!("missing `{sku}`"));
            assert_eq!(entry.canonical_model, canonical, "sku={sku}");
            assert_eq!(entry.activation, ActivationStatus::Candidate, "sku={sku}");
            assert!(!entry.is_production_routable(), "sku={sku}");
        }

        // Zen 7 Mini primary canonical representations are genuinely compressed formats.
        let mini = lookup("zen7-mini").unwrap();
        assert_eq!(mini.representations, &["pq2", "ptq1", "mixed-precision"]);

        // Zen 7 Cyber stays Restricted across EVERY representation.
        let cyber_reps = representations_for("zen7-cyber");
        assert!(cyber_reps.len() >= 4);
        for entry in cyber_reps {
            assert_eq!(entry.activation, ActivationStatus::Restricted);
            assert!(entry.is_restricted());
            assert!(!entry.is_production_routable());
        }

        // production_routable() never includes Restricted or Candidate entries.
        for entry in production_routable() {
            assert_eq!(entry.activation, ActivationStatus::Active);
            assert_ne!(entry.canonical_model, "zen7-cyber");
            assert_ne!(entry.canonical_model, "zen7-mini");
        }
    }

    #[test]
    fn deepseek_v4_and_qwen3_tts_are_natively_supported() {
        let pro = lookup("zen5-pro").unwrap();
        assert!(pro.arch.is_supported());
        assert_eq!(pro.arch, ArchKind::Supported("deepseekv4"));
        let max = lookup("zen5-max").unwrap();
        assert!(max.arch.is_supported());
        assert_eq!(max.arch, ArchKind::Supported("deepseekv4"));
        let tts = lookup("zen3-tts").unwrap();
        assert!(tts.arch.is_supported());
        assert_eq!(tts.arch, ArchKind::SupportedAudio("qwen3-tts"));
        let omni = lookup("zen3-omni").unwrap();
        assert!(omni.arch.is_supported());
        assert_eq!(omni.arch, ArchKind::SupportedVision("qwen3-omni"));
        let z7 = lookup("zen7").unwrap();
        assert!(z7.arch.is_supported());
        assert_eq!(z7.arch, ArchKind::Supported("zen7"));
    }

    #[test]
    fn ported_multimodal_and_asr_are_supported() {
        let vl = lookup("zen3-vl").unwrap();
        assert!(vl.arch.is_supported());
        assert_eq!(vl.arch, ArchKind::SupportedVision("qwen3-vl"));
        let asr = lookup("zen3-asr").unwrap();
        assert!(asr.arch.is_supported());
        assert_eq!(asr.arch, ArchKind::SupportedAudio("qwen3-asr"));
    }

    #[test]
    fn supported_arch_names_match_loaders() {
        for e in all() {
            match &e.arch {
                // Text loaders: NormalLoaderType names.
                ArchKind::Supported(name) => match *name {
                    "qwen2" | "qwen3" | "qwen3moe" | "qwen3next" | "deepseekv3" | "deepseekv4"
                    | "glm4moelite" | "glm4moe" | "llama" | "mixtral" | "gpt_oss" | "zen6"
                    | "zen7" => {}
                    other => panic!(
                        "SKU `{}` uses text arch `{}` not in NormalLoaderType",
                        e.sku, other
                    ),
                },
                // Multimodal loaders: MultimodalLoaderType arch names.
                ArchKind::SupportedVision(name) => assert!(
                    matches!(
                        *name,
                        "qwen2vl"
                            | "qwen2_5vl"
                            | "qwen3-vl"
                            | "qwen3-omni"
                            | "qwen3_5"
                            | "qwen3_5moe"
                    ),
                    "SKU `{}` uses unexpected vision arch `{}`",
                    e.sku,
                    name
                ),
                // Audio loaders (ASR / TTS / Music).
                ArchKind::SupportedAudio(name) => assert!(
                    matches!(*name, "qwen3-asr" | "qwen3-tts" | "ace_step"),
                    "SKU `{}` uses unexpected audio arch `{}`",
                    e.sku,
                    name
                ),
                ArchKind::Unsupported(_) => {}
            }
        }
    }
}
