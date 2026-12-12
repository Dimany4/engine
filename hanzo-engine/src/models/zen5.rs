//! Zen 5 Mixture of Diverse Experts (MoDE) model family module.
//!
//! Unifies the native `hanzo-engine` backbones serving the complete Zen 5 ladder:
//! - **Zen 5 Pro / Max / Ultra (`deepseek4` / `quantized_deepseek4` / `deepseek4_mtp`):**
//!   DeepSeek-V4 class MLA + sparse MoE frontier reasoning tiers.
//! - **Zen 5 / Zen 5 Mini / Zen 5 Coder (`qwen3moe` / `quantized_qwen3_moe`):**
//!   Sparse Qwen3-MoE general and coding tiers.
//! - **Zen 5 Flash & Embeddings (`qwen3` / `quantized_qwen3` / `qwen3_embedding`):**
//!   Dense fast chat and MRL embedding ladder (`0.6B`, `4B`, `8B`).
//! - **Zen 5 Nano (`qwen3-vl`):** Edge vision-language tiers (`0.8B`, `2B`, `4B`, `9B`).
//! - **Zen 5 Omni (`qwen3-omni`):** Omnimodal Thinker-Talker tier.

pub use crate::models::deepseek4::{
    DeepSeekV4 as Zen5FrontierModel, DeepSeekV4Config as Zen5FrontierConfig,
};
pub use crate::models::deepseek4_mtp::MtpHead as Zen5MtpHead;
pub use crate::models::quantized_deepseek4::ModelWeights as Zen5QuantizedFrontierWeights;
pub use crate::models::quantized_qwen3_moe::ModelWeights as Zen5QuantizedMoeWeights;

/// Complexity-aware tier within the Zen 5 ladder and its native `hanzo-engine` loader arch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Zen5Tier {
    Nano,
    Flash,
    Mini,
    General,
    Coder,
    Pro,
    Max,
    Ultra,
    Omni,
    Embedding,
}

impl Zen5Tier {
    /// Resolve any canonical Zen 5 SKU to its native tier.
    pub fn from_sku(sku: &str) -> Option<Self> {
        let lower = sku.trim().to_ascii_lowercase();
        let norm = lower
            .rsplit_once('/')
            .map_or(lower.as_str(), |(_, tail)| tail);
        match norm {
            s if s.starts_with("zen5-nano") || s.starts_with("zen-5-nano") => Some(Self::Nano),
            "zen5-flash" | "zen-5-flash" => Some(Self::Flash),
            "zen5-mini" | "zen-5-mini" => Some(Self::Mini),
            "zen5" | "zen-5" => Some(Self::General),
            "zen5-coder" | "zen-5-coder" => Some(Self::Coder),
            "zen5-pro" | "zen-5-pro" => Some(Self::Pro),
            "zen5-max" | "zen-5-max" => Some(Self::Max),
            "zen5-ultra" | "zen-5-ultra" => Some(Self::Ultra),
            "zen5-omni" | "zen-5-omni" => Some(Self::Omni),
            s if s.starts_with("zen5-embedding") || s.starts_with("zen-5-embedding") => {
                Some(Self::Embedding)
            }
            _ => None,
        }
    }

    /// Native `hanzo-engine` loader architecture name (`NormalLoaderType` / `MultimodalLoaderType`).
    pub const fn loader_arch(self) -> &'static str {
        match self {
            Self::Nano => "qwen3-vl",
            Self::Flash | Self::Embedding => "qwen3",
            Self::Mini | Self::General | Self::Coder => "qwen3moe",
            Self::Pro | Self::Max | Self::Ultra => "deepseekv4",
            Self::Omni => "qwen3-omni",
        }
    }

    /// True when this tier rides on the DeepSeek-V4 native frontier backbone.
    pub const fn uses_deepseek_v4(self) -> bool {
        matches!(self, Self::Pro | Self::Max | Self::Ultra)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zen5_tiers_resolve_to_native_engine_loaders() {
        assert_eq!(Zen5Tier::from_sku("zen5-pro"), Some(Zen5Tier::Pro));
        assert_eq!(Zen5Tier::Pro.loader_arch(), "deepseekv4");
        assert!(Zen5Tier::Pro.uses_deepseek_v4());
        assert_eq!(Zen5Tier::from_sku("zen5-max"), Some(Zen5Tier::Max));
        assert_eq!(Zen5Tier::Max.loader_arch(), "deepseekv4");
        assert_eq!(Zen5Tier::from_sku("zen5-ultra"), Some(Zen5Tier::Ultra));
        assert_eq!(Zen5Tier::from_sku("zen5"), Some(Zen5Tier::General));
        assert_eq!(Zen5Tier::General.loader_arch(), "qwen3moe");
        assert_eq!(Zen5Tier::from_sku("zen5-flash"), Some(Zen5Tier::Flash));
        assert_eq!(Zen5Tier::Flash.loader_arch(), "qwen3");
        assert_eq!(Zen5Tier::from_sku("zen5-nano-4B"), Some(Zen5Tier::Nano));
        assert_eq!(Zen5Tier::Nano.loader_arch(), "qwen3-vl");
        assert_eq!(Zen5Tier::from_sku("zen5-omni"), Some(Zen5Tier::Omni));
        assert_eq!(Zen5Tier::Omni.loader_arch(), "qwen3-omni");
    }
}
