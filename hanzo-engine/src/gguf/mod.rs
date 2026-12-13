mod chat_template;
mod content;
#[cfg(test)]
mod export_test;
mod gguf_tokenizer;
use strum::EnumString;

use anyhow::{Context, Result};
pub(crate) use chat_template::get_gguf_chat_template;
pub(crate) use content::Content;
pub(crate) use gguf_tokenizer::{convert_gguf_to_hf_tokenizer, GgufTokenizerConversion};
use std::str::FromStr;

pub const GGUF_MULTI_FILE_DELIMITER: &str = ";";

#[derive(Debug, EnumString, Clone, Copy, strum::Display)]
#[strum(serialize_all = "lowercase")]
pub enum GGUFArchitecture {
    Llama,
    Mpt,
    Gptneox,
    Gptj,
    Gpt2,
    Bloom,
    Falcon,
    Mamba,
    Rwkv,
    Phi2,
    Phi3,
    Gemma,
    Gemma2,
    #[strum(serialize = "minimax-m2")]
    MiniMaxM2,
    Starcoder2,
    #[strum(to_string = "qwen2", serialize = "zen1", serialize = "zen2")]
    Qwen2,
    #[strum(to_string = "qwen3", serialize = "zen3", serialize = "zen4")]
    Qwen3,
    #[strum(to_string = "qwen3moe", serialize = "zen4moe", serialize = "zen5")]
    Qwen3MoE,
    /// Qwen3-VL text backbone (dense 2/4/8/32B). Structurally identical to `Qwen3`
    /// (same `blk.*` tensor names, q/k-norm, GQA); the only VL-specific bits —
    /// interleaved-MRoPE and DeepStack vision injection — collapse to the plain
    /// Qwen3 path for text-only input (all mrope sections carry the same position
    /// when t==h==w, so the interleaved partition is a no-op). Reuses `QQwen3`.
    Qwen3Vl,
    /// Qwen3-VL MoE text backbone (30B-A3B, 235B-A22B). Same relationship to
    /// `Qwen3MoE` as `Qwen3Vl` is to `Qwen3`. Reuses `QQwen3MoE`.
    Qwen3VlMoE,
    /// Qwen3-Next (80B-A3B) hybrid: Gated-DeltaNet linear attention (3:1) + gated
    /// full attention + 512-expert sparse MoE. Own loader `quantized_qwen3_next`.
    #[strum(to_string = "qwen3next", serialize = "zen4next")]
    Qwen3Next,
    Qwen35,
    Qwen35MoE,
    /// zen7: Qwen3.5 blocks behind hyper-connections, plus a hashed n-gram memory. Files that
    /// spell the architecture `zen6` or the pre-standard way (`crate::legacy`) read as this
    /// variant, `Content` moves the file's keys under `zen6`, and nothing writes it back.
    #[strum(to_string = "zen6", serialize = "zen7")]
    Zen6,
    Mistral3,
    #[strum(serialize = "gpt-oss")]
    GptOss,
    Glm4Moe,
    /// GLM-5.2 (`glm-dsa`): DeepSeek-class split-MLA + 256-expert MoE + a DSA sparse-attention
    /// indexer. Loaded through the deepseek2 GGUF path (the indexer is a no-op for prompts within
    /// its top_k window, i.e. plain dense MLA).
    #[strum(serialize = "glm-dsa")]
    GlmDsa,
    Deepseek2,
    #[strum(to_string = "deepseek4", serialize = "zen5pro", serialize = "zen5max")]
    Deepseek4,
    /// The DeepSeek-V4 MTP draft-head GGUF (a separate file). Never loaded as a
    /// standalone model — opened only by the MTP speculative loader, which reads its
    /// `mtp.0.*` tensors directly.
    #[strum(serialize = "deepseek4_mtp_support")]
    Deepseek4MtpSupport,
}

// Wraps from_str() for some convenience:
// - Case-insensitive variant matching (TODO: is this desirable?)
// - Customized error until potential upstream support: https://github.com/Peternator7/strum/issues/332
impl GGUFArchitecture {
    pub fn from_value<T: AsRef<str> + std::fmt::Display>(value: T) -> Result<Self> {
        let lower = value.as_ref().to_ascii_lowercase();
        let lower = if crate::legacy::is_gguf_architecture(&lower) {
            "zen7".to_string()
        } else {
            lower
        };
        Self::from_str(&lower)
            .with_context(|| format!("Unknown GGUF architecture `{value}`"))
            .map_err(anyhow::Error::msg)
    }
}
