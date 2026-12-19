//! Canonical Qwen3.5 / hybrid MoE building-block facade.
//!
//! Architecture organization across the Qwen3.5 -> Zen 6 / Zen 7 lineage:
//! - **GGUF + shared quantized hybrid blocks:** [`crate::models::quantized_qwen3_5_moe`] defines
//!   the shared building blocks (`FusedMoe`, `GatedFullAttention`, `QGatedDeltaNet`, `DenseMlp`,
//!   `MoeOrMlp`, `DeviceHadamard`, `LayerImpl`, `DecoderLayer`, `PropsGGUF`) and the text-only
//!   GGUF `ModelWeights` loader for `qwen35` / `qwen35moe`.
//! - **Multimodal (VL) Safetensors Qwen3.5:** [`crate::vision_models::qwen3_5`] (dense) and
//!   [`crate::vision_models::qwen3_5_moe`] (MoE) hold the native vision-language Safetensors
//!   models and delegate GDN recurrence + Hanzo DSL operators to [`crate::models::gdn`] and
//!   [`crate::models::zen_dsl`].
//! - **Zen 7 (including pre-standard `qwen4_moe` / `qwen4moe` / `qwen4exp` checkpoints):**
//!   resolved canonically through [`crate::legacy`] into [`crate::models::zen7`] /
//!   [`crate::models::quantized_zen6`], which is the unified Safetensors (BF16/FP8/NVFP4/AFQ/ISQ)
//!   and GGUF (PQ2_0/PTQ1_0/Q4K/Q8) runtime. There is intentionally no separate `qwen4_moe.rs`
//!   file so Qwen4-lineage checkpoints never fork Zen 7 optimizations.

#[allow(unused_imports)]
pub(crate) use crate::models::quantized_qwen3_5_moe::{
    gguf_qmm, text_mrope, verify_arch, Banks, DecoderLayer, DenseMlp, DeviceHadamard, FusedMoe,
    GatedFullAttention, Gemm, HadamardMeta, LayerImpl, ModelWeights, MoeOrMlp, PropsGGUF,
    QGatedDeltaNet, SpecRows,
};
#[allow(unused_imports)]
pub(crate) use crate::vision_models::qwen3_5_moe::Qwen3_5MoeModel;
