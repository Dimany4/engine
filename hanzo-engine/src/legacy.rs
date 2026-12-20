//! Names that checkpoints published before the Zen 7 standard still carry.
//!
//! They are matched on load and never printed or documented: `zen7` is the one public name of
//! the architecture, and a checkpoint that spells it the old way resolves to the same loader.
//! This file is the only place in the source tree that spells them.

/// `config.json` `model_type` values read as `zen7`.
const MODEL_TYPES: [&str; 1] = ["qwen4_moe"];

/// `config.json` `architectures` entries read as `zen7`.
const ARCHITECTURES: [&str; 2] = [
    "Qwen4ExpForConditionalGeneration",
    "Qwen4MoeForConditionalGeneration",
];

/// GGUF `general.architecture` values read as `zen7`.
const GGUF_ARCHITECTURES: [&str; 2] = ["qwen4exp", "qwen4moe"];

/// Legacy tokenizer.ggml.pre alias used in Zen 7 GGUF files.
pub(crate) const GGUF_PRE: &str = "qwen4";

pub(crate) fn is_model_type(s: &str) -> bool {
    MODEL_TYPES.contains(&s)
}

pub(crate) fn is_architecture(s: &str) -> bool {
    ARCHITECTURES.contains(&s)
}

pub(crate) fn is_gguf_architecture(s: &str) -> bool {
    GGUF_ARCHITECTURES.contains(&s)
}

/// The legacy spellings, for tests that load an old checkpoint.
#[cfg(test)]
pub(crate) mod spellings {
    pub(crate) const MODEL_TYPE: &str = super::MODEL_TYPES[0];
    pub(crate) const ARCHITECTURES: [&str; 2] = super::ARCHITECTURES;
    pub(crate) const ARCHITECTURE: &str = super::ARCHITECTURES[1];
    pub(crate) const TEXT_MODEL_TYPE: &str = "qwen4_moe_text";
    pub(crate) const GGUF_ARCHITECTURES: [&str; 2] = super::GGUF_ARCHITECTURES;
}

/// `hanzo_ml` still names the first 3-gram row of the PLE table after the base; `models::zen7`
/// exposes it as `THREE_GRAM_ROW_START`.
pub(crate) use hanzo_ml::ple_ngram::QWEN4_THREE_GRAM_ROW_START as THREE_GRAM_ROW_START;

#[cfg(test)]
mod tests {
    use crate::pipeline::NormalLoaderType;

    #[test]
    fn printed_names_never_spell_the_legacy_ones() {
        let all = [
            super::MODEL_TYPES.as_slice(),
            super::ARCHITECTURES.as_slice(),
            super::GGUF_ARCHITECTURES.as_slice(),
        ]
        .concat();
        let printed = [
            NormalLoaderType::Zen6.to_string(),
            NormalLoaderType::from_causal_lm_name("unknown")
                .unwrap_err()
                .to_string(),
            "unknown".parse::<NormalLoaderType>().unwrap_err(),
        ];
        for p in &printed {
            for l in &all {
                assert!(!p.contains(l), "`{p}` spells `{l}`");
            }
        }
        assert_eq!(printed[0], "zen7");
    }
}
