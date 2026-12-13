# Zen 7 published-checkpoint conversion

Plan only. Nothing here is applied to any published repository.

Published Zen 7 artifacts name the architecture `zen7`. Only attribution that a license
requires stays. Weights are untouched: tensor names (`model.language_model.*`, `model.visual.*`,
`mtp.*`) and every shard hash are unchanged, so the conversion edits config, tokenizer and
processor metadata and renames five code files. Provenance records (`models/manifests/`) keep
the true base id as it appears in its source repository.

## Config map (`config.json`)

| Key | Now | Published |
|---|---|---|
| `model_type` | `qwen4_moe` | `zen7` |
| `architectures` | `["Qwen4MoeForConditionalGeneration"]` | `["Zen7ForCausalLM"]` |
| `text_config.model_type` | `qwen4_moe_text` | `zen7_text` |
| `vision_config.model_type` | `qwen4_moe_vision` | `zen7_vision` |
| `zen7_release.architecture` | `Zen7ForConditionalGeneration` | `Zen7ForCausalLM` |
| `zen7_release.compatible_architecture` | `Qwen4MoeForConditionalGeneration` | removed |
| `zen_architecture`, `zen7_loop` | `zen7_loop_moe`, 3-pass block | removed until the loop is implemented and passes lane E; the engine reads neither key and `zen7_loop_weights.safetensors` is copied through unused |

Engine support today (`hanzo-engine/src/pipeline/loaders/normal_loaders.rs`):
`Zen7ForCausalLM` already resolves to the Zen6 loader. `model_type` is consulted only when
`architectures` is empty (`pipeline/auto.rs`), and that branch matches `qwen4_moe` and `zen6`,
not `zen7`. Before publishing, add `"zen7"` to that match so a config without `architectures`
still loads. GGUF already accepts `zen7` and `qwen4moe` as `general.architecture`
(`gguf/content.rs`).

Not renameable here: `Qwen2VLImageProcessorFast` and `Qwen3VLVideoProcessor` in
`preprocessor_config.json` and `video_preprocessor_config.json` are third-party `transformers`
class names. They go only if Zen 7 ships its own processor classes.

## Tokenizer, processor, code files

| File or key | Now | Published |
|---|---|---|
| `tokenizer_config.json` `tokenizer_class` | `Qwen4Tokenizer` | `Zen7Tokenizer` |
| `tokenizer_config.json` `auto_map` | `tokenization_qwen4.Qwen4Tokenizer` | `tokenization_zen7.Zen7Tokenizer` |
| `processor_config.json`, `preprocessor_config.json`, `video_preprocessor_config.json` | `processing_qwen4.Qwen4VLProcessor` | `processing_zen7.Zen7Processor` |
| `encoding_qwen4.py` | | `encoding_zen7.py` |
| `tokenization_qwen4.py` | | `tokenization_zen7.py` |
| `processing_qwen4.py` | | `processing_zen7.py` |
| `qwen4_detector.py` | | `zen7_detector.py` |
| `test_tokenization_qwen4.py`, `test_compat_tool_order.py` | | renamed to match |
| `chat_template.jinja` line 1 and the comment naming the encoder | `Qwen4` | `Zen7` |
| `README-tokenizer.md` | upstream tokenizer notes, 11 mentions | rewrite as Zen 7 tokenizer notes; keep the encoder protocol text |

The renamed Python files carry no copyright header today (checked: none contain "copyright" or
the licensor's name). Each renamed or edited file gets the modification notice below as its
first comment line, which is what Apache-2.0 section 4(b) asks for.

Acceptance, run on the converted directory before anything is published:

1. Weights: `zprov scan` on the converted directory yields shard hashes equal to the
   unconverted manifest, and `zprov diff` against it reports 0 different tensors.
2. Token ids: `encoding_zen7.py` and the old encoder produce identical ids on a fixed corpus
   covering tools, vision tokens and every special token.
3. Chat template and `tokenizer.json`: new hashes recorded in a `v2` manifest that points at the
   `v1` manifest it was converted from.
4. `hanzo-engine` loads the directory and serves one request on one GPU backend.

## Minimum attribution Apache-2.0 requires

Per Apache-2.0 section 4, for a modified redistribution:

1. A copy of the license: `LICENSE`, verbatim, in every repository and directory that ships
   weights. Keep the original text including its trailing copyright appendix; do not edit it.
2. A statement that the files were changed. Required once per distribution, not per file name.
3. Every copyright, patent, trademark and attribution notice found in the original source
   files. The original has none in its code files; its `LICENSE` is the only notice.
4. The original `NOTICE` text, if it has one. It has none, so no `NOTICE` is required.

Section 6 grants no trademark rights: a card may not imply endorsement by the licensor.

Card wording (the whole attribution paragraph; nothing else about lineage is required):

> License: Apache-2.0, see `LICENSE`. This release contains modifications made by Hanzo AI,
> Inc. and Zoo Labs Foundation to a work distributed under Apache-2.0. It is not endorsed by
> the original licensor.

Modification notice (first comment line of each edited or renamed code file):

> Modified by Hanzo AI, Inc. and Zoo Labs Foundation. Original distributed under Apache-2.0.

Other terms that follow a file, not the model: ModelOpt (Apache-2.0) is a tool, nothing from it
ships; calibration data is not redistributed, so its per-subset licenses attach to nothing in
the directory.
