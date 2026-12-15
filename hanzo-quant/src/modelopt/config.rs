//! The quantization recipe a ModelOpt checkpoint declares, in `hf_quant_config.json` and in
//! `config.json`'s `quantization_config`.

use serde_json::{json, Map, Value};

/// `(config.json quantization_config, hf_quant_config.json)` for a hybrid MoE of `layer_types`
/// (`full_attention` | `linear_attention`) whose PLE n-gram table lives in layer `ple_layer`.
pub fn quant_configs(layer_types: &[String], ple_layer: usize, version: &str) -> (Value, Value) {
    let p = "model.language_model";
    let experts: Vec<String> = (0..layer_types.len())
        .map(|l| format!("{p}.layers.{l}.mlp.experts"))
        .collect();
    let table = format!("{p}.layers.{ple_layer}.ple.ple_embedding.ngram_embedding");

    let mut layers = Map::new();
    for e in &experts {
        layers.insert(e.clone(), json!({"quant_algo": "NVFP4", "group_size": 16}));
    }
    layers.insert(table.clone(), json!({"quant_algo": "FP8"}));

    let mut ignore: Vec<String> = [
        "lm_head",
        "model.language_model.embed_tokens",
        "model.language_model.hyper_connection_mixer*",
    ]
    .map(String::from)
    .into();
    for (l, t) in layer_types.iter().enumerate() {
        let b = format!("{p}.layers.{l}");
        ignore.push(format!("{b}.attn_hyper_connection*"));
        ignore.push(format!("{b}.mlp.gate"));
        ignore.push(format!("{b}.mlp.shared_expert*"));
        ignore.push(format!("{b}.mlp.shared_expert_gate"));
        ignore.push(format!("{b}.mlp_hyper_connection*"));
        ignore.push(if t == "full_attention" {
            format!("{b}.self_attn*")
        } else {
            format!("{b}.linear_attn*")
        });
        if l == ple_layer {
            for x in ["conv1d", "key_proj", "value_proj"] {
                ignore.push(format!("{b}.ple.{x}"));
            }
        }
    }
    ignore.push("model.visual*".into());
    ignore.push("mtp*".into());
    ignore.sort();

    let mut targets = experts.clone();
    targets.sort();
    let groups = json!({
        "group_0": {
            "input_activations": {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16},
            "weights": {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16},
            "targets": targets,
        },
        "group_1": {
            "input_activations": {"dynamic": false, "num_bits": 8, "type": "float"},
            "weights": {"dynamic": false, "num_bits": 8, "type": "float"},
            "targets": [table],
        },
    });
    let producer = json!({"name": "hanzo-quant", "version": version});
    let config = json!({
        "config_groups": groups,
        "quantized_layers": layers,
        "ignore": ignore,
        "quant_algo": "MIXED_PRECISION",
        "producer": producer,
        "quant_method": "modelopt",
    });
    let hf = json!({
        "producer": producer,
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": null,
            "quantized_layers": layers,
            "exclude_modules": ignore,
        },
    });
    (config, hf)
}
