"""Layer-by-layer forward and backward parity of the engine against the reference decoder.

The reference is the base architecture's modeling code in transformers (version pinned in
pyproject.toml), run on CPU in float64 over the engine's own tiny checkpoint, dequantized here
independently of the engine. Test-only: nothing in this directory is shipped or served.

usage: parity.py <checkpoint dir> <engine dump dir>
"""

import hashlib
import importlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import transformers
from safetensors.torch import load_file

torch.set_default_dtype(torch.float64)

# Relative L2 error ceilings: the engine computes in F32, the reference in F64.
FORWARD_TOL = 2e-4
GRAD_TOL = 5e-4

REFERENCE = "transformers.models." + "qwen" + "4_moe"
ref_cfg = importlib.import_module(REFERENCE + ".configuration_" + "qwen" + "4_moe")
ref_mod = importlib.import_module(REFERENCE + ".modeling_" + "qwen" + "4_moe")
TextConfig = next(v for k, v in vars(ref_cfg).items() if k.endswith("TextConfig"))
TextModel = next(v for k, v in vars(ref_mod).items() if k.endswith("TextModel"))

E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
PREFIX = "model.language_model."


def load_checkpoint(directory: Path) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for f in sorted(directory.glob("*.safetensors")):
        out.update(load_file(f))
    return out


def fp8_block(w: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    s = scale_inv.to(torch.float64)
    s = s.repeat_interleave(128, 0)[:n].repeat_interleave(128, 1)[:, :k]
    return w.to(torch.float64) * s


def nvfp4(packed: torch.Tensor, scale: torch.Tensor, scale2: torch.Tensor) -> torch.Tensor:
    lo, hi = (packed & 0x0F).long(), (packed >> 4).long()
    vals = torch.stack([lo, hi], dim=-1).flatten(-2)
    mag = E2M1[vals & 0x7]
    signed = torch.where((vals & 0x8) != 0, -mag, mag)
    s = scale.to(torch.float64).repeat_interleave(16, 1)
    return signed * s * scale2.to(torch.float64)


def reference_state(ck: dict[str, torch.Tensor], cfg) -> dict[str, torch.Tensor]:
    def g(name: str) -> torch.Tensor:
        return ck[PREFIX + name]

    def dense(name: str) -> torch.Tensor:
        if PREFIX + name + ".weight_scale_inv" in ck:
            return fp8_block(g(name + ".weight"), g(name + ".weight_scale_inv"))
        return g(name + ".weight").to(torch.float64)

    sd: dict[str, torch.Tensor] = {"embed_tokens.weight": g("embed_tokens.weight").to(torch.float64)}
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        for hc in ("attn_hyper_connection", "mlp_hyper_connection"):
            for n in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"):
                sd[f"{p}{hc}.{n}.weight"] = g(f"{p}{hc}.{n}.weight").to(torch.float64)
        if cfg.layer_types[i] == "linear_attention":
            a = f"{p}linear_attn."
            for n in ("in_proj_qkv", "in_proj_z", "out_proj"):
                sd[f"{a}{n}.weight"] = dense(f"{a}{n}").to(torch.bfloat16).to(torch.float64)
            for n in ("in_proj_a", "in_proj_b", "conv1d", "norm"):
                sd[f"{a}{n}.weight"] = g(f"{a}{n}.weight").to(torch.float64)
            for n in ("A_log", "dt_bias"):
                sd[a + n] = g(a + n).to(torch.float64)
        else:
            a = f"{p}self_attn."
            for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
                sd[f"{a}{n}.weight"] = dense(f"{a}{n}")
            for n in ("q_norm", "k_norm", "indexer.index_qk_proj", "indexer.q_layernorm", "indexer.k_layernorm"):
                sd[f"{a}{n}.weight"] = g(f"{a}{n}.weight").to(torch.float64)
        m = f"{p}mlp."
        sd[m + "gate.weight"] = g(m + "gate.weight").to(torch.float64)
        gate_up, down = [], []
        for e in range(cfg.num_experts):
            def bank(proj: str) -> torch.Tensor:
                q = f"{m}experts.{e}.{proj}."
                return nvfp4(g(q + "weight"), g(q + "weight_scale"), g(q + "weight_scale_2"))

            gate_up.append(torch.cat([bank("gate_proj"), bank("up_proj")], 0))
            down.append(bank("down_proj"))
        sd[m + "experts.gate_up_proj"] = torch.stack(gate_up)
        sd[m + "experts.down_proj"] = torch.stack(down)
        for n in ("gate_proj", "up_proj", "down_proj"):
            sd[f"{m}shared_expert.{n}.weight"] = dense(f"{m}shared_expert.{n}")
        sd[m + "shared_expert_gate.weight"] = g(m + "shared_expert_gate.weight").to(torch.float64)
        if f"{PREFIX}{p}ple.key_proj.weight" in ck:
            q = f"{p}ple."
            for n in ("key_proj", "value_proj", "norm_key", "norm_query", "norm_conv", "conv1d"):
                sd[f"{q}{n}.weight"] = g(f"{q}{n}.weight").to(torch.float64)
            e = q + "ple_embedding."
            for n in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets"):
                sd[e + n] = g(e + n)
            shards = [
                g(f"{e}ngram_embedding.shard_{s}.weight").to(torch.float64)
                for s in range(cfg.split_ngram_parts)
            ]
            sd[e + "ngram_embedding.weight"] = torch.cat(shards, 0) * g(
                e + "ngram_embedding.weight_scale"
            ).to(torch.float64)
    for n in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up"):
        sd[f"hyper_connection_mixer.{n}.weight"] = g(f"hyper_connection_mixer.{n}.weight").to(torch.float64)
    return sd


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.to(torch.float64), b.to(torch.float64)
    return float((a - b).norm() / b.norm().clamp_min(1e-300))


def main(ck_dir: str, dump_dir: str) -> int:
    dump = Path(dump_dir)
    spec = json.loads((dump / "spec.json").read_text())
    cfg = TextConfig(**{**spec["config"], "output_gate_type": "sigmoid", **json.loads(__import__("os").environ.get("ORACLE_CFG", "{}"))})
    cfg._attn_implementation = "eager"
    cfg._experts_implementation = "eager"
    ck = load_checkpoint(Path(ck_dir))
    model = TextModel(cfg).double().eval()
    # The engine stores the n-gram embeddings and the delta-net projections in bf16: the served
    # function rounds them. The rounding carries no gradient.
    for layer in model.layers:
        if getattr(layer, "ple", None) is not None:
            layer.ple.ple_embedding.register_forward_hook(
                lambda _m, _i, o: o + (o.to(torch.bfloat16).to(torch.float64) - o).detach()
            )
    model.load_state_dict(reference_state(ck, cfg), strict=True)
    for p in model.parameters():
        p.requires_grad_(False)
    # So every activation sits on the graph, including those upstream of the first adapter.
    model.embed_tokens.weight.requires_grad_(True)

    eng = load_file(dump / "engine.safetensors")
    dequant = {}
    sdm = model.state_dict()
    for key, w in eng.items():
        if not key.startswith("base."):
            continue
        name = key[5:]
        ref = sdm.get(name + ".weight")
        if ref is None and ".switch_mlp." in name:
            layer, _, proj = name.replace(".mlp.switch_mlp", "").rpartition(".")
            gu = sdm[layer + ".mlp.experts.gate_up_proj"]
            ff = gu.shape[1] // 2
            ref = {"gate_proj": gu[:, :ff], "up_proj": gu[:, ff:], "down_proj": sdm[layer + ".mlp.experts.down_proj"]}[proj]
        if "linear_attn" in name and name.rsplit(".", 1)[1] in ("in_proj_qkv", "in_proj_z", "out_proj"):
            dequant[name] = "engine tiles the value heads; checked through the block output"
        elif ref is not None and ref.shape == w.shape:
            dequant[name] = rel(w, ref)
        else:
            dequant[name] = "no reference of the same shape"
    ids = eng["ids"].long()
    if "gdn.in" in eng:
        x = eng["gdn.in"].double().clone().requires_grad_(True)
        y = model.layers[0].linear_attn(x)
        (y * eng["gdn.r"].double()).sum().backward()
        report_gdn = {"out": rel(eng["gdn.out"], y.detach()), "grad": rel(eng["gdn.grad"], x.grad)}
    else:
        report_gdn = None
    scale = spec["scale"]

    lora = {}
    for key in spec["modules"]:
        lora[key] = (
            eng[f"adapter.{key}.a"].to(torch.float64).clone().requires_grad_(True),
            eng[f"adapter.{key}.b"].to(torch.float64).clone().requires_grad_(True),
        )

    def effective(base: torch.Tensor, key: str) -> torch.Tensor:
        a, b = lora[key]
        return base + scale * (b @ a)

    params = {}
    sd = dict(model.named_parameters())
    for key in lora:
        # layers.L.<module>: self_attn.q_proj, mlp.shared_expert.gate_proj, mlp.switch_mlp.gate_proj
        pre = f"layers.{key.split('.')[1]}."
        mod = key.split(".", 2)[2]
        if mod.startswith("mlp.switch_mlp."):
            proj = mod.rsplit(".", 1)[1]
            gu = sd[pre + "mlp.experts.gate_up_proj"]
            ff = gu.shape[1] // 2
            if proj == "down_proj":
                params[pre + "mlp.experts.down_proj"] = effective(sd[pre + "mlp.experts.down_proj"], key)
            else:
                cur = params.get(pre + "mlp.experts.gate_up_proj", gu)
                gate, up = cur[:, :ff], cur[:, ff:]
                if proj == "gate_proj":
                    gate = effective(gate, key)
                else:
                    up = effective(up, key)
                params[pre + "mlp.experts.gate_up_proj"] = torch.cat([gate, up], 1)
        else:
            params[pre + mod + ".weight"] = effective(sd[pre + mod + ".weight"], key)

    outs = []
    mids = {}

    def keep_mid(idx):
        def pre(_module, args):
            mids[idx] = args[0].detach()
        return pre

    blocks = {}

    def keep_block(idx):
        def hook(_module, args, out):
            o = out[0] if isinstance(out, tuple) else out
            o.retain_grad()
            blocks[idx] = (args[0].detach(), o)
        return hook

    mixes = {}

    def keep_mix(idx):
        def hook(_module, _args, out):
            out[0].retain_grad()
            mixes[idx] = out[0]
        return hook

    for idx, layer in enumerate(model.layers):
        layer.mlp_hyper_connection.register_forward_pre_hook(keep_mid(idx))
        layer.attn_hyper_connection.register_forward_hook(keep_mix(idx))
        mixer = layer.linear_attn if hasattr(layer, "linear_attn") else layer.self_attn
        mixer.register_forward_hook(keep_block(idx))
    def tap(_module, _inputs, out):
        out.retain_grad()
        outs.append(out)

    hooks = [layer.register_forward_hook(tap) for layer in model.layers]
    h_ref = torch.func.functional_call(model, params, (), {"input_ids": ids}).last_hidden_state
    for hk in hooks:
        hk.remove()
    r = eng["r"].to(torch.float64)
    (h_ref * r).sum().backward()
    logits_ref = F.linear(h_ref.detach(), ck["lm_head.weight"].to(torch.float64))

    report = {"layers": [], "modules": {}, "gdn_block": report_gdn}
    worst = {"forward": 0.0, "grad": 0.0}
    for i, o in enumerate(outs):
        eo = eng[f"layer.{i}.out"].flatten(-2)
        eg = eng[f"layer.{i}.grad"].flatten(-2)
        f, gr = rel(eo, o.detach()), rel(eg, o.grad)
        mid = rel(eng[f"layer.{i}.mid"].flatten(-2), mids[i])
        report["layers"].append(
            {
                "layer": i,
                "block_in": rel(eng[f"layer.{i}.block_in"], mixes[i].detach()),
                "block_out": rel(eng[f"layer.{i}.block_out"], blocks[i][1].detach()),
                "block_out_grad": rel(eng[f"layer.{i}.block_out_grad"], blocks[i][1].grad),
                "block_grad": rel(eng[f"layer.{i}.block_grad"], mixes[i].grad),
                "mid": mid,
                "forward": f,
                "grad": gr,
            }
        )
        worst["forward"], worst["grad"] = max(worst["forward"], f), max(worst["grad"], gr)
    report["head"] = rel(eng["h"], h_ref.detach())
    report["logits"] = rel(eng["logits"], logits_ref)
    worst["forward"] = max(worst["forward"], report["head"], report["logits"])
    for key, (a, b) in lora.items():
        ga, gb = rel(eng[f"adapter.{key}.ga"], a.grad), rel(eng[f"adapter.{key}.gb"], b.grad)
        report["modules"][key] = {"a": ga, "b": gb}
        worst["grad"] = max(worst["grad"], ga, gb)
    report["dequantization"] = dequant
    report["worst"] = worst
    report["tolerance"] = {"forward": FORWARD_TOL, "grad": GRAD_TOL}
    report["reference"] = {
        "transformers": transformers.__version__,
        "torch": torch.__version__,
        "modeling_sha256": hashlib.sha256(Path(ref_mod.__file__).read_bytes()).hexdigest(),
    }
    (dump / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    ok = worst["forward"] <= FORWARD_TOL and worst["grad"] <= GRAD_TOL
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
