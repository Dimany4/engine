#!/usr/bin/env python3
"""Fuse per-expert Switch-LoRA adapters into a ModelOpt NVFP4 MoE checkpoint.

Dequantizes target routed-expert projections (`gate_proj`, `up_proj`, `down_proj`) to FP32 on
CUDA/CPU, adds `scale * (lora_b @ lora_a)`, and re-quantizes back to NVFP4 E2M1 + FP8 E4M3
block-16 scales while preserving the shared `weight_scale_2` invariant between `gate_proj` and
`up_proj` required by Blackwell SM120/SM121 CUTLASS fused MoE (`hanzo_quant::experts::nvfp4`).
Untouched safetensors shards are hardlinked to `--base` so zero extra disk is wasted.

    python3 scripts/fuse_nvfp4_switch_lora.py \
        --base /data/models/zen7-35b-a3b-nvfp4 \
        --adapter adapters.safetensors \
        --out /data/models/zen7-mini-35b-a3b-nvfp4 \
        --layers 24:40 --scale 2.0
"""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

FP4_LUT_LIST = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]
# Exact midpoints between positive E2M1 codebook magnitudes: 0, 0.5, 1, 1.5, 2, 3, 4, 6.
POS_MIDS = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0]
E4M3_MAX = 448.0


def nvfp4_dequant(
    w_u8: torch.Tensor, w_scale_f8: torch.Tensor, ws2: torch.Tensor, lut: torch.Tensor
) -> torch.Tensor:
    """Dequantize `[N, K/2]` uint8 NVFP4 + `[N, K/16]` float8_e4m3fn + scalar f32 -> `[N, K]` f32."""
    n, half_k = w_u8.shape
    k = half_k * 2
    lo = (w_u8 & 0x0F).to(torch.long)
    hi = ((w_u8 >> 4) & 0x0F).to(torch.long)
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(n, k // 16, 16)
    s = w_scale_f8.to(torch.float32) * ws2.to(torch.float32)
    return (vals * s.unsqueeze(-1)).reshape(n, k)


def nvfp4_quant(
    w_f32: torch.Tensor, ws2_f32: float, mids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` f32 -> `(weight u8 [N, K/2], weight_scale f8_e4m3 [N, K/16], ws2 f32 [])`."""
    n, k = w_f32.shape
    assert k % 16 == 0, f"K={k} must be divisible by 16"
    ws2 = max(float(ws2_f32), 1e-12)
    wg = w_f32.view(n, k // 16, 16)
    amax = wg.abs().amax(dim=-1)
    s_f8 = (amax / (6.0 * ws2)).clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    eff_scale = s_f8.to(torch.float32) * ws2
    safe_scale = torch.where(eff_scale > 0, eff_scale, torch.ones_like(eff_scale))
    scaled = torch.where(eff_scale.unsqueeze(-1) > 0, wg / safe_scale.unsqueeze(-1), torch.zeros_like(wg))
    sign_bit = (scaled < 0).to(torch.uint8) << 3
    code_mag = torch.bucketize(scaled.abs(), mids).to(torch.uint8)
    code = torch.where(code_mag == 0, torch.zeros_like(code_mag), sign_bit | code_mag)
    code = code.reshape(n, k // 2, 2)
    packed = code[:, :, 0] | (code[:, :, 1] << 4)
    return (
        packed.contiguous(),
        s_f8.contiguous(),
        torch.tensor(ws2, dtype=torch.float32, device=w_f32.device),
    )


def parse_layers(spec: str, available: list[int]) -> list[int]:
    if spec == "all":
        return sorted(available)
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if ":" in part:
            lo_s, hi_s = part.split(":", 1)
            lo = int(lo_s) if lo_s else min(available)
            hi = int(hi_s) if hi_s else max(available) + 1
            out.update(range(lo, hi))
        else:
            out.add(int(part))
    return sorted(l for l in out if l in available)


def selftest(base_dir: Path, sample_layer: int, device: torch.device) -> None:
    lut = torch.tensor(FP4_LUT_LIST, dtype=torch.float32, device=device)
    mids = torch.tensor(POS_MIDS, dtype=torch.float32, device=device)
    idx = json.loads((base_dir / "model.safetensors.index.json").read_text())
    p = f"model.language_model.layers.{sample_layer}.mlp.experts.0.gate_proj"
    shard = idx["weight_map"][f"{p}.weight"]
    with safe_open(str(base_dir / shard), framework="pt", device=str(device)) as f:
        w = f.get_tensor(f"{p}.weight")
        s = f.get_tensor(f"{p}.weight_scale")
        s2 = f.get_tensor(f"{p}.weight_scale_2")
    deq = nvfp4_dequant(w, s, s2, lut)
    w2, s_2, s2_2 = nvfp4_quant(deq, float(s2.item()), mids)
    deq2 = nvfp4_dequant(w2, s_2, s2_2, lut)
    max_err = float((deq - deq2).abs().max().item())
    cos = float(((deq * deq2).sum() / (deq.norm() * deq2.norm()).clamp_min(1e-12)).item())
    print(f"[selftest] {p}: max_err={max_err:.3e} cos={cos:.6f}", flush=True)
    assert cos > 0.998, f"NVFP4 roundtrip cosine too low: {cos}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, help="Base ModelOpt NVFP4 checkpoint directory")
    ap.add_argument("--adapter", required=True, help="Switch-LoRA adapters.safetensors path")
    ap.add_argument("--out", required=True, help="Output NVFP4 checkpoint directory (same FS as --base)")
    ap.add_argument("--layers", default="all", help="Layer slice e.g. '24:40', '0,1,2', or 'all'")
    ap.add_argument("--scale", type=float, default=2.0, help="LoRA alpha/rank multiplier")
    ap.add_argument("--model-id", default="", help="Optional model id recorded in fusion manifest")
    ap.add_argument("--selftest-only", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = Path(os.path.expanduser(args.base))
    idx = json.loads((base_dir / "model.safetensors.index.json").read_text())
    wmap = idx["weight_map"]
    all_shards = sorted(set(wmap.values()))

    adapters = {}
    with safe_open(os.path.expanduser(args.adapter), framework="pt", device="cpu") as af:
        for k in af.keys():
            adapters[k] = af.get_tensor(k)

    adapter_layers = sorted(
        {
            int(k.split("layers.")[1].split(".")[0])
            for k in adapters
            if ".mlp.switch_mlp.gate_proj.lora_a" in k
        }
    )
    if not adapter_layers:
        raise SystemExit("No `*.mlp.switch_mlp.gate_proj.lora_a` tensors found in adapter")
    layers = parse_layers(args.layers, adapter_layers)
    selftest(base_dir, layers[0], device)
    if args.selftest_only:
        return

    t0 = time.perf_counter()
    out_dir = Path(os.path.expanduser(args.out))
    if out_dir.exists():
        raise SystemExit(f"Output directory {out_dir} already exists; refusing to overwrite")
    out_dir.mkdir(parents=True)

    lut = torch.tensor(FP4_LUT_LIST, dtype=torch.float32, device=device)
    mids = torch.tensor(POS_MIDS, dtype=torch.float32, device=device)

    layer_set = set(layers)
    target_shards = {
        sh
        for k, sh in wmap.items()
        if ".mlp.experts." in k and int(k.split("layers.")[1].split(".")[0]) in layer_set
    }
    print(
        f"[fuse-nvfp4] layers={layers[0]}..{layers[-1]} ({len(layers)}) | "
        f"rewriting {len(target_shards)} shards, hardlinking {len(all_shards) - len(target_shards)}",
        flush=True,
    )

    for item in base_dir.iterdir():
        if item.name.endswith(".safetensors") and item.name in all_shards:
            continue
        if item.is_file():
            shutil.copy2(item, out_dir / item.name)
        elif item.is_dir():
            shutil.copytree(item, out_dir / item.name)

    for sh in all_shards:
        if sh not in target_shards:
            os.link(os.path.realpath(base_dir / sh), out_dir / sh)

    shard_tensors = {}
    for sh in sorted(target_shards):
        with safe_open(str(base_dir / sh), framework="pt", device="cpu") as sf:
            shard_tensors[sh] = {k: sf.get_tensor(k) for k in sf.keys()}

    def get_t(key: str) -> torch.Tensor:
        return shard_tensors[wmap[key]][key]

    def set_t(key: str, val: torch.Tensor) -> None:
        shard_tensors[wmap[key]][key] = val

    fused_count = 0
    delta_norms, base_norms = [], []
    for layer in layers:
        l_t0 = time.perf_counter()
        pfx = f"model.layers.{layer}.mlp.switch_mlp"
        dg_all = args.scale * torch.bmm(
            adapters[f"{pfx}.gate_proj.lora_b"].to(device=device, dtype=torch.float32),
            adapters[f"{pfx}.gate_proj.lora_a"].to(device=device, dtype=torch.float32),
        )
        du_all = args.scale * torch.bmm(
            adapters[f"{pfx}.up_proj.lora_b"].to(device=device, dtype=torch.float32),
            adapters[f"{pfx}.up_proj.lora_a"].to(device=device, dtype=torch.float32),
        )
        dd_all = args.scale * torch.bmm(
            adapters[f"{pfx}.down_proj.lora_b"].to(device=device, dtype=torch.float32),
            adapters[f"{pfx}.down_proj.lora_a"].to(device=device, dtype=torch.float32),
        )
        num_experts = dg_all.shape[0]
        for e in range(num_experts):
            pg = f"model.language_model.layers.{layer}.mlp.experts.{e}.gate_proj"
            pu = f"model.language_model.layers.{layer}.mlp.experts.{e}.up_proj"
            pd = f"model.language_model.layers.{layer}.mlp.experts.{e}.down_proj"

            wg = nvfp4_dequant(get_t(f"{pg}.weight").to(device), get_t(f"{pg}.weight_scale").to(device), get_t(f"{pg}.weight_scale_2").to(device), lut)
            wu = nvfp4_dequant(get_t(f"{pu}.weight").to(device), get_t(f"{pu}.weight_scale").to(device), get_t(f"{pu}.weight_scale_2").to(device), lut)
            if e == 0:
                base_norms.append(float(wg.norm().item()))
                delta_norms.append(float(dg_all[e].norm().item()))
            wg_new = wg + dg_all[e]
            wu_new = wu + du_all[e]
            # Preserve identical gate_proj/up_proj weight_scale_2 for SM120/SM121 fused MoE w13.
            old_ws2_gu = max(float(get_t(f"{pg}.weight_scale_2").item()), float(get_t(f"{pu}.weight_scale_2").item()))
            need_ws2_gu = max(float(wg_new.abs().max().item()), float(wu_new.abs().max().item())) / (6.0 * E4M3_MAX)
            ws2_gu = max(old_ws2_gu, need_ws2_gu)

            qg, sg, s2g = nvfp4_quant(wg_new, ws2_gu, mids)
            qu, su, s2u = nvfp4_quant(wu_new, ws2_gu, mids)
            assert s2g.item() == s2u.item()
            set_t(f"{pg}.weight", qg.cpu())
            set_t(f"{pg}.weight_scale", sg.cpu())
            set_t(f"{pg}.weight_scale_2", s2g.cpu())
            set_t(f"{pu}.weight", qu.cpu())
            set_t(f"{pu}.weight_scale", su.cpu())
            set_t(f"{pu}.weight_scale_2", s2u.cpu())

            wd = nvfp4_dequant(get_t(f"{pd}.weight").to(device), get_t(f"{pd}.weight_scale").to(device), get_t(f"{pd}.weight_scale_2").to(device), lut)
            wd_new = wd + dd_all[e]
            ws2_d = max(float(get_t(f"{pd}.weight_scale_2").item()), float(wd_new.abs().max().item()) / (6.0 * E4M3_MAX))
            qd, sd, s2d = nvfp4_quant(wd_new, ws2_d, mids)
            set_t(f"{pd}.weight", qd.cpu())
            set_t(f"{pd}.weight_scale", sd.cpu())
            set_t(f"{pd}.weight_scale_2", s2d.cpu())
            fused_count += 3

        del dg_all, du_all, dd_all
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  [Layer {layer}] fused {num_experts * 3} projections in {time.perf_counter() - l_t0:.2f}s", flush=True)

    for sh in sorted(target_shards):
        save_file(shard_tensors[sh], str(out_dir / sh), metadata={"format": "pt"})

    manifest = {
        "model_id": args.model_id or out_dir.name,
        "base_nvfp4": str(base_dir),
        "adapter": str(args.adapter),
        "layers": layers,
        "scale": args.scale,
        "fused_expert_projections": fused_count,
        "rewritten_shards": sorted(target_shards),
        "hardlinked_shards": sorted(set(all_shards) - target_shards),
        "mean_e0_base_norm": round(float(np.mean(base_norms)), 4),
        "mean_e0_delta_norm": round(float(np.mean(delta_norms)), 5),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "nvfp4_lora_fusion_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[fuse-nvfp4] DONE in {manifest['elapsed_sec']}s | fused={fused_count}", flush=True)


if __name__ == "__main__":
    main()
