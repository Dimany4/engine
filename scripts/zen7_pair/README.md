# Zen 7 streaming comparison on one NVIDIA GPU

Use a quiet Linux machine with CUDA 13, Rust and an NVFP4 checkpoint. On a dual-GPU IGX select the discrete RTX PRO 6000 by UUID. Build and run from the repository root. Set CUDA_COMPUTE_CAP to 121 on GB10 or 120 on RTX PRO 6000 Blackwell.

```bash
nvidia-smi -L
export CUDA_VISIBLE_DEVICES=GPU-REPLACE_WITH_RTX_UUID CUDA_COMPUTE_CAP=120
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
cargo build --locked --release -p hanzo-cli --features cuda
python3 -m venv .pair-env
source .pair-env/bin/activate
python3 -m pip install tokenizers
export MODEL=/absolute/path/to/zen7-35b-a3b-nvfp4
PASSES=1 OUT=forward bash scripts/zen7_pair/run.sh
python3 scripts/zen7_pair/summarize.py forward
PASSES=1 ORDER="priority fixed" OUT=reverse bash scripts/zen7_pair/run.sh
python3 scripts/zen7_pair/summarize.py reverse
```

Reference [NVFP4 checkpoint](https://huggingface.co/zenlm/zen7-35b-a3b-nvfp4/tree/5619096702146e1f5b6cc7c45247eeb98578868c). Use one local snapshot for both modes. For a separate loop experiment use PASSES=3 and new output directories. Keep power limits and clock settings constant. Record other GPU clients and active paging during the run.

Each mode starts a private loopback server on port 18987, warms it up and runs three trials. Both use the same binary, DFlash disabled, a 64K context limit and a 6144 MiB FP8 KV cache. Fixed uses 50% decode share and disables adaptive prefill. Priority uses 90% and a 250 ms prefill target. These are two explicit profiles. This does not compare releases or identify which knob matters.

Each trial generates 256 tokens alone, then repeats with a separate cold 16K prompt submitted 200 ms after streaming begins. Decode rate uses reported completion tokens minus one over first-to-last output chunk time, including reasoning. Chunk buffering can affect this estimate. First visible text excludes reasoning. The gap covers adjacent output chunks overlapping the long prefill. Compare long first chunk latency as well as short stream speed. A missing cached token count means cache reuse is unknown. This workload does not measure coding correctness or 24-way throughput.

Share fixed.json, priority.json, gpu.txt and the commit and model revision. Server logs and checksums may include local paths.
