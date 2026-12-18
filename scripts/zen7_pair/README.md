# Zen 7 streaming comparison on one NVIDIA GPU

Use a Linux machine with an idle GPU, flock, CUDA 13, Rust and an NVFP4 checkpoint. On a dual-GPU IGX select the discrete RTX PRO 6000 by UUID. Build and run from the repository root. Set CUDA_COMPUTE_CAP to 121 on GB10 or 120 on RTX PRO 6000 Blackwell.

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

## Concurrent 65K regression

On an isolated test GPU with the same environment as above, start one test server. Use a fresh server for each case. Four long prompts require at least 260K aggregate KV tokens plus room for short prompts and generation. Confirm the capacity in the startup log. Reduce concurrency if the cache cannot fit. Record any allocation errors.

```bash
target/release/hanzo-engine serve --host 127.0.0.1 --port 18987 --token-source none \
  --no-ui --no-advertise --no-dflash --served-model-name zen7 --max-seqs 24 \
  text -m "$MODEL" --num-loops 1 --paged-attn on --pa-cache-type f8e4m3 \
  --pa-memory-mb 12288 --max-seq-len 65536
```

In a second shell with the same MODEL and Python environment run the first case, then restart the test server and repeat with LONG=4.

```bash
LONG=1
python3 scripts/zen7_pair/burst.py --tokenizer "$MODEL/tokenizer.json" --long "$LONG" --out "burst-$LONG.json"
```

The first LONG records are long prompts. The next 16 are short. This is a synthetic availability check. The exit code covers transport, stream completion and long prompt truncation. Inspect visible replies separately because reasoning can consume the 128-token budget.

## Local science accuracy check

With an authorized local JSON dataset containing an items array of id, question (including choices) and answer (A through D), run
`python3 scripts/zen7_pair/science.py questions.json results.jsonl --port 18987 --passes 1`.
The client sends only the question and fixed instruction along with generation settings. It records a dataset digest, requested settings, finish reasons and item-level correctness. Request failures stop the run without a summary. Unparseable completed responses count as misses. Use the same parser on every arm. This stricter parser supersedes an exploratory runner that could mistake a letter in reasoning for an answer.

For the final held-out run add `--diamond --precision nvfp4 --weights-sha256 HASH --binary-sha256 HASH`.
Record hashes of the weight manifest and executable from the isolated host. These are operator declarations.
Independently check dataset provenance and effective passes from the server. Use separate new output files
for each precision, supported pass count (1, 3, 6, 9) and sampling mode. Freeze all choices before testing.
Default is greedy. `--samples 8` requests eight concurrent trajectories at temperature 0.7 with consecutive
seeds per question. Unique plurality among parsed votes wins. Ties and no votes score zero.
Capped counts are per trajectory. Do not treat eight-way consensus as pass@1 or tune on Diamond.

### Compare graph replay with eager decoding

Run `python3 scripts/zen7_pair/decode.py graph.jsonl --port 18987` against
an isolated local Zen 7 server with at least eight slots and three passes available.
Restart with the same settings and `ENGINE_CUDA_GRAPHS=0 ENGINE_ZEN6_CUDA_GRAPHS=0`,
then repeat with a fresh output name. Check the graph counters in the server log.
Reverse the order on the next pair. Record GPU, binary and model hashes separately.

Trial zero warms each batch shape. Retain all rows. Compare the median aggregate
tokens per second for each shape separately across complete measured trials.
Review cached tokens, visible output, early stops and host pressure before drawing
conclusions. Linux pswpin/out are host-wide page counts. Stall times are host-wide
microseconds with some task blocked. Missing counters mean unavailable telemetry.
A complete run has three rows per trial plus three warmup rows and exits zero.

### Isolate expert routing and combination

The standalone benchmark compiles the actual CUDA helpers directly. It requires
no weights, server or API access. Select the GPU and set CUDA_COMPUTE_CAP as above.

```bash
nvcc -std=c++17 -O3 --fmad=false -lineinfo -arch=sm_${CUDA_COMPUTE_CAP} \
  scripts/bench_route_decode.cu -o /tmp/bench_route_decode
/tmp/bench_route_decode
for tool in memcheck racecheck; do
  HANZO_ROUTE_CHECK_ONLY=1 compute-sanitizer --tool "$tool" --error-exitcode 3 /tmp/bench_route_decode
done
```

The 630 routing cases check both implementations against CPU stable sorting.
The 100 combination cases compare BF16 outputs byte for byte with the general kernel.
Each timing is a median of seven CUDA event samples, alternating implementation
order, with 16 replays of a 256-node graph after one warmup replay per sample.
The same buffers are reused. This isolates dispatch and execution with hot data.
The timing excludes expert matrix multiplies, attention, sampling and server overhead.

Before starting each server, run.sh checks the selected GPU for compute clients.
An occupied GPU or failed inventory check stops the run. Use the full UUID when
multiple GPUs are present. A local advisory lock coordinates paired runs by the
same user. Other launchers can still take the device, so reserve it for the run.
On shared-memory GPUs, host MemAvailable alone cannot establish GPU headroom.
