# Tuning mixed prompt and decode traffic

Run one local server per trial. Pin the same GPU, model revision, loop count,
context length, KV precision, seed and power settings. Keep other clients off
the server. On a dual-GPU host, select the intended GPU explicitly by UUID
with CUDA_VISIBLE_DEVICES. Record the GPU name and driver in each report.

Use HANZO_PREFILL_TARGET_MS=0 for the fixed chunk baseline. Restart the test
server with HANZO_PREFILL_TARGET_MS=500 for the default feedback controller.
This is a target for a competing prompt step. It cannot guarantee a maximum
gap between output chunks.

Run one cold trial followed by at least five warm trials per configuration.

```sh
python3 scripts/bench_mixed_prefill.py --port 18999 --model zen7 --words 16384 --gen 256
```

The script uses synthetic text on loopback. A unique prefix reduces cross-run
cache reuse. Compare the actual reported prompt lengths. The pause measurement
counts reasoning chunks and includes gaps that cross either boundary of the
long request's wait for first output. A run without overlap fails. Supply
--max-gap-s to enforce a limit after establishing a baseline.

The scheduler starts at 128 tokens per contended batch. Slow rounds reduce
the next budget in proportion to measured wall time. Full rounds taking at
most 75% of the target can grow the budget by roughly 25%, up to 4096.
Each row gets at least one KV block unless the configured chunk cap is lower.
Uncontended prompts keep the configured cap. Multimodal and raw-logit
requests bypass chunk tuning. State stays in the scheduler and resets on
restart. Compare long-request latency and throughput alongside the pause
distribution to catch starvation and throughput regressions.
