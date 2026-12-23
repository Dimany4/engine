# iOS Core ML benchmark driver (bounty #48)

`NpuBench.swift` measures a Core ML export on an iPhone 17 Pro Max using the
canonical contract from `docs/research/hip-1346-npu-48/EXPORT_PATH_SPEC.md`:

- inputs `input_ids` int32 `[1, seq]`, optional `position_ids`, optional
  `kv_in_*` carried from matching outputs;
- output `logits` float32 `[1, vocab]` or `[1, seq, vocab]`.

Modes: `cold` (process launch → load → first token), `warm` (TTFT + N steps),
`sustained` (5-minute decode window, ITL samples, peak `phys_footprint`).
Energy is not readable from an iOS app sandbox; pass `--energy-json` from
Xcode Instruments / MetricKit (`{"total_energy_j": ...}`) or the driver reports
`EXTERNAL_INSTRUMENT_REQUIRED`.

## Host workflow (macOS + Xcode + connected iPhone)

1. Add `NpuBench.swift` to an iOS app target (Core ML, Foundation) that prints
   the JSON result to stdout when launched with driver arguments.
2. Build/install the app on the device (`xcrun devicectl device install app ...`).
3. Package the `.mlpackage` / `.mlmodelc` and a prompt token-id JSON array
   (tokenized from the shared prompts; for the 20-turn suite use the prompts in
   `hanzo-cli/examples/zen6_agent_20turn_bench.rs::developer_turn_prompts`).
4. Run on the host:

```bash
# cold run (reboot or purge caches before this)
python scripts/iphone_npu_bench.py run-ios --app-bundle <app> --device <udid> \
  --mode cold --model <path-in-container> --prompt-ids-file <ids.json> \
  --quant-format PQ2_0 --commit <sha> --out docs/research/hip-1346-npu-48/device_runs/iphone_cold.json

# 5-minute sustained decode (default 300 s)
python scripts/iphone_npu_bench.py run-ios --app-bundle <app> --device <udid> \
  --mode sustained --sustained-seconds 300 --model <path-in-container> \
  --prompt-ids-file <ids.json> --quant-format PQ2_0 --commit <sha> \
  --out docs/research/hip-1346-npu-48/device_runs/iphone_sustained.json

# score candidate vs baseline (same JSON schema)
python scripts/iphone_npu_bench.py score --device-json <iphone_run.json> \
  --baseline-json <baseline_run.json> --out-dir <dir>
```

No results are fabricated on a host without macOS/Xcode/device: `run-ios` fails
closed and all device metrics remain `NOT_MEASURED` in the host scorecard.
