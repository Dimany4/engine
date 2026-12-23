# iOS Core ML benchmark driver (bounty #48)

`NpuBench.swift` measures a Core ML export on an iPhone 17 Pro Max using the
canonical contract from `docs/research/hip-1346-npu-48/EXPORT_PATH_SPEC.md`:

- inputs `input_ids` int32 `[1, seq]`, optional `position_ids`, optional
  `kv_in_*` carried from matching outputs;
- output `logits` float32 `[1, vocab]` or `[1, seq, vocab]`.

Modes: `cold` (process launch -> load -> first token), `warm` (TTFT + N steps),
`sustained` (5-minute decode window, ITL samples, peak `phys_footprint`).
Energy is not readable from an iOS app sandbox; pass `--energy-json` from
Xcode Instruments / MetricKit (`{"total_energy_j": ...}`) or the driver reports
`EXTERNAL_INSTRUMENT_REQUIRED`.

Relative `--model`, `--prompt-ids-file` and `--energy-json` arguments are
resolved against `Bundle.main.resourcePath`, so bundling `model.mlpackage` and
`prompt_ids.json` as app resources is enough.

> Note: this PR ships the export path **specification** and the device driver;
> it does not yet ship a Core ML converter (the host has no macOS/Core ML
> tools). To run a real model you need a `.mlpackage`/`.mlmodelc` matching the
> contract above (for example produced on macOS with `coremltools` from the
> plan in `EXPORT_PATH_SPEC.md`). A tiny test model with `input_ids` ->
> `logits` is enough to validate the measurement driver end to end first.

## Prerequisites

- macOS with Xcode (iOS SDK + Core ML), Apple ID signing team, connected
  iPhone 17 Pro Max with Developer Mode enabled and trusted.
- `scripts/ios/prompts_20turn.json` (verbatim 20 coding-agent prompts; tokenize
  the desired prompt with the model tokenizer into a JSON integer array).

## Step-by-step

1. Create an iOS App target named `NpuBench` in Xcode.
2. Add `NpuBench.swift` to the target and remove the template `SwiftUI App`
   entry point so `@main struct NpuBenchMain` is the app entry point.
3. Add `model.mlpackage` (or `model.mlmodelc`) and `prompt_ids.json` (JSON array
   of token ids) to **Copy Bundle Resources**.
4. Build and install on the device:

```bash
xcrun devicectl list devices
xcodebuild -project NpuBench.xcodeproj -scheme NpuBench -configuration Release \
  -destination 'id=<UDID>' -derivedDataPath build build
xcrun devicectl device install app --device <UDID> \
  build/Build/Products/Release-iphoneos/NpuBench.app
```

5. Launch from the host (from the engine repo):

```bash
# cold: reboot / purge caches first
python scripts/iphone_npu_bench.py run-ios \
  --app-bundle build/Build/Products/Release-iphoneos/NpuBench.app \
  --device <UDID> --mode cold --model model.mlpackage \
  --prompt-ids-file prompt_ids.json --quant-format PQ2_0 --commit <sha> \
  --out docs/research/hip-1346-npu-48/device_runs/iphone_cold.json

# warm + 5-minute sustained decode (default 300 s)
python scripts/iphone_npu_bench.py run-ios \
  --app-bundle build/Build/Products/Release-iphoneos/NpuBench.app \
  --device <UDID> --mode sustained --sustained-seconds 300 \
  --model model.mlpackage --prompt-ids-file prompt_ids.json \
  --quant-format PQ2_0 --commit <sha> \
  --out docs/research/hip-1346-npu-48/device_runs/iphone_sustained.json

# score candidate vs baseline (same JSON schema)
python scripts/iphone_npu_bench.py score --device-json <iphone_run.json> \
  --baseline-json <baseline_run.json> --out-dir <dir>
```

No results are fabricated on a host without macOS/Xcode/device: `run-ios`
fails closed and all device metrics remain `NOT_MEASURED` in the host scorecard.
