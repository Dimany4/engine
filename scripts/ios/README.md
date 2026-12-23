# iOS Core ML benchmark app/driver (bounty #48)

`NpuBench.swift` measures a Core ML export on an iPhone 17 Pro Max using the
canonical contract from `docs/research/hip-1346-npu-48/EXPORT_PATH_SPEC.md`:

- inputs `input_ids` int32 `[1, seq]`, optional `position_ids`, optional
  `kv_in_*` carried from matching outputs;
- output `logits` float32 `[1, vocab]` or `[1, seq, vocab]`.

Modes: `cold` (process launch -> load -> first token), `warm` (TTFT + N steps),
`sustained` (5-minute decode window, ITL samples, peak `phys_footprint`),
plus `suite` (cold + warm + sustained) and `warm_sustained`.
Energy is not readable from an iOS app sandbox; supply `--energy-json` from
Xcode Instruments / MetricKit (`{"total_energy_j": ...}`) or the driver reports
`EXTERNAL_INSTRUMENT_REQUIRED`. Battery-level delta is not substituted for J/token.

> Note: this PR ships the export path **specification**, the SwiftUI app and
> the benchmark driver; it does not yet ship a real Core ML converter for
> 4B/9B/27B. The workflow generates a tiny test model (`input_ids [1,4] ->
> logits [1,8]`) so the full install/run/score pipeline can be validated on the
> phone first. For real models replace `NpuBenchApp/Resources/model.mlpackage`
> and `prompt_ids.json` (tokenized from `scripts/ios/prompts_20turn.json` or a
> dedicated prompt).

## Variant A — no Mac: build IPA on GitHub Actions, install via Sideloadly

1. In the fork (`Dimany4/engine`) enable Actions: **Settings -> Actions ->
   General -> Allow all actions and reusable workflows**.
2. Run workflow **`ios-npu-bench-build`** (`.github/workflows/ios-npu-bench-build.yml`)
   on branch `bounty-48-npu-export` (it also runs on pushes touching
   `scripts/ios/**`).
3. Download artifact **`NpuBench-unsigned-ipa`** -> `NpuBench-unsigned.ipa`.
4. On Windows (no Mac needed): install **Sideloadly** or **AltStore/AltServer**
   (+ iTunes from Apple). Connect the iPhone 17 Pro Max, drag the IPA in,
   sign with your Apple ID. Free Apple ID signing expires after 7 days.
5. Open **NpuBench** on the phone:
   - it auto-runs `cold` on launch (process start -> first token);
   - tap **Warm** and **Sustained 300s** (or **Warm + Sustained**) — results
     are saved in the app Documents folder (visible in Files app) and shown in
     the UI;
   - tap **Copy JSON** to copy the last result, or retrieve the JSON files via
     Files app / AirDrop / shared clipboard.
6. Score on the host:

```bash
python scripts/iphone_npu_bench.py score --device-json <iphone_result.json> \
  --baseline-json <baseline.json> --out-dir <dir>
```

If the app is launched with arguments (e.g. via `run-ios` / `devicectl`),
`--mode cold|warm|sustained|warm_sustained|suite` selects the mode and the
JSON is also printed to stdout.

> Test-model caveat: the generated `test-fp16` model is extremely fast
> (~35k tok/s), so do not run the 300 s sustained mode on it (it would produce
> millions of samples). Use `Cold`/`Warm` on the test model to validate the
> pipeline; run 300 s sustained only with a real exported model.

### Energy caveat (no Mac)

Without Xcode Instruments / external power instrumentation, `energy_per_token_j`
stays `NOT_MEASURED` and G4 cannot fully pass. Record battery `%/s` separately
as a coarse secondary observation only, not as `J/token`.

## Variant B — with a Mac / Xcode (local build + devicectl)

1. `cd scripts/ios && xcodegen generate` (after `brew install xcodegen`).
2. Put `model.mlpackage` and `prompt_ids.json` in `NpuBenchApp/Resources/`
   (the test model can be generated with `python scripts/ios/make_test_model.py`
   on macOS with `pip install coremltools numpy`).
3. Build/install for device with your team/signing, then launch:

```bash
xcodebuild -project NpuBench.xcodeproj -scheme NpuBench -configuration Release \
  -destination 'id=<UDID>' -derivedDataPath build build
xcrun devicectl device install app --device <UDID> \
  build/Build/Products/Release-iphoneos/NpuBench.app

python scripts/iphone_npu_bench.py run-ios \
  --app-bundle build/Build/Products/Release-iphoneos/NpuBench.app \
  --device <UDID> --mode suite \
  --model model.mlpackage --prompt-ids-file prompt_ids.json \
  --quant-format test-fp16 --commit <sha> \
  --out docs/research/hip-1346-npu-48/device_runs/iphone_suite.json
```

## CLI binary (standalone)

`NpuBench.swift` also contains a CLI entry point behind `#if NPU_BENCH_CLI`
(compile for macOS with `-D NPU_BENCH_CLI`). Relative `--model`,
`--prompt-ids-file` and `--energy-json` arguments resolve against
`Bundle.main.resourcePath` when bundled.

No results are fabricated on a host without macOS/Xcode/device: `run-ios`
fails closed and all device metrics remain `NOT_MEASURED` in the host scorecard.
