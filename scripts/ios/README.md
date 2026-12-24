# iOS Core ML benchmark app/driver (bounty #48)

`NpuBench.swift` measures a Core ML export on an iPhone 17 Pro Max using the
canonical contract from `docs/research/hip-1346-npu-48/EXPORT_PATH_SPEC.md`:

- inputs `input_ids` int32 `[1, seq]`, optional `position_ids`, optional
  `kv_in_*` state carried from matching `kv_out_*` / `*_out` outputs;
- output `logits` float32 `[1, vocab]` or `[1, seq, vocab]`.

Modes: `cold` (process launch -> load -> first token), `warm` (one warmup
prediction, then TTFT + N decode steps), `sustained` (one warmup prediction,
then decode for `--sustained-seconds`, default 300 s), plus `suite` and
`warm_sustained` in the SwiftUI app. Energy is not readable from an iOS app
sandbox; supply `--energy-json` from Xcode Instruments / MetricKit
(`{"total_energy_j": ...}`) or the driver reports
`EXTERNAL_INSTRUMENT_REQUIRED`.

Relative `--model`, `--prompt-ids-file` and `--energy-json` arguments resolve
against `Bundle.main.resourcePath`, so bundling `model.mlpackage` and
`prompt_ids.json` as app resources is enough.

> Note: this PR ships the export path **specification**, the SwiftUI app and
> the benchmark driver; it does not yet ship a real Core ML converter for
> 4B/9B/27B. `make_test_model.py` generates a tiny test model
> (`input_ids [1,4] -> logits [1,8]`) to validate the install/run/score
> pipeline; it is not a performance or quality benchmark. For real models
> replace `NpuBenchApp/Resources/model.mlpackage` and `prompt_ids.json`
> (tokenized from `scripts/ios/prompts_20turn.json` or a dedicated prompt).

## Build locally (macOS + Xcode)

The repository CI is Factory-native (`.hanzo/workflows/`); no
`.github/workflows/` build file is included. Build on a Mac with Xcode and
install on the phone (local USB or TestFlight/your own distribution):

1. `brew install xcodegen` (or install the XcodeGen release).
2. Generate the test model on macOS:
   `python -m pip install coremltools numpy && python scripts/ios/make_test_model.py`
3. `cd scripts/ios && xcodegen generate`
4. Put `model.mlpackage` and `prompt_ids.json` in
   `NpuBenchApp/Resources/` (already done for the test model) and build/install:

```bash
xcodebuild -project NpuBench.xcodeproj -scheme NpuBench -configuration Release \
  -destination 'id=<UDID>' -derivedDataPath build build
xcrun devicectl device install app --device <UDID> \
  build/Build/Products/Release-iphoneos/NpuBench.app
```

5. Launch and/or run `scripts/iphone_npu_bench.py run-ios` with `--mode
   cold|warm|sustained|warm_sustained|suite`.

App UI: it auto-runs `cold` on launch; buttons run `Warm`, `Sustained 300s`,
`Warm + Sustained`, `Full Suite`; results are saved in the app Documents
folder (Files app), shown in the UI, and **Copy JSON** copies the full JSON.

If you need an unsigned IPA for a third-party sideloading tool, package
`Payload/NpuBench.app` yourself (unsigned builds with `CODE_SIGNING_ALLOWED=NO`)
and sign it on your own machine; do not commit build/signing pipeline files to
the repo.

> Test-model caveat: the generated `test-fp16` model is extremely fast
> (~35k tok/s), so do not run the 300 s sustained mode on it (it would produce
> millions of samples). Use `Cold`/`Warm` on the test model to validate the
> pipeline; run 300 s sustained only with a real exported model.

No results are fabricated on a host without macOS/Xcode/device: `run-ios`
fails closed and all device metrics remain `NOT_MEASURED` in the host scorecard.
