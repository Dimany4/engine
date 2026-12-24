# Device runs — bounty #48

## `iphone17promax_warm_smoke_test_model.json`

Real-device **pipeline smoke test** on the user's iPhone 17 Pro Max
(`iPhone18,2`, iOS `27.3.0`) using the unsigned IPA built from
`scripts/ios/NpuBenchApp` and the tiny generated Core ML test model
(`scripts/ios/make_test_model.py`, `quantization_format = test-fp16`,
`input_ids [1,4] -> logits [1,8]`), commit `29061a1`. Local container paths
and UUIDs have been scrubbed from the JSON (`model_path` = `model.mlpackage`).

- Mode: `warm`, 4 prompt ids `[1,2,3,4]` -> output ids `[1,2,3,4,7,7,...]`
  (argmax of the test model is token 7, so the decode loop is correct).
- `load_ms ≈ 23.7`, `warm_ttft_ms ≈ 0.171`, ITL p50 ≈ `0.028 ms`, p95 ≈ `0.075 ms`,
  `peak_memory_bytes ≈ 22.2 MB` (app + model footprint), 20 tokens / 19 samples.
- `cold_load_ms = 2420.6 ms` in this JSON includes manual app launch/wait before
  tapping Warm; it is not a controlled cold measurement.
- `energy_per_token_j = null` (`EXTERNAL_INSTRUMENT_REQUIRED`).

**This is NOT a 4B/9B/27B benchmark and NOT an NPU-low-bit performance claim.**
The test model is intentionally tiny (~35k tok/s), so a 300 s sustained run on
it would generate millions of samples and is not meaningful; sustained/cold/
warm matrix measurements require a real exported Core ML model on the device
and external energy instrumentation. G4 remains `NOT_MEASURED` until then.
