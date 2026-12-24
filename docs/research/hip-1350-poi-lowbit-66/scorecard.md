# Bounty #66 scorecard - CPU-verifiable packed low-bit matrix products

Pre-registration: `docs/research/hip-1350-poi-lowbit-66/PREREGISTRATION.md`; specification: `SPEC.md`; harness: `scripts/poi_lowbit_prereg.py`; raw data: `raw_results.json`.

## Decision

**POSITIVE_IMPLEMENTATION_ONLY**

The pre-registered implementation gates pass on a clean tree for the `hanzo.poi.lowbit/v1` profile. This is a reproducible implementation, test and CPU-benchmark receipt for **eligible matrix products only**; it is not a proof of a whole LLM response, not a claim about f32/f16 GPU kernel rounding, not a hardware attestation and not an economic-security claim.

## Measured environment and clean-tree receipt

| field | value |
|---|---|
| measured_at_utc | `2026-12-24T14:41:13+00:00` |
| commit | `c8f520a` (`c8f520a72b315b796c260e6e21f4227509bc09cb`) |
| dirty | `False` |
| base_ref | `284afcc` |
| Cargo manifests/lock changed vs base | `[]` |
| platform | `Windows-10-10.0.19045-SP0` |
| machine / processor | `AMD64` / `Intel64 Family 6 Model 94 Stepping 3, GenuineIntel` |
| rustc | `rustc 1.99.1 (58cf8f9c3 2026-10-13)` |
| cargo | `cargo 1.99.1 (5f94df478 2026-08-27)` |
| build profile | `local fallback binaries compiled at dev opt-level=3 (workspace dev profile optimization; debuginfo may differ)` |
| local build mode | `prebuilt-local-rustc-fallback` |
| fallback note | Local Windows host rustc allocation failure building the full hanzo-engine test/example binary; the exact committed test source and benchmark example were compiled against the same committed module source and real hanzo-ml/hanzo-quant/sha3/float8 rlibs at workspace dev profile opt-level=3. Default harness path remains direct cargo test/cargo run on CI/normal hosts. |
| GPU / model weights | `none` / `none` |
| python | `3.12.8` |
| harness elapsed_ms | `1450.4` |
| harness sha256 | `a68b93b5bc9d5f6cc87a473685b3fd0293a0fe2518d3225014d9a1c45f223f2f` |

## Pre-registered gates

| gate | measured | status |
|---|---|---|
| integration tests passed / failed / ignored | 6 / 0 / 0 | PASS |
| correct packed products verified | 1000 / 1000 | PASS |
| corrupted packed products detected | 1000 / 1000 | PASS |
| benchmark example (prebuilt-local-benchmark-json (exact committed example source, opt-level=3)) | exit 0 | PASS |
| Cargo manifests/lock unchanged vs base | `[]` | PASS |
| clean tree (`dirty=false`) | `False` | PASS |

## Integration test receipt

| test | status |
|---|---|
| `test_profile_and_eligibility_record` | ok |
| `test_ineligible_inputs_fail_closed` | ok |
| `test_verify_1000_correct_products` | ok |
| `test_detect_corrupted_results` | ok |
| `test_exact_integer_semantics_and_fractional_rejection` | ok |
| `test_conformance_with_existing_packed_kernels` | ok |

- Verified products: **1000/1000** across format pairs `(Q8_0,Q4_0)`, `(Q8_0,Q8_0)`, `(Q8_0,F8Q8)` with counts `[334, 333, 333]`, `challenge_vectors=2`, soundness exponent `122` bits.
- Corrupted products rejected: **1000/1000** with `challenge_vectors=2`; theoretical miss bound `2^-122` (not an empirical zero-risk claim).

## CPU benchmark (packed `Q8_0 x Q4_0`, shape `16 x 256` by `16 x 256`, dev profile with `opt-level=3`)

Raw sample count per metric: **25**; warm-up: `3`; challenge vectors measured: `[1, 2, 3]`.

| metric | median ns | min ns | max ns | mean ns | median ops/s |
|---|---:|---:|---:|---:|---:|
| prepare (validate + decode both operands) | 63200.00 | 61800.00 | 98800.00 | 65128.00 | 15822.78 |
| CPU reference prover (exact field product) | 163900.00 | 162700.00 | 169700.00 | 164364.00 | 6101.28 |
| CPU verifier (prepare cached, k=1) | 36400.00 | 36000.00 | 40900.00 | 36832.00 | 27472.53 |
| CPU verifier (prepare cached, k=2) | 71400.00 | 70700.00 | 74000.00 | 71556.00 | 14005.60 |
| CPU verifier (prepare cached, k=3) | 106900.00 | 106000.00 | 109800.00 | 107208.00 | 9354.54 |

- Challenge overhead (median difference `k=3` minus `k=1`, divided by 2): **35250.00 ns per extra vector**; derived challenge bytes `128` per vector (`256` for k=2) plus 32-byte seed; field work per vector `8448` multiply-adds for this shape.
- CPU reference prover / verifier(k=2) median ratio: **2.30x** (naive reference prover only; GPU kernel time NOT_MEASURED).

## Five-dimension scorecard

| dimension | metric | measured / declared value | status |
|---|---|---|---|
| **Cost** | dollar per million tokens incl. verification/settlement | no token sale or settlement; no GPU/model run on this host | NOT_MEASURED / NOT_APPLICABLE |
| **Performance** | CPU verifier k=2 median | 71400.00 ns/op | MEASURED (CPU) |
| **Performance** | CPU reference prover median | 163900.00 ns/op | MEASURED (CPU reference) |
| **Performance** | GPU prover cost, TTFT, throughput, tail latency, completion rate | no GPU/model/checkpoint on host | NOT_MEASURED |
| **Trust** | correct products / corrupted products detected | 1000/1000 verified; 1000/1000 corrupted rejected | MEASURED (test contract) |
| **Trust** | probabilistic soundness bound | <= 1/p per vector = 2^-61; <= p^-k = 2^-122 for default k=2 | DOCUMENTED (Freivalds; seed must be post-commitment) |
| **Decentralization** | verifier dependencies | pure CPU field arithmetic in the engine crate; no network or Hanzo service call; seed/commitment caller-supplied | DESIGN FACT |
| **Sovereignty** | versioned profile and reproducible artifact | `hanzo.poi.lowbit/v1` constant + spec + limits; policy compliant with repo license; no weights/datasets/external SDK copied | DOCUMENTED |

## Accepted numerical semantics and declared limits

- **Verified semantics:** exact dequantized packed-block values (Q4_0/Q8_0 f16 scale, F8Q8 E4M3 scale / 416) embedded in `F_p`, `p = 2^61-1`; verified statement is `C_field == A_field * B_field^T` over `F_p`. Integer-valued operands with difference below `p` equal exact integer multiplication. It is **not** f32/f16 GPU rounding semantics.
- **Not a whole-LLM proof:** attention, normalization, sampling, state updates and output correctness are separate and not covered. This profile proves one eligible matrix product.
- **Seed/commitment limit:** Freivalds soundness requires the challenge seed to be unpredictable before the prover commits; `poi_lowbit` verifies supplied operands/output and does not itself build a Merkle transcript or beacon. Existing `poi_transcript` is the integer transcript layer; low-bit transcript wiring is future work.
- **No GPU/model measurement:** the host has no GPU/NPU and no model weights; only CPU reference prover/verifier timings and synthetic packed matrices plus real-kernel byte conformance are measured.
- **Fixed-seed corruption test is empirical:** 1000/1000 rejection on deterministic test seeds is evidence, not a substitute for the `2^-122` challenge bound under a post-commitment seed.
- **No external audit/hardware attestation/economic security/on-chain integration:** none is claimed; these require separate review before production or real-funds use.
- **AI assistance:** implementation, tests, spec and harness were prepared by an AI assistant; maintainers and independent reviewers decide acceptance, not the assistant.

## Reproduce

```bash
# from the repository root on a clean commit
cargo test -p hanzo-engine --test poi_lowbit --config 'profile.dev.package.hanzo-engine.debug=0' -- --nocapture
cargo run -q -p hanzo-engine --config 'profile.dev.package.hanzo-engine.debug=0' --example poi_lowbit_bench -- --iters 25
python scripts/poi_lowbit_prereg.py --out-dir <temp-dir>
```
