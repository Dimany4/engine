# Pre-registration - Proof of AI low-bit matrix-product verification (`hanzoai/engine#66`)

- **Issue:** [hanzoai/engine#66](https://github.com/hanzoai/engine/issues/66) (HIP-1350, p0, proof-of-ai, research)
- **Protocol/research counterpart:** [zoo-apps/papers#13](https://github.com/zoo-apps/papers/issues/13)
- **Registered:** 2026-12-24, before the record run of the harness
- **Branch:** `bounty-66-poi-lowbit`
- **Implementation:** `hanzo-engine/src/poi_lowbit.rs` (exported from `hanzo-engine/src/lib.rs`), plus the byte-exposure accessor `F8Q8Linear::packed_bytes()` in `hanzo-quant/src/f8q8/mod.rs`
- **Harness:** `scripts/poi_lowbit_prereg.py` (Python standard library plus the local Rust toolchain)
- **Raw data (written by the harness):** `docs/research/hip-1350-poi-lowbit-66/raw_results.json`
- **Scorecard (written by the harness):** `docs/research/hip-1350-poi-lowbit-66/scorecard.md`

This document fixes the hypotheses, scope, metric definitions and decision rule
before the record run. Thresholds and tests below are not tuned after seeing
measurements.

## Question

Can a CPU verifier check an eligible GPU matrix-product result expressed in the
engine's existing packed low-bit formats (`Q4_0`, `Q8_0`, `F8Q8`) with a
Freivalds-style challenge over an explicitly chosen finite field, while
recording exactly what is eligible, what numerical semantics are accepted and
what probabilistic soundness bound applies?

The issue acceptance text is:

> verify 1,000 correct products; detect deliberately corrupted results with a
> documented probabilistic soundness bound; publish prover cost, CPU verifier
> cost, challenge overhead and accepted numerical semantics.

The issue also states explicitly:

> A matrix-product proof is not a proof of a whole LLM response (attention,
> normalization, sampling and state updates are separate operations): state that
> limit explicitly.

## Scope of this run (declared before the run)

Host: CPU-only Windows `amd64`, Rust toolchain `1.99.1` (`x86_64-pc-windows-gnu`),
no GPU/NPU, no real model weights or checkpoints. Therefore:

1. The run verifies packed low-bit matrices constructed from deterministic
   pseudo-random packed blocks and round-trips a conformance subset through the
   real existing `QTensor` (`Q4_0`, `Q8_0`) and `F8Q8Linear` (`F8Q8`) kernels.
2. It measures the **CPU reference prover** (exact field product in `F_p`), the
   **CPU verifier** (decode + prepare + Freivalds verification) and challenge
   overhead on this host. GPU prover/kernel wall time, throughput, memory,
   energy and end-to-end model inference are **NOT_MEASURED** (no GPU / no model).
3. It makes no claim about f32/f16 GPU kernel rounding, attention,
   normalization, sampling, state updates, hardware attestation, economic
   incentives or whole-LLM correctness.

## Hypotheses

- **H1 (explicit eligibility/profile):** the v1 profile records the field
  `p = 2^61 - 1`, block geometry, eligible format pairs `(A, B) in
  {(Q8_0,Q4_0), (Q8_0,Q8_0), (Q8_0,F8Q8)}`, dimension bounds, finite-scale
  requirement, accepted semantics, challenge count and soundness bound; invalid
  dimensions, misaligned columns, non-finite scales, unsupported format pairs,
  out-of-range challenge counts and non-canonical field values are rejected
  fail-closed.
- **H2 (kernel-layout conformance and exact semantics):** decoding the exact
  packed bytes of the existing `QTensor` Q4_0/Q8_0 and `F8Q8Linear` kernels
  reproduces the bytes' dequantized values bit-exact; for integer-valued packed
  entries the field product equals the exact integer matrix product; fractional
  packed scales map through the exact dyadic / 416 embedding in `F_p` and are
  recorded as non-integral, not falsely claimed as integer arithmetic.
- **H3 (1,000 correct products):** 1,000 correct packed products across all
  three eligible format pairs, multiple dimensions and inner depths verify with
  2 challenge vectors and zero failures.
- **H4 (corrupted results detected):** 1,000 deliberately corrupted field
  outputs (entry +/- 1, negation, whole-row perturbation) are rejected by the
  same verifier with zero misses; a genuine chain is still accepted for the
  same seed. The theoretical miss probability for `k` independent uniform
  challenge vectors over `F_p` is at most `p^-k = 2^(-61k)` (for `k=2`,
  `2^-122`), derived from the Freivalds linear-form argument. Detection on the
  fixed deterministic test seeds is empirical evidence, not a proof of zero
  miss for all adversaries; the bound is the claim for an unpredictable beacon
  seed fixed after commitment.
- **H5 (costs measured):** publish measured CPU reference prover time, CPU
  verifier time, challenge overhead per extra challenge vector, and challenge
  payload size; publish the packed decode/prepare cost separately. No dollar
  cost per token is claimed because no token sale, settlement or GPU/model run
  is measured.
- **H6 (declared limits):** verification covers one eligible matrix product
  (`C = A * B^T` in `F_p`) for the packed operands; it does not prove whole-LLM
  inference, GPU rounding semantics, data provenance, hardware attestation, or
  economic security. It binds operands only if the caller commits them (for
  example via an existing `ProofTranscript` or equivalent commitment) and uses
  an unpredictable challenge seed fixed after commitment. Independent security
  review of any on-chain/economic deployment remains required.

## Pre-registered tests and measurements

Integration test `hanzo-engine/tests/poi_lowbit.rs`:

- `test_profile_and_eligibility_record`
- `test_ineligible_inputs_fail_closed`
- `test_verify_1000_correct_products`
- `test_detect_corrupted_results`
- `test_exact_integer_semantics_and_fractional_rejection`
- `test_conformance_with_existing_packed_kernels`

Benchmark example `hanzo-engine/examples/poi_lowbit_bench.rs` measures the
pre-registered shape `t=16, n=16, k=256` with the production `(Q8_0, Q4_0)`
pair and 2 challenge vectors, repeated `--iters 25` (after a warm-up), using the
workspace dev profile (`opt-level = 3`):

```bash
cargo run -q -p hanzo-engine --example poi_lowbit_bench \
  --config 'profile.dev.package.hanzo-engine.debug=0' -- --iters 25
```

The record run uses the workspace dev profile (`opt-level = 3`) with debug
info disabled for the `hanzo-engine` package only, so the large engine test/example
binary fits this host's memory limit; this does not change optimization of the
Rust code or the measured algorithms. The exact same committed sources are
measured.

**Constrained-host fallback (declared before the record run):** the local
Windows host has limited memory and linking the full `hanzo-engine` test/example
binary can fail with a `rustc` allocation failure (the same limitation recorded
on earlier engine bounties). If that happens, the harness may be invoked with
`--test-exe` and `--bench-json` pointing to binaries/JSON produced from the same
committed sources against the same pinned dependency rlibs (for the test:
`hanzo-engine/src/poi_lowbit.rs`, the exact committed `tests/poi_lowbit.rs`
source, real `hanzo-ml`/`hanzo-quant` rlibs built by the workspace, `sha3` and
`float8`; for the benchmark: the exact committed example source compiled with
`opt-level = 3`). `raw_results.json` records `build_mode` and the fallback
note; the default harness path remains direct `cargo test`/`cargo run` for CI
and normal hosts. A fallback record is still compared against the same
pre-registered test and benchmark gates, and current-main CI receipts are
expected to confirm the direct workspace command path before merge.

- `prepare` time: validate + decode both packed matrices + eligibility record;
- CPU reference prover time: exact `C = A * B^T` in `F_p`;
- CPU verifier time: challenge verification with cached prepared operands for
  `k=1`, `k=2`, `k=3` (the separate `prepare` line gives the one-time decode
  cost; total fresh verifier cost is `prepare + verifier_k2`);
- challenge overhead: `(verify k=3 - verify k=1) / 2` and per-vector derived
  challenge size `8 * n` bytes plus 32-byte seed.

The harness also runs the integration tests and checks a clean git tree
(`dirty=false`).

## Pre-registered decision rule

The study is **POSITIVE_IMPLEMENTATION_ONLY** only if:

1. the integration test binary exits 0 and every pre-registered test passes
   with zero failed/skipped/ignored tests;
2. all 1,000 correct products verify and all 1,000 corrupted products are
   rejected in the committed tests;
3. the benchmark example exits 0 with 25 samples for every measured item and
   reports finite positive timings;
4. the git tree is clean (`dirty=false`) at measurement, and no new external
   crate dependency is added to the workspace manifests/lockfile beyond the
   already-pinned toolchain crates (`half`, `float8`, `hanzo-ml`, `hanzo-quant`
   were already dependencies of `hanzo-engine`; `F8Q8Linear::packed_bytes` adds
   no dependency);
5. the specification and scorecard explicitly state accepted numerical
   semantics, the probabilistic soundness bound, and the matrix-product/LLM
   scope limit.

Otherwise the result is **REJECTED_OR_FAILED**.

The verdict is **not** a claim of production readiness, whole-LLM proof,
hardware attestation, economic security or freedom from implementation bugs;
those remain unproven and require separate review and deployment evaluation.

## Honesty rules

- Synthetic packed inputs are clearly marked; conformance tests use the real
  existing quantized kernels, not a reimplementation claim.
- `F_p` arithmetic, not f32 rounding, is the verified semantics. Any GPU kernel
  output in f32/f16 must be separately related to the field result.
- A corrupted-result test on fixed seeds is reported with its measured
  1000/1000 rate and the theoretical `2^-122` (`k=2`) bound separately; the
  empirical run is not substituted for the bound.
- The AI assistant preparing this implementation and harness does not declare
  its own experiments valid; maintainers and independent reviewers decide
  acceptance.
