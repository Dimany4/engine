# Proof of AI: CPU-verifiable packed low-bit matrix products (`hanzoai/engine#66`)

**Issue:** [hanzoai/engine#66](https://github.com/hanzoai/engine/issues/66) (HIP-1350, p0, proof-of-ai, research)  
**Paper counterpart:** [zoo-apps/papers#13](https://github.com/zoo-apps/papers/issues/13) (deterministic, versioned integer matrix-product transcripts with Freivalds-style challenge checks)  
**Implementation:** [`hanzo-engine/src/poi_lowbit.rs`](../../hanzo-engine/src/poi_lowbit.rs) (exported from `hanzo_engine::poi_lowbit`) + `F8Q8Linear::packed_bytes()` in [`hanzo-quant/src/f8q8/mod.rs`](../../hanzo-quant/src/f8q8/mod.rs)  
**Tests / benchmark:** [`hanzo-engine/tests/poi_lowbit.rs`](../../hanzo-engine/tests/poi_lowbit.rs), [`hanzo-engine/examples/poi_lowbit_bench.rs`](../../hanzo-engine/examples/poi_lowbit_bench.rs)  
**Research files:** [`PREREGISTRATION.md`](./PREREGISTRATION.md), [`SPEC.md`](./SPEC.md), [`raw_results.json`](./raw_results.json), [`scorecard.md`](./scorecard.md), harness [`scripts/poi_lowbit_prereg.py`](../../scripts/poi_lowbit_prereg.py)  
**License:** repository license (`MIT`, with `LICENSE-APACHE` in the tree); Cargo dependencies unchanged (`Cargo.toml`, `Cargo.lock` unchanged vs `284afcc`); no new external crate, model weights, dataset, trace or vendor SDK code.

---

## 1. What this delivers

`hanzo.poi.lowbit/v1` is a dedicated execution-side verification profile for the
engine's **existing packed low-bit formats**:

- `Q4_0` (18-byte blocks: f16 scale + 16 packed nibble bytes, 32 elements),
- `Q8_0` (34-byte blocks: f16 scale + 32 signed i8, 32 elements),
- Hanzo `F8Q8` (33-byte blocks: `F8E4M3` scale byte + 32 signed i8, 32 elements).

The verifier checks an eligible matrix product `C[t x n] = A[t x k] * B[n x k]^T`
(rows contiguous along `k`, exactly how the existing `vec_dot` kernels consume
packed rows) with a Freivalds-style challenge over `F_p`, `p = 2^61 - 1`:

1. **Explicit profile/eligibility record.** `LOWBIT_PROFILE_V1` fixes the field,
   block geometry, eligible `(A, B)` format pairs `(Q8_0, Q4_0)`, `(Q8_0, Q8_0)`,
   `(Q8_0, F8Q8)`, dimension bounds (`k, t, n <= 65536`, `k % 32 == 0`), finite
   scale requirement, accepted semantics, challenge range (`1..=8`, default 2)
   and soundness bound. `LowBitPrepared::eligibility()` returns the concrete
   eligibility record for a prepared product.
2. **Exact packed-block semantics in `F_p`.** Each packed entry is decoded
   exactly from its block scale (binary16 mantissa/exponent for Q4_0/Q8_0;
   `F8E4M3` value divided by `F8E4M3::MAX = 416 = 2^5 * 13` for F8Q8) and
   embedded in `F_p` by the canonical rational ring homomorphism (2 and 13 are
   invertible modulo `p`). Verification uses exact `u128` field arithmetic, not
   f32 rounding.
3. **Freivalds challenge verifier.** `LowBitPrepared::verify` derives `k`
   challenge vectors with the existing `poi::derive_challenges_keccak` and checks
   `C r == A (B^T r)` in `O(t*k + n*k + t*n)` field operations per vector versus
   `O(t*k*n)` for exact product recomputation. A caller passes a seed that is
   unpredictable before commitment; fixed-seed tests are labelled empirical.
4. **Kernel conformance and byte accessor.** `F8Q8Linear::packed_bytes()` exposes
   the exact 33-byte packed blocks the F8Q8 kernel reads. Tests round-trip real
   `QTensor` Q4_0/Q8_0 bytes and real `F8Q8Linear` bytes through the profile and
   compare dequantized values bit-for-bit with the existing kernels.
5. **Research artifact.** Pre-registration fixed before the record run, versioned
   specification, reproducible stdlib harness, clean-commit `raw_results.json`,
   generated `scorecard.md` and this README.

## 2. Acceptance mapping

| Acceptance requirement in `hanzoai/engine#66` | Implementation / evidence |
|---|---|
| Freivalds-style verification over an explicitly chosen finite field | `F_p`, `p = 2^61 - 1`; `LowBitPrepared::verify`; `SPEC.md` sections 3-4; `test_profile_and_eligibility_record` |
| using existing packed low-bit kernels with dedicated profile recording eligibility | `Q4_0`, `Q8_0`, `F8Q8` layouts from `hanzo_ml::quantized::k_quants` and `hanzo_quant::f8q8`; `LOWBIT_PROFILE_V1` + `LowBitEligibility`; `test_conformance_with_existing_packed_kernels` bit-exact dequant comparison via real `QTensor`/`F8Q8Linear`; `test_ineligible_inputs_fail_closed` |
| verify 1,000 correct products | `test_verify_1000_correct_products`: **1000 / 1000** verified across all 3 format pairs and varied `t, n, k` (counts `[334, 333, 333]`) |
| detect deliberately corrupted results | `test_detect_corrupted_results`: **1000 / 1000** corrupted outputs rejected (entry +/-1, negation, whole-row perturbation) with 2 challenge vectors |
| documented probabilistic soundness bound | `SPEC.md` section 4 and `scorecard.md`: `<= 1/p = 2^-61` per uniform challenge vector; `<= p^-k = 2^-122` for default `k=2` (requires post-commitment unpredictable seed) |
| publish prover cost | CPU reference exact-product prover median **163,900 ns** for `16 x 256` by `16 x 256` (`~6,101 ops/s`); GPU prover time **NOT_MEASURED** (no GPU) |
| publish CPU verifier cost | **63,200 ns** prepare/decode once + **71,400 ns** verification at `k=2` (cached prepare; ~14,006 ops/s verify-only; total fresh verifier = 134,600 ns); `k=1` 36,400 ns, `k=3` 106,900 ns |
| publish challenge overhead | **35,250 ns** median per extra challenge vector (`(k=3 - k=1)/2`), 128 derived challenge bytes/vector (`256` for `k=2`) + 32-byte seed; 8,448 field multiply-adds/vector for this shape |
| publish accepted numerical semantics | Exact packed-block rational embedding in `F_p`; equals exact integer multiplication when entries are integral and difference bound `< p`; **not** f32/f16 GPU rounding semantics (`SPEC.md` sections 2-3) |
| state proof limits explicitly | matrix product only; **not** a proof of a whole LLM response; no attention/normalization/sampling/state updates; no commitment/beacon; no hardware attestation/economic security; no GPU/model measurement; see `SPEC.md` section 7 and `scorecard.md` |

## 3. Measured results (clean commit `c8f520a`, `dirty=false`)

Raw values are in [`raw_results.json`](./raw_results.json); the rendered summary
is [`scorecard.md`](./scorecard.md). Local host: Windows `amd64`, `rustc/cargo
1.99.1`, CPU-only, no model weights, workspace dev profile optimization
(`opt-level=3`).

| Gate | Measured | Result |
|---|---|---|
| integration tests | 6 passed / 0 failed / 0 ignored | PASS |
| correct packed products verified | 1000 / 1000 (`[334, 333, 333]` across the 3 pairs) | PASS |
| corrupted packed products rejected | 1000 / 1000 with `k=2` | PASS |
| conformance with real kernels | bit-exact dequant for `QTensor` Q4_0/Q8_0 and `F8Q8Linear`; packed bytes verified | PASS |
| exact integer semantics | integer-valued packed blocks match independent integer product; fractional scales flagged non-integral | PASS |
| fail-closed eligibility | bad dims/length/non-finite scales/unsupported pairs/bad challenge counts reject | PASS |
| `Cargo.toml` / `Cargo.lock` vs `284afcc` | no change | PASS |
| clean tree at measurement | `dirty=false` | PASS |

### CPU benchmark (`16 x 256` * `16 x 256`, `(Q8_0, Q4_0)`, 25 samples, warm-up 3)

| Metric | Median ns | Min ns | Max ns | Mean ns | Median ops/s |
|---|---:|---:|---:|---:|---:|
| prepare (validate + decode both operands) | 63,200 | 61,800 | 98,800 | 65,128 | 15,822.78 |
| CPU reference prover (exact field product) | 163,900 | 162,700 | 169,700 | 164,364 | 6,101.28 |
| CPU verifier (cached prepare, k=1) | 36,400 | 36,000 | 40,900 | 36,832 | 27,472.53 |
| CPU verifier (cached prepare, k=2) | 71,400 | 70,700 | 74,000 | 71,556 | 14,005.60 |
| CPU verifier (cached prepare, k=3) | 106,900 | 106,000 | 109,800 | 107,208 | 9,354.54 |

- Challenge overhead: **35,250 ns/extra vector** median (`(106,900 - 36,400) / 2`);
  128 challenge bytes/vector (derived from a 32-byte seed; 256 bytes for `k=2`);
  8,448 field multiply-adds per vector for this shape.
- CPU reference prover / verifier(k=2) median ratio: **2.30x** (naive CPU
  reference prover; not a GPU kernel timing).
- Soundness: per vector `<= 1/p = 2^-61`; default `k=2` `<= 2^-122`.

### Local build honesty note

On this constrained Windows host, `rustc` hit an allocation failure while
building/linking the full `hanzo-engine` test/example binary (the same local
memory limitation seen on earlier engine bounties). The record run therefore
used the declared constrained-host fallback: the **exact committed**
`hanzo-engine/tests/poi_lowbit.rs` source was compiled directly with `rustc`
against the exact committed `poi_lowbit.rs` module source and the real
`hanzo-ml`/`hanzo-quant`/`sha3`/`float8` rlibs already built by the workspace;
the **exact committed** benchmark example source was compiled with `opt-level=3`
against the same module source. `raw_results.json` records
`build_mode = prebuilt-local-rustc-fallback` and the note; the default harness
path remains direct `cargo test -p hanzo-engine --test poi_lowbit` and
`cargo run -q -p hanzo-engine --example poi_lowbit_bench`. Current-main CI
receipts should confirm the direct workspace command path before merge.

## 4. Five-dimension scorecard reading

- **Cost:** no token sale, settlement or GPU/model run on this host, so no
  dollars-per-million-tokens number is claimed; CPU timings above give the
  compute cost profile of verification. GPU kernel/prover cost is
  `NOT_MEASURED`.
- **Performance:** CPU verifier `k=2` 71.4 µs verify + 63.2 µs prepare for a
  `16 x 256` by `16 x 256` pair; challenge overhead 35.25 µs/extra vector.
  GPU prover, TTFT, throughput, tail latency and completion rate are
  `NOT_MEASURED`.
- **Trust:** 6/6 integration tests, 1000/1000 correct products verified,
  1000/1000 corrupted products rejected, fail-closed eligibility and exact
  integer/conformance checks; theoretical miss `<= 2^-122` for `k=2` with a
  post-commitment unpredictable seed.
- **Decentralization:** CPU verification is pure field arithmetic in the engine
  crate; no network or Hanzo-operated service is called. Seed/commitment binding
  is caller-supplied (existing `poi_transcript` is the integer transcript layer;
  low-bit transcript wiring is future work).
- **Sovereignty:** versioned `hanzo.poi.lowbit/v1` spec, reproducible harness,
  clean-commit raw data; repo license retained; no model weights/datasets/vendor
  SDK copied.

## 5. Declared limits / what remains unproven

- **Not a whole-LLM proof.** Only one eligible matrix product is checked;
  attention, normalization, sampling, KV state and output correctness are out of
  scope.
- **Not f32 kernel semantics.** The proof is over exact packed-block rational
  images in `F_p`; it does not certify a GPU kernel's f32/f16 rounding unless
  the kernel emits exact block partial sums/field values or a separate rounding
  argument is verified.
- **Commitment/seed binding is caller responsibility.** `poi_lowbit` verifies a
  supplied `(A, B, C)`; no Merkle transcript or beacon is built here. If the
  seed is predictable before commitment, Freivalds soundness does not hold.
- **Fixed-seed corruption detection is empirical.** The 1000/1000 rejection on
  deterministic seeds is evidence; the stated guarantee is the `p^-k` bound
  under a uniform post-commitment challenge.
- **No GPU, no model weights, no external audit, no hardware attestation, no
  economic bond, no on-chain precompile integration.** None is claimed; all
  require separate work before production or real-funds use.
- **AI assistance:** implementation, tests, spec, benchmark and harness were
  prepared by an AI assistant; the assistant does not declare its own
  experiments valid; maintainers and independent reviewers decide acceptance.

## 6. Reproduction

```bash
# Default workspace commands (on a machine with enough memory for the engine test/example binary)
cargo test -p hanzo-engine --test poi_lowbit \
  --config 'profile.dev.package.hanzo-engine.debug=0' -- --nocapture
cargo run -q -p hanzo-engine \
  --config 'profile.dev.package.hanzo-engine.debug=0' \
  --example poi_lowbit_bench -- --iters 25

# Full pre-registered harness (writes raw_results.json and scorecard.md):
python scripts/poi_lowbit_prereg.py --out-dir <temp-dir>

# Constrained-host fallback flags used for this local receipt:
#   --test-exe <prebuilt integration-test exe> --bench-json <prebuilt benchmark json>
#   --fallback-note "<explicit note>"
```
