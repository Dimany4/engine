# Proof-of-AI Low-Bit Verification Profile v1 - Specification

Status: reference implementation for `hanzoai/engine#66` (HIP-1350 execution side).
Profile version string: `hanzo.poi.lowbit/v1`.
Implementation: `hanzo-engine/src/poi_lowbit.rs` (exported as
`hanzo_engine::poi_lowbit`). Coordination counterpart:
`zoo-apps/papers#13` (deterministic, versioned integer matrix-product transcripts).

## 1. Purpose

A proof-bearing forward pass needs a CPU verifier that checks an expensive GPU
matrix product in less work than recomputation. Existing `poi.rs` provides the
Freivalds core over dense `i64` matrices. Real inference kernels instead read
packed low-bit blocks (`Q4_0`, `Q8_0`, and Hanzo's `F8Q8`). This profile extends
the proof-of-inference execution path to those packed formats with an explicit
versioned eligibility record and accepted numerical semantics.

**Scope limit (stated first):** a matrix-product proof is not a proof of a
whole LLM response. Attention, normalization, sampling and state updates are
separate operations and are not covered by this profile. This profile is also
not a hardware attestation, an economic bond/slashing scheme, or a statement
about f32/f16 GPU rounding.

## 2. Packed formats and eligibility

All formats use blocks of `QK_LOWBIT = 32` elements. A matrix is row-major
packed blocks; columns must be divisible by 32. A row is `cols / 32` blocks.

| format | block bytes | layout | dequantized value (`v`) |
|---|---:|---|---|
| `Q4_0` | 18 | little-endian `u16` `d` (binary16), then 16 bytes of nibbles | `((lo_nibble) - 8) * d` for `j = 0..15`, `((hi_nibble) - 8) * d` for `j = 16..31` |
| `Q8_0` | 34 | little-endian `u16` `d` (binary16), then 32 signed `i8` | `q[j] * d` |
| `F8Q8` | 33 | `F8E4M3` scale byte `e`, then 32 signed `i8` | `q[j] * (e / F8E4M3::MAX)` |

The layouts are those of the existing kernels: `hanzo_ml::quantized::k_quants`
(`BlockQ4_0`, `BlockQ8_0`, `GgmlType::to_float`) and
`hanzo_quant::f8q8::BlockF8Q8` (`dq_d()`). For `F8E4M3` in the pinned `float8`
crate, `F8E4M3::MAX = 416 = 2^5 * 13`.

**Matrix product orientation:** `A` is a packed `[t x k]` row-major matrix;
`B` is a packed `[n x k]` row-major matrix (transposed weight rows, contiguous
along the inner dimension `k`, exactly as the existing `vec_dot(k, weight_row,
activation_row)` kernels read them). The verified product is

```
C[t x n] = A[t x k] * B[n x k]^T
```

**Eligible v1 profile (also exposed as `LOWBIT_PROFILE_V1`):**

- required format pairs `(A, B)`:
  - `(Q8_0, Q4_0)` - GGML Q4_0 weight x Q8_0 activation kernel pair;
  - `(Q8_0, Q8_0)` - Q8_0 weight x Q8_0 activation pair;
  - `(Q8_0, F8Q8)` - Hanzo F8Q8 weight x Q8_0 activation pair;
- `1 <= t, n <= 65536`; `1 <= k <= 65536`; `k % 32 == 0`;
- every block scale is finite (`NaN` and `Inf` are rejected; zero and
  negative finite scales are valid exact values);
- output is a canonical `FieldMatrix` with every entry `< p`;
- `1 <= challenge_vectors <= 8`, default `2`;
- finite field `p = 2^61 - 1`, the Mersenne prime already used by `poi.rs`.

Anything outside this set fails closed with a typed `LowBitError`
(`ZeroDimension`, `MisalignedColumns`, `LengthMismatch`, `NonFiniteScale`,
`ProfileIneligible`, `ShapeMismatch`, `InvalidFieldValue`). Preparation rejects
ineligible pairs/dimensions; verification rejects bad shapes/challenge counts.

## 3. Exact rational-to-field embedding

The field characteristic `p = 2^61 - 1` is odd, so 2 and 13 are invertible
modulo `p`.

- A finite binary16 value has an exact representation `mant * 2^exp`:
  - subnormal (`exp_field = 0`): `mant = frac`, `exp = -24` (zero maps to 0);
  - normal (`1 <= exp_field <= 30`): `mant = 1024 + frac`, `exp = exp_field - 25`;
  - sign bit applies to `mant`; `exp_field = 31` is NaN/Inf and rejected.
- A finite `F8E4M3` byte is converted exactly to its binary16 bits by the
  pinned `float8` crate (`F8E4M3::to_f16`), then decoded as above and divided
  by `F8E4M3::MAX` (416) in `F_p` by multiplying by `416^-1 mod p`.
- Each packed entry `q * scale` is mapped by the canonical ring homomorphism
  `phi` from rationals with denominators dividing powers of 2 and 13 into
  `F_p`. Powers of 2 use modular inverses (`2^-1 = (p+1)/2`); no floating point
  rounding occurs in this path.
- `phi` respects addition and multiplication, so the field matrices satisfy
  `phi(A * B^T) = phi(A) * phi(B)^T` arithmetic. `prepare` decodes both operands
  once into `F_p`; no f32 operation is used for verification.

### Accepted numerical semantics

The profile certifies the statement

```
C_field == A_field * B_field^T   (over F_p)
```

for the exact dequantized values of the packed blocks. It is **not** the
`f32`/`f16` rounding semantics of a GPU `vec_dot`/GEMM kernel.

- When all decoded operand entries are integers (recorded in
  `LowBitEligibility::{a_integer_valued,b_integer_valued}`) and the product
  difference magnitude is below `p`, field equality is identical to exact
  integer matrix multiplication.
- For fractional packed scales (the common production case), equality is in the
  exact rational-embedding image modulo `p`. The probability bound in section 4
  applies to the field statement. A deployment that needs declared rational or
  integer semantics must also enforce its own magnitude/reconstruction bound
  and report `a_integer_valued`/`b_integer_valued`.
- A fast GPU kernel producing rounded f32 outputs must either emit exact block
  partial sums / canonical field outputs or be related to the field result by a
  separately specified and measured rounding argument. Such an argument is out
  of scope for v1.

The profile's eligibility record (`LowBitEligibility`) includes profile
version, field modulus, formats, output shape, inner dimension, integer-valued
flags, default challenge count, soundness exponent bits, accepted semantantics
string and scope-limit string.

## 4. Challenge and soundness

The verifier derives `k` challenge vectors `r^(1)..r^(k)` with
`crate::poi::derive_challenges_keccak(seed, n, k)` (byte-for-byte the existing
cross-language derivation: `h = keccak256(seed || BE32(j) || BE64(i))`,
`r[j][i] = BE_u64(h[..8]) mod p`). The caller supplies a `seed` that is
unpredictable before the prover commits the operands/output (for example
`keccak(beacon || task || transcript_root)`); a prover that knows the seed
before choosing the fake output can defeat any Freivalds check. The seed and
operand commitment binding are caller responsibilities; this module is the
challenge/verification core and does not itself provide a Merkle transcript.

For one vector `r` of length `n`:

```
v = B_field^T r            (length k)
lhs = A_field v            (length t)
rhs = C_field r            (length t)
accept iff lhs == rhs
```

Work is `O(t*k + n*k + t*n)` field operations, versus `O(t*k*n)` for exact
product recomputation. The verifier accepts iff every one of the `k` vectors
passes.

**Soundness bound (probabilistic):** let `D = C_field - A_field B_field^T` be
nonzero over `F_p`. At least one row `d_i` of `D` is a nonzero linear form in
`r`. For uniformly random `r in F_p^n`, `Pr[d_i . r = 0] = 1/p`; by union over
the vectors (independent derivations), the probability that all `k` challenge
vectors are orthogonal to `D` is at most `p^-k = 2^(-61k)`. With the default
`k = 2`, the miss probability is at most `2^-122` (about `1.9e-37`). This bound
is conditioned on a seed chosen after commitment; it is not a deterministic
guarantee and does not cover hash collisions in the challenge derivation beyond
the assumed security of keccak.

## 5. API summary (`hanzo_engine::poi_lowbit`)

- `LOWBIT_PROFILE_V1: LowBitProfile` - immutable profile constants and strings.
- `PackedFormat::{Q4_0, Q8_0, F8Q8}` with `name()`, `block_elems()`,
  `block_bytes()`.
- `LowBitMatrix::from_packed(format, rows, cols, bytes)` - validates layout and
  finite scales; rejects non-canonical/ineligible input fail-closed.
- `LowBitMatrix::{format, rows, cols, blocks_per_row, data, to_f32_vec,
  decode_field, all_entries_integral}`.
- `FieldMatrix::{new, rows, cols, data, get, set}` - canonical entries `< p`.
- `LowBitPrepared::{prepare, eligibility, output_shape, exact_product, verify}`
  - decode once, produce the exact reference product, and run challenge checks.
- `verify_lowbit_product(a, b, c, seed, challenge_vectors)` - convenience.
- `soundness_error_bits(k) -> Option<u32>` - returns `61*k` within `1..=8`.
- Existing `hanzo_quant::f8q8::F8Q8Linear::packed_bytes(&self) -> &[u8]` exposes
  the exact 33-byte packed blocks the F8Q8 kernel reads; no new crate dependency
  is introduced.

Errors are typed, non-panicking results for malformed input; `prepare` and
`verify` check shapes and bounds and return `Err(..)` rather than indexing out
of bounds.

## 6. Cost model and measured quantities

Work units for a product `t x k` by `n x k`:

- `prepare`: decode `t*k + n*k` entries exactly into `F_p` plus validation and
  integrality scan; `O(t*k + n*k)`.
- CPU reference prover (`exact_product`): `t*k*n` field multiply-adds; this is
  not a GPU kernel timing.
- CPU verifier per challenge vector: `n*k + t*k + t*n` field multiply-adds plus
  `k*...` challenge derivation cost; `k` vectors multiply the field work by
  `k` (challenge overhead is linear in `k`, independent of `t*k*n`).
- Challenge payload: a 32-byte seed + challenge count; derived vectors are
  `k * n * 8` bytes if materialized, but can be re-derived from the seed by the
  verifier.

The benchmark example measures `prepare`, CPU reference prover,
verifier `k=1,2,3`, and challenge overhead on the local host with the shape and
iteration count fixed in the pre-registration. No GPU/model/token-cost claim is
made.

## 7. What remains unproven / limits

- **Not a whole-LLM proof.** Only one eligible matrix product is checked.
  Attention, normalization, sampling, KV state updates, tokenization and output
  correctness are outside this profile.
- **Not f32 kernel semantics.** The proof is over exact packed-block rational
  images in `F_p`. It does not prove a GPU kernel's f32/f16 rounding or even
  that a GPU executed this exact product unless operands/output are bound to a
  transcript and the kernel emits the claimed values.
- **Commitment/challenge binding is caller responsibility.** `poi_lowbit`
  verifies a supplied `(A, B, C)`; it does not build a Merkle transcript or
  choose a beacon. The existing `poi_transcript` is the integer transcript
  layer; a low-bit transcript leaf/wiring is future work. If the seed is known
  before commitment, soundness is void.
- **Fixed-seed test detection is empirical.** The 1,000/1,000 corrupted-result
  test result is not a substitute for the `p^-k` bound; an adversary with
  unbounded compute and knowledge of the seed could construct a false output
  that passes for that fixed seed.
- **No independent security audit, no hardware attestation, no economic
  security, no on-chain precompile integration, no real model/GPU benchmark.**
  These are required separately before any production/real-funds claim.
- **Integer equality condition.** `F_p` equality equals exact integer equality
  only when entries are integral and the difference bound is below `p`
  (noted in `LowBitEligibility`); fractional-scale products are exact modulo
  `p`, not equality in the rationals by themselves.
- **Malformed packed data.** `from_packed` validates finite scales and layout;
  scales with negative zero are accepted as zero; pathological but finite
  binary16 values are exact rationals and mapped faithfully. No claim is made
  that the verifier repairs or validates quantization quality.

## 8. Versioning

The profile is versioned by `hanzo.poi.lowbit/v1`. Any change to the digest
input, field modulus, packed layouts, embedding, eligibility allowlist,
dimension bounds or soundness parameters requires a new version string and a
re-run of the pre-registered harness; v1 behavior must not silently change.
