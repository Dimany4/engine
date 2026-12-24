//! Proof-of-Inference LOW-BIT verification profile (`hanzo.poi.lowbit/v1`).
//!
//! The integer Freivalds core in [`crate::poi`] checks `C = A * B` for dense
//! `i64` matrices. Production CNF/GGUF inference instead consumes *packed* low-bit
//! blocks: `Q4_0` and `Q8_0` (`hanzo_ml::quantized::k_quants`) and Hanzo's
//! `F8Q8` (`hanzo_quant::f8q8::BlockF8Q8`). This module defines the dedicated,
//! versioned verification profile for those kernels and records exactly what is
//! eligible.
//!
//! ## Accepted numerical semantics
//!
//! A packed block decodes to an **exact rational** value:
//!
//! * `Q4_0`: `((nibble) - 8) * d`, where `d` is the little-endian `f16` scale;
//! * `Q8_0`: `q_i8 * d`, where `d` is the little-endian `f16` scale;
//! * `F8Q8`: `q_i8 * (d_f8 / 416)`, where `d_f8` is `F8E4M3::MAX = 416` and the
//!   block layout is the 33-byte `repr(C)` `BlockF8Q8` of `hanzo-quant`.
//!
//! Every finite `f16`/`E4M3` value is dyadic (or dyadic divided by `416 = 2^5 * 13`),
//! and both 2 and 13 are invertible modulo `p = 2^61 - 1`. The profile embeds each
//! dequantized entry into `F_p` through that canonical ring homomorphism and
//! verifies the matrix-product equality **in `F_p`**. For operands and output
//! whose entries are integers and whose difference bound is below `p`, this is
//! identically the exact integer matrix product. It is **not** the `f32`/`f16`
//! rounding semantics of any GPU kernel: a fast kernel's rounded output must be
//! checked separately (or must emit the exact block partial sums / field values).
//!
//! A matrix-product proof is not a proof of a whole LLM response: attention,
//! normalization, sampling and state updates are separate operations.
//!
//! ## Orientation
//!
//! Packed rows are contiguous along the inner dimension `k` (32 elements per
//! block), exactly how the existing `vec_dot(k, weight_row, activation_row)`
//! kernels consume them. `A` is a packed `[t x k]` row-major matrix; `B` is a
//! packed `[n x k]` row-major matrix (the transposed weight layout). The product
//! is `C[t x n] = A * B^T`. Eligible (A, B) format pairs are those with an
//! existing packed dot kernel: `(Q8_0, Q4_0)`, `(Q8_0, Q8_0)` and
//! `(Q8_0, F8Q8)` (activations `Q8_0`, weights `Q4_0` / `Q8_0` / `F8Q8`).
//!
//! ## Soundness
//!
//! For field matrices `A`, `B`, `C` with `C != A * B^T` over `F_p`, a uniformly
//! random challenge vector `r in F_p^n` satisfies `C r = A (B^T r)` with
//! probability at most `1/p = 2^-61` (at least one row of `C - A B^T` is a
//! non-zero linear form in `r`). With `k` independent challenge vectors derived
//! by [`crate::poi::derive_challenges_keccak`] from a seed that is unpredictable
//! before the prover commits, the error is at most `p^-k = 2^(-61k)`; the default
//! `k = 2` gives `2^-122`. This is a probabilistic soundness bound, not a
//! deterministic guarantee and not a claim about any other protocol layer.

use crate::poi::{derive_challenges_keccak, P};
use float8::F8E4M3;
use half::f16;
use std::fmt;

/// Version tag of the low-bit verification profile and its domain strings.
pub const LOWBIT_PROFILE_VERSION: &str = "hanzo.poi.lowbit/v1";
/// Elements per packed block for every format in this profile.
pub const QK_LOWBIT: usize = 32;
/// Maximum inner dimension `k` accepted by the v1 profile.
pub const MAX_INNER_DIM: usize = 65_536;
/// Maximum rows of either operand accepted by the v1 profile.
pub const MAX_LOWBIT_ROWS: usize = 65_536;
/// Default number of independent challenge vectors.
pub const DEFAULT_CHALLENGE_VECTORS: usize = 2;
/// Maximum challenge vectors accepted in one verification call.
pub const MAX_CHALLENGE_VECTORS: usize = 8;
/// `F8Q8` scale denominator: `F8E4M3::MAX = 416 = 2^5 * 13`.
pub const F8Q8_SCALE_DENOM: i128 = 416;

/// A packed low-bit block format eligible for the v1 verification profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackedFormat {
    Q4_0,
    Q8_0,
    F8Q8,
}

impl PackedFormat {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Q4_0 => "Q4_0",
            Self::Q8_0 => "Q8_0",
            Self::F8Q8 => "F8Q8",
        }
    }

    pub const fn block_elems(self) -> usize {
        QK_LOWBIT
    }

    pub const fn block_bytes(self) -> usize {
        match self {
            Self::Q4_0 => 18,
            Self::Q8_0 => 34,
            Self::F8Q8 => 33,
        }
    }
}

/// The only `(A, B)` format pairs eligible in v1. `A` is the activation matrix
/// (`Q8_0`), `B` is the weight matrix stored as `[n x k]` (`Q4_0`, `Q8_0` or
/// `F8Q8`). Each pair has a real packed dot kernel in the tree.
pub const ELIGIBLE_FORMAT_PAIRS: &[(PackedFormat, PackedFormat)] = &[
    (PackedFormat::Q8_0, PackedFormat::Q4_0),
    (PackedFormat::Q8_0, PackedFormat::Q8_0),
    (PackedFormat::Q8_0, PackedFormat::F8Q8),
];

/// Versioned description of everything eligible in the v1 profile.
#[derive(Clone, Copy, Debug)]
pub struct LowBitProfile {
    pub version: &'static str,
    pub field_modulus: u64,
    pub field_characteristic_exponent: u32,
    pub block_elems: usize,
    pub eligible_format_pairs: &'static [(PackedFormat, PackedFormat)],
    pub max_inner_dim: usize,
    pub max_rows: usize,
    pub default_challenge_vectors: usize,
    pub max_challenge_vectors: usize,
    pub eligibility_rule: &'static str,
    pub accepted_semantics: &'static str,
    pub soundness_bound: &'static str,
    pub scope_limit: &'static str,
}

/// The single v1 profile constant. Record this value with any proof claim.
pub const LOWBIT_PROFILE_V1: LowBitProfile = LowBitProfile {
    version: LOWBIT_PROFILE_VERSION,
    field_modulus: P,
    field_characteristic_exponent: 61,
    block_elems: QK_LOWBIT,
    eligible_format_pairs: ELIGIBLE_FORMAT_PAIRS,
    max_inner_dim: MAX_INNER_DIM,
    max_rows: MAX_LOWBIT_ROWS,
    default_challenge_vectors: DEFAULT_CHALLENGE_VECTORS,
    max_challenge_vectors: MAX_CHALLENGE_VECTORS,
    eligibility_rule: "A is Q8_0 [t x k]; B is Q4_0, Q8_0 or F8Q8 [n x k] (transposed weight); cols % 32 == 0; 1 <= t,n <= 65536; k <= 65536; every block scale finite (no NaN/Inf); output is a canonical FieldMatrix (entries < p); 1 <= challenge_vectors <= 8.",
    accepted_semantics: "Packed blocks decode to exact rational values (f16 scale for Q4_0/Q8_0; F8E4M3 scale / 416 for F8Q8), embedded in F_p by the canonical homomorphism (2 and 13 invertible mod p). Verified statement: C_field == A_field * B_field^T in F_p. It equals exact integer multiplication when entries are integral and the difference bound is < p. It is NOT the f32/f16 rounding semantics of a GPU kernel.",
    soundness_bound: "Per challenge vector over uniform F_p (p=2^61-1): error <= 1/p = 2^-61. With k independent beacon-derived vectors: error <= p^-k = 2^(-61k); default k=2 gives 2^-122. Probabilistic, not a deterministic guarantee.",
    scope_limit: "A matrix-product proof is not a proof of a whole LLM response: attention, normalization, sampling and state updates are separate operations and are not covered by this profile.",
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LowBitError {
    ZeroDimension,
    MisalignedColumns { cols: usize },
    LengthMismatch { expected: usize, got: usize },
    NonFiniteScale { row: usize, block: usize },
    ProfileIneligible(String),
    ShapeMismatch(String),
    InvalidFieldValue { row: usize, col: usize },
}

impl fmt::Display for LowBitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDimension => write!(f, "low-bit matrix dimensions must be non-zero"),
            Self::MisalignedColumns { cols } => {
                write!(f, "low-bit matrix columns {cols} must be divisible by {QK_LOWBIT}")
            }
            Self::LengthMismatch { expected, got } => {
                write!(f, "low-bit packed length {got}, expected {expected}")
            }
            Self::NonFiniteScale { row, block } => {
                write!(f, "non-finite block scale at row {row}, block {block}")
            }
            Self::ProfileIneligible(why) => write!(f, "product ineligible for v1 profile: {why}"),
            Self::ShapeMismatch(why) => write!(f, "matrix shape mismatch: {why}"),
            Self::InvalidFieldValue { row, col } => {
                write!(f, "field value at ({row},{col}) is not canonical (< p)")
            }
        }
    }
}

impl std::error::Error for LowBitError {}

#[inline]
fn fadd(a: u64, b: u64) -> u64 {
    let s = a + b;
    if s >= P { s - P } else { s }
}

#[inline]
fn fneg(a: u64) -> u64 {
    if a == 0 { 0 } else { P - a }
}

#[inline]
fn fmul(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}

fn fpow(mut base: u64, mut exp: u64) -> u64 {
    let mut out = 1u64;
    while exp > 0 {
        if exp & 1 == 1 {
            out = fmul(out, base);
        }
        base = fmul(base, base);
        exp >>= 1;
    }
    out
}

#[inline]
fn finv(a: u64) -> u64 {
    fpow(a, P - 2)
}

#[inline]
fn mul_pow2(x: u64, exp: i32) -> u64 {
    if exp >= 0 {
        fmul(x, ((1u128 << exp) % P as u128) as u64)
    } else {
        // exp is in [-24, 5] for finite binary16 values in this profile.
        let inv2 = (P + 1) / 2; // 2^-1 mod p
        let mut out = x;
        for _ in 0..(-exp) {
            out = fmul(out, inv2);
        }
        out
    }
}

#[inline]
fn mul_signed_q(scale: u64, q: i64) -> u64 {
    if q >= 0 {
        fmul(scale, q as u64)
    } else {
        fneg(fmul(scale, (-q) as u64))
    }
}

/// Exact rational value of finite binary16 bits as `mant * 2^exp`.
/// Returns `None` for NaN/Inf.
fn f16_rat_bits(bits: u16) -> Option<(i128, i32)> {
    let exp_field = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x3ff) as i128;
    let sign = (bits >> 15) & 1 != 0;
    let (mut mant, exp) = if exp_field == 0 {
        if frac == 0 {
            return Some((0, 0));
        }
        (frac, -24)
    } else if exp_field == 31 {
        return None;
    } else {
        (1024 + frac, exp_field - 25)
    };
    if sign {
        mant = -mant;
    }
    Some((mant, exp))
}

/// Embed `mant * 2^exp` exactly into `F_p`.
fn dyadic_to_field(mant: i128, exp: i32) -> u64 {
    if mant == 0 {
        return 0;
    }
    let mag = mant.unsigned_abs() as u64;
    let f = mul_pow2(mag, exp);
    if mant < 0 { fneg(f) } else { f }
}

fn f16_bits_to_field(bits: u16) -> Option<u64> {
    let (mant, exp) = f16_rat_bits(bits)?;
    Some(dyadic_to_field(mant, exp))
}

fn f8q8_scale_field(scale_bits: u8, inv_max: u64) -> Option<u64> {
    let f = F8E4M3::from_bits(scale_bits);
    if !f.is_finite() {
        return None;
    }
    let bits = f.to_f16().to_bits();
    let (mant, exp) = f16_rat_bits(bits)?;
    Some(fmul(dyadic_to_field(mant, exp), inv_max))
}

fn f8q8_inv_max() -> u64 {
    let bits = F8E4M3::MAX.to_f16().to_bits();
    let max_val = f16_bits_to_field(bits).expect("F8E4M3::MAX is finite");
    finv(max_val)
}

fn is_eligible_pair(a: PackedFormat, b: PackedFormat) -> bool {
    ELIGIBLE_FORMAT_PAIRS.contains(&(a, b))
}

/// A packed low-bit matrix in one of the existing kernel layouts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LowBitMatrix {
    format: PackedFormat,
    rows: usize,
    cols: usize,
    data: Vec<u8>,
}

impl LowBitMatrix {
    /// Validate and own `data` as row-major packed blocks for `format`.
    /// Rejects zero dimensions, columns not divisible by 32, wrong length and
    /// any NaN/Inf block scale. Validates each block's scale once.
    pub fn from_packed(
        format: PackedFormat,
        rows: usize,
        cols: usize,
        data: &[u8],
    ) -> Result<Self, LowBitError> {
        if rows == 0 || cols == 0 {
            return Err(LowBitError::ZeroDimension);
        }
        if cols % QK_LOWBIT != 0 {
            return Err(LowBitError::MisalignedColumns { cols });
        }
        let bpr = cols / QK_LOWBIT;
        let blocks = rows
            .checked_mul(bpr)
            .ok_or_else(|| LowBitError::ProfileIneligible("dimension overflow".into()))?;
        let expected = blocks
            .checked_mul(format.block_bytes())
            .ok_or_else(|| LowBitError::ProfileIneligible("byte length overflow".into()))?;
        if data.len() != expected {
            return Err(LowBitError::LengthMismatch { expected, got: data.len() });
        }
        let mut off = 0usize;
        for row in 0..rows {
            for block in 0..bpr {
                match format {
                    PackedFormat::Q4_0 | PackedFormat::Q8_0 => {
                        let bits = u16::from_le_bytes([data[off], data[off + 1]]);
                        if (bits & 0x7c00) == 0x7c00 {
                            return Err(LowBitError::NonFiniteScale { row, block });
                        }
                    }
                    PackedFormat::F8Q8 => {
                        if !F8E4M3::from_bits(data[off]).is_finite() {
                            return Err(LowBitError::NonFiniteScale { row, block });
                        }
                    }
                }
                off += format.block_bytes();
            }
        }
        Ok(Self { format, rows, cols, data: data.to_vec() })
    }

    pub fn format(&self) -> PackedFormat { self.format }
    pub fn rows(&self) -> usize { self.rows }
    pub fn cols(&self) -> usize { self.cols }
    pub fn blocks_per_row(&self) -> usize { self.cols / QK_LOWBIT }
    pub fn data(&self) -> &[u8] { &self.data }

    /// Dequantize with the same arithmetic the existing kernels use
    /// (`to_float` for Q4_0/Q8_0, `dq_d()` for F8Q8). This is a convenience for
    /// conformance tests and diagnostics; verification itself uses
    /// [`Self::decode_field`], never rounding floats.
    pub fn to_f32_vec(&self) -> Vec<f32> {
        let bpr = self.blocks_per_row();
        let mut out = vec![0f32; self.rows * self.cols];
        for r in 0..self.rows {
            for b in 0..bpr {
                let off = (r * bpr + b) * self.format.block_bytes();
                let dst = r * self.cols + b * QK_LOWBIT;
                match self.format {
                    PackedFormat::Q4_0 => {
                        let d = f16::from_bits(u16::from_le_bytes([self.data[off], self.data[off + 1]])).to_f32();
                        for j in 0..16 {
                            let byte = self.data[off + 2 + j];
                            let x0 = (byte & 0x0f) as i16 - 8;
                            let x1 = (byte >> 4) as i16 - 8;
                            out[dst + j] = (x0 as f32) * d;
                            out[dst + j + 16] = (x1 as f32) * d;
                        }
                    }
                    PackedFormat::Q8_0 => {
                        let d = f16::from_bits(u16::from_le_bytes([self.data[off], self.data[off + 1]])).to_f32();
                        for j in 0..QK_LOWBIT {
                            out[dst + j] = (self.data[off + 2 + j] as i8) as f32 * d;
                        }
                    }
                    PackedFormat::F8Q8 => {
                        let d = F8E4M3::from_bits(self.data[off]).to_f32() / F8E4M3::MAX.to_f32();
                        for j in 0..QK_LOWBIT {
                            out[dst + j] = (self.data[off + 1 + j] as i8) as f32 * d;
                        }
                    }
                }
            }
        }
        out
    }

    /// Decode every packed entry to its exact field image in `F_p`, row-major.
    pub fn decode_field(&self) -> Result<Vec<u64>, LowBitError> {
        let bpr = self.blocks_per_row();
        let inv_max = f8q8_inv_max();
        let mut out = vec![0u64; self.rows * self.cols];
        for r in 0..self.rows {
            for b in 0..bpr {
                let off = (r * bpr + b) * self.format.block_bytes();
                let dst = r * self.cols + b * QK_LOWBIT;
                match self.format {
                    PackedFormat::Q4_0 => {
                        let bits = u16::from_le_bytes([self.data[off], self.data[off + 1]]);
                        let scale = f16_bits_to_field(bits)
                            .ok_or(LowBitError::NonFiniteScale { row: r, block: b })?;
                        for j in 0..16 {
                            let byte = self.data[off + 2 + j];
                            let lo = (byte & 0x0f) as i64 - 8;
                            let hi = (byte >> 4) as i64 - 8;
                            out[dst + j] = mul_signed_q(scale, lo);
                            out[dst + j + 16] = mul_signed_q(scale, hi);
                        }
                    }
                    PackedFormat::Q8_0 => {
                        let bits = u16::from_le_bytes([self.data[off], self.data[off + 1]]);
                        let scale = f16_bits_to_field(bits)
                            .ok_or(LowBitError::NonFiniteScale { row: r, block: b })?;
                        for j in 0..QK_LOWBIT {
                            out[dst + j] =
                                mul_signed_q(scale, (self.data[off + 2 + j] as i8) as i64);
                        }
                    }
                    PackedFormat::F8Q8 => {
                        let scale = f8q8_scale_field(self.data[off], inv_max)
                            .ok_or(LowBitError::NonFiniteScale { row: r, block: b })?;
                        for j in 0..QK_LOWBIT {
                            out[dst + j] =
                                mul_signed_q(scale, (self.data[off + 1 + j] as i8) as i64);
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// True iff every decoded packed entry is an exact integer. Used by the
    /// profile record so callers know when `F_p` equality equals exact integer
    /// equality (with the difference bound below `p`).
    pub fn all_entries_integral(&self) -> bool {
        let bpr = self.blocks_per_row();
        for r in 0..self.rows {
            for b in 0..bpr {
                let off = (r * bpr + b) * self.format.block_bytes();
                match self.format {
                    PackedFormat::Q4_0 => {
                        let bits = u16::from_le_bytes([self.data[off], self.data[off + 1]]);
                        let Some((sm, se)) = f16_rat_bits(bits) else { return false; };
                        for j in 0..16 {
                            let byte = self.data[off + 2 + j];
                            let lo = (byte & 0x0f) as i128 - 8;
                            let hi = (byte >> 4) as i128 - 8;
                            if !dyadic_integer(lo * sm, se) || !dyadic_integer(hi * sm, se) {
                                return false;
                            }
                        }
                    }
                    PackedFormat::Q8_0 => {
                        let bits = u16::from_le_bytes([self.data[off], self.data[off + 1]]);
                        let Some((sm, se)) = f16_rat_bits(bits) else { return false; };
                        for j in 0..QK_LOWBIT {
                            let q = (self.data[off + 2 + j] as i8) as i128;
                            if !dyadic_integer(q * sm, se) {
                                return false;
                            }
                        }
                    }
                    PackedFormat::F8Q8 => {
                        let f = F8E4M3::from_bits(self.data[off]);
                        if !f.is_finite() {
                            return false;
                        }
                        let Some((sm, se)) = f16_rat_bits(f.to_f16().to_bits()) else { return false; };
                        for j in 0..QK_LOWBIT {
                            let q = (self.data[off + 1 + j] as i8) as i128;
                            if !f8q8_integer(q * sm, se) {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        true
    }
}

fn dyadic_integer(num: i128, exp: i32) -> bool {
    if num == 0 || exp >= 0 {
        return true;
    }
    let shift = (-exp) as u32;
    if shift >= 120 {
        return false;
    }
    num.rem_euclid(1i128 << shift) == 0
}

fn f8q8_integer(num: i128, exp: i32) -> bool {
    // value = num * 2^exp / (2^5 * 13)
    if num == 0 {
        return true;
    }
    if num % 13 != 0 {
        return false;
    }
    let e = exp - 5;
    if e >= 0 {
        return true;
    }
    let shift = (-e) as u32;
    if shift >= 120 {
        return false;
    }
    num.rem_euclid(1i128 << shift) == 0
}

/// A matrix of canonical field elements in `F_p` (`0 <= v < p`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldMatrix {
    rows: usize,
    cols: usize,
    data: Vec<u64>,
}

impl FieldMatrix {
    pub fn new(rows: usize, cols: usize, data: Vec<u64>) -> Result<Self, LowBitError> {
        if rows == 0 || cols == 0 {
            return Err(LowBitError::ZeroDimension);
        }
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| LowBitError::ProfileIneligible("field matrix overflow".into()))?;
        if data.len() != expected {
            return Err(LowBitError::ShapeMismatch(format!(
                "data length {} != {rows} x {cols}", data.len()
            )));
        }
        for (idx, &v) in data.iter().enumerate() {
            if v >= P {
                return Err(LowBitError::InvalidFieldValue { row: idx / cols, col: idx % cols });
            }
        }
        Ok(Self { rows, cols, data })
    }

    fn zeroed(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0; rows * cols] }
    }

    pub fn rows(&self) -> usize { self.rows }
    pub fn cols(&self) -> usize { self.cols }
    pub fn data(&self) -> &[u64] { &self.data }

    pub fn get(&self, row: usize, col: usize) -> u64 {
        self.data[row * self.cols + col]
    }

    pub fn set(&mut self, row: usize, col: usize, value: u64) -> Result<(), LowBitError> {
        if row >= self.rows || col >= self.cols {
            return Err(LowBitError::ShapeMismatch(format!("index ({row},{col}) out of range")));
        }
        if value >= P {
            return Err(LowBitError::InvalidFieldValue { row, col });
        }
        self.data[row * self.cols + col] = value;
        Ok(())
    }
}

/// The exact eligibility record attached to a prepared product. This is the
/// profile's answer to "what exactly is eligible for this verification?".
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LowBitEligibility {
    pub profile_version: &'static str,
    pub field_modulus: u64,
    pub a_format: PackedFormat,
    pub b_format: PackedFormat,
    pub output_rows: usize,
    pub inner_dim: usize,
    pub output_cols: usize,
    pub a_integer_valued: bool,
    pub b_integer_valued: bool,
    pub default_challenge_vectors: usize,
    pub soundness_exponent_bits: u32,
    pub accepted_semantics: &'static str,
    pub scope_limit: &'static str,
}

/// Decoded operands prepared once for prover/verifier use.
#[derive(Clone, Debug)]
pub struct LowBitPrepared {
    a_rows: usize,
    inner: usize,
    b_rows: usize,
    a_fields: Vec<u64>,
    b_fields: Vec<u64>,
    eligibility: LowBitEligibility,
}

impl LowBitPrepared {
    /// Validate profile eligibility and decode both operands exactly into `F_p`.
    pub fn prepare(a: &LowBitMatrix, b: &LowBitMatrix) -> Result<Self, LowBitError> {
        if a.rows == 0 || b.rows == 0 || a.cols == 0 {
            return Err(LowBitError::ZeroDimension);
        }
        if a.cols != b.cols {
            return Err(LowBitError::ShapeMismatch(format!(
                "inner dimension {} != {}", a.cols, b.cols
            )));
        }
        if !is_eligible_pair(a.format, b.format) {
            return Err(LowBitError::ProfileIneligible(format!(
                "format pair ({}, {}) is not in the v1 allowlist",
                a.format.name(), b.format.name()
            )));
        }
        if a.cols > MAX_INNER_DIM || a.rows > MAX_LOWBIT_ROWS || b.rows > MAX_LOWBIT_ROWS {
            return Err(LowBitError::ProfileIneligible(format!(
                "shapes t={} k={} n={} exceed v1 bounds",
                a.rows, a.cols, b.rows
            )));
        }
        let a_fields = a.decode_field()?;
        let b_fields = b.decode_field()?;
        let eligibility = LowBitEligibility {
            profile_version: LOWBIT_PROFILE_VERSION,
            field_modulus: P,
            a_format: a.format,
            b_format: b.format,
            output_rows: a.rows,
            inner_dim: a.cols,
            output_cols: b.rows,
            a_integer_valued: a.all_entries_integral(),
            b_integer_valued: b.all_entries_integral(),
            default_challenge_vectors: DEFAULT_CHALLENGE_VECTORS,
            soundness_exponent_bits: 61 * DEFAULT_CHALLENGE_VECTORS as u32,
            accepted_semantics: LOWBIT_PROFILE_V1.accepted_semantics,
            scope_limit: LOWBIT_PROFILE_V1.scope_limit,
        };
        Ok(Self {
            a_rows: a.rows,
            inner: a.cols,
            b_rows: b.rows,
            a_fields,
            b_fields,
            eligibility,
        })
    }

    pub fn eligibility(&self) -> &LowBitEligibility { &self.eligibility }
    pub fn output_shape(&self) -> (usize, usize) { (self.a_rows, self.b_rows) }

    /// Exact reference product `C[t x n] = A[t x k] * B[n x k]^T` in `F_p`.
    /// This is O(t*k*n) field operations: a CPU reference prover, not a GPU
    /// kernel benchmark.
    pub fn exact_product(&self) -> FieldMatrix {
        let (t, k, n) = (self.a_rows, self.inner, self.b_rows);
        let mut c = FieldMatrix::zeroed(t, n);
        for i in 0..t {
            let arow = &self.a_fields[i * k..(i + 1) * k];
            for j in 0..n {
                let brow = &self.b_fields[j * k..(j + 1) * k];
                let mut acc = 0u64;
                for x in 0..k {
                    acc = fadd(acc, fmul(arow[x], brow[x]));
                }
                c.data[i * n + j] = acc;
            }
        }
        c
    }

    /// Freivalds-style check over packed operands and a claimed field product.
    /// Returns `Ok(true)` only if every derived challenge vector passes.
    /// `seed` must be unpredictable before the prover commits (for example a
    /// keccak of beacon || task || transcript root); `challenge_vectors` must be
    /// in `1..=MAX_CHALLENGE_VECTORS`. Never panics on bad shapes/values.
    pub fn verify(
        &self,
        c: &FieldMatrix,
        seed: &[u8],
        challenge_vectors: usize,
    ) -> Result<bool, LowBitError> {
        if challenge_vectors == 0 || challenge_vectors > MAX_CHALLENGE_VECTORS {
            return Err(LowBitError::ProfileIneligible(format!(
                "challenge_vectors {challenge_vectors} not in 1..={MAX_CHALLENGE_VECTORS}"
            )));
        }
        if c.rows != self.a_rows || c.cols != self.b_rows {
            return Err(LowBitError::ShapeMismatch(format!(
                "output {} x {} != expected {} x {}",
                c.rows, c.cols, self.a_rows, self.b_rows
            )));
        }
        let (t, k, n) = (self.a_rows, self.inner, self.b_rows);
        let challenges = derive_challenges_keccak(seed, n, challenge_vectors);
        let mut v = vec![0u64; k];
        for r in &challenges {
            for x in 0..k {
                let mut acc = 0u64;
                for j in 0..n {
                    let rj = r[j];
                    if rj != 0 {
                        acc = fadd(acc, fmul(self.b_fields[j * k + x], rj));
                    }
                }
                v[x] = acc;
            }
            for i in 0..t {
                let arow = &self.a_fields[i * k..(i + 1) * k];
                let mut lhs = 0u64;
                for x in 0..k {
                    lhs = fadd(lhs, fmul(arow[x], v[x]));
                }
                let crow = &c.data[i * n..(i + 1) * n];
                let mut rhs = 0u64;
                for j in 0..n {
                    rhs = fadd(rhs, fmul(crow[j], r[j]));
                }
                if lhs != rhs {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}

/// Convenience: prepare and verify in one call. For repeated verification
/// (several outputs or benchmarks) prepare once and call
/// [`LowBitPrepared::verify`].
pub fn verify_lowbit_product(
    a: &LowBitMatrix,
    b: &LowBitMatrix,
    c: &FieldMatrix,
    seed: &[u8],
    challenge_vectors: usize,
) -> Result<bool, LowBitError> {
    LowBitPrepared::prepare(a, b)?.verify(c, seed, challenge_vectors)
}

/// Bit-length exponent `61 * k` of the stated upper bound `p^-k`, or `None`
/// when `challenge_vectors` is outside the v1 profile.
pub fn soundness_error_bits(challenge_vectors: usize) -> Option<u32> {
    if challenge_vectors == 0 || challenge_vectors > MAX_CHALLENGE_VECTORS {
        None
    } else {
        Some(61 * challenge_vectors as u32)
    }
}
