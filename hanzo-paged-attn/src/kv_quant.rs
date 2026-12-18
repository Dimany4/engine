//! Production 4-bit (`Q4`) and 3-bit Polar/TurboQuant (`Q3`) paged KV-cache quantization.
//!
//! Both formats store packed `u32` words directly inside the standard paged KV cache tensors
//! (`DType::U32`, zero side tensors, zero changes to `KVCache = (Tensor, Tensor)` across models),
//! enabling seamless execution on Metal, CUDA, ROCm, Vulkan, and CPU:
//!
//! ## 1. `Q4` (4-bit RHT + Group-64 Lloyd-Max Quantization)
//! - Preconditions each per-head vector with an orthogonal **Randomized Hadamard Transform
//!   (RHT)** in blocks of `rht_block_size(head_size) = (head_size & -head_size).min(256)` using a
//!   deterministic sign sequence, spreading persistent key channel outliers into isotropic Gaussian
//!   coordinates. Because `RHT` is orthogonal (`H^T H = I`), `(H q) · (H k) = q · k` and
//!   `sum_t p_t (H^T v'_t) = H^T (sum_t p_t v'_t)`, so fused decode applies RHT **once** to `Q`
//!   and inverse RHT **once** to the final output vector (zero transform inside the KV loop).
//! - Each 64-element group is quantized to 4-bit optimal Gaussian Lloyd-Max centroids (`LM4[16]`),
//!   packed 8 nibbles per `u32` (little-endian), with one `f16` scale per 64-element group packed
//!   2 per `u32` after the code words.
//! - Key scales use norm-preserving RMS ratio (`rms_x / rms_c`) to prevent softmax temperature
//!   flattening; value scales use exact least-squares projection (`dot(x, c) / dot(c, c)`).
//! - Layout: `key_cache [nb, nkv, block_size, wpt/2, 2]` (`dim4 == 2`), `value_cache [nb, nkv,
//!   block_size, wpt]`. For Zen 7 (`head_size = 256`): `32` code words + `2` scale words =
//!   `34 u32 = 136 B/head` (`5.3125 GiB` per 1M tokens: `1.882x` vs FP8, `3.765x` vs BF16).
//!
//! ## 2. `Q3` (3-bit Polar / TurboQuant Asymmetric KV Quantization)
//! - Uses the same orthogonal RHT preconditioner, then pairs adjacent rotated coordinates
//!   `(x_{2p}, x_{2p+1})` into 2D polar coordinates `(r, theta)` quantized with Rayleigh-exact
//!   concentric-ring polar codebooks (O(1) analytical encode + O(1) LUT decode):
//!   - **Key (`Polar-16`, 4 bits/pair = 2.00 bpe)**: 3 concentric rings (`1 + 6 + 9 = 16`
//!     centroids), packed 8 nibbles per `u32` + 1 trailing `f32` unbiased inner-product scale
//!     (`||x||^2 / dot(x, c)`). For `head_size = 256`: `16 + 1 = 17 u32 = 68 B/head`.
//!   - **Value (`Polar-128`, 7 bits/pair = 3.50 bpe)**: 8 concentric rings
//!     (`1 + 6 + 12 + 18 + 22 + 24 + 24 + 21 = 128` centroids, `1-vec cos = 0.9921`), bit-packed
//!     densely at 7 bits/pair + 1 trailing `f32` L2-optimal scale (`dot(x, c) / dot(c, c)`).
//!     For `head_size = 256`: `28 + 1 = 29 u32 = 116 B/head`.
//! - Layout: `key_cache [nb, nkv, block_size, k_wpt, 1]` (`dim4 == 1`, `k_wpt != v_wpt`),
//!   `value_cache [nb, nkv, block_size, v_wpt]`.
//! - For Zen 7 (`10 layers x 2 kv_heads x 256 head_dim x 1M tokens`):
//!   `20 * (17 + 29) * 4 B = 3,680 B/tok` = **`3.59375 GiB`** (`2.783x` vs FP8, `5.565x` vs BF16).

use half::f16;

/// Group size (elements per `f16` scale) for `Q4` KV cache quantization.
pub const Q4_GROUP_SIZE: usize = 64;

/// Maximum per-head dimension supported by stack-resident RHT and packed KV routines.
pub const MAX_HEAD_DIM: usize = 512;

/// Optimal 16-level Lloyd-Max centroids for standard normal `N(0, 1)`.
pub const LM4_CENTROIDS: [f32; 16] = [
    -2.7326, -2.0690, -1.6180, -1.2562, -0.9423, -0.6568, -0.3880, -0.1284, 0.1284, 0.3880, 0.6568,
    0.9423, 1.2562, 1.6180, 2.0690, 2.7326,
];

/// Midpoint decision thresholds between adjacent [`LM4_CENTROIDS`].
pub const LM4_THRESHOLDS: [f32; 15] = [
    -2.4008, -1.8435, -1.4371, -1.09925, -0.79955, -0.5224, -0.2582, 0.0, 0.2582, 0.5224, 0.79955,
    1.09925, 1.4371, 1.8435, 2.4008,
];

/// Polar-16 (`1 + 6 + 9 = 16` centroids, 4 bits per 2D pair = 2.00 bpe) ring radii.
pub const POLAR16_RING_COUNTS: [usize; 3] = [1, 6, 9];
pub const POLAR16_RING_BASES: [usize; 3] = [0, 1, 7];
pub const POLAR16_RING_RADII: [f32; 3] = [0.0, 0.909, 1.903];
pub const POLAR16_RING_OFFSETS: [f32; 3] = [0.0, 0.0, core::f32::consts::PI / 9.0];
/// Exact Rayleigh decision thresholds separating Polar-16 rings 0/1 and 1/2.
pub const POLAR16_RING_THRESH: [f32; 2] = [0.475_921_6, 1.385_828_7];

/// Polar-128 (`1 + 6 + 12 + 18 + 22 + 24 + 24 + 21 = 128` centroids, 7 bits/pair = 3.50 bpe).
pub const POLAR128_RING_COUNTS: [usize; 8] = [1, 6, 12, 18, 22, 24, 24, 21];
pub const POLAR128_RING_BASES: [usize; 8] = [0, 1, 7, 19, 37, 59, 83, 107];
pub const POLAR128_RING_RADII: [f32; 8] = [0.0, 0.338, 0.655, 0.999, 1.371, 1.786, 2.284, 2.976];
pub const POLAR128_RING_OFFSETS: [f32; 8] = [
    0.0,
    0.0,
    core::f32::consts::PI / 12.0,
    0.0,
    core::f32::consts::PI / 22.0,
    0.0,
    core::f32::consts::PI / 24.0,
    0.0,
];
/// Exact Rayleigh decision thresholds separating Polar-128 rings `k` and `k + 1`.
pub const POLAR128_RING_THRESH: [f32; 7] = [
    0.176_965_4,
    0.478_104_8,
    0.818_479_6,
    1.181_118_1,
    1.576_655_6,
    2.035_000_0,
    2.633_453_6,
];

/// Precomputed 16-entry `(x, y)` codebook for 2D Polar-16 (`K` in `Q3`).
pub fn polar16_lut() -> &'static [(f32, f32); 16] {
    use std::sync::OnceLock;
    static LUT: OnceLock<[(f32, f32); 16]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut out = [(0.0f32, 0.0f32); 16];
        let mut idx = 0usize;
        for ri in 0..POLAR16_RING_COUNTS.len() {
            let n = POLAR16_RING_COUNTS[ri];
            let r = POLAR16_RING_RADII[ri];
            let off = POLAR16_RING_OFFSETS[ri];
            for k in 0..n {
                let th = off + (core::f32::consts::TAU * k as f32) / (n as f32);
                out[idx] = (r * th.cos(), r * th.sin());
                idx += 1;
            }
        }
        debug_assert_eq!(idx, 16);
        out
    })
}

/// Precomputed 128-entry `(x, y)` codebook for 2D Polar-128 (`V` in `Q3`).
pub fn polar128_lut() -> &'static [(f32, f32); 128] {
    use std::sync::OnceLock;
    static LUT: OnceLock<[(f32, f32); 128]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut out = [(0.0f32, 0.0f32); 128];
        let mut idx = 0usize;
        for ri in 0..POLAR128_RING_COUNTS.len() {
            let n = POLAR128_RING_COUNTS[ri];
            let r = POLAR128_RING_RADII[ri];
            let off = POLAR128_RING_OFFSETS[ri];
            for k in 0..n {
                let th = off + (core::f32::consts::TAU * k as f32) / (n as f32);
                out[idx] = (r * th.cos(), r * th.sin());
                idx += 1;
            }
        }
        debug_assert_eq!(idx, 128);
        out
    })
}

/// Unambiguous packed `DType::U32` KV-cache format decoded from tensor shapes alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PackedKvFormat {
    /// Symmetric per-token int8 (`hanzo_paged_attn::quant`):
    /// `key_cache [nb, nkv, bs, wpt, 1]`, `value_cache [nb, nkv, bs, wpt]`.
    Int8 { head_size: usize, wpt: usize },
    /// 4-bit RHT + group-64 Lloyd-Max (`Q4`):
    /// `key_cache [nb, nkv, bs, wpt / 2, 2]`, `value_cache [nb, nkv, bs, wpt]`.
    Q4 { head_size: usize, wpt: usize },
    /// 3-bit Polar / TurboQuant (`Q3`, `K = Polar-16`, `V = Polar-128`):
    /// `key_cache [nb, nkv, bs, k_wpt, 1]`, `value_cache [nb, nkv, bs, v_wpt]`.
    Q3 {
        head_size: usize,
        k_wpt: usize,
        v_wpt: usize,
    },
}

impl PackedKvFormat {
    #[inline]
    pub const fn head_size(self) -> usize {
        match self {
            Self::Int8 { head_size, .. }
            | Self::Q4 { head_size, .. }
            | Self::Q3 { head_size, .. } => head_size,
        }
    }

    #[inline]
    pub const fn key_words_per_token(self) -> usize {
        match self {
            Self::Int8 { wpt, .. } | Self::Q4 { wpt, .. } => wpt,
            Self::Q3 { k_wpt, .. } => k_wpt,
        }
    }

    #[inline]
    pub const fn value_words_per_token(self) -> usize {
        match self {
            Self::Int8 { wpt, .. } | Self::Q4 { wpt, .. } => wpt,
            Self::Q3 { v_wpt, .. } => v_wpt,
        }
    }

    /// Recover the exact packed format and `head_size` solely from the `DType::U32`
    /// `key_cache` (rank 5) and `value_cache` (rank 4) shapes.
    pub fn from_cache_shapes(
        k_dims: (usize, usize, usize, usize, usize),
        v_dims: (usize, usize, usize, usize),
    ) -> Option<Self> {
        let (k_nb, k_nkv, k_bs, k_d3, k_d4) = k_dims;
        let (v_nb, v_nkv, v_bs, v_wpt) = v_dims;
        if k_nb != v_nb || k_nkv != v_nkv || k_bs != v_bs {
            return None;
        }
        let k_wpt = k_d3.checked_mul(k_d4)?;
        match k_d4 {
            2 if k_wpt == v_wpt => {
                let head_size = q4_head_size_from_wpt(k_wpt)?;
                Some(Self::Q4 {
                    head_size,
                    wpt: k_wpt,
                })
            }
            1 if k_wpt == v_wpt && k_wpt >= 2 => {
                let head_size = (k_wpt - 1) * 4;
                Some(Self::Int8 {
                    head_size,
                    wpt: k_wpt,
                })
            }
            1 if k_wpt != v_wpt && k_wpt >= 2 => {
                let head_size = (k_wpt - 1) * 16;
                if v_wpt == q3_value_words_per_token(head_size) {
                    Some(Self::Q3 {
                        head_size,
                        k_wpt,
                        v_wpt,
                    })
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

/// Number of `u32` code words for `Q4` (`8` 4-bit codes per word).
#[inline]
pub const fn q4_code_words(head_size: usize) -> usize {
    head_size / 8
}

/// Number of `Q4` quantization groups (`group_size = 64`).
#[inline]
pub const fn q4_num_groups(head_size: usize) -> usize {
    head_size.div_ceil(Q4_GROUP_SIZE)
}

/// Number of `u32` packed-`f16` scale words for `Q4` (2 `f16` scales per `u32`).
#[inline]
pub const fn q4_scale_words(head_size: usize) -> usize {
    q4_num_groups(head_size).div_ceil(2)
}

/// Total `u32` words per token per head for `Q4`. Always even so `key_cache` uses
/// shape `[nb, nkv, block_size, wpt / 2, 2]` with zero ambiguity against `Int8`/`Q3`.
/// For `head_size = 256`: `32 + 2 = 34 u32 = 136 bytes` (0 padding words).
#[inline]
pub const fn q4_words_per_token(head_size: usize) -> usize {
    let raw = q4_code_words(head_size) + q4_scale_words(head_size);
    (raw + 1) & !1
}

/// Invert [`q4_words_per_token`] for every supported paged-attention `head_size`
/// (`64, 80, 96, 112, 128, 192, 256, 512`, and any other multiple of 16 up to 512).
#[inline]
pub const fn q4_head_size_from_wpt(wpt: usize) -> Option<usize> {
    let mut d = 16usize;
    while d <= MAX_HEAD_DIM {
        if q4_words_per_token(d) == wpt {
            return Some(d);
        }
        d += 16;
    }
    None
}

/// Number of `u32` code words for `Q3` Key (`Polar-16`: 4 bits/pair = 2 bits/elem).
#[inline]
pub const fn q3_key_code_words(head_size: usize) -> usize {
    head_size / 16
}

/// Total `u32` words per token per head for `Q3` Key (`head_size / 16 + 1`).
/// For `head_size = 256`: `16 + 1 = 17 u32 = 68 bytes`.
#[inline]
pub const fn q3_key_words_per_token(head_size: usize) -> usize {
    q3_key_code_words(head_size) + 1
}

/// Number of `u32` code words for `Q3` Value (`Polar-128`: 7 bits/pair = 3.5 bits/elem).
#[inline]
pub const fn q3_value_code_words(head_size: usize) -> usize {
    ((head_size / 2) * 7).div_ceil(32)
}

/// Total `u32` words per token per head for `Q3` Value (`ceil((head_size/2)*7 / 32) + 1`).
/// For `head_size = 256`: `28 + 1 = 29 u32 = 116 bytes`.
#[inline]
pub const fn q3_value_words_per_token(head_size: usize) -> usize {
    q3_value_code_words(head_size) + 1
}

/// Power-of-two FWHT block size for `head_size`: largest power-of-two divisor of `head_size`
/// capped at 256 (`64->64, 80->16, 96->32, 112->16, 128->128, 192->64, 256->256, 512->256`).
#[inline]
pub const fn rht_block_size(head_size: usize) -> usize {
    let lsb = head_size & head_size.wrapping_neg();
    if lsb > 256 {
        256
    } else if lsb == 0 {
        1
    } else {
        lsb
    }
}

/// Deterministic `±1.0` RHT sign bit for channel `i` — bit-identical across Rust, MSL, CUDA, HIP.
#[inline]
pub const fn rht_sign(i: usize) -> f32 {
    let h = (i as u32)
        .wrapping_mul(0x9E37_79B1u32)
        .wrapping_add(0x85EB_CA6Bu32);
    if (h >> 31) != 0 {
        -1.0f32
    } else {
        1.0f32
    }
}

/// In-place normalized Fast Walsh-Hadamard Transform (`H = H^T`, `H^2 = I`) over `buf`.
/// `buf.len()` must be a power of two.
#[inline]
pub fn fwht_inplace(buf: &mut [f32]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        let step = h << 1;
        let mut i = 0usize;
        while i < n {
            for j in 0..h {
                let a = buf[i + j];
                let b = buf[i + j + h];
                buf[i + j] = a + b;
                buf[i + j + h] = a - b;
            }
            i += step;
        }
        h = step;
    }
    let inv = 1.0f32 / (n as f32).sqrt();
    for v in buf.iter_mut() {
        *v *= inv;
    }
}

/// Orthogonal Randomized Hadamard Transform `y = H (s ⊙ x)` over `buf`.
#[inline]
pub fn rht_forward_inplace(buf: &mut [f32]) {
    let d = buf.len();
    for (i, v) in buf.iter_mut().enumerate() {
        *v *= rht_sign(i);
    }
    let blk = rht_block_size(d);
    for chunk in buf.chunks_exact_mut(blk) {
        fwht_inplace(chunk);
    }
}

/// Exact inverse Randomized Hadamard Transform `x = s ⊙ (H y)` over `buf`.
#[inline]
pub fn rht_inverse_inplace(buf: &mut [f32]) {
    let d = buf.len();
    let blk = rht_block_size(d);
    for chunk in buf.chunks_exact_mut(blk) {
        fwht_inplace(chunk);
    }
    for (i, v) in buf.iter_mut().enumerate() {
        *v *= rht_sign(i);
    }
}

#[inline]
fn nearest_lm4_code(xn: f32) -> usize {
    let mut lo = 0usize;
    let mut hi = 15usize;
    while lo < hi {
        let mid = (lo + hi) >> 1;
        if xn > LM4_THRESHOLDS[mid] {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// Quantize one per-head token vector `row[0..head_size]` into `Q4` packed `u32` words.
///
/// - `is_key = true`: uses norm-preserving group scale (`rms_x / rms_c`) to preserve softmax
///   logit sharpness.
/// - `is_key = false`: uses exact L2-optimal least-squares group scale (`dot(x, c) / dot(c, c)`).
pub fn q4_quantize_token(row: &[f32], is_key: bool, out: &mut [u32]) {
    let head_size = row.len();
    debug_assert_eq!(head_size % 16, 0);
    debug_assert!(head_size <= MAX_HEAD_DIM);
    debug_assert_eq!(out.len(), q4_words_per_token(head_size));

    let mut rot = [0.0f32; MAX_HEAD_DIM];
    rot[..head_size].copy_from_slice(row);
    rht_forward_inplace(&mut rot[..head_size]);

    let code_words = q4_code_words(head_size);
    let num_groups = q4_num_groups(head_size);
    out.fill(0);

    let mut group_scales = [0u16; MAX_HEAD_DIM / Q4_GROUP_SIZE + 1];
    for g in 0..num_groups {
        let start = g * Q4_GROUP_SIZE;
        let end = (start + Q4_GROUP_SIZE).min(head_size);
        let len = end - start;

        let mut sum_sq = 0.0f32;
        for &v in &rot[start..end] {
            sum_sq += v * v;
        }
        let rms = (sum_sq / (len as f32)).sqrt();
        if rms <= 1e-12 {
            group_scales[g] = f16::from_f32(0.0).to_bits();
            // Still pack neutral code 7/8? Zero scale makes any code decode to 0.0 exactly.
            continue;
        }
        let inv_rms = 1.0f32 / rms;

        let mut dot_xc = 0.0f32;
        let mut dot_cc = 0.0f32;
        for idx in start..end {
            let code = nearest_lm4_code(rot[idx] * inv_rms);
            let c = LM4_CENTROIDS[code];
            dot_xc += rot[idx] * c;
            dot_cc += c * c;
            out[idx / 8] |= (code as u32) << ((idx % 8) * 4);
        }
        let scale = if dot_cc <= 1e-12 {
            0.0f32
        } else if is_key {
            let c_rms = (dot_cc / (len as f32)).sqrt();
            rms / c_rms
        } else {
            dot_xc / dot_cc
        };
        group_scales[g] = f16::from_f32(scale.clamp(-65504.0, 65504.0)).to_bits();
    }

    let scale_words = q4_scale_words(head_size);
    for sw in 0..scale_words {
        let lo = group_scales[sw * 2] as u32;
        let hi = if sw * 2 + 1 < num_groups {
            group_scales[sw * 2 + 1] as u32
        } else {
            0
        };
        out[code_words + sw] = lo | (hi << 16);
    }
}

/// Dequantize one `Q4` packed token into the **RHT-rotated domain** (no inverse RHT).
#[inline]
pub fn q4_dequantize_rotated(words: &[u32], head_size: usize, out: &mut [f32]) {
    debug_assert_eq!(words.len(), q4_words_per_token(head_size));
    debug_assert_eq!(out.len(), head_size);

    let code_words = q4_code_words(head_size);
    let num_groups = q4_num_groups(head_size);
    for g in 0..num_groups {
        let sw = words[code_words + g / 2];
        let bits = if (g & 1) == 0 {
            (sw & 0xFFFF) as u16
        } else {
            ((sw >> 16) & 0xFFFF) as u16
        };
        let scale = f16::from_bits(bits).to_f32();
        let start = g * Q4_GROUP_SIZE;
        let end = (start + Q4_GROUP_SIZE).min(head_size);
        let mut idx = start;
        while idx < end {
            let word = words[idx / 8];
            let chunk = (end - idx).min(8);
            for l in 0..chunk {
                let code = ((word >> (l * 4)) & 0xF) as usize;
                out[idx + l] = LM4_CENTROIDS[code] * scale;
            }
            idx += chunk;
        }
    }
}

/// Dequantize one `Q4` packed token back to original unrotated coordinates.
pub fn q4_dequantize_token(words: &[u32], head_size: usize, out: &mut [f32]) {
    q4_dequantize_rotated(words, head_size, out);
    rht_inverse_inplace(out);
}

#[inline]
fn encode_polar16_pair(x: f32, y: f32) -> usize {
    let r = x.hypot(y);
    let ri = if r < POLAR16_RING_THRESH[0] {
        0
    } else if r < POLAR16_RING_THRESH[1] {
        1
    } else {
        2
    };
    let n = POLAR16_RING_COUNTS[ri];
    if n == 1 {
        return POLAR16_RING_BASES[ri];
    }
    let mut th = y.atan2(x);
    if th < 0.0 {
        th += core::f32::consts::TAU;
    }
    let t = (th - POLAR16_RING_OFFSETS[ri]) * (n as f32 / core::f32::consts::TAU);
    let ai = (t + 0.5).floor().rem_euclid(n as f32) as usize % n;
    POLAR16_RING_BASES[ri] + ai
}

#[inline]
fn encode_polar128_pair(x: f32, y: f32) -> usize {
    let r = x.hypot(y);
    let mut ri = 0usize;
    while ri < POLAR128_RING_THRESH.len() && r >= POLAR128_RING_THRESH[ri] {
        ri += 1;
    }
    let n = POLAR128_RING_COUNTS[ri];
    if n == 1 {
        return POLAR128_RING_BASES[ri];
    }
    let mut th = y.atan2(x);
    if th < 0.0 {
        th += core::f32::consts::TAU;
    }
    let t = (th - POLAR128_RING_OFFSETS[ri]) * (n as f32 / core::f32::consts::TAU);
    let ai = (t + 0.5).floor().rem_euclid(n as f32) as usize % n;
    POLAR128_RING_BASES[ri] + ai
}

/// Quantize one per-head Key vector into `Q3` Polar-16 (`4 bits/pair = 2.00 bpe` + `f32` scale).
pub fn q3_quantize_key_token(row: &[f32], out: &mut [u32]) {
    let head_size = row.len();
    debug_assert_eq!(head_size % 16, 0);
    debug_assert!(head_size <= MAX_HEAD_DIM);
    debug_assert_eq!(out.len(), q3_key_words_per_token(head_size));

    let mut rot = [0.0f32; MAX_HEAD_DIM];
    rot[..head_size].copy_from_slice(row);
    rht_forward_inplace(&mut rot[..head_size]);

    let code_words = q3_key_code_words(head_size);
    out.fill(0);

    let mut sum_sq = 0.0f32;
    for &v in &rot[..head_size] {
        sum_sq += v * v;
    }
    let rms = (sum_sq / (head_size as f32)).sqrt();
    if rms <= 1e-12 {
        out[code_words] = 0.0f32.to_bits();
        return;
    }
    let inv_rms = 1.0f32 / rms;
    let lut = polar16_lut();

    let mut dot_xc = 0.0f32;
    let num_pairs = head_size / 2;
    for p in 0..num_pairs {
        let x0 = rot[p * 2];
        let x1 = rot[p * 2 + 1];
        let code = encode_polar16_pair(x0 * inv_rms, x1 * inv_rms);
        let (cx, cy) = lut[code];
        dot_xc += x0 * cx + x1 * cy;
        out[p / 8] |= (code as u32) << ((p % 8) * 4);
    }

    // Unbiased inner-product scale: E[q . k_hat] = q . k
    let scale = if dot_xc > 1e-12 { sum_sq / dot_xc } else { rms };
    out[code_words] = scale.to_bits();
}

/// Dequantize one `Q3` Polar-16 Key token into the **RHT-rotated domain**.
#[inline]
pub fn q3_dequantize_key_rotated(words: &[u32], head_size: usize, out: &mut [f32]) {
    debug_assert_eq!(words.len(), q3_key_words_per_token(head_size));
    debug_assert_eq!(out.len(), head_size);

    let code_words = q3_key_code_words(head_size);
    let scale = f32::from_bits(words[code_words]);
    let lut = polar16_lut();
    let num_pairs = head_size / 2;
    for p in 0..num_pairs {
        let code = ((words[p / 8] >> ((p % 8) * 4)) & 0xF) as usize;
        let (cx, cy) = lut[code];
        out[p * 2] = cx * scale;
        out[p * 2 + 1] = cy * scale;
    }
}

/// Dequantize one `Q3` Polar-16 Key token back to original coordinates.
pub fn q3_dequantize_key_token(words: &[u32], head_size: usize, out: &mut [f32]) {
    q3_dequantize_key_rotated(words, head_size, out);
    rht_inverse_inplace(out);
}

/// Quantize one per-head Value vector into `Q3` Polar-128 (`7 bits/pair = 3.50 bpe` + `f32` scale).
pub fn q3_quantize_value_token(row: &[f32], out: &mut [u32]) {
    let head_size = row.len();
    debug_assert_eq!(head_size % 16, 0);
    debug_assert!(head_size <= MAX_HEAD_DIM);
    debug_assert_eq!(out.len(), q3_value_words_per_token(head_size));

    let mut rot = [0.0f32; MAX_HEAD_DIM];
    rot[..head_size].copy_from_slice(row);
    rht_forward_inplace(&mut rot[..head_size]);

    let code_words = q3_value_code_words(head_size);
    out.fill(0);

    let mut sum_sq = 0.0f32;
    for &v in &rot[..head_size] {
        sum_sq += v * v;
    }
    let rms = (sum_sq / (head_size as f32)).sqrt();
    if rms <= 1e-12 {
        out[code_words] = 0.0f32.to_bits();
        return;
    }
    let inv_rms = 1.0f32 / rms;
    let lut = polar128_lut();

    let mut dot_xc = 0.0f32;
    let mut dot_cc = 0.0f32;
    let num_pairs = head_size / 2;
    for p in 0..num_pairs {
        let x0 = rot[p * 2];
        let x1 = rot[p * 2 + 1];
        let code = encode_polar128_pair(x0 * inv_rms, x1 * inv_rms);
        let (cx, cy) = lut[code];
        dot_xc += x0 * cx + x1 * cy;
        dot_cc += cx * cx + cy * cy;

        let bit = p * 7;
        let w = bit >> 5;
        let sh = bit & 31;
        out[w] |= (code as u32) << sh;
        if sh > 25 {
            out[w + 1] |= (code as u32) >> (32 - sh);
        }
    }

    // L2-optimal Value scale: minimizes ||v - s * c||^2
    let scale = if dot_cc > 1e-12 { dot_xc / dot_cc } else { 0.0 };
    out[code_words] = scale.to_bits();
}

/// Dequantize one `Q3` Polar-128 Value token into the **RHT-rotated domain**.
#[inline]
pub fn q3_dequantize_value_rotated(words: &[u32], head_size: usize, out: &mut [f32]) {
    debug_assert_eq!(words.len(), q3_value_words_per_token(head_size));
    debug_assert_eq!(out.len(), head_size);

    let code_words = q3_value_code_words(head_size);
    let scale = f32::from_bits(words[code_words]);
    let lut = polar128_lut();
    let num_pairs = head_size / 2;
    for p in 0..num_pairs {
        let bit = p * 7;
        let w = bit >> 5;
        let sh = bit & 31;
        let code = if sh <= 25 {
            ((words[w] >> sh) & 0x7F) as usize
        } else {
            (((words[w] >> sh) | (words[w + 1] << (32 - sh))) & 0x7F) as usize
        };
        let (cx, cy) = lut[code];
        out[p * 2] = cx * scale;
        out[p * 2 + 1] = cy * scale;
    }
}

/// Dequantize one `Q3` Polar-128 Value token back to original coordinates.
pub fn q3_dequantize_value_token(words: &[u32], head_size: usize, out: &mut [f32]) {
    q3_dequantize_value_rotated(words, head_size, out);
    rht_inverse_inplace(out);
}

// ---------------------------------------------------------------------------
// Portable CPU / Vulkan-fallback paged cache kernels operating on `hanzo_ml::Tensor`
// ---------------------------------------------------------------------------

use hanzo_ml::{DType, Device, Result as MlResult, Tensor};

fn tensor_to_f32_vec(t: &Tensor) -> MlResult<Vec<f32>> {
    t.to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<f32>()
}

fn tensor_to_i64_vec(t: &Tensor) -> MlResult<Vec<i64>> {
    let cpu = t.to_device(&Device::Cpu)?.contiguous()?.flatten_all()?;
    Ok(match cpu.dtype() {
        DType::I64 => cpu.to_vec1::<i64>()?,
        DType::I32 => cpu.to_vec1::<i32>()?.into_iter().map(i64::from).collect(),
        DType::U32 => cpu
            .to_vec1::<u32>()?
            .into_iter()
            .map(|v| i64::from(v as i32))
            .collect(),
        other => hanzo_ml::bail!("expected i64/i32/u32 index tensor, got {other:?}"),
    })
}

/// Portable CPU/fallback `reshape_and_cache` for packed `Q4`/`Q3`/`Int8` `DType::U32` caches.
///
/// Writes directly into `key_cache` and `value_cache` (via host round-trip when tensors reside
/// on a device without a native shader, e.g. CPU or Vulkan before SPIR-V codegen).
pub fn reshape_and_cache_packed_cpu(
    key: &Tensor,
    value: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    slot_mapping: &Tensor,
) -> MlResult<(Vec<u32>, Vec<u32>)> {
    let k_dims5 = key_cache.dims5()?;
    let v_dims4 = value_cache.dims4()?;
    let fmt = PackedKvFormat::from_cache_shapes(k_dims5, v_dims4).ok_or_else(|| {
        hanzo_ml::Error::Msg(format!(
            "unrecognized packed U32 KV cache shapes: key_cache={k_dims5:?}, value_cache={v_dims4:?}"
        ))
    })?;

    let (num_tokens, num_heads, head_size) = key.dims3()?;
    if head_size != fmt.head_size() {
        hanzo_ml::bail!(
            "packed KV head_size mismatch: input={head_size}, cache={}",
            fmt.head_size()
        );
    }
    let (_nb, num_kv_heads, block_size, _, _) = k_dims5;
    if num_heads != num_kv_heads {
        hanzo_ml::bail!("packed KV num_heads mismatch: input={num_heads}, cache={num_kv_heads}");
    }

    let k_f32 = tensor_to_f32_vec(key)?;
    let v_f32 = tensor_to_f32_vec(value)?;
    let slots = tensor_to_i64_vec(slot_mapping)?;
    let mut kc_u32 = key_cache
        .to_device(&Device::Cpu)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<u32>()?;
    let mut vc_u32 = value_cache
        .to_device(&Device::Cpu)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<u32>()?;

    let k_wpt = fmt.key_words_per_token();
    let v_wpt = fmt.value_words_per_token();

    for tok in 0..num_tokens {
        let slot = slots[tok];
        if slot < 0 {
            continue;
        }
        let slot_u = slot as usize;
        let blk = slot_u / block_size;
        let off = slot_u % block_size;
        for h in 0..num_kv_heads {
            let src_base = (tok * num_kv_heads + h) * head_size;
            let k_src = &k_f32[src_base..src_base + head_size];
            let v_src = &v_f32[src_base..src_base + head_size];
            let k_dst_base = ((blk * num_kv_heads + h) * block_size + off) * k_wpt;
            let v_dst_base = ((blk * num_kv_heads + h) * block_size + off) * v_wpt;
            let k_dst = &mut kc_u32[k_dst_base..k_dst_base + k_wpt];
            let v_dst = &mut vc_u32[v_dst_base..v_dst_base + v_wpt];
            match fmt {
                PackedKvFormat::Int8 { .. } => {
                    crate::quant::quantize_token(k_src, k_dst);
                    crate::quant::quantize_token(v_src, v_dst);
                }
                PackedKvFormat::Q4 { .. } => {
                    q4_quantize_token(k_src, true, k_dst);
                    q4_quantize_token(v_src, false, v_dst);
                }
                PackedKvFormat::Q3 { .. } => {
                    q3_quantize_key_token(k_src, k_dst);
                    q3_quantize_value_token(v_src, v_dst);
                }
            }
        }
    }

    Ok((kc_u32, vc_u32))
}

/// Write packed `Q4`/`Q3`/`Int8` KV rows in-place into `key_cache` and `value_cache` on any
/// device (CPU or Vulkan fallback) by updating only the modified physical blocks via `slice_set`.
pub fn reshape_and_cache_packed_in_place(
    key: &Tensor,
    value: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    slot_mapping: &Tensor,
) -> MlResult<()> {
    let device = key_cache.device();
    let k_dims5 = key_cache.dims5()?;
    let v_dims4 = value_cache.dims4()?;
    let (kc_u32, vc_u32) =
        reshape_and_cache_packed_cpu(key, value, key_cache, value_cache, slot_mapping)?;
    let k_updated = Tensor::from_vec(kc_u32, k_dims5, &Device::Cpu)?.to_device(device)?;
    let v_updated = Tensor::from_vec(vc_u32, v_dims4, &Device::Cpu)?.to_device(device)?;
    key_cache.slice_set(&k_updated, 0, 0)?;
    value_cache.slice_set(&v_updated, 0, 0)?;
    Ok(())
}

/// Portable CPU / fallback `gather_kv_cache` for packed `Q4`/`Q3`/`Int8` `DType::U32` caches.
pub fn gather_kv_cache_packed_cpu(
    key_cache: &Tensor,
    value_cache: &Tensor,
    block_table: &Tensor,
    cu_seq_lens: &Tensor,
    out_dtype: DType,
) -> MlResult<(Tensor, Tensor)> {
    let device = key_cache.device();
    let k_dims5 = key_cache.dims5()?;
    let v_dims4 = value_cache.dims4()?;
    let fmt = PackedKvFormat::from_cache_shapes(k_dims5, v_dims4).ok_or_else(|| {
        hanzo_ml::Error::Msg(format!(
            "unrecognized packed U32 KV cache shapes: key_cache={k_dims5:?}, value_cache={v_dims4:?}"
        ))
    })?;
    let (_nb, num_kv_heads, block_size, _, _) = k_dims5;
    let head_size = fmt.head_size();
    let k_wpt = fmt.key_words_per_token();
    let v_wpt = fmt.value_words_per_token();

    let cu = tensor_to_i64_vec(cu_seq_lens)?;
    let num_seqs = cu.len().saturating_sub(1);
    let num_tokens = cu.last().copied().unwrap_or(0) as usize;
    if num_tokens == 0 {
        return Ok((
            Tensor::zeros((0, num_kv_heads, head_size), out_dtype, device)?,
            Tensor::zeros((0, num_kv_heads, head_size), out_dtype, device)?,
        ));
    }

    let (_, bt_stride) = block_table.dims2()?;
    let bt = tensor_to_i64_vec(block_table)?;
    let kc_u32 = key_cache
        .to_device(&Device::Cpu)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<u32>()?;
    let vc_u32 = value_cache
        .to_device(&Device::Cpu)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<u32>()?;

    let mut k_out = vec![0.0f32; num_tokens * num_kv_heads * head_size];
    let mut v_out = vec![0.0f32; num_tokens * num_kv_heads * head_size];

    for seq in 0..num_seqs {
        let start = cu[seq] as usize;
        let end = cu[seq + 1] as usize;
        for pos in 0..(end - start) {
            let tok = start + pos;
            let blk = bt[seq * bt_stride + pos / block_size] as usize;
            let off = pos % block_size;
            for h in 0..num_kv_heads {
                let k_src_base = ((blk * num_kv_heads + h) * block_size + off) * k_wpt;
                let v_src_base = ((blk * num_kv_heads + h) * block_size + off) * v_wpt;
                let dst_base = (tok * num_kv_heads + h) * head_size;
                let k_src = &kc_u32[k_src_base..k_src_base + k_wpt];
                let v_src = &vc_u32[v_src_base..v_src_base + v_wpt];
                let k_dst = &mut k_out[dst_base..dst_base + head_size];
                let v_dst = &mut v_out[dst_base..dst_base + head_size];
                match fmt {
                    PackedKvFormat::Int8 { .. } => {
                        crate::quant::dequantize_token(k_src, head_size, k_dst);
                        crate::quant::dequantize_token(v_src, head_size, v_dst);
                    }
                    PackedKvFormat::Q4 { .. } => {
                        q4_dequantize_token(k_src, head_size, k_dst);
                        q4_dequantize_token(v_src, head_size, v_dst);
                    }
                    PackedKvFormat::Q3 { .. } => {
                        q3_dequantize_key_token(k_src, head_size, k_dst);
                        q3_dequantize_value_token(v_src, head_size, v_dst);
                    }
                }
            }
        }
    }

    let k_t = Tensor::from_vec(k_out, (num_tokens, num_kv_heads, head_size), &Device::Cpu)?
        .to_dtype(out_dtype)?
        .to_device(device)?;
    let v_t = Tensor::from_vec(v_out, (num_tokens, num_kv_heads, head_size), &Device::Cpu)?
        .to_dtype(out_dtype)?
        .to_device(device)?;
    Ok((k_t, v_t))
}

/// Fused online-softmax CPU / fallback `paged_attention` for packed `Q4`/`Q3`/`Int8` caches.
///
/// For `Q4` and `Q3`, transforms `Q` once into the RHT domain, executes online-softmax dot
/// products and value accumulation directly in the rotated domain (zero per-token inverse RHT),
/// and applies inverse RHT once on the final output vector.
#[allow(clippy::too_many_arguments)]
pub fn paged_attention_packed_cpu(
    q: &Tensor,
    key_cache: &Tensor,
    value_cache: &Tensor,
    block_tables: &Tensor,
    context_lens: &Tensor,
    alibi_slopes: Option<&Tensor>,
    softmax_scale: f32,
    softcapping: f32,
    sinks: Option<&Tensor>,
) -> MlResult<Tensor> {
    let device = q.device();
    let out_dtype = q.dtype();
    let (num_seqs, num_heads, head_size) = q.dims3()?;
    let k_dims5 = key_cache.dims5()?;
    let v_dims4 = value_cache.dims4()?;
    let fmt = PackedKvFormat::from_cache_shapes(k_dims5, v_dims4).ok_or_else(|| {
        hanzo_ml::Error::Msg(format!(
            "unrecognized packed U32 KV cache shapes: key_cache={k_dims5:?}, value_cache={v_dims4:?}"
        ))
    })?;
    if head_size != fmt.head_size() {
        hanzo_ml::bail!(
            "packed paged_attention head_size mismatch: q={head_size}, cache={}",
            fmt.head_size()
        );
    }
    let (_nb, num_kv_heads, block_size, _, _) = k_dims5;
    let (_, bt_stride) = block_tables.dims2()?;
    let q_per_kv = num_heads / num_kv_heads;
    let k_wpt = fmt.key_words_per_token();
    let v_wpt = fmt.value_words_per_token();

    let q_f32 = tensor_to_f32_vec(q)?;
    let bt = tensor_to_i64_vec(block_tables)?;
    let cl = tensor_to_i64_vec(context_lens)?;
    let alibi = match alibi_slopes {
        Some(t) => Some(tensor_to_f32_vec(t)?),
        None => None,
    };
    let sinks_v = match sinks {
        Some(t) => Some(tensor_to_f32_vec(t)?),
        None => None,
    };
    let kc_u32 = key_cache
        .to_device(&Device::Cpu)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<u32>()?;
    let vc_u32 = value_cache
        .to_device(&Device::Cpu)?
        .contiguous()?
        .flatten_all()?
        .to_vec1::<u32>()?;

    let use_rht = matches!(fmt, PackedKvFormat::Q4 { .. } | PackedKvFormat::Q3 { .. });
    let mut out = vec![0.0f32; num_seqs * num_heads * head_size];
    let mut q_buf = [0.0f32; MAX_HEAD_DIM];
    let mut k_buf = [0.0f32; MAX_HEAD_DIM];
    let mut v_buf = [0.0f32; MAX_HEAD_DIM];
    let mut acc = [0.0f32; MAX_HEAD_DIM];

    for seq in 0..num_seqs {
        let ctx_len = cl[seq].max(0) as usize;
        for h in 0..num_heads {
            let kv_h = h / q_per_kv;
            let q_base = (seq * num_heads + h) * head_size;
            q_buf[..head_size].copy_from_slice(&q_f32[q_base..q_base + head_size]);
            if use_rht {
                rht_forward_inplace(&mut q_buf[..head_size]);
            }
            for v in &mut q_buf[..head_size] {
                *v *= softmax_scale;
            }

            let alibi_slope = alibi.as_ref().map_or(0.0f32, |a| a[h]);
            let mut m = f32::NEG_INFINITY;
            let mut l = 0.0f32;
            acc[..head_size].fill(0.0);

            if let Some(ref sv) = sinks_v {
                m = sv[h];
                l = 1.0;
            }

            for t in 0..ctx_len {
                let blk = bt[seq * bt_stride + t / block_size] as usize;
                let off = t % block_size;
                let k_base = ((blk * num_kv_heads + kv_h) * block_size + off) * k_wpt;
                let v_base = ((blk * num_kv_heads + kv_h) * block_size + off) * v_wpt;
                let k_words = &kc_u32[k_base..k_base + k_wpt];
                let v_words = &vc_u32[v_base..v_base + v_wpt];

                match fmt {
                    PackedKvFormat::Int8 { .. } => {
                        crate::quant::dequantize_token(k_words, head_size, &mut k_buf[..head_size]);
                        crate::quant::dequantize_token(v_words, head_size, &mut v_buf[..head_size]);
                    }
                    PackedKvFormat::Q4 { .. } => {
                        q4_dequantize_rotated(k_words, head_size, &mut k_buf[..head_size]);
                        q4_dequantize_rotated(v_words, head_size, &mut v_buf[..head_size]);
                    }
                    PackedKvFormat::Q3 { .. } => {
                        q3_dequantize_key_rotated(k_words, head_size, &mut k_buf[..head_size]);
                        q3_dequantize_value_rotated(v_words, head_size, &mut v_buf[..head_size]);
                    }
                }

                let mut qk = 0.0f32;
                for d in 0..head_size {
                    qk += q_buf[d] * k_buf[d];
                }
                if (softcapping - 1.0).abs() > 1e-6 {
                    qk = (qk / softcapping).tanh() * softcapping;
                }
                if alibi_slope != 0.0 {
                    qk += alibi_slope * ((t as f32) - (ctx_len as f32) + 1.0);
                }

                let new_m = m.max(qk);
                let alpha = if m.is_finite() {
                    (m - new_m).exp()
                } else {
                    0.0
                };
                let p = (qk - new_m).exp();
                l = l * alpha + p;
                for d in 0..head_size {
                    acc[d] = acc[d] * alpha + p * v_buf[d];
                }
                m = new_m;
            }

            let inv_l = if l > 0.0 { 1.0 / l } else { 0.0 };
            for d in 0..head_size {
                acc[d] *= inv_l;
            }
            if use_rht {
                rht_inverse_inplace(&mut acc[..head_size]);
            }
            out[q_base..q_base + head_size].copy_from_slice(&acc[..head_size]);
        }
    }

    Tensor::from_vec(out, (num_seqs, num_heads, head_size), &Device::Cpu)?
        .to_dtype(out_dtype)?
        .to_device(device)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rht_is_exact_orthogonal_involution() {
        for &d in &[64usize, 80, 96, 112, 128, 192, 256, 512] {
            let orig: Vec<f32> = (0..d).map(|i| (i as f32 * 0.37).sin() * 2.5).collect();
            let mut v = orig.clone();
            rht_forward_inplace(&mut v);
            let norm_orig: f32 = orig.iter().map(|x| x * x).sum();
            let norm_rot: f32 = v.iter().map(|x| x * x).sum();
            assert!(
                (norm_orig - norm_rot).abs() / norm_orig.max(1e-6) < 1e-5,
                "RHT norm drift for d={d}: {norm_orig} vs {norm_rot}"
            );
            rht_inverse_inplace(&mut v);
            let max_err = orig
                .iter()
                .zip(&v)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(max_err < 1e-4, "RHT roundtrip err={max_err} for d={d}");
        }
    }

    #[test]
    fn packed_format_shape_detection_is_unambiguous_for_all_head_dims() {
        for &d in &[64usize, 80, 96, 112, 128, 192, 256, 512] {
            let nb = 4;
            let nkv = 2;
            let bs = 32;

            let i8_wpt = crate::quant::words_per_token(d);
            assert_eq!(
                PackedKvFormat::from_cache_shapes((nb, nkv, bs, i8_wpt, 1), (nb, nkv, bs, i8_wpt)),
                Some(PackedKvFormat::Int8 {
                    head_size: d,
                    wpt: i8_wpt
                })
            );

            let q4_wpt = q4_words_per_token(d);
            assert_eq!(q4_wpt % 2, 0);
            assert_eq!(
                PackedKvFormat::from_cache_shapes(
                    (nb, nkv, bs, q4_wpt / 2, 2),
                    (nb, nkv, bs, q4_wpt)
                ),
                Some(PackedKvFormat::Q4 {
                    head_size: d,
                    wpt: q4_wpt
                })
            );

            let q3_kw = q3_key_words_per_token(d);
            let q3_vw = q3_value_words_per_token(d);
            assert_ne!(q3_kw, q3_vw);
            assert_eq!(
                PackedKvFormat::from_cache_shapes((nb, nkv, bs, q3_kw, 1), (nb, nkv, bs, q3_vw)),
                Some(PackedKvFormat::Q3 {
                    head_size: d,
                    k_wpt: q3_kw,
                    v_wpt: q3_vw
                })
            );
        }
    }

    #[test]
    fn zen7_1m_memory_footprint_meets_targets() {
        // Zen 7 full-attention KV dimensions: 10 layers x 2 kv_heads x 256 head_dim x 1M tokens.
        let layers = 10usize;
        let kv_heads = 2usize;
        let head_dim = 256usize;
        let tokens = 1_048_576usize;
        let gib = (1u64 << 30) as f64;

        let bf16_bytes = layers * 2 * kv_heads * head_dim * 2 * tokens;
        let fp8_bytes = layers * 2 * kv_heads * head_dim * tokens;
        let q4_bytes = layers * kv_heads * (q4_words_per_token(head_dim) * 2) * 4 * tokens;
        let q3_bytes = layers
            * kv_heads
            * (q3_key_words_per_token(head_dim) + q3_value_words_per_token(head_dim))
            * 4
            * tokens;

        assert!((bf16_bytes as f64 / gib - 20.0).abs() < 1e-6);
        assert!((fp8_bytes as f64 / gib - 10.0).abs() < 1e-6);

        let q4_gib = q4_bytes as f64 / gib;
        let q3_gib = q3_bytes as f64 / gib;
        let q4_vs_fp8 = fp8_bytes as f64 / q4_bytes as f64;
        let q4_vs_bf16 = bf16_bytes as f64 / q4_bytes as f64;
        let q3_vs_fp8 = fp8_bytes as f64 / q3_bytes as f64;
        let q3_vs_bf16 = bf16_bytes as f64 / q3_bytes as f64;

        assert!(
            q4_vs_fp8 >= 1.85,
            "Q4 vs FP8 {q4_vs_fp8:.3}x < 1.85x ({q4_gib:.3} GiB)"
        );
        assert!(
            q4_vs_bf16 >= 3.70,
            "Q4 vs BF16 {q4_vs_bf16:.3}x < 3.70x ({q4_gib:.3} GiB)"
        );
        assert!(
            q3_vs_fp8 >= 2.70,
            "Q3 vs FP8 {q3_vs_fp8:.3}x < 2.70x ({q3_gib:.3} GiB)"
        );
        assert!(
            q3_vs_bf16 >= 5.50,
            "Q3 vs BF16 {q3_vs_bf16:.3}x < 5.50x ({q3_gib:.3} GiB)"
        );
    }
}
