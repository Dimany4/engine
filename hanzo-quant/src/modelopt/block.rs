//! NVFP4 and FP8 weight quantization in the NVIDIA ModelOpt checkpoint format.
//!
//! A weight `W [rows, cols]` becomes packed E2M1 codes `[rows, cols/2]` (low nibble first), one
//! E4M3 scale per 16 values `[rows, cols/16]`, and one F32 `weight_scale_2` per tensor:
//!
//! ```text
//! weight_scale_2 = amax(W) * (1 / (6 * 448))
//! block_scale    = argmin over the 126 positive finite E4M3 values s of
//!                  sum (w - deq(w; s))^2,   deq(w; s) = e2m1_rne(w / (s * ws2)) * s * ws2
//! ```
//!
//! The block scale is the E4M3 value whose round trip is closest to the block, not the one that
//! maps the block's largest magnitude to 6. Ties keep the smaller scale. It is data-free; a
//! ModelOpt checkpoint agrees on about half the block scales, and the rest of the difference is
//! not explained (activation weighting is a hypothesis, not a finding). Dequantization is
//! `e2m1(code) * f32(block_scale) * weight_scale_2`. Division is IEEE; unlike the
//! activation quantizer there is no served fast-math formula to reproduce.

use float8::F8E4M3;

use crate::quantize::{e2m1_decode, e2m1_encode, NVFP4_BLOCK};

const E2M1_MAX: f32 = 6.0;
pub(crate) const E4M3_MAX: f32 = 448.0;

/// The `weight_scale_2` of a tensor whose largest magnitude is `amax`.
/// ModelOpt multiplies by the reciprocal; dividing differs in the last bit for about 1 in 5.
pub fn global_scale(amax: f32) -> f32 {
    amax * (1.0 / (E2M1_MAX * E4M3_MAX))
}

/// The E4M3 bytes of the 126 positive finite values, ascending.
fn candidates() -> &'static [(u8, f32); 126] {
    static C: std::sync::OnceLock<[(u8, f32); 126]> = std::sync::OnceLock::new();
    C.get_or_init(|| {
        std::array::from_fn(|i| (i as u8 + 1, F8E4M3::from_bits(i as u8 + 1).to_f32()))
    })
}

/// The value of `x` after a round trip through E2M1 at step `d`.
fn round_trip(x: f32, d: f32) -> f32 {
    e2m1_decode(e2m1_encode(x / d)) * d
}

/// The scale byte of block `b` under `global`: the sweep's winner (zero blocks take the smallest).
fn block_scale(b: &[f32], global: f32) -> u8 {
    let (mut best, mut at) = (f32::INFINITY, 1u8);
    for (bits, s) in candidates() {
        let d = s * global;
        let err: f32 = b.iter().map(|x| (x - round_trip(*x, d)).powi(2)).sum();
        if err < best {
            (best, at) = (err, *bits);
        }
    }
    at
}

/// Quantize `w` (rows of `cols`, `cols` a multiple of 16) under `global`. Appends `w.len() / 2`
/// code bytes and `w.len() / 16` scale bytes.
pub fn quantize_nvfp4(w: &[f32], global: f32, codes: &mut Vec<u8>, scales: &mut Vec<u8>) {
    for b in w.chunks_exact(NVFP4_BLOCK) {
        let s = block_scale(b, global);
        scales.push(s);
        let d = F8E4M3::from_bits(s).to_f32() * global;
        if d == 0.0 {
            // An all-zero tensor: every value is zero, and 0/0 has no code.
            codes.extend(std::iter::repeat(0).take(NVFP4_BLOCK / 2));
            continue;
        }
        for p in b.chunks_exact(2) {
            codes.push(e2m1_encode(p[0] / d) | (e2m1_encode(p[1] / d) << 4));
        }
    }
}

/// The values `quantize_nvfp4` stands for.
pub fn dequantize_nvfp4(codes: &[u8], scales: &[u8], global: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(codes.len() * 2);
    for (blk, s) in codes.chunks_exact(NVFP4_BLOCK / 2).zip(scales) {
        let d = F8E4M3::from_bits(*s).to_f32() * global;
        for c in blk {
            out.push(e2m1_decode(c & 15) * d);
            out.push(e2m1_decode(c >> 4) * d);
        }
    }
    out
}

/// The `weight_scale` of a per-tensor E4M3 table whose largest magnitude is `amax`.
pub fn fp8_scale(amax: f32) -> f32 {
    amax / E4M3_MAX
}

/// Per-tensor E4M3: `q = e4m3_rne(w / scale)`.
pub fn quantize_fp8(w: &[f32], scale: f32, out: &mut Vec<u8>) {
    out.extend(
        w.iter()
            .map(|x| F8E4M3::from_f32((x / scale).clamp(-E4M3_MAX, E4M3_MAX)).to_bits()),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quantize(w: &[f32], global: f32) -> (Vec<u8>, Vec<u8>) {
        let (mut c, mut s) = (vec![], vec![]);
        quantize_nvfp4(w, global, &mut c, &mut s);
        (c, s)
    }

    #[test]
    fn codebook_blocks_round_trip_exactly() {
        // Both signs of every code. With global 1/448 the scale 448 is a step of 1, the smallest
        // step that holds a 6, so the sweep picks it and every value is a code.
        let book = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let w: Vec<f32> = book.iter().flat_map(|v| [*v, -*v]).collect();
        let global = 1.0 / 448.0;
        let (c, s) = quantize(&w, global);
        assert_eq!(s, [0x7E]);
        assert_eq!(dequantize_nvfp4(&c, &s, global), w);
    }

    #[test]
    fn known_bytes() {
        // Low nibble first, sign in bit 3, -0 keeps its sign. The block holds a 6 and a 0.5, so
        // the smallest exact step is 1: scale 448 under global 1/448.
        let w = [
            6.0f32, -6.0, 3.0, 0.0, 1.0, 0.5, 1.5, -1.5, 2.0, -2.0, 4.0, -4.0, 0.5, -0.5, -0.0, 6.0,
        ];
        let (c, s) = quantize(&w, 1.0 / 448.0);
        assert_eq!(s, [0x7E]);
        assert_eq!(c, [0xF7, 0x05, 0x12, 0xB3, 0xC4, 0xE6, 0x91, 0x78]);
    }

    #[test]
    fn sweep_is_no_worse_than_the_amax_scale() {
        // The amax rule (largest magnitude to 6) is one of the sweep's candidates.
        let w: Vec<f32> = (0..16 * 64)
            .map(|i| ((i as f32) * 0.731).sin() * (1.0 + (i % 16) as f32 / 4.0))
            .collect();
        let global = global_scale(w.iter().fold(0f32, |a, x| a.max(x.abs())));
        let (c, s) = quantize(&w, global);
        let swept = dequantize_nvfp4(&c, &s, global);
        for (i, b) in w.chunks_exact(16).enumerate() {
            let amax = b.iter().fold(0f32, |a, x| a.max(x.abs()));
            let d = F8E4M3::from_f32((amax / 6.0 / global).min(E4M3_MAX)).to_f32() * global;
            let base: f32 = b.iter().map(|x| (x - round_trip(*x, d)).powi(2)).sum();
            let got: f32 = b
                .iter()
                .zip(&swept[i * 16..])
                .map(|(x, y)| (x - y).powi(2))
                .sum();
            assert!(got <= base, "block {i}: {got} > {base}");
        }
    }

    #[test]
    fn empty_block_decodes_to_zero() {
        let global = global_scale(1.0);
        let (c, s) = quantize(&[0.0; 16], global);
        assert!(c.iter().all(|b| *b == 0));
        assert!(dequantize_nvfp4(&c, &s, global).iter().all(|v| *v == 0.0));
    }

    #[test]
    fn fp8_round_trip_bound() {
        let w: Vec<f32> = (0..1000).map(|i| ((i as f32) * 0.37).sin() * 5.0).collect();
        let scale = fp8_scale(5.0);
        let mut q = vec![];
        quantize_fp8(&w, scale, &mut q);
        for (x, b) in w.iter().zip(q) {
            let y = F8E4M3::from_bits(b).to_f32() * scale;
            assert!(
                (x - y).abs() <= x.abs() / 16.0 + scale * 2f32.powi(-9),
                "{x} {y}"
            );
        }
    }

    #[test]
    fn the_table_holds_126_values_and_ties_keep_the_smaller() {
        let c = candidates();
        assert_eq!(c.len(), 126);
        assert!(c.windows(2).all(|w| w[0].1 < w[1].1));
        // A zero block ties every candidate: the smallest wins.
        assert_eq!(block_scale(&[0.0; 16], 1.0 / 2688.0), 1);
    }

    #[test]
    fn global_scale_is_the_reciprocal_product() {
        let amax = 0.0123456f32;
        assert_eq!(global_scale(amax), amax * (1.0 / 2688.0));
    }

    #[test]
    fn zero_tensor_has_zero_codes() {
        let (c, s) = quantize(&[0.0; 32], global_scale(0.0));
        assert!(c.iter().all(|b| *b == 0));
        assert_eq!(s.len(), 2);
    }
}
