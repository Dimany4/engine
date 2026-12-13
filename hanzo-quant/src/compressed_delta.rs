// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Zero-materialization loader and runtime mounter for compressed low-rank + sparse behavioral
//! corrections (`ΔW_i = U_{r_i} V_{r_i}^T + S_i`) stored as compact `.safetensors` bundles.
//!
//! Supported factor encodings (per module, adaptive heterogeneous ranks `r_i` supported):
//! - **BF16**: `<module>.u.data` (`BF16 [N, r]`), `<module>.v.data` (`BF16 [r, K]`)
//! - **INT8 per-row symmetric**: `<module>.u.q` (`I8 [N, r]`) + `<module>.u.scale` (`F16 [N]`),
//!   `<module>.v.q` (`I8 [r, K]`) + `<module>.v.scale` (`F16 [r]`)
//! - **FP8 E4M3FN per-row**: `<module>.u.q` (`U8 [N, r]`) + `<module>.u.scale` (`F16 [N]`),
//!   `<module>.v.q` (`U8 [r, K]`) + `<module>.v.scale` (`F16 [r]`)
//!
//! Supported sparse residual encoding (optional per module):
//! - **Delta-encoded CSR**: `<module>.s.row_ptr` (`I32 [N+1]`), `<module>.s.col_delta` (`U16 [nnz]`),
//!   `<module>.s.vals` (`BF16 [nnz]`)
//!
//! All modules mount directly onto [`LowBitResidualLinear`] (`set_low_rank` / `set_sparse`) and
//! execute `y = Q(W)x + U_r(V_r^T x) + S x` without ever materializing a dense `[N, K]` delta
//! tensor. Unmounting (`unmount_from`) restores exact zero-delta base execution.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use ::safetensors::tensor::TensorView;
use ::safetensors::{Dtype as StDtype, SafeTensors};
use half::{bf16, f16};
use hanzo_ml::{bail, Device, Result};

use crate::lowbit_residual::{LowBitResidualLinear, LowRankResidual, SparseCsrResidual};

/// Encoding format detected for a module's low-rank factors `(U, V)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FactorEncoding {
    Bf16,
    Int8PerRow,
    Fp8E4M3PerRow,
}

/// One decoded compact correction module ready for zero-materialization execution.
#[derive(Clone, Debug)]
pub struct CompressedDeltaModule {
    pub module_name: String,
    pub n_out: usize,
    pub k_in: usize,
    pub rank: usize,
    pub nnz: usize,
    pub factor_encoding: FactorEncoding,
    pub low_rank: LowRankResidual,
    pub sparse: Option<SparseCsrResidual>,
}

/// Multi-module compact behavioral correction bundle (`ΔW_i = U_{r_i} V_{r_i}^T + S_i`).
#[derive(Clone, Debug)]
pub struct CompressedDeltaBundle {
    modules: BTreeMap<String, CompressedDeltaModule>,
    source_bytes: usize,
}

impl CompressedDeltaBundle {
    /// Load a compact correction `.safetensors` file directly into device-ready residuals
    /// without materializing dense `[N, K]` delta matrices.
    pub fn load(path: impl AsRef<Path>, dev: &Device) -> Result<Self> {
        let bytes = std::fs::read(path.as_ref()).map_err(|e| {
            hanzo_ml::Error::msg(format!(
                "failed to read compressed delta bundle {}: {e}",
                path.as_ref().display()
            ))
        })?;
        Self::from_safetensors_bytes(&bytes, dev)
    }

    /// Parse a compact correction bundle from raw `.safetensors` bytes.
    pub fn from_safetensors_bytes(bytes: &[u8], dev: &Device) -> Result<Self> {
        let st = SafeTensors::deserialize(bytes)
            .map_err(|e| hanzo_ml::Error::msg(format!("invalid compressed delta safetensors: {e}")))?;

        let mut module_names: BTreeSet<String> = BTreeSet::new();
        for name in st.names() {
            if let Some(prefix) = name
                .strip_suffix(".u.data")
                .or_else(|| name.strip_suffix(".u.q"))
            {
                module_names.insert(prefix.to_string());
            }
        }
        if module_names.is_empty() {
            bail!("compressed delta bundle contains no `<module>.u.data` or `<module>.u.q` tensors");
        }

        let mut modules = BTreeMap::new();
        for mname in module_names {
            let (u_f32, n_out, r_u, enc_u) = decode_factor(&st, &format!("{mname}.u"))?;
            let (v_rk_f32, r_v, k_in, enc_v) = decode_factor(&st, &format!("{mname}.v"))?;
            if r_u != r_v || r_u == 0 {
                bail!(
                    "compressed delta module {mname}: rank mismatch U=({n_out},{r_u}), V=({r_v},{k_in})"
                );
            }
            if enc_u != enc_v {
                bail!(
                    "compressed delta module {mname}: mismatched factor encodings U={enc_u:?}, V={enc_v:?}"
                );
            }
            // Python stores V as [rank, k_in]; LowRankResidual expects V as [k_in, rank].
            let v_kr_f32 = transpose_2d(&v_rk_f32, r_v, k_in);
            let low_rank =
                LowRankResidual::from_slices(&u_f32, &v_kr_f32, n_out, k_in, r_u, 1.0, dev)?;

            let sparse = if st.tensor(&format!("{mname}.s.row_ptr")).is_ok() {
                decode_delta_csr(&st, &mname, n_out, k_in, dev)?
            } else {
                None
            };
            let nnz = sparse.as_ref().map_or(0, SparseCsrResidual::nnz);

            modules.insert(
                mname.clone(),
                CompressedDeltaModule {
                    module_name: mname,
                    n_out,
                    k_in,
                    rank: r_u,
                    nnz,
                    factor_encoding: enc_u,
                    low_rank,
                    sparse,
                },
            );
        }

        Ok(Self {
            modules,
            source_bytes: bytes.len(),
        })
    }

    pub fn len(&self) -> usize {
        self.modules.len()
    }

    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    pub fn source_bytes(&self) -> usize {
        self.source_bytes
    }

    pub fn module_names(&self) -> impl Iterator<Item = &str> {
        self.modules.keys().map(String::as_str)
    }

    pub fn get(&self, module_name: &str) -> Option<&CompressedDeltaModule> {
        self.modules.get(module_name)
    }

    /// Mount this bundle's low-rank and sparse residuals for `module_name` onto `linear`
    /// without modifying the quantized base weight or materializing dense `[N, K]` tensors.
    /// Returns `Ok(true)` if the module was present and mounted, `Ok(false)` if not in bundle.
    pub fn mount_into(&self, module_name: &str, linear: &LowBitResidualLinear) -> Result<bool> {
        let Some(m) = self.modules.get(module_name) else {
            return Ok(false);
        };
        linear.set_low_rank(Some(m.low_rank.clone()))?;
        linear.set_sparse(m.sparse.clone())?;
        Ok(true)
    }

    /// Unmount residuals from `linear`, restoring exact zero-delta base execution.
    pub fn unmount_from(linear: &LowBitResidualLinear) -> Result<()> {
        linear.clear_residuals()
    }
}

/// Decode a 2D factor matrix (`BF16`, `INT8` per-row, or `FP8 E4M3FN` per-row) into row-major `Vec<f32>`.
fn decode_factor(
    st: &SafeTensors<'_>,
    prefix: &str,
) -> Result<(Vec<f32>, usize, usize, FactorEncoding)> {
    if let Ok(tv) = st.tensor(&format!("{prefix}.data")) {
        let (rows, cols) = dims2(&tv, &format!("{prefix}.data"))?;
        let vals = view_to_f32_bf16_or_f32(&tv, &format!("{prefix}.data"))?;
        return Ok((vals, rows, cols, FactorEncoding::Bf16));
    }
    let q_name = format!("{prefix}.q");
    let s_name = format!("{prefix}.scale");
    let q_tv = st
        .tensor(&q_name)
        .map_err(|_| hanzo_ml::Error::msg(format!("missing factor tensor {prefix}.data or {q_name}")))?;
    let s_tv = st
        .tensor(&s_name)
        .map_err(|_| hanzo_ml::Error::msg(format!("missing factor scale tensor {s_name}")))?;
    let (rows, cols) = dims2(&q_tv, &q_name)?;
    let scales = view_to_f32_scale(&s_tv, &s_name)?;
    if scales.len() != rows {
        bail!("{s_name} len {} != rows {rows}", scales.len());
    }
    let raw = q_tv.data();
    let mut out = Vec::with_capacity(rows * cols);
    match q_tv.dtype() {
        StDtype::I8 => {
            for r in 0..rows {
                let sc = scales[r];
                let row_slice = &raw[r * cols..(r + 1) * cols];
                for &b in row_slice {
                    out.push(f32::from(b as i8) * sc);
                }
            }
            Ok((out, rows, cols, FactorEncoding::Int8PerRow))
        }
        StDtype::U8 | StDtype::F8_E4M3 => {
            for r in 0..rows {
                let sc = scales[r];
                let row_slice = &raw[r * cols..(r + 1) * cols];
                for &b in row_slice {
                    out.push(decode_fp8_e4m3fn(b) * sc);
                }
            }
            Ok((out, rows, cols, FactorEncoding::Fp8E4M3PerRow))
        }
        other => bail!("{q_name}: unsupported quantized factor dtype {other:?}"),
    }
}

/// Decode IEEE-like FP8 E4M3FN byte (1 sign, 4 exponent bias=7, 3 mantissa, no Inf, 0x7F/0xFF=NaN).
#[inline]
fn decode_fp8_e4m3fn(bits: u8) -> f32 {
    let sign = if (bits & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((bits >> 3) & 0x0F) as i32;
    let mant = (bits & 0x07) as u32;
    if exp == 0 {
        if mant == 0 {
            return if sign < 0.0 { -0.0 } else { 0.0 };
        }
        // Subnormal: (-1)^s * 2^-6 * (mant / 8)
        return sign * (mant as f32) * (1.0f32 / 512.0f32);
    }
    if exp == 15 && mant == 7 {
        return f32::NAN;
    }
    let frac = 1.0f32 + (mant as f32) / 8.0f32;
    sign * frac * 2.0f32.powi(exp - 7)
}

/// Decode delta-encoded `uint16` CSR sparse residual (`row_ptr`, `col_delta`, `vals`).
fn decode_delta_csr(
    st: &SafeTensors<'_>,
    mname: &str,
    n_out: usize,
    k_in: usize,
    dev: &Device,
) -> Result<Option<SparseCsrResidual>> {
    let rp_name = format!("{mname}.s.row_ptr");
    let cd_name = format!("{mname}.s.col_delta");
    let v_name = format!("{mname}.s.vals");

    let rp_tv = st
        .tensor(&rp_name)
        .map_err(|_| hanzo_ml::Error::msg(format!("missing {rp_name}")))?;
    let cd_tv = st
        .tensor(&cd_name)
        .map_err(|_| hanzo_ml::Error::msg(format!("missing {cd_name}")))?;
    let v_tv = st
        .tensor(&v_name)
        .map_err(|_| hanzo_ml::Error::msg(format!("missing {v_name}")))?;

    let row_ptr = view_to_u32_from_i32_or_u32(&rp_tv, &rp_name)?;
    if row_ptr.len() != n_out + 1 {
        bail!("{rp_name} len {} != n_out + 1 ({})", row_ptr.len(), n_out + 1);
    }
    let col_deltas = view_to_u16(&cd_tv, &cd_name)?;
    let vals = view_to_f32_bf16_or_f32(&v_tv, &v_name)?;
    let nnz = vals.len();
    if col_deltas.len() != nnz {
        bail!("{cd_name} len {} != {v_name} len {nnz}", col_deltas.len());
    }
    if nnz == 0 {
        return Ok(None);
    }

    let mut col_idx = vec![0u32; nnz];
    for r in 0..n_out {
        let s = row_ptr[r] as usize;
        let e = row_ptr[r + 1] as usize;
        if e < s || e > nnz {
            bail!("{rp_name} invalid range {s}..{e} at row {r} (nnz={nnz})");
        }
        let mut acc: u32 = 0;
        for p in s..e {
            acc = acc
                .checked_add(u32::from(col_deltas[p]))
                .ok_or_else(|| hanzo_ml::Error::msg("CSR column delta overflow"))?;
            if acc as usize >= k_in {
                bail!("{cd_name} decoded col {acc} >= k_in {k_in} at row {r}");
            }
            col_idx[p] = acc;
        }
    }

    let sp = SparseCsrResidual::new(n_out, k_in, row_ptr, col_idx, vals, 1.0, dev)?;
    Ok(Some(sp))
}

fn dims2(tv: &TensorView<'_>, name: &str) -> Result<(usize, usize)> {
    let sh = tv.shape();
    if sh.len() != 2 {
        bail!("{name}: expected 2D tensor, got shape {sh:?}");
    }
    Ok((sh[0], sh[1]))
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            dst[c * rows + r] = src[r * cols + c];
        }
    }
    dst
}

fn view_to_f32_bf16_or_f32(tv: &TensorView<'_>, name: &str) -> Result<Vec<f32>> {
    let raw = tv.data();
    match tv.dtype() {
        StDtype::BF16 => Ok(raw
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        StDtype::F16 => Ok(raw
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()),
        StDtype::F32 => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        other => bail!("{name}: expected BF16/F16/F32, got {other:?}"),
    }
}

fn view_to_f32_scale(tv: &TensorView<'_>, name: &str) -> Result<Vec<f32>> {
    view_to_f32_bf16_or_f32(tv, name)
}

fn view_to_u32_from_i32_or_u32(tv: &TensorView<'_>, name: &str) -> Result<Vec<u32>> {
    let raw = tv.data();
    match tv.dtype() {
        StDtype::I32 => {
            let mut out = Vec::with_capacity(raw.len() / 4);
            for c in raw.chunks_exact(4) {
                let v = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                if v < 0 {
                    bail!("{name}: negative row_ptr entry {v}");
                }
                out.push(v as u32);
            }
            Ok(out)
        }
        StDtype::U32 => Ok(raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        other => bail!("{name}: expected I32/U32, got {other:?}"),
    }
}

fn view_to_u16(tv: &TensorView<'_>, name: &str) -> Result<Vec<u16>> {
    let raw = tv.data();
    match tv.dtype() {
        StDtype::U16 => Ok(raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()),
        StDtype::I16 => {
            let mut out = Vec::with_capacity(raw.len() / 2);
            for c in raw.chunks_exact(2) {
                let v = i16::from_le_bytes([c[0], c[1]]);
                if v < 0 {
                    bail!("{name}: negative u16 delta {v}");
                }
                out.push(v as u16);
            }
            Ok(out)
        }
        other => bail!("{name}: expected U16, got {other:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::safetensors::serialize;
    use hanzo_ml::quantized::{GgmlDType, QTensor};
    use hanzo_ml::Tensor;

    fn make_bf16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn make_f16_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        }
        out
    }

    fn make_i32_bytes(vals: &[i32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn make_u16_bytes(vals: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn bf16_and_int8_adaptive_bundle_zero_mat_parity_and_unmount() -> Result<()> {
        let n_out = 64usize;
        let k_in = 128usize;
        let r_bf16 = 4usize;
        let r_int8 = 8usize;

        // Deterministic synthetic factors
        let u_bf16_f32: Vec<f32> = (0..n_out * r_bf16)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.01)
            .collect();
        let v_bf16_f32: Vec<f32> = (0..r_bf16 * k_in)
            .map(|i| (((i * 13 + 7) % 31) as f32 - 15.0) * 0.01)
            .collect();

        // INT8 per-row factors
        let u_i8_raw: Vec<u8> = (0..n_out * r_int8)
            .map(|i| ((((i * 23 + 5) % 199) as i32 - 99) as i8) as u8)
            .collect();
        let u_i8_sc: Vec<f32> = (0..n_out).map(|r| 0.002 + (r as f32) * 1e-4).collect();
        let v_i8_raw: Vec<u8> = (0..r_int8 * k_in)
            .map(|i| ((((i * 11 + 2) % 199) as i32 - 99) as i8) as u8)
            .collect();
        let v_i8_sc: Vec<f32> = (0..r_int8).map(|r| 0.003 + (r as f32) * 2e-4).collect();

        // Delta-encoded sparse residual for module A: 2 entries in row 1 (cols 5, 19 -> deltas 5, 14) and 1 in row 3 (col 100 -> delta 100)
        let mut row_ptr = vec![0i32; n_out + 1];
        for r in 2..=n_out {
            row_ptr[r] = 2;
        }
        for r in 4..=n_out {
            row_ptr[r] = 3;
        }
        let col_deltas = vec![5u16, 14u16, 100u16];
        let sp_vals = vec![0.25f32, -0.125f32, 0.5f32];

        let u_bf16_bytes = make_bf16_bytes(&u_bf16_f32);
        let v_bf16_bytes = make_bf16_bytes(&v_bf16_f32);
        let u_sc_bytes = make_f16_bytes(&u_i8_sc);
        let v_sc_bytes = make_f16_bytes(&v_i8_sc);
        let rp_bytes = make_i32_bytes(&row_ptr);
        let cd_bytes = make_u16_bytes(&col_deltas);
        let sp_val_bytes = make_bf16_bytes(&sp_vals);

        let tensors: Vec<(String, TensorView<'_>)> = vec![
            (
                "layer.24.proj_a.u.data".into(),
                TensorView::new(StDtype::BF16, vec![n_out, r_bf16], &u_bf16_bytes).unwrap(),
            ),
            (
                "layer.24.proj_a.v.data".into(),
                TensorView::new(StDtype::BF16, vec![r_bf16, k_in], &v_bf16_bytes).unwrap(),
            ),
            (
                "layer.24.proj_a.s.row_ptr".into(),
                TensorView::new(StDtype::I32, vec![n_out + 1], &rp_bytes).unwrap(),
            ),
            (
                "layer.24.proj_a.s.col_delta".into(),
                TensorView::new(StDtype::U16, vec![3], &cd_bytes).unwrap(),
            ),
            (
                "layer.24.proj_a.s.vals".into(),
                TensorView::new(StDtype::BF16, vec![3], &sp_val_bytes).unwrap(),
            ),
            (
                "layer.25.proj_b.u.q".into(),
                TensorView::new(StDtype::I8, vec![n_out, r_int8], &u_i8_raw).unwrap(),
            ),
            (
                "layer.25.proj_b.u.scale".into(),
                TensorView::new(StDtype::F16, vec![n_out], &u_sc_bytes).unwrap(),
            ),
            (
                "layer.25.proj_b.v.q".into(),
                TensorView::new(StDtype::I8, vec![r_int8, k_in], &v_i8_raw).unwrap(),
            ),
            (
                "layer.25.proj_b.v.scale".into(),
                TensorView::new(StDtype::F16, vec![r_int8], &v_sc_bytes).unwrap(),
            ),
        ];

        let st_bytes = serialize(tensors, None)
            .map_err(|e| hanzo_ml::Error::msg(format!("serialize failed: {e}")))?;

        let dev = Device::Cpu;
        let bundle = CompressedDeltaBundle::from_safetensors_bytes(&st_bytes, &dev)?;
        assert_eq!(bundle.len(), 2);
        let mod_a = bundle.get("layer.24.proj_a").unwrap();
        assert_eq!(mod_a.rank, r_bf16);
        assert_eq!(mod_a.nnz, 3);
        assert_eq!(mod_a.factor_encoding, FactorEncoding::Bf16);
        let mod_b = bundle.get("layer.25.proj_b").unwrap();
        assert_eq!(mod_b.rank, r_int8);
        assert_eq!(mod_b.nnz, 0);
        assert_eq!(mod_b.factor_encoding, FactorEncoding::Int8PerRow);

        // Quantized Q8_0 base weight wrapped in LowBitResidualLinear
        let base_w_vec: Vec<f32> = (0..n_out * k_in)
            .map(|i| (((i * 7 + 11) % 37) as f32 - 18.0) * 0.02)
            .collect();
        let base_w = Tensor::from_vec(base_w_vec, (n_out, k_in), &dev)?;
        let qt = QTensor::quantize(&base_w, GgmlDType::Q8_0)?;
        let linear = LowBitResidualLinear::new(qt, None, None, None, None)?;

        let x_vec: Vec<f32> = (0..2 * k_in)
            .map(|i| (((i * 19 + 1) % 41) as f32 - 20.0) * 0.05)
            .collect();
        let x = Tensor::from_vec(x_vec, (2, k_in), &dev)?;

        let y_base = linear.forward(&x)?;
        assert!(bundle.mount_into("layer.24.proj_a", &linear)?);
        let y_mounted = linear.forward(&x)?;

        // Compute exact dense reference: y_base + x @ (U_bf16 @ V_bf16 + S)^T
        let u_q = Tensor::from_vec(
            u_bf16_f32
                .iter()
                .map(|&v| bf16::from_f32(v).to_f32())
                .collect(),
            (n_out, r_bf16),
            &dev,
        )?;
        let v_q = Tensor::from_vec(
            v_bf16_f32
                .iter()
                .map(|&v| bf16::from_f32(v).to_f32())
                .collect(),
            (r_bf16, k_in),
            &dev,
        )?;
        let mut s_dense = vec![0.0f32; n_out * k_in];
        s_dense[1 * k_in + 5] = bf16::from_f32(0.25).to_f32();
        s_dense[1 * k_in + 19] = bf16::from_f32(-0.125).to_f32();
        s_dense[3 * k_in + 100] = bf16::from_f32(0.5).to_f32();
        let s_t = Tensor::from_vec(s_dense, (n_out, k_in), &dev)?;
        let delta_dense = u_q.matmul(&v_q)?.add(&s_t)?;
        let y_expected = y_base.add(&x.matmul(&delta_dense.t()?)?)?;

        let max_err: f32 = y_mounted
            .sub(&y_expected)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar()?;
        assert!(
            max_err < 1e-5,
            "zero-materialization parity err {max_err} >= 1e-5"
        );

        // Verify bit-exact unmount restores y_base with 0.0 diff!
        CompressedDeltaBundle::unmount_from(&linear)?;
        let y_unmounted = linear.forward(&x)?;
        let unmount_diff: f32 = y_unmounted
            .sub(&y_base)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar()?;
        assert_eq!(unmount_diff, 0.0, "unmount must be bit-exact 0.0");

        // Verify INT8 per-row module mounts cleanly and matches dequantized dense reference
        assert!(bundle.mount_into("layer.25.proj_b", &linear)?);
        let y_i8 = linear.forward(&x)?;
        let u_ref: &[u8] = &u_i8_raw;
        let u_i8_f32: Vec<f32> = (0..n_out)
            .flat_map(|r| {
                let sc = f16::from_f32(u_i8_sc[r]).to_f32();
                (0..r_int8).map(move |c| f32::from(u_ref[r * r_int8 + c] as i8) * sc)
            })
            .collect();
        let v_ref: &[u8] = &v_i8_raw;
        let v_i8_f32: Vec<f32> = (0..r_int8)
            .flat_map(|r| {
                let sc = f16::from_f32(v_i8_sc[r]).to_f32();
                (0..k_in).map(move |c| f32::from(v_ref[r * k_in + c] as i8) * sc)
            })
            .collect();
        let delta_i8 = Tensor::from_vec(u_i8_f32, (n_out, r_int8), &dev)?
            .matmul(&Tensor::from_vec(v_i8_f32, (r_int8, k_in), &dev)?)?;
        let y_i8_expected = y_base.add(&x.matmul(&delta_i8.t()?)?)?;
        let i8_err: f32 = y_i8
            .sub(&y_i8_expected)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar()?;
        assert!(i8_err < 1e-5, "INT8 factor parity err {i8_err} >= 1e-5");

        Ok(())
    }

    #[test]
    fn fp8_e4m3fn_decoder_matches_exact_values() {
        assert_eq!(decode_fp8_e4m3fn(0x00), 0.0);
        assert_eq!(decode_fp8_e4m3fn(0x38), 1.0); // exp=7, mant=0 -> 1.0
        assert_eq!(decode_fp8_e4m3fn(0xB8), -1.0);
        assert_eq!(decode_fp8_e4m3fn(0x7E), 448.0); // max finite E4M3FN = 448.0
        assert!(decode_fp8_e4m3fn(0x7F).is_nan());
        assert_eq!(decode_fp8_e4m3fn(0x01), 1.0 / 512.0); // smallest subnormal
    }

    #[test]
    fn real_zen7_compact_bundles_load_if_present() -> Result<()> {
        let dir = std::path::Path::new("/data/models/patches/nullspace_compressed");
        if !dir.exists() {
            return Ok(());
        }
        let dev = Device::Cpu;
        for (fname, expected_enc) in [
            (
                "zen7_nullspace_l24_35_svd_r64_s1_bf16_compact.safetensors",
                FactorEncoding::Bf16,
            ),
            (
                "zen7_nullspace_l24_35_svd_r64_s1_int8_compact.safetensors",
                FactorEncoding::Int8PerRow,
            ),
            (
                "zen7_nullspace_l24_35_adaptive_e995_s05_int8_compact.safetensors",
                FactorEncoding::Int8PerRow,
            ),
            (
                "zen7_nullspace_l24_35_adaptive_e995_s10_int8_compact.safetensors",
                FactorEncoding::Int8PerRow,
            ),
        ] {
            let p = dir.join(fname);
            if !p.exists() {
                continue;
            }
            let t0 = std::time::Instant::now();
            let bundle = CompressedDeltaBundle::load(&p, &dev)?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            assert_eq!(bundle.len(), 57, "{fname} must contain 57 L24-35 modules");
            let first = bundle
                .module_names()
                .next()
                .and_then(|k| bundle.get(k))
                .unwrap();
            assert_eq!(first.factor_encoding, expected_enc);
            // Smoke zero-materialization forward on the first module (decode M=1)
            let x = Tensor::ones((1, first.k_in), hanzo_ml::DType::F32, &dev)?;
            let y_lr = first.low_rank.forward_2d(&x, hanzo_ml::DType::F32)?;
            let y_tot = match &first.sparse {
                Some(sp) => sp.add_to_output_2d(&x, &y_lr)?,
                None => y_lr,
            };
            assert_eq!(y_tot.dims2()?, (1, first.n_out));
            eprintln!(
                "[real_bundle] {fname}: 57 modules ({:.2} MiB) loaded in {:.1} ms (first mod {}x{} r={} nnz={})",
                bundle.source_bytes() as f64 / (1024.0 * 1024.0),
                elapsed_ms,
                first.n_out,
                first.k_in,
                first.rank,
                first.nnz
            );
        }
        Ok(())
    }
}
