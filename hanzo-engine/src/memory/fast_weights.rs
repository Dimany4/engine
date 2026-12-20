#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Zen 8 Tier-3 Null-Space Fast Weights (`ΔW_fast ∈ R^{d_out × d_in}`).
//!
//! Session-scoped rank-`r` fast weights updated online via rank-1 Delta or Woodbury RLS
//! projected through `P_0 = I - K_0 (K_0^T K_0 + λ I)^{-1} K_0^T`, enforcing exact Frobenius
//! norm cap (`max_frob`), MVCC snapshot/rollback (`overlay_rev: u64`), zero-allocation
//! `apply_add`, and `zeroize()`.

use std::collections::BTreeMap;

use hanzo_ml::{bail, Result};

use super::solver::{cholesky_solve, truncated_svd, Mat, WoodburyRlsState};
use super::LowRankWeightDelta;

#[derive(Clone, Debug)]
pub struct FastWeightsConfig {
    pub d_out: usize,
    pub d_in: usize,
    pub rank: usize,
    pub lambda: f64,
    pub mu: f64,
    pub max_frob: f64,
    pub max_history: usize,
}

impl FastWeightsConfig {
    pub fn new(d_out: usize, d_in: usize, rank: usize) -> Self {
        Self {
            d_out,
            d_in,
            rank,
            lambda: 0.0,
            mu: 1e-4,
            max_frob: 4.0,
            max_history: 16,
        }
    }

    fn validate(&self) -> Result<()> {
        if self.d_out == 0
            || self.d_in == 0
            || self.rank == 0
            || !self.lambda.is_finite()
            || self.lambda < 0.0
            || !self.mu.is_finite()
            || self.mu <= 0.0
            || !self.max_frob.is_finite()
            || self.max_frob <= 0.0
        {
            bail!("FastWeightsConfig invalid dimensions or hyperparameters");
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FastWeightUpdateStats {
    pub overlay_rev: u64,
    pub residual_before: f64,
    pub residual_after: f64,
    pub frobenius_norm: f64,
    pub capped: bool,
}

type FastWeightsSnapshot = (Mat, WoodburyRlsState, bool);

/// Build symmetric projector `P_0 = I - K_0 (K_0^T K_0 + λ I)^{-1} K_0^T`.
/// For `λ = 0`, computes thin SVD + Modified Gram-Schmidt so `P_0 K_0 = 0` holds to `< 1e-13`.
pub fn build_null_projector(d_in: usize, k_preserved: Option<&Mat>, lambda: f64) -> Result<Mat> {
    if d_in == 0 || !lambda.is_finite() || lambda < 0.0 {
        bail!("build_null_projector invalid d_in={d_in} or lambda={lambda}");
    }
    let Some(k0) = k_preserved.filter(|m| m.cols > 0) else {
        return Ok(Mat::identity(d_in));
    };
    if k0.rows != d_in {
        bail!("build_null_projector k0 rows {} != d_in {d_in}", k0.rows);
    }
    let mut p0 = if lambda > 0.0 {
        let k0_t = k0.transpose();
        let mut gram = k0_t.matmul(k0)?;
        (0..k0.cols).for_each(|i| gram[(i, i)] += lambda);
        Mat::identity(d_in).sub(&k0.matmul(&cholesky_solve(&gram, &k0_t)?)?)?
    } else {
        let (u_full, s0, _) = truncated_svd(k0, k0.cols.min(d_in))?;
        let s_max = s0.first().copied().unwrap_or(0.0);
        if s_max <= 1e-15 {
            return Ok(Mat::identity(d_in));
        }
        let kept = s0.iter().take_while(|&&sv| sv > s_max * 1e-12).count();
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(kept);
        for c in 0..kept {
            let mut col: Vec<f64> = (0..d_in).map(|r| u_full[(r, c)]).collect();
            for prev in &basis {
                let dot: f64 = col.iter().zip(prev).map(|(a, b)| a * b).sum();
                col.iter_mut().zip(prev).for_each(|(v, &p)| *v -= dot * p);
            }
            let norm = col.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > 1e-12 {
                col.iter_mut().for_each(|v| *v /= norm);
                basis.push(col);
            }
        }
        let mut p = Mat::identity(d_in);
        for u in &basis {
            for i in 0..d_in {
                (0..d_in).for_each(|j| p[(i, j)] -= u[i] * u[j]);
            }
        }
        p
    };
    for i in 0..d_in {
        for j in (i + 1)..d_in {
            let avg = 0.5 * (p0[(i, j)] + p0[(j, i)]);
            p0[(i, j)] = avg;
            p0[(j, i)] = avg;
        }
    }
    Ok(p0)
}

/// Session-scoped rank-`r` null-space fast-weight delta `ΔW_fast ∈ R^{d_out × d_in}`.
#[derive(Clone, Debug)]
pub struct NullSpaceFastWeights {
    pub cfg: FastWeightsConfig,
    pub overlay_rev: u64,
    rank: usize,
    p0: Mat,
    rls: WoodburyRlsState,
    dw: Mat,
    has_nonzero: bool,
    snapshots: BTreeMap<u64, FastWeightsSnapshot>,
}

impl NullSpaceFastWeights {
    pub fn new(cfg: FastWeightsConfig, k_preserved: Option<&Mat>) -> Result<Self> {
        cfg.validate()?;
        let rank = cfg.rank.min(cfg.d_out).min(cfg.d_in);
        let p0 = build_null_projector(cfg.d_in, k_preserved, cfg.lambda)?;
        let rls = WoodburyRlsState::new(cfg.d_out, cfg.d_in, None, 0.0, cfg.mu)?;
        let dw = Mat::zeros(cfg.d_out, cfg.d_in);
        let snapshots = BTreeMap::from([(0, (dw.clone(), rls.clone(), false))]);
        Ok(Self {
            cfg,
            overlay_rev: 0,
            rank,
            p0,
            rls,
            dw,
            has_nonzero: false,
            snapshots,
        })
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        !self.has_nonzero
    }
    pub fn weights(&self) -> &Mat {
        &self.dw
    }
    pub fn projector(&self) -> &Mat {
        &self.p0
    }
    pub fn frobenius_norm(&self) -> f64 {
        self.dw.frobenius_norm()
    }

    /// Online rank-1 Woodbury RLS update projected through `P_0`.
    pub fn update_woodbury(&mut self, k: &[f64], v: &[f64]) -> Result<FastWeightUpdateStats> {
        let (kc, vc) = self.checked_pair(k, v)?;
        let r0 = vc.sub(&self.dw.matmul(&kc)?)?.frobenius_norm();
        self.rls.update_residuals(&self.p0.matmul(&kc)?, &vc)?;
        self.commit_dw(self.rls.dw.matmul(&self.p0)?, &kc, &vc, r0)
    }

    /// Online rank-1 normalized Delta update projected through `P_0`.
    pub fn update_delta(&mut self, k: &[f64], v: &[f64], lr: f64) -> Result<FastWeightUpdateStats> {
        if !lr.is_finite() || lr <= 0.0 {
            bail!("update_delta lr must be finite and > 0");
        }
        let (kc, vc) = self.checked_pair(k, v)?;
        let err = vc.sub(&self.dw.matmul(&kc)?)?;
        let r0 = err.frobenius_norm();
        let kp = self.p0.matmul(&kc)?;
        let step = lr / (kp.data.iter().map(|x| x * x).sum::<f64>() + self.cfg.mu);
        let mut dw_next = self.dw.clone();
        for o in 0..self.cfg.d_out {
            let s = step * err.data[o];
            let row = &mut dw_next.data[o * self.cfg.d_in..(o + 1) * self.cfg.d_in];
            row.iter_mut().zip(&kp.data).for_each(|(w, &p)| *w += s * p);
        }
        self.commit_dw(dw_next.matmul(&self.p0)?, &kc, &vc, r0)
    }

    /// Record an MVCC snapshot at `self.overlay_rev` and return its revision stamp.
    pub fn snapshot(&mut self) -> u64 {
        let rev = self.overlay_rev;
        self.snapshots
            .insert(rev, (self.dw.clone(), self.rls.clone(), self.has_nonzero));
        while self.snapshots.len() > self.cfg.max_history.saturating_add(1) {
            let Some(old) = self.snapshots.keys().copied().find(|&r| r != 0 && r != rev) else {
                break;
            };
            self.snapshots.remove(&old);
        }
        rev
    }

    /// Restore bit-exact weights, RLS state, and revision from a pinned MVCC snapshot.
    pub fn rollback_to(&mut self, rev: u64) -> Result<()> {
        let Some((dw, rls, has_nonzero)) = self.snapshots.get(&rev).cloned() else {
            bail!("NullSpaceFastWeights::rollback_to unknown rev {rev}");
        };
        self.overlay_rev = rev;
        self.dw = dw;
        self.rls = rls;
        self.has_nonzero = has_nonzero;
        Ok(())
    }

    /// Compute `ΔW_fast x` (`Vec<f32>` of length `d_out`).
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.cfg.d_out];
        self.apply_add(x, &mut out);
        out
    }

    /// Zero-allocation additive fast path: `out += ΔW_fast x`.
    #[inline]
    pub fn apply_add(&self, x: &[f32], out: &mut [f32]) {
        if !self.has_nonzero || x.len() != self.cfg.d_in || out.len() != self.cfg.d_out {
            return;
        }
        for (o, dst) in out.iter_mut().enumerate() {
            let row = &self.dw.data[o * self.cfg.d_in..(o + 1) * self.cfg.d_in];
            *dst += row
                .iter()
                .zip(x)
                .map(|(&w, &xi)| w * f64::from(xi))
                .sum::<f64>() as f32;
        }
    }

    /// Overwrite all weight, RLS, and snapshot buffers with exact zero bits and reset to rev `0`.
    pub fn zeroize(&mut self) {
        self.dw.data.fill(0.0);
        self.rls.dw.data.fill(0.0);
        self.rls.p_inv.data.fill(0.0);
        for (dw, rls, _) in self.snapshots.values_mut() {
            dw.data.fill(0.0);
            rls.dw.data.fill(0.0);
            rls.p_inv.data.fill(0.0);
        }
        self.snapshots.clear();
        self.rls = WoodburyRlsState::new(self.cfg.d_out, self.cfg.d_in, None, 0.0, self.cfg.mu)
            .expect("validated mu");
        self.overlay_rev = 0;
        self.has_nonzero = false;
        self.snapshot();
    }

    /// Export balanced low-rank factors `ΔW_fast ≈ U V^T` for [`super::MemoryBank::value_proj_delta`].
    pub fn to_low_rank_delta(&self) -> Result<Option<LowRankWeightDelta>> {
        if !self.has_nonzero {
            return Ok(None);
        }
        let (u_m, s_m, v_m) = truncated_svd(&self.dw, self.rank)?;
        let r = s_m.len();
        if r == 0 || s_m[0] <= 1e-15 {
            return Ok(None);
        }
        let (mut u, mut v) = (
            vec![0.0f32; self.cfg.d_out * r],
            vec![0.0f32; self.cfg.d_in * r],
        );
        for (k, &sv) in s_m.iter().enumerate() {
            let root = sv.max(0.0).sqrt();
            (0..self.cfg.d_out).for_each(|o| u[o * r + k] = (u_m[(o, k)] * root) as f32);
            (0..self.cfg.d_in).for_each(|i| v[i * r + k] = (v_m[(i, k)] * root) as f32);
        }
        let lr = LowRankWeightDelta {
            d_out: self.cfg.d_out,
            d_in: self.cfg.d_in,
            rank: r,
            u,
            v,
        };
        lr.validate()?;
        Ok(Some(lr))
    }

    fn checked_pair(&self, k: &[f64], v: &[f64]) -> Result<(Mat, Mat)> {
        if k.len() != self.cfg.d_in || v.len() != self.cfg.d_out {
            bail!("NullSpaceFastWeights vector length mismatch");
        }
        if k.iter().chain(v).any(|x| !x.is_finite()) {
            bail!("NullSpaceFastWeights update contains non-finite values");
        }
        Ok((
            Mat::from_vec(self.cfg.d_in, 1, k.to_vec())?,
            Mat::from_vec(self.cfg.d_out, 1, v.to_vec())?,
        ))
    }

    fn commit_dw(
        &mut self,
        mut dw: Mat,
        k: &Mat,
        v: &Mat,
        r0: f64,
    ) -> Result<FastWeightUpdateStats> {
        if self.rank < self.cfg.d_out.min(self.cfg.d_in) {
            let (u, s, vt) = truncated_svd(&dw, self.rank)?;
            let mut recon = Mat::zeros(self.cfg.d_out, self.cfg.d_in);
            for (c, &sv) in s.iter().enumerate().filter(|(_, &sv)| sv > 1e-15) {
                for o in 0..self.cfg.d_out {
                    let uoc = u[(o, c)] * sv;
                    let row = &mut recon.data[o * self.cfg.d_in..(o + 1) * self.cfg.d_in];
                    (0..self.cfg.d_in).for_each(|i| row[i] += uoc * vt[(i, c)]);
                }
            }
            dw = recon.matmul(&self.p0)?;
        }
        let mut fro = dw.frobenius_norm();
        let capped = fro > self.cfg.max_frob;
        if capped {
            dw = dw.scale(self.cfg.max_frob / fro);
            fro = dw.frobenius_norm();
        }
        self.dw = dw;
        self.overlay_rev += 1;
        self.has_nonzero = fro > 0.0;
        let residual_after = v.sub(&self.dw.matmul(k)?)?.frobenius_norm();
        Ok(FastWeightUpdateStats {
            overlay_rev: self.overlay_rev,
            residual_before: r0,
            residual_after,
            frobenius_norm: fro,
            capped,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det_mat(rows: usize, cols: usize, mut s: u64) -> Mat {
        let data = (0..(rows * cols))
            .map(|_| {
                s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                2.0 * (((z ^ (z >> 31)) >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 1.0
            })
            .collect();
        Mat::from_vec(rows, cols, data).expect("valid shape")
    }

    fn col(m: &Mat, c: usize) -> Vec<f64> {
        (0..m.rows).map(|r| m[(r, c)]).collect()
    }

    fn bits(m: &Mat) -> Vec<u64> {
        m.data.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn null_space_drift_mse_cut_and_woodbury_ridge_parity() -> Result<()> {
        let (d_out, d_in, mu) = (8, 14, 1e-5);
        let (k0, kr, wt) = (
            det_mat(d_in, 4, 101),
            det_mat(d_in, 5, 202),
            det_mat(d_out, d_in, 303),
        );
        let mut cfg = FastWeightsConfig::new(d_out, d_in, d_out);
        cfg.mu = mu;
        cfg.max_frob = 1e6;
        let mut fw = NullSpaceFastWeights::new(cfg, Some(&k0))?;
        let kp = fw.projector().matmul(&kr)?;
        let vt = wt.matmul(&kp)?;
        let mse0 = vt.frobenius_norm().powi(2) / (d_out * kr.cols) as f64;
        for c in 0..kr.cols {
            fw.update_woodbury(&col(&kr, c), &col(&vt, c))?;
        }
        let mse1 =
            vt.sub(&fw.weights().matmul(&kr)?)?.frobenius_norm().powi(2) / (d_out * kr.cols) as f64;
        assert!(mse0 / mse1.max(1e-30) > 100.0);
        // Exact closed-form null-space Ridge parity + preserved-subspace drift < 1e-12.
        let mut a = kp.matmul(&kp.transpose())?;
        (0..d_in).for_each(|i| a[(i, i)] += mu);
        let ridge = cholesky_solve(&a, &kp.matmul(&vt.transpose())?)?
            .transpose()
            .matmul(fw.projector())?;
        assert!(fw.weights().sub(&ridge)?.max_abs() < 1e-10);
        assert!(fw.weights().matmul(&k0)?.max_abs() < 1e-12);
        fw.update_delta(&col(&kr, 0), &col(&vt, 0), 0.5)?;
        assert!(fw.weights().matmul(&k0)?.max_abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn frobenius_cap_rank_cap_and_mvcc_rollback_bit_exact() -> Result<()> {
        let (k0, kn, vb) = (
            det_mat(12, 4, 707),
            det_mat(12, 5, 808),
            det_mat(8, 5, 909).scale(20.0),
        );
        let mut cfg = FastWeightsConfig::new(8, 12, 3);
        cfg.mu = 1e-3;
        cfg.max_frob = 0.5;
        let mut fw = NullSpaceFastWeights::new(cfg, Some(&k0))?;
        let (mut saw_cap, mut rev2, mut rev2_bits) = (false, 0, Vec::new());
        for c in 0..kn.cols {
            saw_cap |= fw.update_woodbury(&col(&kn, c), &col(&vb, c))?.capped;
            if c == 1 {
                rev2 = fw.snapshot();
                rev2_bits = bits(fw.weights());
            }
        }
        assert!(saw_cap && (fw.frobenius_norm() - 0.5).abs() < 1e-12);
        assert!(fw.weights().matmul(&k0)?.max_abs() < 1e-12);
        let lr = fw.to_low_rank_delta()?.expect("low-rank delta");
        let x: Vec<f32> = (0..12).map(|i| (i as f32 - 5.5) * 0.1).collect();
        let mut y_lr = vec![0.0f32; 8];
        lr.add_matvec(&x, 1.0, &mut y_lr);
        fw.apply(&x)
            .iter()
            .zip(&y_lr)
            .for_each(|(a, b)| assert!((a - b).abs() < 1e-5));
        fw.rollback_to(rev2)?;
        assert_eq!((fw.overlay_rev, bits(fw.weights())), (rev2, rev2_bits));
        fw.rollback_to(0)?;
        assert!(
            fw.overlay_rev == 0
                && fw.is_zero()
                && fw.weights().data.iter().all(|v| v.to_bits() == 0)
        );
        assert!(fw.apply(&x).iter().all(|v| v.to_bits() == 0));
        fw.update_woodbury(&col(&kn, 0), &col(&vb, 0))?;
        fw.zeroize();
        assert!(fw.overlay_rev == 0 && fw.is_zero() && fw.rollback_to(rev2).is_err());
        Ok(())
    }
}
