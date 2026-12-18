#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Mathematical weight-space editing and quantization residual solvers for Zen7.
//!
//! Implements preservation-constrained, closed-form and incremental linear-algebra solvers:
//! - Ridge / MEMIT closed-form solver via stable Cholesky solve (never explicit inversion)
//! - EMMET equality-constrained batch editor
//! - AlphaEdit null-space constrained projector (`P_perp = I - U_C U_C^T`)
//! - Incremental Woodbury / Recursive Least Squares (RLS) updater
//! - Gate-aware local Jacobian + bounded trust-region solver for Zen 7's nonlinear PLE gate
//! - Low-bit + low-rank SVD + sparse sensitive residual decomposition (`W ≈ Q_b(W) + U V^T + S`)
//!   with optional QuaRot Walsh-Hadamard orthogonal rotation.

use hanzo_ml::{bail, Result};

/// Row-major `f64` dense matrix (`rows × cols`) for numerically stable offline/online solves.
#[derive(Clone, Debug, PartialEq)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Mat {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m[(i, i)] = 1.0;
        }
        m
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        if data.len() != rows * cols {
            bail!("Mat::from_vec length {} != {rows}x{cols}", data.len());
        }
        Ok(Self { rows, cols, data })
    }

    pub fn from_f32_slice(rows: usize, cols: usize, data: &[f32]) -> Result<Self> {
        if data.len() != rows * cols {
            bail!("Mat::from_f32_slice length {} != {rows}x{cols}", data.len());
        }
        Ok(Self {
            rows,
            cols,
            data: data.iter().map(|&v| f64::from(v)).collect(),
        })
    }

    pub fn to_f32_vec(&self) -> Vec<f32> {
        self.data.iter().map(|&v| v as f32).collect()
    }

    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out[(c, r)] = self[(r, c)];
            }
        }
        out
    }

    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            bail!(
                "Mat::matmul shape mismatch: ({}x{}) * ({}x{})",
                self.rows,
                self.cols,
                rhs.rows,
                rhs.cols
            );
        }
        let mut out = Self::zeros(self.rows, rhs.cols);
        for i in 0..self.rows {
            let a_row = &self.data[i * self.cols..(i + 1) * self.cols];
            let o_row = &mut out.data[i * rhs.cols..(i + 1) * rhs.cols];
            for k in 0..self.cols {
                let aik = a_row[k];
                if aik == 0.0 {
                    continue;
                }
                let b_row = &rhs.data[k * rhs.cols..(k + 1) * rhs.cols];
                for j in 0..rhs.cols {
                    o_row[j] += aik * b_row[j];
                }
            }
        }
        Ok(out)
    }

    pub fn add(&self, rhs: &Self) -> Result<Self> {
        if self.rows != rhs.rows || self.cols != rhs.cols {
            bail!("Mat::add shape mismatch");
        }
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(&rhs.data)
                .map(|(a, b)| a + b)
                .collect(),
        })
    }

    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        if self.rows != rhs.rows || self.cols != rhs.cols {
            bail!("Mat::sub shape mismatch");
        }
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data: self
                .data
                .iter()
                .zip(&rhs.data)
                .map(|(a, b)| a - b)
                .collect(),
        })
    }

    pub fn scale(&self, s: f64) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|v| v * s).collect(),
        }
    }

    pub fn frobenius_norm(&self) -> f64 {
        self.data.iter().map(|v| v * v).sum::<f64>().sqrt()
    }

    pub fn max_abs(&self) -> f64 {
        self.data
            .iter()
            .copied()
            .map(f64::abs)
            .fold(0.0f64, f64::max)
    }
}

impl std::ops::Index<(usize, usize)> for Mat {
    type Output = f64;
    fn index(&self, (r, c): (usize, usize)) -> &f64 {
        &self.data[r * self.cols + c]
    }
}

impl std::ops::IndexMut<(usize, usize)> for Mat {
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut f64 {
        &mut self.data[r * self.cols + c]
    }
}

/// Lower-triangular Cholesky factorization `A = L L^T` for symmetric positive-definite `A`.
/// Adds tiny progressive diagonal jitter only if needed to guard against near-singular inputs.
pub fn cholesky_spd(a: &Mat) -> Result<Mat> {
    if a.rows != a.cols {
        bail!(
            "cholesky_spd requires a square matrix, got {}x{}",
            a.rows,
            a.cols
        );
    }
    let n = a.rows;
    let mut jitter = 0.0f64;
    for attempt in 0..8 {
        let mut l = Mat::zeros(n, n);
        let mut ok = true;
        for i in 0..n {
            for j in 0..=i {
                let mut sum = 0.5 * (a[(i, j)] + a[(j, i)]);
                if i == j {
                    sum += jitter;
                }
                for k in 0..j {
                    sum -= l[(i, k)] * l[(j, k)];
                }
                if i == j {
                    if sum <= 1e-18 || !sum.is_finite() {
                        ok = false;
                        break;
                    }
                    l[(i, j)] = sum.sqrt();
                } else {
                    l[(i, j)] = sum / l[(j, j)];
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            return Ok(l);
        }
        jitter = if attempt == 0 { 1e-12 } else { jitter * 10.0 };
    }
    bail!("cholesky_spd failed: matrix is not positive definite even after diagonal jitter")
}

/// Solves `A X = B` for SPD `A` (`n × n`) and `B` (`n × m`) using Cholesky factorization.
pub fn cholesky_solve(a: &Mat, b: &Mat) -> Result<Mat> {
    if a.rows != a.cols || a.rows != b.rows {
        bail!(
            "cholesky_solve shape mismatch: A={}x{}, B={}x{}",
            a.rows,
            a.cols,
            b.rows,
            b.cols
        );
    }
    let n = a.rows;
    let m = b.cols;
    let l = cholesky_spd(a)?;
    // Forward substitution: L Y = B
    let mut y = Mat::zeros(n, m);
    for col in 0..m {
        for i in 0..n {
            let mut sum = b[(i, col)];
            for k in 0..i {
                sum -= l[(i, k)] * y[(k, col)];
            }
            y[(i, col)] = sum / l[(i, i)];
        }
    }
    // Backward substitution: L^T X = Y
    let mut x = Mat::zeros(n, m);
    for col in 0..m {
        for i in (0..n).rev() {
            let mut sum = y[(i, col)];
            for k in (i + 1)..n {
                sum -= l[(k, i)] * x[(k, col)];
            }
            x[(i, col)] = sum / l[(i, i)];
        }
    }
    Ok(x)
}

/// Symmetric Jacobi eigendecomposition: returns `(eigenvalues_desc, eigenvectors_cols)`.
pub fn symmetric_eigen(a: &Mat, max_sweeps: usize) -> Result<(Vec<f64>, Mat)> {
    if a.rows != a.cols {
        bail!("symmetric_eigen requires square matrix");
    }
    let n = a.rows;
    let mut d = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            d[(i, j)] = 0.5 * (a[(i, j)] + a[(j, i)]);
        }
    }
    let mut v = Mat::identity(n);
    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d[(p, q)];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= 1e-15 {
                    continue;
                }
                let app = d[(p, p)];
                let aqq = d[(q, q)];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                d[(p, p)] = app - t * apq;
                d[(q, q)] = aqq + t * apq;
                d[(p, q)] = 0.0;
                d[(q, p)] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = d[(r, p)];
                        let arq = d[(r, q)];
                        d[(r, p)] = c * arp - s * arq;
                        d[(p, r)] = d[(r, p)];
                        d[(r, q)] = s * arp + c * arq;
                        d[(q, r)] = d[(r, q)];
                    }
                    let vrp = v[(r, p)];
                    let vrq = v[(r, q)];
                    v[(r, p)] = c * vrp - s * vrq;
                    v[(r, q)] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= 1e-13 {
            break;
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[(j, j)].total_cmp(&d[(i, i)]));
    let evals: Vec<f64> = order.iter().map(|&i| d[(i, i)]).collect();
    let mut evecs = Mat::zeros(n, n);
    for (new_c, &old_c) in order.iter().enumerate() {
        for r in 0..n {
            evecs[(r, new_c)] = v[(r, old_c)];
        }
    }
    Ok((evals, evecs))
}

/// Truncated SVD `A ≈ U * diag(S) * V^T` via symmetric eigen-decomposition of the smaller Gram
/// matrix (`A^T A` or `A A^T`). Returns `(U [m × r], S [r], V [n × r])`.
pub fn truncated_svd(a: &Mat, rank: usize) -> Result<(Mat, Vec<f64>, Mat)> {
    let m = a.rows;
    let n = a.cols;
    let r = rank.min(m).min(n);
    if r == 0 {
        return Ok((Mat::zeros(m, 0), Vec::new(), Mat::zeros(n, 0)));
    }
    if n <= m {
        let ata = a.transpose().matmul(a)?;
        let (evals, evecs) = symmetric_eigen(&ata, 64)?;
        let mut s = Vec::with_capacity(r);
        let mut u = Mat::zeros(m, r);
        let mut v = Mat::zeros(n, r);
        for k in 0..r {
            let sigma = evals[k].max(0.0).sqrt();
            s.push(sigma);
            for j in 0..n {
                v[(j, k)] = evecs[(j, k)];
            }
            if sigma > 1e-15 {
                for i in 0..m {
                    let mut acc = 0.0;
                    for j in 0..n {
                        acc += a[(i, j)] * v[(j, k)];
                    }
                    u[(i, k)] = acc / sigma;
                }
            }
        }
        Ok((u, s, v))
    } else {
        let aat = a.matmul(&a.transpose())?;
        let (evals, evecs) = symmetric_eigen(&aat, 64)?;
        let mut s = Vec::with_capacity(r);
        let mut u = Mat::zeros(m, r);
        let mut v = Mat::zeros(n, r);
        for k in 0..r {
            let sigma = evals[k].max(0.0).sqrt();
            s.push(sigma);
            for i in 0..m {
                u[(i, k)] = evecs[(i, k)];
            }
            if sigma > 1e-15 {
                for j in 0..n {
                    let mut acc = 0.0;
                    for i in 0..m {
                        acc += a[(i, j)] * u[(i, k)];
                    }
                    v[(j, k)] = acc / sigma;
                }
            }
        }
        Ok((u, s, v))
    }
}

/// Diagnostics returned by preservation-constrained weight-space editors.
#[derive(Clone, Debug)]
pub struct EditDiagnostics {
    pub residual_before: f64,
    pub residual_after: f64,
    pub preservation_drift: f64,
    pub delta_frobenius: f64,
}

fn evaluate_edit(
    w: &Mat,
    dw: &Mat,
    k: &Mat,
    v: &Mat,
    cov: Option<&Mat>,
) -> Result<EditDiagnostics> {
    let r_before = v.sub(&w.matmul(k)?)?.frobenius_norm();
    let w_new = w.add(dw)?;
    let r_after = v.sub(&w_new.matmul(k)?)?.frobenius_norm();
    let preservation_drift = if let Some(c) = cov {
        // sqrt(tr(dW C dW^T))
        let dw_c = dw.matmul(c)?;
        let mut tr = 0.0;
        for i in 0..dw.rows {
            for j in 0..dw.cols {
                tr += dw_c[(i, j)] * dw[(i, j)];
            }
        }
        tr.max(0.0).sqrt()
    } else {
        0.0
    };
    Ok(EditDiagnostics {
        residual_before: r_before,
        residual_after: r_after,
        preservation_drift,
        delta_frobenius: dw.frobenius_norm(),
    })
}

/// Closed-form Ridge / MEMIT preservation-constrained solver:
///
/// ```text
/// min_{ΔW} ||(W + ΔW) K - V||_F^2 + λ tr(ΔW C ΔW^T) + μ ||ΔW||_F^2
/// ```
///
/// Solved via stable Cholesky solve: `(K K^T + λ C + μ I) (ΔW)^T = K (V - W K)^T`.
/// Shapes: `W [d_out × d_in]`, `K [d_in × n_edits]`, `V [d_out × n_edits]`, `C [d_in × d_in]`.
pub fn solve_ridge_memit(
    w: &Mat,
    k: &Mat,
    v: &Mat,
    cov: Option<&Mat>,
    lambda: f64,
    mu: f64,
) -> Result<(Mat, EditDiagnostics)> {
    let d_in = w.cols;
    if k.rows != d_in || v.rows != w.rows || k.cols != v.cols {
        bail!("solve_ridge_memit shape mismatch");
    }
    let residual = v.sub(&w.matmul(k)?)?; // [d_out × n_edits]
    let kt = k.transpose();
    let mut a = k.matmul(&kt)?; // [d_in × d_in]
    if let Some(c) = cov {
        if c.rows != d_in || c.cols != d_in {
            bail!("solve_ridge_memit covariance shape mismatch");
        }
        for i in 0..d_in {
            for j in 0..d_in {
                a[(i, j)] += lambda * c[(i, j)];
            }
        }
    }
    for i in 0..d_in {
        a[(i, i)] += mu.max(1e-12);
    }
    let rhs = k.matmul(&residual.transpose())?; // [d_in × d_out]
    let dw_t = cholesky_solve(&a, &rhs)?; // [d_in × d_out]
    let dw = dw_t.transpose();
    let diag = evaluate_edit(w, &dw, k, v, cov)?;
    Ok((dw, diag))
}

/// EMMET equality-constrained batch editor:
///
/// ```text
/// min_{ΔW} tr(ΔW (λ C + μ I) ΔW^T)   subject to   (W + ΔW) K = V
/// ```
///
/// Closed-form KKT solution via two stable Cholesky solves (no explicit inverse):
/// 1. `M = λ C + μ I`, solve `M U = K` (`U = M^{-1} K`).
/// 2. `G = K^T U + ε I`, solve `G Y^T = (V - W K)^T`.
/// 3. `ΔW = Y U^T`.
pub fn solve_emmet(
    w: &Mat,
    k: &Mat,
    v: &Mat,
    cov: Option<&Mat>,
    lambda: f64,
    mu: f64,
    gram_eps: f64,
) -> Result<(Mat, EditDiagnostics)> {
    let d_in = w.cols;
    let n_edits = k.cols;
    if k.rows != d_in || v.rows != w.rows || v.cols != n_edits {
        bail!("solve_emmet shape mismatch");
    }
    let mut m = Mat::zeros(d_in, d_in);
    if let Some(c) = cov {
        if c.rows != d_in || c.cols != d_in {
            bail!("solve_emmet covariance shape mismatch");
        }
        for i in 0..d_in {
            for j in 0..d_in {
                m[(i, j)] = lambda * c[(i, j)];
            }
        }
    }
    for i in 0..d_in {
        m[(i, i)] += mu.max(1e-8);
    }
    let u = cholesky_solve(&m, k)?; // [d_in × n_edits]
    let mut gram = k.transpose().matmul(&u)?; // [n_edits × n_edits]
    for i in 0..n_edits {
        gram[(i, i)] += gram_eps.max(1e-10);
    }
    let residual = v.sub(&w.matmul(k)?)?; // [d_out × n_edits]
    let y_t = cholesky_solve(&gram, &residual.transpose())?; // [n_edits × d_out]
    let dw = y_t.transpose().matmul(&u.transpose())?; // [d_out × d_in]
    let diag = evaluate_edit(w, &dw, k, v, cov)?;
    Ok((dw, diag))
}

/// AlphaEdit null-space constrained solver:
///
/// Computes the orthonormal basis `U_C` of significant preservation directions in `C`
/// (`eigenvalue > null_threshold * max_eigenvalue`), constructs the null-space projector
/// `P_perp = I - U_C U_C^T`, and solves inside the null space:
///
/// ```text
/// K_p = P_perp K
/// (K_p K_p^T + μ I) Z^T = K_p (V - W K)^T
/// ΔW = Z P_perp
/// ```
///
/// Guarantees `ΔW U_C = 0` (exact preservation along protected activation subspace).
pub fn solve_alpha_edit(
    w: &Mat,
    k: &Mat,
    v: &Mat,
    cov: &Mat,
    mu: f64,
    null_threshold: f64,
) -> Result<(Mat, usize, EditDiagnostics)> {
    let d_in = w.cols;
    if cov.rows != d_in
        || cov.cols != d_in
        || k.rows != d_in
        || v.rows != w.rows
        || k.cols != v.cols
    {
        bail!("solve_alpha_edit shape mismatch");
    }
    let (evals, evecs) = symmetric_eigen(cov, 64)?;
    let max_ev = evals.first().copied().unwrap_or(0.0).max(0.0);
    let cut = max_ev * null_threshold.clamp(0.0, 1.0);
    let kept_protected = evals.iter().take_while(|&&ev| ev > cut).count();

    // P_perp = I - U_prot U_prot^T
    let mut p_perp = Mat::identity(d_in);
    for col in 0..kept_protected {
        for i in 0..d_in {
            let ui = evecs[(i, col)];
            for j in 0..d_in {
                p_perp[(i, j)] -= ui * evecs[(j, col)];
            }
        }
    }

    let k_proj = p_perp.matmul(k)?; // [d_in × n_edits]
    let residual = v.sub(&w.matmul(k)?)?;
    let mut a = k_proj.matmul(&k_proj.transpose())?;
    for i in 0..d_in {
        a[(i, i)] += mu.max(1e-10);
    }
    let rhs = k_proj.matmul(&residual.transpose())?;
    let z_t = cholesky_solve(&a, &rhs)?;
    let dw = z_t.transpose().matmul(&p_perp)?;
    let diag = evaluate_edit(w, &dw, k, v, Some(cov))?;
    Ok((dw, kept_protected, diag))
}

/// Low-rank balanced factors returned by [`solve_alpha_edit_dual_low_rank`]:
/// `ΔW ≈ B A` (`B: [d_out × r]`, `A: [r × d_in]`), ready for direct zero-materialization export
/// into [`hanzo_quant::CompressedDeltaBundle`] with `scale = 1.0`.
#[derive(Clone, Debug)]
pub struct DualAlphaEditLowRank {
    /// Left factor `B = U_m diag(sqrt(σ))` with shape `[d_out × rank]`.
    pub b: Mat,
    /// Right factor `A = diag(sqrt(σ)) V^T` with shape `[rank × d_in]`.
    pub a: Mat,
    /// Effective rank `r <= min(max_rank, n_edits, d_out, d_in)`.
    pub rank: usize,
    /// Number of protected preservation directions orthogonalized out of `K_1`.
    pub kept_protected: usize,
    /// Edit residual `||V_1||_F` before applying `ΔW`.
    pub residual_before: f64,
    /// Edit residual `||V_1 - (B A) K_1||_F` after low-rank truncation.
    pub residual_after: f64,
    /// Anchor preservation drift `||(B A) K_0||_F` (exact `~0` along protected subspace).
    pub preservation_drift: f64,
    /// Frobenius norm `||B A||_F`.
    pub delta_frobenius: f64,
}

/// Fast Gram-space (dual) AlphaEdit null-space constrained low-rank solver for additive residuals
/// `ΔW ∈ R^{d_out × d_in}`:
///
/// Given edit keys `K_1 [d_in × n_1]`, target additive outputs `V_1 [d_out × n_1]`, and optional
/// preservation anchor keys `K_0 [d_in × n_0]`:
/// 1. Compute thin orthonormal basis `U_0 [d_in × r_0]` of `K_0` (`σ^2 > null_threshold * σ_max^2`).
/// 2. Project edit keys into the null space: `K_p = K_1 - U_0 (U_0^T K_1)`.
/// 3. Solve the compact `n_1 × n_1` SPD dual system `(K_p^T K_p + μ I) Y^T = V_1^T` via Cholesky.
///    By the Woodbury push-through identity, `ΔW = Y K_p^T` is algebraically identical to
///    [`solve_alpha_edit`] (with `W = 0`, `C = K_0 K_0^T`) while running in `O((d_in + d_out) n^2)`
///    instead of `O(d_in^3)` — enabling millisecond solves on 35B hidden widths (`d_in >= 2048`).
/// 4. Compute the exact Eckart-Young rank-`r` balanced SVD factorization `ΔW ≈ B A` (`B = U sqrt(Σ)`,
///    `A = sqrt(Σ) V^T`) in `O((d_in + d_out) n_1^2)` without ever materializing dense `d_out × d_in`.
pub fn solve_alpha_edit_dual_low_rank(
    k_edit: &Mat,
    v_edit: &Mat,
    k_anchor: Option<&Mat>,
    max_rank: usize,
    mu: f64,
    null_threshold: f64,
) -> Result<DualAlphaEditLowRank> {
    let d_in = k_edit.rows;
    let n_edits = k_edit.cols;
    let d_out = v_edit.rows;
    if d_in == 0 || d_out == 0 || n_edits == 0 || v_edit.cols != n_edits {
        bail!(
            "solve_alpha_edit_dual_low_rank invalid shapes: K=({d_in}x{n_edits}), V=({d_out}x{})",
            v_edit.cols
        );
    }
    if max_rank == 0 {
        bail!("solve_alpha_edit_dual_low_rank requires max_rank >= 1");
    }

    // 1. Null-space projection against anchor subspace U_0 (thin SVD of K_0).
    let (k_proj, kept_protected) = if let Some(k0) = k_anchor.filter(|m| m.cols > 0) {
        if k0.rows != d_in {
            bail!(
                "solve_alpha_edit_dual_low_rank anchor rows {} != d_in {d_in}",
                k0.rows
            );
        }
        let max_k0_rank = k0.cols.min(d_in);
        let (u0_full, s0, _) = truncated_svd(k0, max_k0_rank)?;
        let max_ev = s0.first().copied().unwrap_or(0.0).powi(2);
        let cut = max_ev * null_threshold.clamp(0.0, 1.0);
        let kept = s0.iter().take_while(|&&sv| sv * sv > cut).count();
        if kept == 0 {
            (k_edit.clone(), 0)
        } else {
            let mut u0 = Mat::zeros(d_in, kept);
            for i in 0..d_in {
                for j in 0..kept {
                    u0[(i, j)] = u0_full[(i, j)];
                }
            }
            // K_p = K_1 - U_0 (U_0^T K_1)
            let proj_coords = u0.transpose().matmul(k_edit)?; // [kept × n_edits]
            let in_subspace = u0.matmul(&proj_coords)?; // [d_in × n_edits]
            (k_edit.sub(&in_subspace)?, kept)
        }
    } else {
        (k_edit.clone(), 0)
    };

    // 2. Solve compact n_1 × n_1 SPD Gram system: (K_p^T K_p + μ I) Y^T = V_1^T.
    let mut gram = k_proj.transpose().matmul(&k_proj)?; // [n_edits × n_edits]
    let reg = mu.max(1e-10);
    for i in 0..n_edits {
        gram[(i, i)] += reg;
    }
    let y_t = cholesky_solve(&gram, &v_edit.transpose())?; // [n_edits × d_out]
    let y = y_t.transpose(); // [d_out × n_edits]

    // 3. Exact Eckart-Young balanced low-rank SVD of ΔW = Y K_p^T without materializing [d_out × d_in].
    let k_eff = n_edits.min(d_in);
    let (u_k, s_k, v_k) = truncated_svd(&k_proj, k_eff)?; // K_p = U_k diag(s_k) V_k^T
    // M = Y V_k diag(s_k)  [d_out × k_eff]
    let mut m = y.matmul(&v_k)?;
    for i in 0..d_out {
        for j in 0..k_eff {
            m[(i, j)] *= s_k[j];
        }
    }
    let rank = max_rank.min(k_eff).min(d_out).max(1);
    let (u_m, sigma, w_m) = truncated_svd(&m, rank)?; // M ≈ U_m diag(sigma) W_m^T
    let v_right = u_k.matmul(&w_m)?; // [d_in × rank] orthonormal columns

    // Symmetrically distribute singular values: B = U_m sqrt(Σ) [d_out × r], A = sqrt(Σ) V_right^T [r × d_in].
    let mut b = Mat::zeros(d_out, rank);
    let mut a = Mat::zeros(rank, d_in);
    let mut fro_sq = 0.0f64;
    for r in 0..rank {
        let sv = sigma[r].max(0.0);
        fro_sq += sv * sv;
        let root = sv.sqrt();
        for i in 0..d_out {
            b[(i, r)] = u_m[(i, r)] * root;
        }
        for j in 0..d_in {
            a[(r, j)] = root * v_right[(j, r)];
        }
    }

    // 4. Exact low-rank diagnostics without materializing dense ΔW.
    let residual_before = v_edit.frobenius_norm();
    let pred_edit = b.matmul(&a.matmul(k_edit)?)?;
    let residual_after = v_edit.sub(&pred_edit)?.frobenius_norm();
    let preservation_drift = if let Some(k0) = k_anchor.filter(|m| m.cols > 0) {
        let pred_anchor = b.matmul(&a.matmul(k0)?)?;
        pred_anchor.frobenius_norm()
    } else {
        0.0
    };

    Ok(DualAlphaEditLowRank {
        b,
        a,
        rank,
        kept_protected,
        residual_before,
        residual_after,
        preservation_drift,
        delta_frobenius: fro_sq.sqrt(),
    })
}

/// Exact Full-Covariance Tikhonov / MEMIT low-rank weight-space solver:
///
/// Minimizes `||ΔW K_1 - V_1||_F^2 + λ_0 ||ΔW K_0||_F^2 + μ ||ΔW||_F^2` exactly in `O(d_in^3)`
/// via `G = K_1 K_1^T + λ_0 K_0 K_0^T + μ I`, `ΔW = (V_1 K_1^T) G^{-1}`, followed by exact
/// Eckart-Young balanced rank-`r` SVD (`ΔW ≈ B A`).
///
/// Unlike hard null-space truncation (`I - U_0 U_0^T`), this:
/// 1. Protects 100% of all anchor tokens (not only top eigenvalues above `null_threshold`),
/// 2. Never saturates when `n_edits > d_in` (e.g. paraphrase-augmented edits on compact MoE shared
///    experts with `d_in = 512`), and
/// 3. Preserves shared semantic directions needed for unseen paraphrase and multilingual transfer.
pub fn solve_tikhonov_covariance_low_rank(
    k_edit: &Mat,
    v_edit: &Mat,
    k_anchor: Option<&Mat>,
    max_rank: usize,
    lambda_anchor: f64,
    mu: f64,
) -> Result<DualAlphaEditLowRank> {
    let d_in = k_edit.rows;
    let n_edits = k_edit.cols;
    let d_out = v_edit.rows;
    if d_in == 0 || d_out == 0 || n_edits == 0 || v_edit.cols != n_edits {
        bail!(
            "solve_tikhonov_covariance_low_rank invalid shapes: K=({d_in}x{n_edits}), V=({d_out}x{})",
            v_edit.cols
        );
    }
    if max_rank == 0 {
        bail!("solve_tikhonov_covariance_low_rank requires max_rank >= 1");
    }

    // 1. Build SPD normal matrix G = K_1 K_1^T + λ_0 K_0 K_0^T + μ I  [d_in × d_in].
    let mut g = k_edit.matmul(&k_edit.transpose())?;
    let mut kept_protected = 0usize;
    if let Some(k0) = k_anchor.filter(|m| m.cols > 0) {
        if k0.rows != d_in {
            bail!(
                "solve_tikhonov_covariance_low_rank anchor rows {} != d_in {d_in}",
                k0.rows
            );
        }
        let lam = lambda_anchor.max(0.0);
        if lam > 0.0 {
            let c0 = k0.matmul(&k0.transpose())?;
            for i in 0..d_in {
                for j in 0..d_in {
                    g[(i, j)] += lam * c0[(i, j)];
                }
            }
            kept_protected = k0.cols.min(d_in);
        }
    }
    let reg = mu.max(1e-8);
    for i in 0..d_in {
        g[(i, i)] += reg;
    }

    // 2. Solve G X = K_1 V_1^T  =>  ΔW = X^T  [d_out × d_in].
    let rhs = k_edit.matmul(&v_edit.transpose())?; // [d_in × d_out]
    let x = cholesky_solve(&g, &rhs)?; // [d_in × d_out]
    let dw = x.transpose(); // [d_out × d_in]

    // 3. Exact Eckart-Young balanced thin SVD: ΔW ≈ B A.
    let rank = max_rank.min(d_in).min(d_out).max(1);
    let (u, sigma, v) = truncated_svd(&dw, rank)?;
    let mut b = Mat::zeros(d_out, rank);
    let mut a = Mat::zeros(rank, d_in);
    let mut fro_sq = 0.0f64;
    for r in 0..rank {
        let sv = sigma[r].max(0.0);
        fro_sq += sv * sv;
        let root = sv.sqrt();
        for i in 0..d_out {
            b[(i, r)] = u[(i, r)] * root;
        }
        for j in 0..d_in {
            a[(r, j)] = root * v[(j, r)];
        }
    }

    let residual_before = v_edit.frobenius_norm();
    let pred_edit = b.matmul(&a.matmul(k_edit)?)?;
    let residual_after = v_edit.sub(&pred_edit)?.frobenius_norm();
    let preservation_drift = if let Some(k0) = k_anchor.filter(|m| m.cols > 0) {
        b.matmul(&a.matmul(k0)?)?.frobenius_norm()
    } else {
        0.0
    };

    Ok(DualAlphaEditLowRank {
        b,
        a,
        rank,
        kept_protected,
        residual_before,
        residual_after,
        preservation_drift,
        delta_frobenius: fro_sq.sqrt(),
    })
}

/// Incremental Woodbury / Recursive Least Squares (RLS) state for `O(d^2 b)` online memory updates.
///
/// Maintains `P = (K K^T + λ C + μ I)^{-1}` and `ΔW = R P` where `R = Σ_t (v_t - W k_t) k_t^T`,
/// so inserting new knowledge `(K_new, V_new)` matches full-batch `solve_ridge_memit` without
/// refactoring the full normal equations from scratch.
#[derive(Clone, Debug)]
pub struct WoodburyRlsState {
    pub p_inv: Mat, // [d_in × d_in]
    pub dw: Mat,    // [d_out × d_in]
    pub n_updates: usize,
}

impl WoodburyRlsState {
    /// Initialize from preservation covariance `C`, regularization `lambda`, `mu`, and output width.
    pub fn new(d_out: usize, d_in: usize, cov: Option<&Mat>, lambda: f64, mu: f64) -> Result<Self> {
        let mut base = Mat::zeros(d_in, d_in);
        if let Some(c) = cov {
            if c.rows != d_in || c.cols != d_in {
                bail!("WoodburyRlsState covariance shape mismatch");
            }
            for i in 0..d_in {
                for j in 0..d_in {
                    base[(i, j)] = lambda * c[(i, j)];
                }
            }
        }
        for i in 0..d_in {
            base[(i, i)] += mu.max(1e-12);
        }
        let p_inv = cholesky_solve(&base, &Mat::identity(d_in))?;
        Ok(Self {
            p_inv,
            dw: Mat::zeros(d_out, d_in),
            n_updates: 0,
        })
    }

    /// Apply a rank-`b` Woodbury update for new keys `K_new [d_in × b]` and targets `V_new [d_out × b]`:
    ///
    /// ```text
    /// G = (I_b + K_new^T P K_new)^{-1}
    /// K_gain = P K_new G                          [d_in × b]
    /// P_next = P - K_gain K_new^T P
    /// ΔW_next = ΔW + (V_new - (W + ΔW) K_new) K_gain^T
    /// ```
    pub fn update_batch(&mut self, w_base: &Mat, k_new: &Mat, v_new: &Mat) -> Result<()> {
        let b = k_new.cols;
        if b == 0 {
            return Ok(());
        }
        let pk = self.p_inv.matmul(k_new)?; // [d_in × b]
        let mut s_mat = k_new.transpose().matmul(&pk)?; // [b × b]
        for i in 0..b {
            s_mat[(i, i)] += 1.0;
        }
        // Solve S * K_gain^T = (P K)^T  => K_gain = (S^{-1} (P K)^T)^T
        let k_gain_t = cholesky_solve(&s_mat, &pk.transpose())?; // [b × d_in]
        let k_gain = k_gain_t.transpose(); // [d_in × b]

        // Prediction error using current W + ΔW:
        let w_cur = w_base.add(&self.dw)?;
        let err = v_new.sub(&w_cur.matmul(k_new)?)?; // [d_out × b]
        let delta_inc = err.matmul(&k_gain_t)?; // [d_out × d_in]
        self.dw = self.dw.add(&delta_inc)?;

        // Update P_next = P - K_gain (P K)^T (symmetrized to prevent floating-point drift)
        let p_dec = k_gain.matmul(&pk.transpose())?;
        let mut p_next = self.p_inv.sub(&p_dec)?;
        for i in 0..p_next.rows {
            for j in (i + 1)..p_next.cols {
                let sym = 0.5 * (p_next[(i, j)] + p_next[(j, i)]);
                p_next[(i, j)] = sym;
                p_next[(j, i)] = sym;
            }
        }
        self.p_inv = p_next;
        self.n_updates += b;
        Ok(())
    }
}

/// Zen 7 nonlinear PLE gate parameters for gate-aware EngramEdit optimization.
#[derive(Clone, Debug)]
pub struct PleGateParams {
    pub streams: usize,
    pub hidden: usize,
    pub w_key: Mat,           // [(streams * hidden) × e_dim]
    pub w_value: Mat,         // [hidden × e_dim]
    pub norm_query: Vec<f64>, // [streams * hidden]
    pub norm_key: Vec<f64>,   // [streams * hidden]
    pub eps: f64,
}

/// Exact signed-sqrt function matching `hanzo_ml::Tensor::sign() * abs().maximum(1e-6).sqrt()`.
#[inline]
pub fn ple_signed_sqrt(score: f64) -> f64 {
    let sgn = if score > 0.0 {
        1.0
    } else if score < 0.0 {
        -1.0
    } else {
        0.0
    };
    sgn * score.abs().max(1e-6).sqrt()
}

/// Exact piecewise derivative of [`ple_signed_sqrt`] with respect to `score`.
/// Inside `|score| <= 1e-6`, `max(|score|, 1e-6)` is constant on each side of zero,
/// so the true derivative is `0.0` (matching finite differences at `score = ±1e-8`).
#[inline]
pub fn ple_signed_sqrt_deriv(score: f64) -> f64 {
    let a = score.abs();
    if a <= 1e-6 {
        0.0
    } else {
        0.5 / a.sqrt()
    }
}

/// Evaluates Zen 7's exact per-stream PLE gate and gated value `gv_s = g_s * (W_v e)`.
/// Returns `(gates [streams], value [hidden], gv [streams * hidden])`.
pub fn eval_ple_gate(
    params: &PleGateParams,
    x_streams: &[f64],
    e: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let n = params.streams;
    let h = params.hidden;
    let e_dim = params.w_value.cols;
    if x_streams.len() != n * h || e.len() != e_dim {
        bail!("eval_ple_gate dimension mismatch");
    }
    // value = W_value @ e
    let mut value = vec![0.0f64; h];
    for i in 0..h {
        let mut s = 0.0;
        for j in 0..e_dim {
            s += params.w_value[(i, j)] * e[j];
        }
        value[i] = s;
    }
    let scale = 1.0 / (h as f64).sqrt();
    let mut gates = Vec::with_capacity(n);
    let mut gv = vec![0.0f64; n * h];
    for s_idx in 0..n {
        let off = s_idx * h;
        let mut k_s = vec![0.0f64; h];
        let mut k_sq = 0.0;
        let mut q_sq = 0.0;
        for i in 0..h {
            let mut acc = 0.0;
            for j in 0..e_dim {
                acc += params.w_key[(off + i, j)] * e[j];
            }
            k_s[i] = acc;
            k_sq += acc * acc;
            let xi = x_streams[off + i];
            q_sq += xi * xi;
        }
        let krstd = 1.0 / (k_sq / h as f64 + params.eps).sqrt();
        let qrstd = 1.0 / (q_sq / h as f64 + params.eps).sqrt();
        let mut dot = 0.0;
        for i in 0..h {
            let kn = k_s[i] * krstd * params.norm_key[off + i];
            let qn = x_streams[off + i] * qrstd * params.norm_query[off + i];
            dot += kn * qn;
        }
        let score = dot * scale;
        let signed_sqrt = ple_signed_sqrt(score);
        let gate = 1.0 / (1.0 + (-signed_sqrt).exp());
        gates.push(gate);
        for i in 0..h {
            gv[off + i] = gate * value[i];
        }
    }
    Ok((gates, value, gv))
}

/// Computes the exact analytical Jacobian `d(gv)/d(e)` (`[streams * hidden, e_dim]`)
/// of [`eval_ple_gate`] via per-stream RMSNorm + piecewise-clamped `ple_signed_sqrt` + sigmoid.
pub fn ple_gate_jacobian(
    params: &PleGateParams,
    x_streams: &[f64],
    e: &[f64],
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Mat)> {
    let n = params.streams;
    let h = params.hidden;
    let e_dim = e.len();
    let (gates, value, gv) = eval_ple_gate(params, x_streams, e)?;
    let mut j_mat = Mat::zeros(n * h, e_dim);
    let scale = 1.0 / (h as f64).sqrt();
    for s_idx in 0..n {
        let off = s_idx * h;
        let mut k_s = vec![0.0f64; h];
        let mut k_sq = 0.0;
        let mut q_sq = 0.0;
        for i in 0..h {
            let mut acc = 0.0;
            for j in 0..e_dim {
                acc += params.w_key[(off + i, j)] * e[j];
            }
            k_s[i] = acc;
            k_sq += acc * acc;
            let xi = x_streams[off + i];
            q_sq += xi * xi;
        }
        let krstd = 1.0 / (k_sq / h as f64 + params.eps).sqrt();
        let qrstd = 1.0 / (q_sq / h as f64 + params.eps).sqrt();
        let mut qn_w = vec![0.0f64; h];
        let mut dot = 0.0;
        for i in 0..h {
            let qn = x_streams[off + i] * qrstd * params.norm_query[off + i];
            qn_w[i] = qn * params.norm_key[off + i];
            dot += k_s[i] * krstd * qn_w[i];
        }
        let score = dot * scale;
        let d_signed_d_score = ple_signed_sqrt_deriv(score);
        let g = gates[s_idx];
        let d_gate_d_score = g * (1.0 - g) * d_signed_d_score;

        let coeff = (dot * krstd * krstd) / (h as f64);
        let mut d_gate_de = vec![0.0f64; e_dim];
        if d_gate_d_score != 0.0 {
            for i in 0..h {
                let d_score_dk = scale * (krstd * qn_w[i] - coeff * k_s[i]);
                let w_factor = d_gate_d_score * d_score_dk;
                for j in 0..e_dim {
                    d_gate_de[j] += w_factor * params.w_key[(off + i, j)];
                }
            }
        }
        for i in 0..h {
            let row = off + i;
            let vi = value[i];
            for j in 0..e_dim {
                j_mat[(row, j)] = g * params.w_value[(i, j)] + vi * d_gate_de[j];
            }
        }
    }
    Ok((gates, value, gv, j_mat))
}

/// Gate-aware local Jacobian + bounded trust-region solver for Zen 7's nonlinear PLE block.
///
/// Finds a bounded N-gram embedding delta `Δe` (`||Δe||_2 <= max_norm`) such that:
/// `gv_s(e_0 + Δe) ≈ target_gv_s` across all `streams` (opening the nonlinear PLE gate AND
/// aligning the projected value simultaneously), using exact per-stream analytical Jacobians
/// with damped Gauss-Newton steps and trust-region projection.
pub fn solve_ple_gate_aware_delta(
    params: &PleGateParams,
    x_streams: &[f64],
    e_base: &[f64],
    target_value: &[f64],
    target_gate: f64,
    max_norm: f64,
    iters: usize,
    damping: f64,
) -> Result<(Vec<f64>, f64, f64, Vec<f64>)> {
    let n = params.streams;
    let h = params.hidden;
    let e_dim = e_base.len();
    if target_value.len() != h {
        bail!("solve_ple_gate_aware_delta target_value len != hidden");
    }
    let mut target_gv = vec![0.0f64; n * h];
    for s in 0..n {
        for i in 0..h {
            target_gv[s * h + i] = target_gate * target_value[i];
        }
    }
    let loss_fn = |de: &[f64]| -> Result<(f64, Vec<f64>, Vec<f64>)> {
        let e_cur: Vec<f64> = e_base.iter().zip(de).map(|(a, b)| a + b).collect();
        let (gates, _, gv) = eval_ple_gate(params, x_streams, &e_cur)?;
        let mut r = Vec::with_capacity(n * h);
        let mut sq = 0.0;
        for i in 0..(n * h) {
            let diff = gv[i] - target_gv[i];
            r.push(diff);
            sq += diff * diff;
        }
        Ok((sq.sqrt(), r, gates))
    };

    let mut de = vec![0.0f64; e_dim];
    let (loss_before, _, _) = loss_fn(&de)?;

    let mut cur_damp = damping.max(1e-4);
    for _ in 0..iters {
        let e_cur: Vec<f64> = e_base.iter().zip(&de).map(|(a, b)| a + b).collect();
        let (_gates, _value, gv, j_mat) = ple_gate_jacobian(params, x_streams, &e_cur)?;
        let cur_err_sq: f64 = gv
            .iter()
            .zip(&target_gv)
            .map(|(a, b)| (a - b) * (a - b))
            .sum();

        // Gauss-Newton step: (J^T J + damp * I) step = -J^T r
        let mut r_mat = Mat::zeros(n * h, 1);
        for i in 0..(n * h) {
            r_mat[(i, 0)] = gv[i] - target_gv[i];
        }
        let jt = j_mat.transpose();
        let mut h_mat = jt.matmul(&j_mat)?;
        for j in 0..e_dim {
            h_mat[(j, j)] += cur_damp;
        }
        let neg_grad = jt.matmul(&r_mat)?.scale(-1.0);
        let step_mat = cholesky_solve(&h_mat, &neg_grad)?;

        // Trust-region ball projection ||de_cand||_2 <= max_norm
        let mut cand = vec![0.0f64; e_dim];
        let mut norm_sq = 0.0;
        for j in 0..e_dim {
            cand[j] = de[j] + step_mat[(j, 0)];
            norm_sq += cand[j] * cand[j];
        }
        let norm = norm_sq.sqrt();
        if norm > max_norm && norm > 0.0 {
            let s = max_norm / norm;
            for v in &mut cand {
                *v *= s;
            }
        }
        let (cand_err, _, _) = loss_fn(&cand)?;
        if cand_err * cand_err < cur_err_sq {
            de = cand;
            cur_damp = (cur_damp * 0.5).max(1e-5);
        } else {
            cur_damp = (cur_damp * 4.0).min(1e4);
        }
    }
    let (loss_after, _, final_gates) = loss_fn(&de)?;
    Ok((de, loss_before, loss_after, final_gates))
}

/// In-place orthonormal Walsh-Hadamard transform (QuaRot rotation) for power-of-two length slices.
pub fn fwht_inplace(x: &mut [f64]) -> Result<()> {
    let n = x.len();
    if n == 0 || !n.is_power_of_two() {
        bail!("fwht_inplace requires power-of-two length, got {n}");
    }
    let mut len = 1usize;
    while len < n {
        let step = len * 2;
        for i in (0..n).step_by(step) {
            for j in 0..len {
                let u = x[i + j];
                let v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
        len = step;
    }
    let inv_sqrt_n = 1.0 / (n as f64).sqrt();
    for v in x.iter_mut() {
        *v *= inv_sqrt_n;
    }
    Ok(())
}

/// Candidate quantization precision for Workstream B decomposition `W ≈ Q_b(W) + U V^T + S`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantPrecision {
    /// 1.58-bit absmean ternary `{-1, 0, +1}` with per-group FP16 scale.
    Ternary1_58,
    /// Exact production GGUF `PTQ1_0` packed 128-element base-3 ternary (28 bytes / 128 = 1.75 bpw).
    Ptq1_0,
    /// Exact production GGUF `PQ2_0` packed 128-element 2-bit codec `{-1, 0, +1, +2}*d` (34 bytes / 128 = 2.125 bpw).
    Pq2_0,
    /// 2-bit per-group 4-level affine `[min, max]` (`q in {0,1,2,3}`, exact parity with Python `int2`).
    Int2,
    /// 3-bit per-group 8-level affine `[min, max]`.
    Int3,
    /// 4-bit per-group 16-level affine `[min, max]`.
    Int4,
    /// 8-bit per-group 256-level affine `[min, max]`.
    Int8,
}

impl QuantPrecision {
    pub fn bits_per_weight(self) -> f64 {
        match self {
            Self::Ternary1_58 => 1.585,
            Self::Ptq1_0 => 1.75,
            Self::Pq2_0 => 2.125,
            Self::Int2 => 2.0,
            Self::Int3 => 3.0,
            Self::Int4 => 4.0,
            Self::Int8 => 8.0,
        }
    }

    /// Overhead bytes per group beyond raw weight bits (0 for exact packed GGUF block formats whose
    /// `bits_per_weight` already includes the block header scale).
    pub fn group_header_bytes(self) -> usize {
        match self {
            Self::Ptq1_0 | Self::Pq2_0 => 0,
            Self::Ternary1_58 => 2, // FP16 scale
            Self::Int2 | Self::Int3 | Self::Int4 | Self::Int8 => 4, // FP16 scale + FP16 zero/min
        }
    }
}

/// Result of decomposing `W ≈ Q_b(W) + U V^T + S` with optional QuaRot Walsh-Hadamard rotation.
#[derive(Clone, Debug)]
pub struct QuantDecompositionReport {
    pub precision: QuantPrecision,
    pub group_size: usize,
    pub used_hadamard: bool,
    pub low_rank: usize,
    pub sparse_nnz: usize,
    pub rel_err_quant_only: f64,
    pub rel_err_quant_plus_lowrank: f64,
    pub rel_err_full: f64,
    pub bf16_bytes: usize,
    pub compressed_bytes: usize,
    pub compression_ratio: f64,
}

/// Quantize and dequantize one group of weights with explicit, documented semantics.
/// `Int2`/`Int3`/`Int4`/`Int8` use exact `2^b`-level affine `[min, max]` scaling matching
/// `scripts/zen7_math_qual.py`. `Pq2_0` and `Ptq1_0` are handled at tensor level via
/// `hanzo_ml::quantized::QTensor::quantize` so they exercise the exact production GGUF codecs.
pub fn quantize_dequantize_group(vals: &[f64], prec: QuantPrecision) -> Vec<f64> {
    let mut out = vec![0.0f64; vals.len()];
    if vals.is_empty() {
        return out;
    }
    match prec {
        QuantPrecision::Ternary1_58 => {
            let mean_abs = vals.iter().map(|v| v.abs()).sum::<f64>() / vals.len() as f64;
            if mean_abs <= 1e-12 {
                return out;
            }
            for (o, &v) in out.iter_mut().zip(vals) {
                let q = (v / mean_abs).round().clamp(-1.0, 1.0);
                *o = q * mean_abs;
            }
        }
        QuantPrecision::Int2
        | QuantPrecision::Int3
        | QuantPrecision::Int4
        | QuantPrecision::Int8 => {
            let levels = match prec {
                QuantPrecision::Int2 => 3.0f64,   // 4 levels: {0, 1, 2, 3}
                QuantPrecision::Int3 => 7.0f64,   // 8 levels
                QuantPrecision::Int4 => 15.0f64,  // 16 levels
                QuantPrecision::Int8 => 255.0f64, // 256 levels
                _ => unreachable!(),
            };
            let mn = vals.iter().copied().fold(f64::INFINITY, f64::min);
            let mx = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let span = mx - mn;
            if span <= 1e-12 {
                for o in &mut out {
                    *o = mn;
                }
                return out;
            }
            let scale = span / levels;
            for (o, &v) in out.iter_mut().zip(vals) {
                let q = ((v - mn) / scale).round().clamp(0.0, levels);
                *o = mn + q * scale;
            }
        }
        QuantPrecision::Pq2_0 | QuantPrecision::Ptq1_0 => {
            // Handled via exact production `QTensor::quantize` in `decompose_quant_lowrank_sparse`;
            // fallback to per-block exact formula if called directly on a slice.
            let amax = vals.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
            let d = f64::from(half::f16::from_f32(amax as f32).to_f32());
            if d <= 0.0 {
                return out;
            }
            let id = 1.0 / d;
            let max_code: i32 = if prec == QuantPrecision::Pq2_0 { 3 } else { 2 };
            for (o, &v) in out.iter_mut().zip(vals) {
                let q = ((v * id).round() as i32 + 1).clamp(0, max_code);
                *o = (q - 1) as f64 * d;
            }
        }
    }
    out
}

/// Decompose a weight matrix as `W ≈ Q_b(W) + U V^T + S` with optional QuaRot Walsh-Hadamard
/// rotation on the input dimension (when `cols` is a power of two).
///
/// For `QuantPrecision::Pq2_0` and `QuantPrecision::Ptq1_0` (when `cols % 128 == 0`), this
/// round-trips directly through `hanzo_ml::quantized::QTensor::quantize` and `dequantize` so
/// the reported error reflects the exact production GGUF block packing and FP16 block scales.
pub fn decompose_quant_lowrank_sparse(
    w: &Mat,
    precision: QuantPrecision,
    group_size: usize,
    low_rank: usize,
    sparse_frac: f64,
    use_hadamard: bool,
) -> Result<(Mat, QuantDecompositionReport)> {
    let w_norm = w.frobenius_norm().max(1e-12);
    let apply_had = use_hadamard && w.cols.is_power_of_two();

    // Optional QuaRot orthogonal rotation on rows: W_rot = W H
    let mut w_work = w.clone();
    if apply_had {
        for r in 0..w.rows {
            let row = &mut w_work.data[r * w.cols..(r + 1) * w.cols];
            fwht_inplace(row)?;
        }
    }

    // 1. Base low-bit quantization Q_b(W_work)
    let gs = if matches!(precision, QuantPrecision::Pq2_0 | QuantPrecision::Ptq1_0) {
        128
    } else {
        group_size.max(1)
    };
    let mut q_work = Mat::zeros(w.rows, w.cols);
    if matches!(precision, QuantPrecision::Pq2_0 | QuantPrecision::Ptq1_0) && w.cols % 128 == 0 {
        let ggml_dt = match precision {
            QuantPrecision::Pq2_0 => hanzo_ml::quantized::GgmlDType::PQ2_0,
            QuantPrecision::Ptq1_0 => hanzo_ml::quantized::GgmlDType::PTQ1_0,
            _ => unreachable!(),
        };
        let t = hanzo_ml::Tensor::from_vec(
            w_work.to_f32_vec(),
            (w.rows, w.cols),
            &hanzo_ml::Device::Cpu,
        )?;
        let qt = hanzo_ml::quantized::QTensor::quantize(&t, ggml_dt)?;
        let dq: Vec<f32> = qt
            .dequantize(&hanzo_ml::Device::Cpu)?
            .flatten_all()?
            .to_vec1()?;
        q_work = Mat::from_f32_slice(w.rows, w.cols, &dq)?;
    } else {
        for r in 0..w.rows {
            let src = &w_work.data[r * w.cols..(r + 1) * w.cols];
            let dst = &mut q_work.data[r * w.cols..(r + 1) * w.cols];
            for start in (0..w.cols).step_by(gs) {
                let end = (start + gs).min(w.cols);
                let dq = quantize_dequantize_group(&src[start..end], precision);
                dst[start..end].copy_from_slice(&dq);
            }
        }
    }

    // Inverse Hadamard to measure error in original weight space (orthogonal -> same norm!)
    let mut q_base = q_work.clone();
    if apply_had {
        for r in 0..w.rows {
            fwht_inplace(&mut q_base.data[r * w.cols..(r + 1) * w.cols])?;
        }
    }
    let res1 = w.sub(&q_base)?;
    let rel_err_quant_only = res1.frobenius_norm() / w_norm;

    // 2. Numerical SVD low-rank residual U V^T on R1 = W - Q_b(W)
    let mut recon = q_base;
    if low_rank > 0 {
        let (u, s, v) = truncated_svd(&res1, low_rank)?;
        let r = s.len();
        let mut us = u;
        for i in 0..us.rows {
            for k in 0..r {
                us[(i, k)] *= s[k];
            }
        }
        let lr = us.matmul(&v.transpose())?;
        recon = recon.add(&lr)?;
    }
    let res2 = w.sub(&recon)?;
    let rel_err_quant_plus_lowrank = res2.frobenius_norm() / w_norm;

    // 3. Sparse sensitive exceptions S (top-k largest magnitude residuals of R2)
    let total = w.rows * w.cols;
    let sparse_nnz = ((total as f64) * sparse_frac.clamp(0.0, 0.25)).round() as usize;
    if sparse_nnz > 0 {
        let mut idxs: Vec<usize> = (0..total).collect();
        idxs.select_nth_unstable_by(sparse_nnz.min(total - 1), |&a, &b| {
            res2.data[b].abs().total_cmp(&res2.data[a].abs())
        });
        for &idx in &idxs[..sparse_nnz.min(total)] {
            recon.data[idx] += res2.data[idx];
        }
    }
    let rel_err_full = w.sub(&recon)?.frobenius_norm() / w_norm;

    let n_groups = w.rows * w.cols.div_ceil(gs);
    let base_bytes = ((total as f64) * precision.bits_per_weight() / 8.0).ceil() as usize
        + n_groups * precision.group_header_bytes();
    let lr_bytes = (w.rows + w.cols) * low_rank.min(w.rows.min(w.cols)) * 2;
    let sparse_bytes = sparse_nnz * 6;
    let compressed_bytes = base_bytes + lr_bytes + sparse_bytes;
    let bf16_bytes = total * 2;

    Ok((
        recon,
        QuantDecompositionReport {
            precision,
            group_size: gs,
            used_hadamard: apply_had,
            low_rank: low_rank.min(w.rows.min(w.cols)),
            sparse_nnz,
            rel_err_quant_only,
            rel_err_quant_plus_lowrank,
            rel_err_full,
            bf16_bytes,
            compressed_bytes,
            compression_ratio: bf16_bytes as f64 / compressed_bytes.max(1) as f64,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};

    fn rand_mat(rng: &mut StdRng, rows: usize, cols: usize, scale: f64) -> Mat {
        let data = (0..rows * cols)
            .map(|_| rng.random_range(-scale..scale))
            .collect();
        Mat { rows, cols, data }
    }

    #[test]
    fn ridge_emmet_alphaedit_and_woodbury_rls_verify() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(20261211);
        let d_in = 16;
        let d_out = 12;
        let n_preserve = 6;
        let n_edits = 4;

        let w = rand_mat(&mut rng, d_out, d_in, 0.5);
        let k_pres = rand_mat(&mut rng, d_in, n_preserve, 1.0);
        let cov = k_pres.matmul(&k_pres.transpose())?;
        let k_new = rand_mat(&mut rng, d_in, n_edits, 1.0);
        let v_new = rand_mat(&mut rng, d_out, n_edits, 1.0);

        let (dw_ridge, diag_ridge) = solve_ridge_memit(&w, &k_new, &v_new, Some(&cov), 0.5, 1e-4)?;
        assert!(diag_ridge.residual_after < 0.35 * diag_ridge.residual_before);

        let (_dw_emmet, diag_emmet) = solve_emmet(&w, &k_new, &v_new, Some(&cov), 1.0, 1e-3, 1e-9)?;
        assert!(diag_emmet.residual_after < 1e-6);

        let (dw_alpha, protected_dim, diag_alpha) =
            solve_alpha_edit(&w, &k_new, &v_new, &cov, 1e-6, 1e-6)?;
        assert_eq!(protected_dim, n_preserve);
        let drift_on_preserved = dw_alpha.matmul(&k_pres)?.frobenius_norm();
        assert!(drift_on_preserved < 1e-10);
        assert!(diag_alpha.residual_after < 1e-4);

        let mut rls = WoodburyRlsState::new(d_out, d_in, Some(&cov), 0.5, 1e-4)?;
        for col in 0..n_edits {
            let mut kc = Mat::zeros(d_in, 1);
            let mut vc = Mat::zeros(d_out, 1);
            for r in 0..d_in {
                kc[(r, 0)] = k_new[(r, col)];
            }
            for r in 0..d_out {
                vc[(r, 0)] = v_new[(r, col)];
            }
            rls.update_batch(&w, &kc, &vc)?;
        }
        let rls_vs_batch = rls.dw.sub(&dw_ridge)?.max_abs();
        assert!(rls_vs_batch < 1e-8);
        Ok(())
    }

    #[test]
    fn ple_gate_jacobian_clamp_boundary_and_unequal_streams_match_finite_diff() -> Result<()> {
        // 1. Explicit clamp boundary test at score = ±1e-8, 0.0, and active region 0.25
        for &s in &[1e-8_f64, -1e-8_f64, 5e-7_f64, -5e-7_f64] {
            let eps = 1e-10;
            let fd = (ple_signed_sqrt(s + eps) - ple_signed_sqrt(s - eps)) / (2.0 * eps);
            let an = ple_signed_sqrt_deriv(s);
            assert!(
                (fd - an).abs() < 1e-9 && an == 0.0,
                "clamp boundary mismatch at s={s:e}: fd={fd:e}, an={an:e}"
            );
        }
        assert_eq!(ple_signed_sqrt(0.0), 0.0);
        let s_act = 0.25_f64;
        let fd_act = (ple_signed_sqrt(s_act + 1e-7) - ple_signed_sqrt(s_act - 1e-7)) / 2e-7;
        assert!((fd_act - ple_signed_sqrt_deriv(s_act)).abs() < 1e-8);

        // 2. Full Jacobian finite-difference check with UNEQUAL stream magnitudes [0.05, 1.0, 10.0, 200.0]
        let mut rng = StdRng::seed_from_u64(31415);
        let streams = 4;
        let hidden = 6;
        let e_dim = 8;
        let params = PleGateParams {
            streams,
            hidden,
            w_key: rand_mat(&mut rng, streams * hidden, e_dim, 0.5),
            w_value: rand_mat(&mut rng, hidden, e_dim, 0.5),
            norm_query: (0..streams * hidden)
                .map(|i| 0.5 + 0.1 * (i % 5) as f64)
                .collect(),
            norm_key: (0..streams * hidden)
                .map(|i| 0.7 + 0.08 * (i % 4) as f64)
                .collect(),
            eps: 1e-6,
        };
        let scales = [0.05_f64, 1.0, 10.0, 200.0];
        let mut x_streams = vec![0.0; streams * hidden];
        for s in 0..streams {
            for i in 0..hidden {
                x_streams[s * hidden + i] = scales[s] * rng.random_range(-1.0..1.0);
            }
        }
        let e: Vec<f64> = (0..e_dim).map(|_| rng.random_range(-0.6..0.6)).collect();
        let (_, _, _, j_an) = ple_gate_jacobian(&params, &x_streams, &e)?;
        let h_fd = 1e-6;
        let mut max_err = 0.0f64;
        for j in 0..e_dim {
            let mut ep = e.clone();
            let mut em = e.clone();
            ep[j] += h_fd;
            em[j] -= h_fd;
            let (_, _, gvp) = eval_ple_gate(&params, &x_streams, &ep)?;
            let (_, _, gvm) = eval_ple_gate(&params, &x_streams, &em)?;
            for row in 0..(streams * hidden) {
                let fd = (gvp[row] - gvm[row]) / (2.0 * h_fd);
                max_err = max_err.max((fd - j_an[(row, j)]).abs());
            }
        }
        assert!(
            max_err < 1e-6,
            "analytical PLE Jacobian diverged from central finite diff under unequal streams: max_err={max_err:e}"
        );
        Ok(())
    }

    #[test]
    fn ple_gate_aware_solver_opens_nonlinear_gate_and_hits_target() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(77);
        let streams = 4;
        let hidden = 8;
        let e_dim = 16;
        let params = PleGateParams {
            streams,
            hidden,
            w_key: rand_mat(&mut rng, streams * hidden, e_dim, 0.4),
            w_value: rand_mat(&mut rng, hidden, e_dim, 0.4),
            norm_query: vec![1.0; streams * hidden],
            norm_key: vec![1.0; streams * hidden],
            eps: 1e-6,
        };
        let x_streams: Vec<f64> = (0..streams * hidden)
            .map(|_| rng.random_range(-1.0..1.0))
            .collect();
        let e_base: Vec<f64> = (0..e_dim).map(|_| rng.random_range(-0.2..0.2)).collect();
        let target_val: Vec<f64> = (0..hidden).map(|_| rng.random_range(-0.5..0.5)).collect();

        let (de, before, after, gates) = solve_ple_gate_aware_delta(
            &params,
            &x_streams,
            &e_base,
            &target_val,
            0.85,
            6.0,
            25,
            1e-2,
        )?;
        let de_norm = de.iter().map(|v| v * v).sum::<f64>().sqrt();
        assert!(de_norm <= 6.0 + 1e-6, "trust region violated: {de_norm}");
        assert!(
            after < 0.25 * before,
            "gate-aware PLE solver failed to reduce nonlinear residual: before={before:.4} after={after:.4} gates={gates:?}"
        );
        Ok(())
    }

    #[test]
    fn quant_int2_four_level_parity_and_production_pq2_ptq1_roundtrip() -> Result<()> {
        // Exact 4-level affine parity check on [-1, -1/3, 1/3, 1]
        let probe = [-1.0_f64, -1.0 / 3.0, 1.0 / 3.0, 1.0];
        let recon = quantize_dequantize_group(&probe, QuantPrecision::Int2);
        for (a, b) in probe.iter().zip(&recon) {
            assert!(
                (a - b).abs() < 1e-12,
                "Int2 4-level affine reconstruction mismatch: expected {a}, got {b}"
            );
        }

        // Exact production QTensor::quantize round-trip for PQ2_0 and PTQ1_0 on 128-col matrix,
        // verifying exact block byte accounting and monotonic residual error reduction
        // (W_q -> W_q + UV^T -> W_q + UV^T + S).
        let mut rng = StdRng::seed_from_u64(99);
        let mut w = rand_mat(&mut rng, 16, 128, 0.25);
        for i in 0..8 {
            w[(i * 2, i * 11)] = 3.5;
        }
        for &prec in &[QuantPrecision::Pq2_0, QuantPrecision::Ptq1_0] {
            let (_, r_plain) = decompose_quant_lowrank_sparse(&w, prec, 128, 2, 0.01, false)?;
            assert!(
                r_plain.rel_err_quant_only.is_finite() && r_plain.rel_err_quant_only < 1.0,
                "{prec:?}: invalid quant error {}",
                r_plain.rel_err_quant_only
            );
            assert!(r_plain.rel_err_quant_plus_lowrank < r_plain.rel_err_quant_only);
            assert!(r_plain.rel_err_full < r_plain.rel_err_quant_plus_lowrank);
            assert!(
                r_plain.compression_ratio > 2.5,
                "{prec:?}: compression_ratio={:.2}",
                r_plain.compression_ratio
            );
        }
        // QuaRot Hadamard reduces outlier error on 4-level affine Int2
        let (_, r_i2_plain) =
            decompose_quant_lowrank_sparse(&w, QuantPrecision::Int2, 128, 4, 0.02, false)?;
        let (_, r_i2_had) =
            decompose_quant_lowrank_sparse(&w, QuantPrecision::Int2, 128, 4, 0.02, true)?;
        assert!(
            r_i2_had.rel_err_quant_only < r_i2_plain.rel_err_quant_only,
            "Int2 affine QuaRot should reduce outlier error: plain={:.4}, had={:.4}",
            r_i2_plain.rel_err_quant_only,
            r_i2_had.rel_err_quant_only
        );
        Ok(())
    }

    #[test]
    fn quant_lowrank_sparse_with_hadamard_reduces_error_monotonically() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(99);
        let mut w = rand_mat(&mut rng, 32, 64, 0.25);
        for i in 0..8 {
            w[(i * 3, i * 7)] = 4.5;
        }
        let (_, r_plain) =
            decompose_quant_lowrank_sparse(&w, QuantPrecision::Ternary1_58, 32, 4, 0.02, false)?;
        let (_, r_had) =
            decompose_quant_lowrank_sparse(&w, QuantPrecision::Ternary1_58, 32, 4, 0.02, true)?;
        assert!(r_had.rel_err_quant_only < r_plain.rel_err_quant_only);
        assert!(r_had.rel_err_quant_plus_lowrank < r_had.rel_err_quant_only);
        assert!(r_had.rel_err_full < r_had.rel_err_quant_plus_lowrank);
        assert!(r_had.compression_ratio > 2.5);
        Ok(())
    }

    #[test]
    fn dual_alpha_edit_low_rank_matches_dense_alpha_edit_exactly() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(42);
        let (d_out, d_in, n_edit, n_anchor) = (32, 48, 6, 12);
        let w_zero = Mat::zeros(d_out, d_in);
        let k_edit = rand_mat(&mut rng, d_in, n_edit, 1.0);
        let v_edit = rand_mat(&mut rng, d_out, n_edit, 1.0);
        let k_anchor = rand_mat(&mut rng, d_in, n_anchor, 1.0);
        let cov = k_anchor.matmul(&k_anchor.transpose())?;

        let (dw_dense, kept_dense, diag_dense) =
            solve_alpha_edit(&w_zero, &k_edit, &v_edit, &cov, 1e-4, 1e-3)?;
        let dual =
            solve_alpha_edit_dual_low_rank(&k_edit, &v_edit, Some(&k_anchor), n_edit, 1e-4, 1e-3)?;

        assert_eq!(dual.kept_protected, kept_dense);
        assert_eq!(dual.rank, n_edit);
        let dw_dual = dual.b.matmul(&dual.a)?;
        let diff = dw_dense.sub(&dw_dual)?.max_abs();
        assert!(
            diff < 1e-7,
            "dual low-rank AlphaEdit diverged from dense solve_alpha_edit: max_abs={diff:e}"
        );
        assert!(
            dual.preservation_drift < 1e-9,
            "anchor drift not zero: {:e}",
            dual.preservation_drift
        );
        assert!(
            (dual.residual_after - diag_dense.residual_after).abs() < 1e-7,
            "residual mismatch: dual={} dense={}",
            dual.residual_after,
            diag_dense.residual_after
        );
        Ok(())
    }

    #[test]
    fn tikhonov_covariance_low_rank_prevents_overspecified_anchor_collapse() -> Result<()> {
        let mut rng = StdRng::seed_from_u64(1337);
        // Overspecified regime (n_edit > d_in and n_anchor > d_in) mimicking Zen 7 d_in=512 under 4-view aug
        let (d_out, d_in, n_edit, n_anchor) = (24, 16, 40, 32);
        let k_edit = rand_mat(&mut rng, d_in, n_edit, 1.0);
        let v_edit = rand_mat(&mut rng, d_out, n_edit, 1.0);
        let k_anchor = rand_mat(&mut rng, d_in, n_anchor, 1.0);

        let weak = solve_tikhonov_covariance_low_rank(
            &k_edit,
            &v_edit,
            Some(&k_anchor),
            12,
            0.0,
            0.25,
        )?;
        let strong = solve_tikhonov_covariance_low_rank(
            &k_edit,
            &v_edit,
            Some(&k_anchor),
            12,
            10.0,
            0.25,
        )?;
        assert_eq!(strong.rank, 12);
        assert!(strong.residual_after < strong.residual_before);
        assert!(
            strong.preservation_drift < weak.preservation_drift * 0.35,
            "expected Tikhonov anchor_lambda=10 to sharply cut anchor drift: strong={} weak={}",
            strong.preservation_drift,
            weak.preservation_drift
        );
        Ok(())
    }
}
