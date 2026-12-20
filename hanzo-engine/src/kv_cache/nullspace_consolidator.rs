#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Native Rust **P1 Retention-Preserving Orthogonal Null-Space Projection (`P_perp(C_found)`)
//! & Routed-Expert-Only Consolidation** (`NullSpaceProjector` & `SparseExpertNullSpaceConsolidator`).
//!
//! Closes the final Section 2 Audit native Rust kernel gap in `hanzo-engine` by providing a
//! zero-dependency, pure-Rust **`f64`** null-space projector and fail-closed routed-expert
//! consolidation engine:
//!
//! 1. **Exact `f64` Foundational Subspace Projector ([`NullSpaceProjector`])**:
//!    - Computes the exact symmetric foundational anchor covariance `C_found = (1/N) A^T A` in `f64`.
//!    - Performs cyclic Jacobi symmetric eigendecomposition with Rutishauser numerically stable
//!      Givens updates followed by two-pass Modified Gram-Schmidt re-orthonormalization of the
//!      retained foundational basis `U_r`.
//!    - Constructs the exact orthogonal complement projector `P_perp = I - U_r U_r^T`, guaranteeing
//!      machine-precision idempotence (`||P_perp^2 - P_perp||_F < 1e-12`), symmetry
//!      (`||P_perp - P_perp^T||_F < 1e-12`), and null-space isolation
//!      (`||C_found P_perp DeltaW||_F / ||DeltaW||_F < 1e-12`).
//!    - Supports left projection (`P_perp * dW`), right projection (`dW * P_perp`), and dual
//!      null-space projection (`P_perp_L * dW * P_perp_R`).
//! 2. **Routed-Expert-Only Consolidator ([`SparseExpertNullSpaceConsolidator`])**:
//!    - Enforces Section 2 Audit & P1 invariants fail-closed via [`ManifestGuard`]:
//!      - Hard-blocks ANY write targeting `shared_expert.*`, `ple.*`, `safety.*`, etc.
//!      - Hard-blocks non-routed dense backbone tensors (attention, router/gate, embeddings).
//!      - Hard-blocks cross-quantization raw merges across mismatched [`QuantFormatTag`] formats.
//!    - Projects candidate routed-expert weight deltas strictly through `P_perp`, enforces an
//!      optional Frobenius norm cap (scaling uniformly to preserve exact null-space membership),
//!      computes exact L2 weight deltas and canonical IEEE-754 SHA-256 pre/post weight digests,
//!      and requires a valid non-self-issued [`ExternalVerificationReceipt`] before committing to
//!      [`PromotionTier::FoundationDurable`].
//!    - Executes every commit inside an atomic CoW `Arc<Vec<f64>>` transaction with bit-exact
//!      rollback on any rejected receipt or post-condition failure.
//! 3. **`TttEvictionAbsorber` Consolidation Bridge**:
//!    - [`SparseExpertNullSpaceConsolidator::stage_from_ttt_absorber`] and
//!      [`SparseExpertNullSpaceConsolidator::consolidate_from_ttt_absorber`] safely extract
//!      orthogonalized routed-expert updates from verified [`TttEvictionAbsorber`] fast weights
//!      (`W1Delta`, `W2Delta`, or `EffectiveLinearizedMap`) with bit-exact rollback on rejected
//!      receipts.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::kv_cache::latent_mvcc::{
    ExternalVerificationReceipt, ManifestGuard, ManifestGuardViolation, PromotionTier,
    QuantFormatTag,
};
use crate::kv_cache::ttt_absorber::{TttEvictionAbsorber, TttWeightsSnapshot};

/// Side on which `P_perp` is multiplied against a weight delta matrix `DeltaW` (`[rows, cols]`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectionSide {
    /// Right projection `DeltaW_safe = DeltaW * P_perp` (requires `cols == projector.dim()`).
    ///
    /// Appropriate for standard row-major linear weights `W: [out_dim, in_dim]` where `y = W x`,
    /// preserving `(W + DeltaW * P_perp) a == W a` for every foundational input anchor `a`.
    #[default]
    Right,
    /// Left projection `DeltaW_safe = P_perp * DeltaW` (requires `rows == projector.dim()`).
    ///
    /// Appropriate for column-oriented weights `W: [in_dim, out_dim]` where `y^T = x^T W`,
    /// satisfying `C_found * (P_perp * DeltaW) == 0`.
    Left,
}

/// Errors returned by [`NullSpaceProjector`] and [`SparseExpertNullSpaceConsolidator`].
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum NullSpaceError {
    #[error("invalid dimension: {0}")]
    InvalidDimension(String),

    #[error("invalid configuration: {0}")]
    InvalidConfig(String),

    #[error("non-finite input: {0}")]
    NonFiniteInput(String),

    #[error("manifest guard violation: {0}")]
    ManifestGuard(#[from] ManifestGuardViolation),

    #[error(
        "blocked non-routed-expert target '{target}': P1 consolidation permits routed experts only"
    )]
    NonRoutedExpertTarget { target: String },

    #[error("routed expert '{tensor_name}' is not registered in consolidator")]
    ExpertNotFound { tensor_name: String },

    #[error(
        "shape mismatch: expected [{expected_rows}, {expected_cols}], got [{actual_rows}, {actual_cols}]"
    )]
    ShapeMismatch {
        expected_rows: usize,
        expected_cols: usize,
        actual_rows: usize,
        actual_cols: usize,
    },

    #[error("null-space leak {leak:.3e} exceeds configured ceiling {max_allowed:.3e}")]
    NullSpaceLeakExceeded { leak: f64, max_allowed: f64 },

    #[error("staged pre-weight SHA-256 mismatch (expected {expected}, current {actual})")]
    StagedHashMismatch { expected: String, actual: String },

    #[error("TTT absorber consolidation bridge error: {0}")]
    TttBridgeError(String),
}

/// Configuration controlling foundational subspace rank selection and Jacobi precision in
/// [`NullSpaceProjector`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NullSpaceProjectorConfig {
    /// Cumulative eigenvalue energy fraction in `(0.0, 1.0]` retained in the foundational basis
    /// `U_r`. Default `0.999` (99.9% variance); `1.0` captures every direction above
    /// `eigenvalue_floor`.
    pub energy_threshold: f64,
    /// Relative eigenvalue noise floor (`lambda_min = eigenvalue_floor * max(lambda_max, 1.0)`).
    /// Eigenvalues at or below this floor are treated as numerical null-space directions.
    pub eigenvalue_floor: f64,
    /// Optional explicit foundational rank `r` overriding `energy_threshold`.
    pub fixed_rank: Option<usize>,
    /// Optional hard upper bound on retained foundational rank `r`.
    pub max_rank: Option<usize>,
    /// Maximum cyclic Jacobi sweeps for symmetric eigendecomposition (default `200`).
    pub max_jacobi_sweeps: usize,
}

impl Default for NullSpaceProjectorConfig {
    fn default() -> Self {
        Self {
            energy_threshold: 0.999,
            eigenvalue_floor: 1e-12,
            fixed_rank: None,
            max_rank: None,
            max_jacobi_sweeps: 200,
        }
    }
}

impl NullSpaceProjectorConfig {
    /// Preset capturing 100% of non-zero foundational directions above `1e-12` relative floor.
    pub fn exact_nullspace() -> Self {
        Self {
            energy_threshold: 1.0,
            eigenvalue_floor: 1e-12,
            fixed_rank: None,
            max_rank: None,
            max_jacobi_sweeps: 200,
        }
    }

    pub fn with_energy_threshold(mut self, energy_threshold: f64) -> Self {
        self.energy_threshold = energy_threshold;
        self
    }

    pub fn with_eigenvalue_floor(mut self, eigenvalue_floor: f64) -> Self {
        self.eigenvalue_floor = eigenvalue_floor;
        self
    }

    pub fn with_fixed_rank(mut self, rank: usize) -> Self {
        self.fixed_rank = Some(rank);
        self
    }

    pub fn with_max_rank(mut self, max_rank: usize) -> Self {
        self.max_rank = Some(max_rank);
        self
    }

    pub fn with_max_jacobi_sweeps(mut self, sweeps: usize) -> Self {
        self.max_jacobi_sweeps = sweeps;
        self
    }

    pub fn validate(&self) -> Result<(), NullSpaceError> {
        if !self.energy_threshold.is_finite()
            || self.energy_threshold <= 0.0
            || self.energy_threshold > 1.0
        {
            return Err(NullSpaceError::InvalidConfig(format!(
                "energy_threshold must be finite in (0.0, 1.0], got {}",
                self.energy_threshold
            )));
        }
        if !self.eigenvalue_floor.is_finite() || self.eigenvalue_floor < 0.0 {
            return Err(NullSpaceError::InvalidConfig(format!(
                "eigenvalue_floor must be finite and >= 0.0, got {}",
                self.eigenvalue_floor
            )));
        }
        if self.max_jacobi_sweeps == 0 {
            return Err(NullSpaceError::InvalidConfig(
                "max_jacobi_sweeps must be > 0".to_string(),
            ));
        }
        Ok(())
    }
}

/// Self-verified numerical diagnostics for [`NullSpaceProjector`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NullSpaceProjectorDiagnostics {
    pub dim: usize,
    pub foundational_rank: usize,
    pub nullspace_dim: usize,
    pub captured_energy_ratio: f64,
    /// `||P_perp^2 - P_perp||_F` (should be `< 1e-12`).
    pub idempotence_error: f64,
    /// `||P_perp - P_perp^T||_F` (should be `< 1e-12`).
    pub symmetry_error: f64,
    /// `||U_r^T U_r - I_r||_F` (should be `< 1e-12`).
    pub basis_orthonormality_error: f64,
    /// `||C_found * P_perp||_F / ||C_found||_F` (`0.0` if `C_found == 0`).
    pub covariance_projector_leak: f64,
}

/// Pure-Rust `f64` orthogonal complement projector `P_perp = I - U_r U_r^T` built from the exact
/// symmetric eigendecomposition of foundational anchor covariance `C_found = (1/N) A^T A`.
#[derive(Clone, Debug, PartialEq)]
pub struct NullSpaceProjector {
    dim: usize,
    foundational_rank: usize,
    config: NullSpaceProjectorConfig,
    /// Exact symmetric covariance `C_found` (`dim x dim`, row-major).
    covariance_f64: Vec<f64>,
    /// All eigenvalues of `C_found` sorted descending (`len == dim`).
    eigenvalues: Vec<f64>,
    /// Orthonormal foundational basis vectors `U_r` stored as `r` contiguous rows of length `dim`
    /// (`basis_u[k * dim .. (k + 1) * dim]` is the `k`-th orthonormal unit column of `U_r`).
    basis_u: Vec<f64>,
    /// Explicit symmetric orthogonal projector `P_perp = I - U_r U_r^T` (`dim x dim`, row-major).
    projector_p_perp: Vec<f64>,
    /// Ratio of total positive eigenvalue energy captured by `U_r`.
    captured_energy_ratio: f64,
}

impl NullSpaceProjector {
    /// Build a [`NullSpaceProjector`] from row-major `f64` anchor activations `A` of shape
    /// `[num_samples, dim]`, computing `C_found = (1 / num_samples) A^T A`.
    pub fn from_anchors_f64(
        anchors_flat: &[f64],
        num_samples: usize,
        dim: usize,
        config: NullSpaceProjectorConfig,
    ) -> Result<Self, NullSpaceError> {
        config.validate()?;
        if dim == 0 {
            return Err(NullSpaceError::InvalidDimension(
                "anchor feature dim must be > 0".to_string(),
            ));
        }
        if num_samples == 0 {
            return Err(NullSpaceError::InvalidDimension(
                "num_samples must be > 0".to_string(),
            ));
        }
        let expected_len = num_samples.checked_mul(dim).ok_or_else(|| {
            NullSpaceError::InvalidDimension("num_samples * dim overflow".to_string())
        })?;
        if anchors_flat.len() != expected_len {
            return Err(NullSpaceError::InvalidDimension(format!(
                "expected {} anchor elements ({num_samples} x {dim}), got {}",
                expected_len,
                anchors_flat.len()
            )));
        }
        if !anchors_flat.iter().all(|x| x.is_finite()) {
            return Err(NullSpaceError::NonFiniteInput(
                "anchor activations contain NaN or Inf".to_string(),
            ));
        }

        let inv_n = 1.0 / (num_samples as f64);
        let mut cov = vec![0.0f64; dim * dim];
        for s in 0..num_samples {
            let row = &anchors_flat[s * dim..(s + 1) * dim];
            for i in 0..dim {
                let ai = row[i];
                if ai == 0.0 {
                    continue;
                }
                let cov_row = &mut cov[i * dim..i * dim + dim];
                for j in i..dim {
                    cov_row[j] += ai * row[j];
                }
            }
        }
        for i in 0..dim {
            for j in i..dim {
                let v = cov[i * dim + j] * inv_n;
                cov[i * dim + j] = v;
                cov[j * dim + i] = v;
            }
        }

        Self::from_covariance_f64(&cov, dim, config)
    }

    /// Build a [`NullSpaceProjector`] from a slice of `f64` anchor row slices.
    pub fn from_anchor_rows_f64(
        rows: &[&[f64]],
        config: NullSpaceProjectorConfig,
    ) -> Result<Self, NullSpaceError> {
        if rows.is_empty() {
            return Err(NullSpaceError::InvalidDimension(
                "anchor rows must be non-empty".to_string(),
            ));
        }
        let dim = rows[0].len();
        if dim == 0 {
            return Err(NullSpaceError::InvalidDimension(
                "anchor row dim must be > 0".to_string(),
            ));
        }
        let mut flat = Vec::with_capacity(rows.len() * dim);
        for (idx, row) in rows.iter().enumerate() {
            if row.len() != dim {
                return Err(NullSpaceError::InvalidDimension(format!(
                    "anchor row {idx} has len {}, expected {dim}",
                    row.len()
                )));
            }
            flat.extend_from_slice(row);
        }
        Self::from_anchors_f64(&flat, rows.len(), dim, config)
    }

    /// Build a [`NullSpaceProjector`] from a slice of `f32` anchor row slices (promoted losslessly
    /// to `f64` before covariance accumulation and Jacobi eigendecomposition).
    pub fn from_anchor_rows_f32(
        rows: &[&[f32]],
        config: NullSpaceProjectorConfig,
    ) -> Result<Self, NullSpaceError> {
        if rows.is_empty() {
            return Err(NullSpaceError::InvalidDimension(
                "anchor rows must be non-empty".to_string(),
            ));
        }
        let dim = rows[0].len();
        if dim == 0 {
            return Err(NullSpaceError::InvalidDimension(
                "anchor row dim must be > 0".to_string(),
            ));
        }
        let mut flat = Vec::with_capacity(rows.len() * dim);
        for (idx, row) in rows.iter().enumerate() {
            if row.len() != dim {
                return Err(NullSpaceError::InvalidDimension(format!(
                    "anchor row {idx} has len {}, expected {dim}",
                    row.len()
                )));
            }
            for &x in *row {
                if !x.is_finite() {
                    return Err(NullSpaceError::NonFiniteInput(format!(
                        "anchor row {idx} contains non-finite f32 value"
                    )));
                }
                flat.push(f64::from(x));
            }
        }
        Self::from_anchors_f64(&flat, rows.len(), dim, config)
    }

    /// Build a [`NullSpaceProjector`] directly from a symmetric `dim x dim` foundational covariance
    /// matrix `C_found` in `f64`.
    pub fn from_covariance_f64(
        cov_in: &[f64],
        dim: usize,
        config: NullSpaceProjectorConfig,
    ) -> Result<Self, NullSpaceError> {
        config.validate()?;
        if dim == 0 {
            return Err(NullSpaceError::InvalidDimension(
                "covariance dim must be > 0".to_string(),
            ));
        }
        let expected_len = dim
            .checked_mul(dim)
            .ok_or_else(|| NullSpaceError::InvalidDimension("dim * dim overflow".to_string()))?;
        if cov_in.len() != expected_len {
            return Err(NullSpaceError::InvalidDimension(format!(
                "expected {expected_len} covariance entries ({dim} x {dim}), got {}",
                cov_in.len()
            )));
        }
        if !cov_in.iter().all(|x| x.is_finite()) {
            return Err(NullSpaceError::NonFiniteInput(
                "covariance matrix contains NaN or Inf".to_string(),
            ));
        }

        // Symmetrize C_found = 0.5 * (C + C^T) to eliminate any floating-point asymmetry.
        let mut covariance_f64 = vec![0.0f64; expected_len];
        for i in 0..dim {
            for j in i..dim {
                let sym = 0.5 * (cov_in[i * dim + j] + cov_in[j * dim + i]);
                covariance_f64[i * dim + j] = sym;
                covariance_f64[j * dim + i] = sym;
            }
        }

        // Exact pure-Rust f64 cyclic Jacobi eigendecomposition.
        let (eigenvalues, eigenvectors_cols) =
            jacobi_symmetric_eigen_f64(&covariance_f64, dim, config.max_jacobi_sweeps);

        let total_energy: f64 = eigenvalues.iter().filter(|&&l| l > 0.0).sum();
        let lambda_max = eigenvalues.first().copied().unwrap_or(0.0).max(0.0);
        let floor = config.eigenvalue_floor * lambda_max.max(1.0);

        let selected_rank = if total_energy <= 0.0 || lambda_max <= 0.0 {
            0
        } else if let Some(fixed_r) = config.fixed_rank {
            let r = fixed_r.min(dim);
            match config.max_rank {
                Some(max_r) => r.min(max_r),
                None => r,
            }
        } else {
            let mut r = 0usize;
            let mut cum = 0.0f64;
            for &lam in &eigenvalues {
                if lam <= floor {
                    break;
                }
                if let Some(max_r) = config.max_rank {
                    if r >= max_r {
                        break;
                    }
                }
                r += 1;
                cum += lam;
                if config.energy_threshold < 1.0 && (cum / total_energy) >= config.energy_threshold
                {
                    break;
                }
            }
            r
        };

        // Extract top `selected_rank` eigenvectors and apply two-pass Modified Gram-Schmidt
        // ("twice is enough") to guarantee ||U_r^T U_r - I_r||_F < 1e-14 even for degenerate spectra.
        let mut basis_u = Vec::with_capacity(selected_rank * dim);
        let mut actual_rank = 0usize;
        for k in 0..selected_rank {
            let mut vec_k = eigenvectors_cols[k].clone();
            // Two-pass MGS against previously accepted orthonormal basis vectors.
            for _pass in 0..2 {
                for prev in 0..actual_rank {
                    let u_prev = &basis_u[prev * dim..(prev + 1) * dim];
                    let dot = dot_f64(&vec_k, u_prev);
                    for m in 0..dim {
                        vec_k[m] -= dot * u_prev[m];
                    }
                }
            }
            let norm = l2_norm_f64(&vec_k);
            if norm > 1e-14 {
                let inv = 1.0 / norm;
                for x in &mut vec_k {
                    *x *= inv;
                }
                basis_u.extend_from_slice(&vec_k);
                actual_rank += 1;
            }
        }

        let captured_energy_ratio = if total_energy > 0.0 {
            let captured: f64 = eigenvalues
                .iter()
                .take(actual_rank)
                .filter(|&&l| l > 0.0)
                .sum();
            (captured / total_energy).clamp(0.0, 1.0)
        } else {
            1.0
        };

        // Build explicit symmetric orthogonal projector P_perp = I - U_r U_r^T.
        let mut projector_p_perp = vec![0.0f64; dim * dim];
        for i in 0..dim {
            for j in i..dim {
                let mut uu = 0.0f64;
                for k in 0..actual_rank {
                    let row_k = &basis_u[k * dim..(k + 1) * dim];
                    uu += row_k[i] * row_k[j];
                }
                let val = if i == j { 1.0 - uu } else { -uu };
                projector_p_perp[i * dim + j] = val;
                projector_p_perp[j * dim + i] = val;
            }
        }

        Ok(Self {
            dim,
            foundational_rank: actual_rank,
            config,
            covariance_f64,
            eigenvalues,
            basis_u,
            projector_p_perp,
            captured_energy_ratio,
        })
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn foundational_rank(&self) -> usize {
        self.foundational_rank
    }

    #[inline]
    pub fn nullspace_dim(&self) -> usize {
        self.dim.saturating_sub(self.foundational_rank)
    }

    #[inline]
    pub fn config(&self) -> &NullSpaceProjectorConfig {
        &self.config
    }

    #[inline]
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    #[inline]
    pub fn covariance_matrix(&self) -> &[f64] {
        &self.covariance_f64
    }

    #[inline]
    pub fn projector_matrix(&self) -> &[f64] {
        &self.projector_p_perp
    }

    /// Orthonormal foundational basis vectors `U_r` packed as `foundational_rank` contiguous
    /// length-`dim` slices.
    #[inline]
    pub fn basis_vectors(&self) -> &[f64] {
        &self.basis_u
    }

    #[inline]
    pub fn captured_energy_ratio(&self) -> f64 {
        self.captured_energy_ratio
    }

    /// Exact Frobenius idempotence error `||P_perp^2 - P_perp||_F`.
    pub fn idempotence_error(&self) -> f64 {
        let d = self.dim;
        let p = &self.projector_p_perp;
        let mut err_sq = 0.0f64;
        for i in 0..d {
            for j in 0..d {
                let mut p2_ij = 0.0f64;
                for k in 0..d {
                    p2_ij += p[i * d + k] * p[k * d + j];
                }
                let diff = p2_ij - p[i * d + j];
                err_sq += diff * diff;
            }
        }
        err_sq.sqrt()
    }

    /// Exact Frobenius symmetry error `||P_perp - P_perp^T||_F`.
    pub fn symmetry_error(&self) -> f64 {
        let d = self.dim;
        let p = &self.projector_p_perp;
        let mut err_sq = 0.0f64;
        for i in 0..d {
            for j in 0..d {
                let diff = p[i * d + j] - p[j * d + i];
                err_sq += diff * diff;
            }
        }
        err_sq.sqrt()
    }

    /// Exact Frobenius orthonormality error `||U_r^T U_r - I_r||_F` of the foundational basis.
    pub fn basis_orthonormality_error(&self) -> f64 {
        let d = self.dim;
        let r = self.foundational_rank;
        let mut err_sq = 0.0f64;
        for i in 0..r {
            let ui = &self.basis_u[i * d..(i + 1) * d];
            for j in 0..r {
                let uj = &self.basis_u[j * d..(j + 1) * d];
                let dot = dot_f64(ui, uj);
                let target = if i == j { 1.0 } else { 0.0 };
                let diff = dot - target;
                err_sq += diff * diff;
            }
        }
        err_sq.sqrt()
    }

    /// Relative Frobenius operator leak `||C_found * P_perp||_F / ||C_found||_F` (`0.0` if `C_found == 0`).
    pub fn covariance_projector_leak(&self) -> f64 {
        let cov_norm = l2_norm_f64(&self.covariance_f64);
        if cov_norm <= 1e-30 {
            return 0.0;
        }
        let d = self.dim;
        let c = &self.covariance_f64;
        let p = &self.projector_p_perp;
        let mut leak_sq = 0.0f64;
        for i in 0..d {
            for j in 0..d {
                let mut acc = 0.0f64;
                for k in 0..d {
                    acc += c[i * d + k] * p[k * d + j];
                }
                leak_sq += acc * acc;
            }
        }
        leak_sq.sqrt() / cov_norm
    }

    /// Compute full self-verification diagnostics for this projector.
    pub fn diagnostics(&self) -> NullSpaceProjectorDiagnostics {
        NullSpaceProjectorDiagnostics {
            dim: self.dim,
            foundational_rank: self.foundational_rank,
            nullspace_dim: self.nullspace_dim(),
            captured_energy_ratio: self.captured_energy_ratio,
            idempotence_error: self.idempotence_error(),
            symmetry_error: self.symmetry_error(),
            basis_orthonormality_error: self.basis_orthonormality_error(),
            covariance_projector_leak: self.covariance_projector_leak(),
        }
    }

    /// Project a single vector `v` (`len == dim`) into the exact orthogonal complement
    /// `P_perp v = v - U_r (U_r^T v)` using two-pass re-orthogonalization for full `f64` precision.
    pub fn project_vector(&self, v: &[f64]) -> Result<Vec<f64>, NullSpaceError> {
        if v.len() != self.dim {
            return Err(NullSpaceError::InvalidDimension(format!(
                "project_vector: expected len {}, got {}",
                self.dim,
                v.len()
            )));
        }
        if !v.iter().all(|x| x.is_finite()) {
            return Err(NullSpaceError::NonFiniteInput(
                "project_vector input contains NaN or Inf".to_string(),
            ));
        }
        let mut out = v.to_vec();
        self.project_vector_in_place(&mut out);
        Ok(out)
    }

    #[inline]
    fn project_vector_in_place(&self, vec: &mut [f64]) {
        let d = self.dim;
        let r = self.foundational_rank;
        if r == 0 {
            return;
        }
        if r == d {
            vec.fill(0.0);
            return;
        }
        // Two-pass orthogonal projection removes residual rounding error along U_r to ~1e-16.
        for _pass in 0..2 {
            for k in 0..r {
                let uk = &self.basis_u[k * d..(k + 1) * d];
                let dot = dot_f64(vec, uk);
                for m in 0..d {
                    vec[m] -= dot * uk[m];
                }
            }
        }
    }

    /// Left-project a row-major weight delta `raw_delta` (`[rows, cols]`, `rows == dim`):
    /// computes `P_perp * raw_delta`, guaranteeing `C_found * (P_perp * raw_delta) == 0`.
    pub fn project_delta_left(
        &self,
        raw_delta: &[f64],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f64>, NullSpaceError> {
        validate_matrix_input(raw_delta, rows, cols)?;
        if rows != self.dim {
            return Err(NullSpaceError::InvalidDimension(format!(
                "project_delta_left requires rows == projector.dim() ({}), got rows={rows}",
                self.dim
            )));
        }
        let mut out = raw_delta.to_vec();
        if self.foundational_rank == 0 {
            return Ok(out);
        }
        if self.foundational_rank == self.dim {
            out.fill(0.0);
            return Ok(out);
        }
        let mut col_buf = vec![0.0f64; rows];
        for c in 0..cols {
            for r in 0..rows {
                col_buf[r] = out[r * cols + c];
            }
            self.project_vector_in_place(&mut col_buf);
            for r in 0..rows {
                out[r * cols + c] = col_buf[r];
            }
        }
        Ok(out)
    }

    /// Right-project a row-major weight delta `raw_delta` (`[rows, cols]`, `cols == dim`):
    /// computes `raw_delta * P_perp`, guaranteeing `(W + raw_delta * P_perp) a == W a` for all
    /// foundational anchor inputs `a` and `(raw_delta * P_perp) * C_found == 0`.
    pub fn project_delta_right(
        &self,
        raw_delta: &[f64],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f64>, NullSpaceError> {
        validate_matrix_input(raw_delta, rows, cols)?;
        if cols != self.dim {
            return Err(NullSpaceError::InvalidDimension(format!(
                "project_delta_right requires cols == projector.dim() ({}), got cols={cols}",
                self.dim
            )));
        }
        let mut out = raw_delta.to_vec();
        if self.foundational_rank == 0 {
            return Ok(out);
        }
        if self.foundational_rank == self.dim {
            out.fill(0.0);
            return Ok(out);
        }
        for r in 0..rows {
            self.project_vector_in_place(&mut out[r * cols..(r + 1) * cols]);
        }
        Ok(out)
    }

    /// Project a row-major weight delta `raw_delta` (`[rows, cols]`) on the requested
    /// [`ProjectionSide`].
    pub fn project_delta(
        &self,
        raw_delta: &[f64],
        rows: usize,
        cols: usize,
        side: ProjectionSide,
    ) -> Result<Vec<f64>, NullSpaceError> {
        match side {
            ProjectionSide::Left => self.project_delta_left(raw_delta, rows, cols),
            ProjectionSide::Right => self.project_delta_right(raw_delta, rows, cols),
        }
    }

    /// Dual null-space projection `P_perp_left * raw_delta * P_perp_right`, simultaneously
    /// eliminating leakage into both left (output/row) and right (input/column) foundational
    /// anchor subspaces.
    pub fn project_delta_dual(
        left: &Self,
        right: &Self,
        raw_delta: &[f64],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f64>, NullSpaceError> {
        let right_proj = right.project_delta_right(raw_delta, rows, cols)?;
        left.project_delta_left(&right_proj, rows, cols)
    }

    /// Compute exact left null-space leak `||C_found * projected_delta||_F / ||denom_ref||_F`
    /// where `projected_delta` is `[rows, cols]` with `rows == self.dim`.
    /// Returns `0.0` if `||denom_ref||_F == 0`.
    pub fn measure_projected_leak_left(
        &self,
        projected_delta: &[f64],
        denom_ref: &[f64],
        rows: usize,
        cols: usize,
    ) -> Result<f64, NullSpaceError> {
        validate_matrix_input(projected_delta, rows, cols)?;
        validate_matrix_input(denom_ref, rows, cols)?;
        if rows != self.dim {
            return Err(NullSpaceError::InvalidDimension(format!(
                "measure_projected_leak_left requires rows == {}, got {rows}",
                self.dim
            )));
        }
        let denom = l2_norm_f64(denom_ref);
        if denom <= 1e-30 {
            return Ok(0.0);
        }
        let d = self.dim;
        let c = &self.covariance_f64;
        let mut leak_sq = 0.0f64;
        for i in 0..d {
            for j in 0..cols {
                let mut acc = 0.0f64;
                for k in 0..d {
                    acc += c[i * d + k] * projected_delta[k * cols + j];
                }
                leak_sq += acc * acc;
            }
        }
        Ok(leak_sq.sqrt() / denom)
    }

    /// Compute exact right null-space leak `||projected_delta * C_found||_F / ||denom_ref||_F`
    /// where `projected_delta` is `[rows, cols]` with `cols == self.dim`.
    /// Returns `0.0` if `||denom_ref||_F == 0`.
    pub fn measure_projected_leak_right(
        &self,
        projected_delta: &[f64],
        denom_ref: &[f64],
        rows: usize,
        cols: usize,
    ) -> Result<f64, NullSpaceError> {
        validate_matrix_input(projected_delta, rows, cols)?;
        validate_matrix_input(denom_ref, rows, cols)?;
        if cols != self.dim {
            return Err(NullSpaceError::InvalidDimension(format!(
                "measure_projected_leak_right requires cols == {}, got {cols}",
                self.dim
            )));
        }
        let denom = l2_norm_f64(denom_ref);
        if denom <= 1e-30 {
            return Ok(0.0);
        }
        let d = self.dim;
        let c = &self.covariance_f64;
        let mut leak_sq = 0.0f64;
        for i in 0..rows {
            for j in 0..d {
                let mut acc = 0.0f64;
                for k in 0..d {
                    acc += projected_delta[i * d + k] * c[k * d + j];
                }
                leak_sq += acc * acc;
            }
        }
        Ok(leak_sq.sqrt() / denom)
    }

    /// Project `raw_delta` on the left and return exact `||C_found * P_perp * raw_delta||_F / ||raw_delta||_F`.
    pub fn nullspace_leak_left(
        &self,
        raw_delta: &[f64],
        rows: usize,
        cols: usize,
    ) -> Result<f64, NullSpaceError> {
        let proj = self.project_delta_left(raw_delta, rows, cols)?;
        self.measure_projected_leak_left(&proj, raw_delta, rows, cols)
    }

    /// Project `raw_delta` on the right and return exact `||(raw_delta * P_perp) * C_found||_F / ||raw_delta||_F`.
    pub fn nullspace_leak_right(
        &self,
        raw_delta: &[f64],
        rows: usize,
        cols: usize,
    ) -> Result<f64, NullSpaceError> {
        let proj = self.project_delta_right(raw_delta, rows, cols)?;
        self.measure_projected_leak_right(&proj, raw_delta, rows, cols)
    }

    /// Measure exact null-space leak on the specified [`ProjectionSide`].
    pub fn measure_projected_leak(
        &self,
        projected_delta: &[f64],
        denom_ref: &[f64],
        rows: usize,
        cols: usize,
        side: ProjectionSide,
    ) -> Result<f64, NullSpaceError> {
        match side {
            ProjectionSide::Left => {
                self.measure_projected_leak_left(projected_delta, denom_ref, rows, cols)
            }
            ProjectionSide::Right => {
                self.measure_projected_leak_right(projected_delta, denom_ref, rows, cols)
            }
        }
    }

    /// Dual null-space leak metrics `(left_leak, right_leak)` for `P_perp_L * raw_delta * P_perp_R`.
    pub fn dual_nullspace_leaks(
        left: &Self,
        right: &Self,
        raw_delta: &[f64],
        rows: usize,
        cols: usize,
    ) -> Result<(f64, f64), NullSpaceError> {
        let dual = Self::project_delta_dual(left, right, raw_delta, rows, cols)?;
        let left_leak = left.measure_projected_leak_left(&dual, raw_delta, rows, cols)?;
        let right_leak = right.measure_projected_leak_right(&dual, raw_delta, rows, cols)?;
        Ok((left_leak, right_leak))
    }
}

/// Target identity and quantization contract for a sparse routed MoE expert weight matrix.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutedExpertTarget {
    pub tensor_name: String,
    pub layer_idx: usize,
    pub expert_id: usize,
    pub quant_format: QuantFormatTag,
    pub projection_side: ProjectionSide,
}

impl RoutedExpertTarget {
    pub fn new(
        tensor_name: impl Into<String>,
        layer_idx: usize,
        expert_id: usize,
        quant_format: QuantFormatTag,
    ) -> Self {
        Self {
            tensor_name: tensor_name.into(),
            layer_idx,
            expert_id,
            quant_format,
            projection_side: ProjectionSide::Right,
        }
    }

    pub fn with_projection_side(mut self, side: ProjectionSide) -> Self {
        self.projection_side = side;
        self
    }
}

/// CoW `f64` master weight matrix for a single sparse routed expert, supporting `O(1)` atomic
/// rollback, bit-exact IEEE-754 SHA-256 digests, and lossless `f32` export.
#[derive(Clone, Debug, PartialEq)]
pub struct RoutedExpertWeights {
    pub target: RoutedExpertTarget,
    pub rows: usize,
    pub cols: usize,
    data: Arc<Vec<f64>>,
}

impl RoutedExpertWeights {
    pub fn new(
        target: RoutedExpertTarget,
        rows: usize,
        cols: usize,
        data: Vec<f64>,
    ) -> Result<Self, NullSpaceError> {
        validate_matrix_input(&data, rows, cols)?;
        Ok(Self {
            target,
            rows,
            cols,
            data: Arc::new(data),
        })
    }

    pub fn from_f32(
        target: RoutedExpertTarget,
        rows: usize,
        cols: usize,
        data_f32: &[f32],
    ) -> Result<Self, NullSpaceError> {
        let mut data = Vec::with_capacity(data_f32.len());
        for &x in data_f32 {
            if !x.is_finite() {
                return Err(NullSpaceError::NonFiniteInput(
                    "routed expert f32 weights contain NaN or Inf".to_string(),
                ));
            }
            data.push(f64::from(x));
        }
        Self::new(target, rows, cols, data)
    }

    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        self.data.as_slice()
    }

    #[inline]
    pub fn arc_data(&self) -> &Arc<Vec<f64>> {
        &self.data
    }

    /// Export weights as `f32` for downstream runtime/quantization serialization.
    pub fn to_f32_vec(&self) -> Vec<f32> {
        self.data.iter().map(|&x| x as f32).collect()
    }

    /// Exact Frobenius norm `||W||_F`.
    pub fn frobenius_norm(&self) -> f64 {
        l2_norm_f64(&self.data)
    }

    /// Canonical SHA-256 hex digest over exact IEEE-754 little-endian bit patterns of all weights.
    pub fn sha256_hex(&self) -> String {
        sha256_f64_slice(&self.data)
    }

    /// Evaluate linear map in exact `f64`:
    /// - For [`ProjectionSide::Right`] (`[out_dim, in_dim]`): computes `y = W * x` (`x.len() == cols`).
    /// - For [`ProjectionSide::Left`] (`[in_dim, out_dim]`): computes `y = W^T * x` (`x.len() == rows`).
    pub fn forward_f64(&self, input: &[f64]) -> Result<Vec<f64>, NullSpaceError> {
        if !input.iter().all(|x| x.is_finite()) {
            return Err(NullSpaceError::NonFiniteInput(
                "forward_f64 input contains NaN or Inf".to_string(),
            ));
        }
        match self.target.projection_side {
            ProjectionSide::Right => {
                if input.len() != self.cols {
                    return Err(NullSpaceError::InvalidDimension(format!(
                        "forward_f64 (Right): expected input len {}, got {}",
                        self.cols,
                        input.len()
                    )));
                }
                let mut out = vec![0.0f64; self.rows];
                for r in 0..self.rows {
                    let row = &self.data[r * self.cols..(r + 1) * self.cols];
                    out[r] = dot_f64(row, input);
                }
                Ok(out)
            }
            ProjectionSide::Left => {
                if input.len() != self.rows {
                    return Err(NullSpaceError::InvalidDimension(format!(
                        "forward_f64 (Left): expected input len {}, got {}",
                        self.rows,
                        input.len()
                    )));
                }
                let mut out = vec![0.0f64; self.cols];
                for r in 0..self.rows {
                    let xr = input[r];
                    let row = &self.data[r * self.cols..(r + 1) * self.cols];
                    for c in 0..self.cols {
                        out[c] += xr * row[c];
                    }
                }
                Ok(out)
            }
        }
    }
}

/// Consolidation safety configuration for [`SparseExpertNullSpaceConsolidator`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConsolidationConfig {
    /// Maximum Frobenius norm `||DeltaW_safe||_F` allowed per consolidation step. Deltas exceeding
    /// this cap are uniformly scaled by `cap / ||DeltaW_safe||_F`, preserving exact null-space
    /// membership (`C_found * (alpha * P_perp * DeltaW) == 0`).
    pub max_delta_frobenius_norm: f64,
    /// Fail-closed ceiling on measured null-space leak after projection (default `1e-10`).
    pub max_nullspace_leak: f64,
    /// Enforce P1 routed-expert-only path validation in addition to [`ManifestGuard`] (default `true`).
    pub require_routed_expert_path: bool,
    /// Enforce exact [`QuantFormatTag`] equality between source delta and target expert (default `true`).
    pub enforce_exact_quant_match: bool,
}

impl Default for ConsolidationConfig {
    fn default() -> Self {
        Self {
            max_delta_frobenius_norm: 1.0,
            max_nullspace_leak: 1e-10,
            require_routed_expert_path: true,
            enforce_exact_quant_match: true,
        }
    }
}

impl ConsolidationConfig {
    pub fn with_max_delta_frobenius_norm(mut self, cap: f64) -> Self {
        self.max_delta_frobenius_norm = cap;
        self
    }

    pub fn with_max_nullspace_leak(mut self, max_leak: f64) -> Self {
        self.max_nullspace_leak = max_leak;
        self
    }

    pub fn validate(&self) -> Result<(), NullSpaceError> {
        if !self.max_delta_frobenius_norm.is_finite() || self.max_delta_frobenius_norm <= 0.0 {
            return Err(NullSpaceError::InvalidConfig(format!(
                "max_delta_frobenius_norm must be finite and > 0.0, got {}",
                self.max_delta_frobenius_norm
            )));
        }
        if !self.max_nullspace_leak.is_finite() || self.max_nullspace_leak < 0.0 {
            return Err(NullSpaceError::InvalidConfig(format!(
                "max_nullspace_leak must be finite and >= 0.0, got {}",
                self.max_nullspace_leak
            )));
        }
        Ok(())
    }
}

/// Strategy for extracting a candidate routed-expert weight delta from a verified
/// [`TttEvictionAbsorber`] relative to its pre-adaptation [`TttWeightsSnapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TttConsolidationExtractionMode {
    /// Extract `scale * (W1_cur - W1_base)` for `head_idx` (`shape = [hidden_dim, dim]`).
    W1Delta { head_idx: usize, scale: f64 },
    /// Extract `scale * (W2_cur - W2_base)` for `head_idx` (`shape = [dim, hidden_dim]`).
    W2Delta { head_idx: usize, scale: f64 },
    /// Extract the exact `f64` linearized residual-MLP operator delta
    /// `scale * (W2_cur * W1_cur - W2_base * W1_base)` for `head_idx` (`shape = [dim, dim]`).
    EffectiveLinearizedMap { head_idx: usize, scale: f64 },
}

/// Immutable staged consolidation artifact produced prior to commit, exposing the exact
/// `artifact_sha256` that an external verifier signs in an [`ExternalVerificationReceipt`].
#[derive(Clone, Debug, PartialEq)]
pub struct StagedConsolidation {
    pub tensor_name: String,
    pub layer_idx: usize,
    pub expert_id: usize,
    pub source_quant: QuantFormatTag,
    pub target_quant: QuantFormatTag,
    pub projection_side: ProjectionSide,
    pub rows: usize,
    pub cols: usize,
    pub raw_delta_norm: f64,
    pub projected_delta_norm: f64,
    pub applied_delta_norm: f64,
    pub was_norm_capped: bool,
    pub nullspace_leak: f64,
    pub pre_weight_sha256: String,
    pub post_weight_sha256: String,
    pub safe_delta_sha256: String,
    pub artifact_sha256: String,
    pub safe_delta: Vec<f64>,
    candidate_weights: Arc<Vec<f64>>,
}

impl StagedConsolidation {
    #[inline]
    pub fn candidate_weights(&self) -> &[f64] {
        self.candidate_weights.as_slice()
    }
}

/// Immutable audit record emitted when a routed-expert consolidation commits.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConsolidationOutcome {
    pub commit_seq: u64,
    pub tensor_name: String,
    pub layer_idx: usize,
    pub expert_id: usize,
    pub target_tier: PromotionTier,
    pub raw_delta_norm: f64,
    pub projected_delta_norm: f64,
    pub applied_delta_norm: f64,
    pub was_norm_capped: bool,
    pub nullspace_leak: f64,
    pub pre_weight_sha256: String,
    pub post_weight_sha256: String,
    pub safe_delta_sha256: String,
    pub artifact_sha256: String,
    pub verification_receipt_sha256: Option<String>,
}

/// Cumulative operational telemetry for [`SparseExpertNullSpaceConsolidator`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ConsolidatorStats {
    pub commits_accepted: u64,
    pub foundation_promotions: u64,
    pub rollbacks_executed: u64,
    pub guard_rejections: u64,
    pub norm_cap_triggers: u64,
}

/// P1 Retention-Preserving Sparse Routed-Expert-Only Null-Space Consolidator.
///
/// Enforces [`ManifestGuard`] + routed-expert-only invariants, projects every weight delta
/// strictly through `P_perp(C_found)`, caps Frobenius norm, verifies external receipts before
/// [`PromotionTier::FoundationDurable`] commits, and rolls back bit-exact on any rejection.
#[derive(Clone, Debug)]
pub struct SparseExpertNullSpaceConsolidator {
    config: ConsolidationConfig,
    guard: ManifestGuard,
    projector: NullSpaceProjector,
    experts: BTreeMap<String, RoutedExpertWeights>,
    audit_log: Vec<ConsolidationOutcome>,
    stats: ConsolidatorStats,
}

impl SparseExpertNullSpaceConsolidator {
    pub fn new(
        projector: NullSpaceProjector,
        config: ConsolidationConfig,
    ) -> Result<Self, NullSpaceError> {
        Self::with_guard(projector, config, ManifestGuard::new())
    }

    pub fn with_guard(
        projector: NullSpaceProjector,
        config: ConsolidationConfig,
        guard: ManifestGuard,
    ) -> Result<Self, NullSpaceError> {
        config.validate()?;
        Ok(Self {
            config,
            guard,
            projector,
            experts: BTreeMap::new(),
            audit_log: Vec::new(),
            stats: ConsolidatorStats::default(),
        })
    }

    #[inline]
    pub fn config(&self) -> &ConsolidationConfig {
        &self.config
    }

    #[inline]
    pub fn guard(&self) -> &ManifestGuard {
        &self.guard
    }

    #[inline]
    pub fn projector(&self) -> &NullSpaceProjector {
        &self.projector
    }

    #[inline]
    pub fn expert(&self, tensor_name: &str) -> Option<&RoutedExpertWeights> {
        self.experts.get(tensor_name)
    }

    #[inline]
    pub fn audit_log(&self) -> &[ConsolidationOutcome] {
        &self.audit_log
    }

    #[inline]
    pub fn stats(&self) -> ConsolidatorStats {
        self.stats
    }

    /// Enforce Section 2 Audit [`ManifestGuard`] (blocking `shared_expert.*`, `ple.*`, `safety.*`,
    /// and cross-quantization merges) plus P1 routed-expert-only path validation.
    pub fn validate_target_write(
        &self,
        tensor_name: &str,
        source_quant: &QuantFormatTag,
        target_quant: &QuantFormatTag,
    ) -> Result<(), NullSpaceError> {
        // 1. Section 2 Audit ManifestGuard check FIRST so protected layers always emit
        //    `ManifestGuardViolation::ProtectedLayerDenseWrite`.
        self.guard.validate_write_target(tensor_name, true)?;
        // 2. P1 routed-expert-only path invariant.
        if self.config.require_routed_expert_path && !is_routed_expert_tensor_name(tensor_name) {
            return Err(NullSpaceError::NonRoutedExpertTarget {
                target: tensor_name.to_string(),
            });
        }
        // 3. Cross-quantization merge guard.
        self.guard.validate_merge_quantization(
            source_quant,
            target_quant,
            self.config.enforce_exact_quant_match,
        )?;
        Ok(())
    }

    /// Register a sparse routed expert weight matrix for null-space consolidation.
    /// Rejects protected layers (`shared_expert.*`, `ple.*`, `safety.*`), non-routed targets,
    /// and shapes incompatible with `projector.dim()`.
    pub fn register_routed_expert(
        &mut self,
        weights: RoutedExpertWeights,
    ) -> Result<(), NullSpaceError> {
        let name = weights.target.tensor_name.as_str();
        if let Err(err) = self.validate_target_write(
            name,
            &weights.target.quant_format,
            &weights.target.quant_format,
        ) {
            self.stats.guard_rejections += 1;
            return Err(err);
        }
        let projected_axis = match weights.target.projection_side {
            ProjectionSide::Right => weights.cols,
            ProjectionSide::Left => weights.rows,
        };
        if projected_axis != self.projector.dim() {
            return Err(NullSpaceError::InvalidDimension(format!(
                "expert '{}' {:?}-projected axis {} does not match projector dim {}",
                weights.target.tensor_name,
                weights.target.projection_side,
                projected_axis,
                self.projector.dim()
            )));
        }
        self.experts
            .insert(weights.target.tensor_name.clone(), weights);
        Ok(())
    }

    /// Stage a candidate routed-expert delta through `P_perp(C_found)` WITHOUT mutating committed
    /// weights, returning exact L2 norms, measured null-space leak, pre/post weight SHA-256
    /// digests, and the canonical `artifact_sha256` for external verification receipt signing.
    pub fn stage_routed_expert_update(
        &mut self,
        tensor_name: &str,
        raw_delta: &[f64],
        source_quant: &QuantFormatTag,
    ) -> Result<StagedConsolidation, NullSpaceError> {
        // Fail-closed guard check BEFORE expert lookup so protected names are always explicitly blocked.
        if let Err(err) = self.guard.validate_write_target(tensor_name, true) {
            self.stats.guard_rejections += 1;
            return Err(err.into());
        }
        if self.config.require_routed_expert_path && !is_routed_expert_tensor_name(tensor_name) {
            self.stats.guard_rejections += 1;
            return Err(NullSpaceError::NonRoutedExpertTarget {
                target: tensor_name.to_string(),
            });
        }

        let Some(expert) = self.experts.get(tensor_name) else {
            return Err(NullSpaceError::ExpertNotFound {
                tensor_name: tensor_name.to_string(),
            });
        };

        if let Err(err) =
            self.validate_target_write(tensor_name, source_quant, &expert.target.quant_format)
        {
            self.stats.guard_rejections += 1;
            return Err(err);
        }

        let rows = expert.rows;
        let cols = expert.cols;
        let expected_len = rows * cols;
        if raw_delta.len() != expected_len {
            return Err(NullSpaceError::ShapeMismatch {
                expected_rows: rows,
                expected_cols: cols,
                actual_rows: 1,
                actual_cols: raw_delta.len(),
            });
        }
        if !raw_delta.iter().all(|x| x.is_finite()) {
            return Err(NullSpaceError::NonFiniteInput(
                "raw_delta contains NaN or Inf".to_string(),
            ));
        }

        let side = expert.target.projection_side;
        let raw_delta_norm = l2_norm_f64(raw_delta);

        // 1. Project strictly through P_perp.
        let mut safe_delta = self.projector.project_delta(raw_delta, rows, cols, side)?;
        let projected_delta_norm = l2_norm_f64(&safe_delta);

        // 2. Enforce Frobenius norm cap uniformly (preserves exact null-space membership).
        let cap = self.config.max_delta_frobenius_norm;
        let was_norm_capped = projected_delta_norm > cap;
        if was_norm_capped {
            let scale = cap / projected_delta_norm;
            for x in &mut safe_delta {
                *x *= scale;
            }
        }
        let applied_delta_norm = l2_norm_f64(&safe_delta);

        // 3. Measure exact null-space leak on the final applied delta (normalized by raw delta norm,
        //    or applied delta norm if raw is 0).
        let nullspace_leak =
            self.projector
                .measure_projected_leak(&safe_delta, raw_delta, rows, cols, side)?;
        if !nullspace_leak.is_finite() || nullspace_leak > self.config.max_nullspace_leak {
            return Err(NullSpaceError::NullSpaceLeakExceeded {
                leak: nullspace_leak,
                max_allowed: self.config.max_nullspace_leak,
            });
        }

        // 4. Construct candidate post-update weights and canonical SHA-256 digests.
        let pre_weight_sha256 = expert.sha256_hex();
        let mut post_weights = Vec::with_capacity(expected_len);
        for (&w, &dw) in expert.as_slice().iter().zip(safe_delta.iter()) {
            let nw = w + dw;
            if !nw.is_finite() {
                return Err(NullSpaceError::NonFiniteInput(
                    "post-consolidation weight overflowed to non-finite".to_string(),
                ));
            }
            post_weights.push(nw);
        }
        let post_weight_sha256 = sha256_f64_slice(&post_weights);
        let safe_delta_sha256 = sha256_f64_slice(&safe_delta);
        let artifact_sha256 = compute_consolidation_artifact_sha256(
            &expert.target,
            source_quant,
            &pre_weight_sha256,
            &post_weight_sha256,
            &safe_delta_sha256,
        );

        Ok(StagedConsolidation {
            tensor_name: expert.target.tensor_name.clone(),
            layer_idx: expert.target.layer_idx,
            expert_id: expert.target.expert_id,
            source_quant: source_quant.clone(),
            target_quant: expert.target.quant_format.clone(),
            projection_side: side,
            rows,
            cols,
            raw_delta_norm,
            projected_delta_norm,
            applied_delta_norm,
            was_norm_capped,
            nullspace_leak,
            pre_weight_sha256,
            post_weight_sha256,
            safe_delta_sha256,
            artifact_sha256,
            safe_delta,
            candidate_weights: Arc::new(post_weights),
        })
    }

    /// Atomically commit a [`StagedConsolidation`] with CoW transaction semantics and bit-exact
    /// rollback on any [`ManifestGuard`] or [`ExternalVerificationReceipt`] rejection.
    pub fn commit_staged(
        &mut self,
        staged: &StagedConsolidation,
        target_tier: PromotionTier,
        receipt: Option<&ExternalVerificationReceipt>,
    ) -> Result<ConsolidationOutcome, NullSpaceError> {
        if let Err(err) = self.validate_target_write(
            &staged.tensor_name,
            &staged.source_quant,
            &staged.target_quant,
        ) {
            self.stats.guard_rejections += 1;
            return Err(err);
        }

        let Some(expert) = self.experts.get_mut(&staged.tensor_name) else {
            return Err(NullSpaceError::ExpertNotFound {
                tensor_name: staged.tensor_name.clone(),
            });
        };

        // Snapshot CoW Arc handle BEFORE speculative swap for O(1) bit-exact rollback.
        let rollback_arc = Arc::clone(&expert.data);
        let current_sha = sha256_f64_slice(&rollback_arc);
        if current_sha != staged.pre_weight_sha256 {
            self.stats.rollbacks_executed += 1;
            return Err(NullSpaceError::StagedHashMismatch {
                expected: staged.pre_weight_sha256.clone(),
                actual: current_sha,
            });
        }

        // Speculatively apply candidate weights.
        expert.data = Arc::clone(&staged.candidate_weights);

        // Enforce FoundationDurable ExternalVerificationReceipt gate; rollback bit-exact on failure.
        if target_tier == PromotionTier::FoundationDurable {
            if let Err(err) = self
                .guard
                .validate_foundation_promotion(&staged.artifact_sha256, receipt)
            {
                expert.data = rollback_arc;
                self.stats.guard_rejections += 1;
                self.stats.rollbacks_executed += 1;
                return Err(err.into());
            }
        }

        // Verify post-commit hash matches staged artifact bit-for-bit.
        let committed_sha = expert.sha256_hex();
        if committed_sha != staged.post_weight_sha256 {
            expert.data = rollback_arc;
            self.stats.rollbacks_executed += 1;
            return Err(NullSpaceError::StagedHashMismatch {
                expected: staged.post_weight_sha256.clone(),
                actual: committed_sha,
            });
        }

        let commit_seq = (self.audit_log.len() as u64) + 1;
        let outcome = ConsolidationOutcome {
            commit_seq,
            tensor_name: staged.tensor_name.clone(),
            layer_idx: staged.layer_idx,
            expert_id: staged.expert_id,
            target_tier,
            raw_delta_norm: staged.raw_delta_norm,
            projected_delta_norm: staged.projected_delta_norm,
            applied_delta_norm: staged.applied_delta_norm,
            was_norm_capped: staged.was_norm_capped,
            nullspace_leak: staged.nullspace_leak,
            pre_weight_sha256: staged.pre_weight_sha256.clone(),
            post_weight_sha256: staged.post_weight_sha256.clone(),
            safe_delta_sha256: staged.safe_delta_sha256.clone(),
            artifact_sha256: staged.artifact_sha256.clone(),
            verification_receipt_sha256: receipt.map(ExternalVerificationReceipt::digest_sha256),
        };

        self.audit_log.push(outcome.clone());
        self.stats.commits_accepted += 1;
        if target_tier == PromotionTier::FoundationDurable {
            self.stats.foundation_promotions += 1;
        }
        if staged.was_norm_capped {
            self.stats.norm_cap_triggers += 1;
        }
        Ok(outcome)
    }

    /// Stage and atomically commit a routed-expert weight delta in one call.
    /// On any guard or receipt rejection, rolls back bit-exact leaving expert weights untouched.
    pub fn consolidate_routed_expert(
        &mut self,
        tensor_name: &str,
        raw_delta: &[f64],
        source_quant: &QuantFormatTag,
        target_tier: PromotionTier,
        receipt: Option<&ExternalVerificationReceipt>,
    ) -> Result<ConsolidationOutcome, NullSpaceError> {
        let staged = self.stage_routed_expert_update(tensor_name, raw_delta, source_quant)?;
        self.commit_staged(&staged, target_tier, receipt)
    }

    /// Extract a verified candidate delta from a live [`TttEvictionAbsorber`] relative to its
    /// baseline [`TttWeightsSnapshot`] and stage it through `P_perp(C_found)`.
    pub fn stage_from_ttt_absorber(
        &mut self,
        tensor_name: &str,
        baseline: &TttWeightsSnapshot,
        absorber: &TttEvictionAbsorber,
        mode: TttConsolidationExtractionMode,
        source_quant: &QuantFormatTag,
    ) -> Result<StagedConsolidation, NullSpaceError> {
        let (raw_delta, delta_rows, delta_cols) =
            extract_ttt_fast_weight_delta_f64(baseline, absorber, mode)?;

        // Check shape against registered expert early for a crisp error message.
        if let Some(expert) = self.experts.get(tensor_name) {
            if expert.rows != delta_rows || expert.cols != delta_cols {
                return Err(NullSpaceError::ShapeMismatch {
                    expected_rows: expert.rows,
                    expected_cols: expert.cols,
                    actual_rows: delta_rows,
                    actual_cols: delta_cols,
                });
            }
        }

        self.stage_routed_expert_update(tensor_name, &raw_delta, source_quant)
    }

    /// End-to-end bridge extracting safe orthogonalized routed-expert updates from a verified
    /// [`TttEvictionAbsorber`] fast-weight delta and committing them atomically through `P_perp`
    /// with [`ManifestGuard`] + [`ExternalVerificationReceipt`] enforcement and bit-exact rollback
    /// on rejected receipts.
    #[allow(clippy::too_many_arguments)]
    pub fn consolidate_from_ttt_absorber(
        &mut self,
        tensor_name: &str,
        baseline: &TttWeightsSnapshot,
        absorber: &TttEvictionAbsorber,
        mode: TttConsolidationExtractionMode,
        source_quant: &QuantFormatTag,
        target_tier: PromotionTier,
        receipt: Option<&ExternalVerificationReceipt>,
    ) -> Result<ConsolidationOutcome, NullSpaceError> {
        let staged =
            self.stage_from_ttt_absorber(tensor_name, baseline, absorber, mode, source_quant)?;
        self.commit_staged(&staged, target_tier, receipt)
    }
}

/// Extract an exact `f64` candidate weight delta matrix `(delta, rows, cols)` from a verified
/// [`TttEvictionAbsorber`] relative to `baseline`.
fn extract_ttt_fast_weight_delta_f64(
    baseline: &TttWeightsSnapshot,
    absorber: &TttEvictionAbsorber,
    mode: TttConsolidationExtractionMode,
) -> Result<(Vec<f64>, usize, usize), NullSpaceError> {
    if absorber.config() != &baseline.config {
        return Err(NullSpaceError::TttBridgeError(
            "absorber config does not match baseline snapshot config".to_string(),
        ));
    }
    if !absorber.is_all_finite() || !baseline.weights.is_all_finite() {
        return Err(NullSpaceError::NonFiniteInput(
            "TTT absorber or baseline snapshot contains non-finite fast weights".to_string(),
        ));
    }
    let actual_base_sha = baseline.weights.sha256_hex();
    if !baseline.weights_sha256.is_empty() && actual_base_sha != baseline.weights_sha256 {
        return Err(NullSpaceError::TttBridgeError(format!(
            "baseline snapshot weights_sha256 mismatch (expected {}, got {actual_base_sha})",
            baseline.weights_sha256
        )));
    }

    let cfg = absorber.config();
    let d = cfg.dim;
    let h = cfg.hidden_dim;
    let cur_w = absorber.weights();
    let base_w = &baseline.weights;

    match mode {
        TttConsolidationExtractionMode::W1Delta { head_idx, scale } => {
            validate_ttt_head_and_scale(head_idx, cfg.num_heads, scale)?;
            let len = h * d;
            let off = head_idx * len;
            let mut delta = Vec::with_capacity(len);
            for i in 0..len {
                delta.push(scale * (f64::from(cur_w.w1[off + i]) - f64::from(base_w.w1[off + i])));
            }
            Ok((delta, h, d))
        }
        TttConsolidationExtractionMode::W2Delta { head_idx, scale } => {
            validate_ttt_head_and_scale(head_idx, cfg.num_heads, scale)?;
            let len = d * h;
            let off = head_idx * len;
            let mut delta = Vec::with_capacity(len);
            for i in 0..len {
                delta.push(scale * (f64::from(cur_w.w2[off + i]) - f64::from(base_w.w2[off + i])));
            }
            Ok((delta, d, h))
        }
        TttConsolidationExtractionMode::EffectiveLinearizedMap { head_idx, scale } => {
            validate_ttt_head_and_scale(head_idx, cfg.num_heads, scale)?;
            let w1_off = head_idx * h * d;
            let w2_off = head_idx * d * h;
            let cw1 = &cur_w.w1[w1_off..w1_off + h * d];
            let cw2 = &cur_w.w2[w2_off..w2_off + d * h];
            let bw1 = &base_w.w1[w1_off..w1_off + h * d];
            let bw2 = &base_w.w2[w2_off..w2_off + d * h];

            // Compute scale * (W2_cur * W1_cur - W2_base * W1_base) in exact f64 ([d, d]).
            let mut delta = vec![0.0f64; d * d];
            for i in 0..d {
                for j in 0..d {
                    let mut cur_acc = 0.0f64;
                    let mut base_acc = 0.0f64;
                    for k in 0..h {
                        cur_acc += f64::from(cw2[i * h + k]) * f64::from(cw1[k * d + j]);
                        base_acc += f64::from(bw2[i * h + k]) * f64::from(bw1[k * d + j]);
                    }
                    delta[i * d + j] = scale * (cur_acc - base_acc);
                }
            }
            Ok((delta, d, d))
        }
    }
}

fn validate_ttt_head_and_scale(
    head_idx: usize,
    num_heads: usize,
    scale: f64,
) -> Result<(), NullSpaceError> {
    if head_idx >= num_heads {
        return Err(NullSpaceError::TttBridgeError(format!(
            "head_idx {head_idx} >= absorber num_heads {num_heads}"
        )));
    }
    if !scale.is_finite() {
        return Err(NullSpaceError::NonFiniteInput(format!(
            "TTT extraction scale must be finite, got {scale}"
        )));
    }
    Ok(())
}

/// Returns `true` iff `tensor_name` explicitly addresses an indexed sparse routed MoE expert
/// (e.g. `model.layers.5.experts.17.down_proj`, `routed_experts.3.w2`, `experts.0.gate_proj`).
///
/// Rejects unindexed router/gate weights, dense attention/FFN layers, and embeddings.
pub fn is_routed_expert_tensor_name(tensor_name: &str) -> bool {
    let lower = tensor_name.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    let segments: Vec<&str> = lower.split(['.', '/']).filter(|s| !s.is_empty()).collect();
    for window in segments.windows(2) {
        let prefix = window[0];
        let next = window[1];
        if matches!(prefix, "experts" | "routed_experts" | "routed_expert")
            && !next.is_empty()
            && next.bytes().all(|b| b.is_ascii_digit())
        {
            return true;
        }
    }
    for seg in &segments {
        if let Some(rest) = seg
            .strip_prefix("routed_expert_")
            .or_else(|| seg.strip_prefix("expert_"))
        {
            if !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()) {
                return true;
            }
        }
    }
    false
}

/// Pure-Rust cyclic Jacobi symmetric eigensolver in `f64` using Rutishauser's numerically stable
/// Givens rotation updates.
///
/// Returns `(eigenvalues, eigenvectors_cols)` sorted in descending order of eigenvalue, where
/// `eigenvectors_cols[k]` has length `dim` and satisfies `A * v_k = lambda_k * v_k`.
fn jacobi_symmetric_eigen_f64(
    sym_matrix: &[f64],
    dim: usize,
    max_sweeps: usize,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    if dim == 0 {
        return (Vec::new(), Vec::new());
    }
    if dim == 1 {
        return (vec![sym_matrix[0]], vec![vec![1.0]]);
    }

    let mut a = sym_matrix.to_vec();
    let mut v = vec![0.0f64; dim * dim];
    for i in 0..dim {
        v[i * dim + i] = 1.0;
    }

    let scale = l2_norm_f64(&a).max(1.0);
    let tol = 1e-15 * scale;

    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..dim {
            for q in (p + 1)..dim {
                let apq = a[p * dim + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= tol {
                    continue;
                }

                let app = a[p * dim + p];
                let aqq = a[q * dim + q];
                let diff = aqq - app;
                let t = if abs_apq < 1e-30 * diff.abs() {
                    apq / diff
                } else {
                    let tau = diff / (2.0 * apq);
                    if tau >= 0.0 {
                        1.0 / (tau + (1.0 + tau * tau).sqrt())
                    } else {
                        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                    }
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let tau_rot = s / (1.0 + c);
                let h = t * apq;

                a[p * dim + p] = app - h;
                a[q * dim + q] = aqq + h;
                a[p * dim + q] = 0.0;
                a[q * dim + p] = 0.0;

                for k in 0..dim {
                    if k != p && k != q {
                        let g = a[k * dim + p];
                        let w = a[k * dim + q];
                        let new_kp = g - s * (w + tau_rot * g);
                        let new_kq = w + s * (g - tau_rot * w);
                        a[k * dim + p] = new_kp;
                        a[p * dim + k] = new_kp;
                        a[k * dim + q] = new_kq;
                        a[q * dim + k] = new_kq;
                    }
                }

                for k in 0..dim {
                    let vp = v[k * dim + p];
                    let vq = v[k * dim + q];
                    v[k * dim + p] = vp - s * (vq + tau_rot * vp);
                    v[k * dim + q] = vq + s * (vp - tau_rot * vq);
                }
            }
        }
        if max_off <= tol {
            break;
        }
    }

    let mut pairs: Vec<(f64, Vec<f64>)> = (0..dim)
        .map(|col| {
            let lam = a[col * dim + col];
            let mut vec_col = Vec::with_capacity(dim);
            for row in 0..dim {
                vec_col.push(v[row * dim + col]);
            }
            (lam, vec_col)
        })
        .collect();

    pairs.sort_by(|lhs, rhs| rhs.0.total_cmp(&lhs.0));

    let mut eigenvalues = Vec::with_capacity(dim);
    let mut eigenvectors = Vec::with_capacity(dim);
    for (lam, vec_col) in pairs {
        eigenvalues.push(lam);
        eigenvectors.push(vec_col);
    }
    (eigenvalues, eigenvectors)
}

fn validate_matrix_input(data: &[f64], rows: usize, cols: usize) -> Result<(), NullSpaceError> {
    if rows == 0 || cols == 0 {
        return Err(NullSpaceError::InvalidDimension(format!(
            "matrix dimensions must be non-zero, got [{rows}, {cols}]"
        )));
    }
    let expected = rows.checked_mul(cols).ok_or_else(|| {
        NullSpaceError::InvalidDimension(format!("matrix size overflow for [{rows}, {cols}]"))
    })?;
    if data.len() != expected {
        return Err(NullSpaceError::InvalidDimension(format!(
            "expected {expected} matrix elements ({rows} x {cols}), got {}",
            data.len()
        )));
    }
    if !data.iter().all(|x| x.is_finite()) {
        return Err(NullSpaceError::NonFiniteInput(
            "matrix contains NaN or Inf".to_string(),
        ));
    }
    Ok(())
}

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut acc = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

#[inline]
fn l2_norm_f64(v: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for &x in v {
        acc += x * x;
    }
    acc.sqrt()
}

fn sha256_update_str(h: &mut Sha256, s: &str) {
    h.update((s.len() as u64).to_le_bytes());
    h.update(s.as_bytes());
}

fn sha256_f64_slice(data: &[f64]) -> String {
    let mut h = Sha256::new();
    h.update((data.len() as u64).to_le_bytes());
    for &x in data {
        h.update(x.to_bits().to_le_bytes());
    }
    hex::encode(h.finalize())
}

fn compute_consolidation_artifact_sha256(
    target: &RoutedExpertTarget,
    source_quant: &QuantFormatTag,
    pre_weight_sha256: &str,
    post_weight_sha256: &str,
    safe_delta_sha256: &str,
) -> String {
    let mut h = Sha256::new();
    sha256_update_str(&mut h, "hanzo.nullspace.consolidation.v1");
    sha256_update_str(&mut h, &target.tensor_name);
    h.update((target.layer_idx as u64).to_le_bytes());
    h.update((target.expert_id as u64).to_le_bytes());
    let src_q = serde_json::to_string(source_quant).unwrap_or_default();
    let dst_q = serde_json::to_string(&target.quant_format).unwrap_or_default();
    sha256_update_str(&mut h, &src_q);
    sha256_update_str(&mut h, &dst_q);
    let side_tag = match target.projection_side {
        ProjectionSide::Right => 0u8,
        ProjectionSide::Left => 1u8,
    };
    h.update([side_tag]);
    sha256_update_str(&mut h, pre_weight_sha256);
    sha256_update_str(&mut h, post_weight_sha256);
    sha256_update_str(&mut h, safe_delta_sha256);
    hex::encode(h.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_cache::ttt_absorber::TttAbsorberConfig;
    use crate::kv_cache::unlimited_qsa::EvictedKvBlock;

    fn splitmix64(state: &mut u64) -> f64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let bits = z >> 11;
        let u = (bits as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }

    /// Generate `num_samples` anchor activations lying strictly inside an `actual_rank`-dimensional
    /// non-axis-aligned foundational subspace of `R^dim` across multiple synthetic tasks.
    fn generate_multitask_anchors(
        num_samples: usize,
        dim: usize,
        actual_rank: usize,
        seed: u64,
    ) -> (Vec<f64>, Vec<Vec<f64>>) {
        let mut rng = seed;
        // Construct `actual_rank` linearly independent basis directions in R^dim, orthonormalized.
        let mut basis: Vec<Vec<f64>> = Vec::with_capacity(actual_rank);
        for _ in 0..actual_rank {
            let mut v: Vec<f64> = (0..dim).map(|_| splitmix64(&mut rng)).collect();
            for _pass in 0..2 {
                for prev in &basis {
                    let dot = dot_f64(&v, prev);
                    for m in 0..dim {
                        v[m] -= dot * prev[m];
                    }
                }
            }
            let n = l2_norm_f64(&v);
            for x in &mut v {
                *x /= n;
            }
            basis.push(v);
        }

        // Sample multi-task anchor activations across 3 task scales inside span(basis).
        let mut anchors = vec![0.0f64; num_samples * dim];
        for s in 0..num_samples {
            let task_scale = match s % 3 {
                0 => 2.5,
                1 => 1.5,
                _ => 0.9,
            };
            for r in 0..actual_rank {
                let coeff = task_scale
                    * (0.4 + 0.6 * splitmix64(&mut rng).abs())
                    * if splitmix64(&mut rng) >= 0.0 {
                        1.0
                    } else {
                        -1.0
                    };
                for m in 0..dim {
                    anchors[s * dim + m] += coeff * basis[r][m];
                }
            }
        }
        (anchors, basis)
    }

    fn make_valid_receipt(artifact_sha256: &str) -> ExternalVerificationReceipt {
        ExternalVerificationReceipt {
            receipt_id: "rcpt-nullspace-001".to_string(),
            verifier_id: "ci-foundation-verifier-v2".to_string(),
            benchmark_suite: "zen8-retention-mmlu-code-v1".to_string(),
            passed: true,
            exit_code: 0,
            artifact_sha256: artifact_sha256.to_string(),
            issued_at_ms: 1_776_000_000_000,
        }
    }

    #[test]
    fn test_projector_idempotence_symmetry_and_orthonormality_f64() {
        let dim = 16;
        let rank = 6;
        let (anchors, _) = generate_multitask_anchors(64, dim, rank, 0xA11C_E001);
        let proj = NullSpaceProjector::from_anchors_f64(
            &anchors,
            64,
            dim,
            NullSpaceProjectorConfig::default(),
        )
        .expect("projector build");

        let diag = proj.diagnostics();
        println!(
            "[nullspace_consolidator] projector_diag: dim={} rank={} null_dim={} energy={:.12} idempotence={:.3e} symmetry={:.3e} basis_ortho={:.3e} cov_leak={:.3e}",
            diag.dim,
            diag.foundational_rank,
            diag.nullspace_dim,
            diag.captured_energy_ratio,
            diag.idempotence_error,
            diag.symmetry_error,
            diag.basis_orthonormality_error,
            diag.covariance_projector_leak
        );
        assert_eq!(diag.dim, dim);
        assert_eq!(diag.foundational_rank, rank);
        assert_eq!(diag.nullspace_dim, dim - rank);
        assert!(
            diag.captured_energy_ratio >= 0.9999999999,
            "expected full energy capture on exact rank-6 anchors, got {}",
            diag.captured_energy_ratio
        );
        assert!(
            diag.idempotence_error < 1e-12,
            "idempotence error ||P^2 - P||_F = {:.3e} >= 1e-12",
            diag.idempotence_error
        );
        assert!(
            diag.symmetry_error < 1e-12,
            "symmetry error ||P - P^T||_F = {:.3e} >= 1e-12",
            diag.symmetry_error
        );
        assert!(
            diag.basis_orthonormality_error < 1e-12,
            "basis orthonormality error ||U^T U - I||_F = {:.3e} >= 1e-12",
            diag.basis_orthonormality_error
        );
        assert!(
            diag.covariance_projector_leak < 1e-12,
            "covariance projector leak = {:.3e} >= 1e-12",
            diag.covariance_projector_leak
        );
    }

    #[test]
    fn test_exact_nullspace_leak_left_and_right_multi_task_anchors() {
        let dim = 24;
        let rank = 9;
        let (anchors, _) = generate_multitask_anchors(120, dim, rank, 0xBEEF_2026);
        let proj = NullSpaceProjector::from_anchors_f64(
            &anchors,
            120,
            dim,
            NullSpaceProjectorConfig::default(),
        )
        .expect("projector build");
        assert_eq!(proj.foundational_rank(), rank);

        let mut rng = 0xCAFE_1234;
        // Left projection: DeltaW is [24, 18]
        let raw_left: Vec<f64> = (0..(dim * 18))
            .map(|_| splitmix64(&mut rng) * 3.0)
            .collect();
        let leak_left = proj
            .nullspace_leak_left(&raw_left, dim, 18)
            .expect("left leak");
        assert!(
            leak_left < 1e-12,
            "left null-space leak ||C_found P_perp dW||_F / ||dW||_F = {:.3e} >= 1e-12",
            leak_left
        );

        // Right projection: DeltaW is [18, 24]
        let raw_right: Vec<f64> = (0..(18 * dim))
            .map(|_| splitmix64(&mut rng) * 3.0)
            .collect();
        let leak_right = proj
            .nullspace_leak_right(&raw_right, 18, dim)
            .expect("right leak");
        println!(
            "[nullspace_consolidator] multitask_leaks: left_leak={:.3e} right_leak={:.3e}",
            leak_left, leak_right
        );
        assert!(
            leak_right < 1e-12,
            "right null-space leak ||(dW P_perp) C_found||_F / ||dW||_F = {:.3e} >= 1e-12",
            leak_right
        );

        // Ensure projected delta retains significant orthogonal learning energy.
        let safe_right = proj
            .project_delta_right(&raw_right, 18, dim)
            .expect("project right");
        let retained_ratio = l2_norm_f64(&safe_right) / l2_norm_f64(&raw_right);
        assert!(
            retained_ratio > 0.5 && retained_ratio < 0.99,
            "expected nontrivial null-space retention ratio, got {retained_ratio}"
        );
    }

    #[test]
    fn test_dual_nullspace_projection_leak_below_1e12() {
        let out_dim = 16;
        let in_dim = 20;
        let (anchors_out, _) = generate_multitask_anchors(80, out_dim, 5, 0x1111_AAAA);
        let (anchors_in, _) = generate_multitask_anchors(96, in_dim, 7, 0x2222_BBBB);

        let left_proj = NullSpaceProjector::from_anchors_f64(
            &anchors_out,
            80,
            out_dim,
            NullSpaceProjectorConfig::default(),
        )
        .expect("left projector");
        let right_proj = NullSpaceProjector::from_anchors_f64(
            &anchors_in,
            96,
            in_dim,
            NullSpaceProjectorConfig::default(),
        )
        .expect("right projector");

        let mut rng = 0x3333_CCCC;
        let raw_delta: Vec<f64> = (0..(out_dim * in_dim))
            .map(|_| splitmix64(&mut rng) * 2.0)
            .collect();

        let dual_delta = NullSpaceProjector::project_delta_dual(
            &left_proj,
            &right_proj,
            &raw_delta,
            out_dim,
            in_dim,
        )
        .expect("dual projection");
        let (left_leak, right_leak) = NullSpaceProjector::dual_nullspace_leaks(
            &left_proj,
            &right_proj,
            &raw_delta,
            out_dim,
            in_dim,
        )
        .expect("dual leaks");
        println!(
            "[nullspace_consolidator] dual_leaks: left_leak={:.3e} right_leak={:.3e}",
            left_leak, right_leak
        );

        assert!(
            left_leak < 1e-12,
            "dual left leak = {:.3e} >= 1e-12",
            left_leak
        );
        assert!(
            right_leak < 1e-12,
            "dual right leak = {:.3e} >= 1e-12",
            right_leak
        );
        assert!(
            l2_norm_f64(&dual_delta) > 0.25 * l2_norm_f64(&raw_delta),
            "dual projection should preserve orthogonal complement energy"
        );
    }

    #[test]
    fn test_configurable_energy_threshold_and_fixed_rank() {
        // Diagonal covariance with exact known spectrum: [100, 50, 10, 1, 0.05, 0, 0, 0] (sum = 161.05).
        let dim = 8;
        let diag_vals = [100.0, 50.0, 10.0, 1.0, 0.05, 0.0, 0.0, 0.0];
        let mut cov = vec![0.0f64; dim * dim];
        for i in 0..dim {
            cov[i * dim + i] = diag_vals[i];
        }

        // 90% energy: 100/161.05 = 0.6209 < 0.90; (100+50)/161.05 = 0.9314 >= 0.90 -> rank 2.
        let p90 = NullSpaceProjector::from_covariance_f64(
            &cov,
            dim,
            NullSpaceProjectorConfig::default().with_energy_threshold(0.90),
        )
        .unwrap();
        assert_eq!(p90.foundational_rank(), 2);

        // 99.9% energy: (100+50+10+1)/161.05 = 0.9996895 >= 0.999 -> rank 4.
        let p999 = NullSpaceProjector::from_covariance_f64(
            &cov,
            dim,
            NullSpaceProjectorConfig::default().with_energy_threshold(0.999),
        )
        .unwrap();
        assert_eq!(p999.foundational_rank(), 4);

        // Exact nullspace (100% above floor): captures all 5 positive directions -> rank 5.
        let p_exact = NullSpaceProjector::from_covariance_f64(
            &cov,
            dim,
            NullSpaceProjectorConfig::exact_nullspace(),
        )
        .unwrap();
        assert_eq!(p_exact.foundational_rank(), 5);
        assert!(p_exact.covariance_projector_leak() < 1e-14);

        // Fixed rank override -> rank 3.
        let p_fixed = NullSpaceProjector::from_covariance_f64(
            &cov,
            dim,
            NullSpaceProjectorConfig::default().with_fixed_rank(3),
        )
        .unwrap();
        assert_eq!(p_fixed.foundational_rank(), 3);
    }

    #[test]
    fn test_manifest_guard_hard_blocks_protected_and_non_routed_layers() {
        let dim = 8;
        let (anchors, _) = generate_multitask_anchors(24, dim, 3, 0x4444_0001);
        let proj = NullSpaceProjector::from_anchors_f64(
            &anchors,
            24,
            dim,
            NullSpaceProjectorConfig::default(),
        )
        .unwrap();
        let mut cons =
            SparseExpertNullSpaceConsolidator::new(proj, ConsolidationConfig::default()).unwrap();

        let protected_targets = [
            "shared_expert.down_proj",
            "model.layers.12.mlp.shared_expert.gate_proj",
            "model.layers.0.shared_experts.up_proj",
            "ple.embed",
            "model.layers.4.per_layer_embed.weight",
            "safety.gate",
            "model.safety_guard.head",
            "model.immutable_safety.proj",
        ];

        let raw_delta = vec![0.1f64; 4 * dim];
        for &target in &protected_targets {
            let weights = RoutedExpertWeights::new(
                RoutedExpertTarget::new(target, 0, 0, QuantFormatTag::BF16),
                4,
                dim,
                vec![0.0f64; 4 * dim],
            )
            .unwrap();
            let reg_err = cons.register_routed_expert(weights).unwrap_err();
            assert!(
                matches!(
                    reg_err,
                    NullSpaceError::ManifestGuard(
                        ManifestGuardViolation::ProtectedLayerDenseWrite { .. }
                    )
                ),
                "expected ProtectedLayerDenseWrite on register for '{target}', got {reg_err:?}"
            );

            let stage_err = cons
                .consolidate_routed_expert(
                    target,
                    &raw_delta,
                    &QuantFormatTag::BF16,
                    PromotionTier::SessionEphemeral,
                    None,
                )
                .unwrap_err();
            assert!(
                matches!(
                    stage_err,
                    NullSpaceError::ManifestGuard(
                        ManifestGuardViolation::ProtectedLayerDenseWrite { .. }
                    )
                ),
                "expected ProtectedLayerDenseWrite on consolidate for '{target}', got {stage_err:?}"
            );
        }

        // Dense backbone attention / router targets must also be rejected as non-routed-expert targets.
        for &non_routed in &[
            "model.layers.0.self_attn.q_proj.weight",
            "model.layers.5.mlp.gate.weight",
            "model.embed_tokens.weight",
            "model.layers.3.mlp.experts.router.weight",
        ] {
            let weights = RoutedExpertWeights::new(
                RoutedExpertTarget::new(non_routed, 0, 0, QuantFormatTag::BF16),
                4,
                dim,
                vec![0.0f64; 4 * dim],
            )
            .unwrap();
            let err = cons.register_routed_expert(weights).unwrap_err();
            assert!(
                matches!(err, NullSpaceError::NonRoutedExpertTarget { .. }),
                "expected NonRoutedExpertTarget for '{non_routed}', got {err:?}"
            );
        }

        assert!(cons.stats().guard_rejections >= (protected_targets.len() * 2 + 4) as u64);
        assert!(cons.audit_log().is_empty());
    }

    #[test]
    fn test_manifest_guard_blocks_cross_quantization_merge() {
        let dim = 8;
        let (anchors, _) = generate_multitask_anchors(32, dim, 3, 0x5555_0001);
        let proj = NullSpaceProjector::from_anchors_f64(
            &anchors,
            32,
            dim,
            NullSpaceProjectorConfig::default(),
        )
        .unwrap();
        let mut cons =
            SparseExpertNullSpaceConsolidator::new(proj, ConsolidationConfig::default()).unwrap();

        let tensor = "model.layers.7.mlp.experts.11.down_proj.weight";
        let weights = RoutedExpertWeights::new(
            RoutedExpertTarget::new(tensor, 7, 11, QuantFormatTag::BF16),
            4,
            dim,
            vec![0.5f64; 4 * dim],
        )
        .unwrap();
        let initial_sha = weights.sha256_hex();
        cons.register_routed_expert(weights).unwrap();

        let raw_delta = vec![0.05f64; 4 * dim];
        for bad_quant in [
            QuantFormatTag::Q4K,
            QuantFormatTag::Nvfp4,
            QuantFormatTag::Q8_0,
        ] {
            let err = cons
                .consolidate_routed_expert(
                    tensor,
                    &raw_delta,
                    &bad_quant,
                    PromotionTier::SessionEphemeral,
                    None,
                )
                .unwrap_err();
            assert!(
                matches!(
                    err,
                    NullSpaceError::ManifestGuard(
                        ManifestGuardViolation::CrossQuantizationRawMerge { .. }
                    )
                ),
                "expected CrossQuantizationRawMerge for {bad_quant:?}, got {err:?}"
            );
        }

        // Expert weights must remain bit-exact untouched.
        assert_eq!(cons.expert(tensor).unwrap().sha256_hex(), initial_sha);
    }

    #[test]
    fn test_foundational_anchor_preservation_while_learning_new_task() {
        let in_dim = 20;
        let out_dim = 12;
        let found_rank = 8;
        let n_anchors = 80;

        let (anchors, _) = generate_multitask_anchors(n_anchors, in_dim, found_rank, 0x7777_0001);
        let proj = NullSpaceProjector::from_anchors_f64(
            &anchors,
            n_anchors,
            in_dim,
            NullSpaceProjectorConfig::default(),
        )
        .unwrap();
        assert_eq!(proj.foundational_rank(), found_rank);

        let mut rng = 0x7777_9999;
        let w0_data: Vec<f64> = (0..(out_dim * in_dim))
            .map(|_| 0.25 * splitmix64(&mut rng))
            .collect();
        let tensor = "model.layers.14.mlp.experts.23.down_proj.weight";
        let w0 = RoutedExpertWeights::new(
            RoutedExpertTarget::new(tensor, 14, 23, QuantFormatTag::BF16),
            out_dim,
            in_dim,
            w0_data.clone(),
        )
        .unwrap();

        // Record exact baseline outputs on all 80 foundational anchor inputs.
        let baseline_anchor_outputs: Vec<Vec<f64>> = (0..n_anchors)
            .map(|s| {
                w0.forward_f64(&anchors[s * in_dim..(s + 1) * in_dim])
                    .unwrap()
            })
            .collect();

        // Construct a new routed-expert task with a hidden linear target W_task operating on
        // inputs spanning the orthogonal null-space (plus some overlapping foundational noise
        // so an unprojected update would severely damage anchors!).
        let mut x_new_list: Vec<Vec<f64>> = Vec::new();
        for _ in 0..32 {
            let raw_x: Vec<f64> = (0..in_dim).map(|_| splitmix64(&mut rng)).collect();
            let null_x = proj.project_vector(&raw_x).unwrap();
            let norm = l2_norm_f64(&null_x);
            x_new_list.push(null_x.into_iter().map(|v| v / norm).collect());
        }
        let target_delta_true: Vec<f64> = (0..(out_dim * in_dim))
            .map(|_| 0.4 * splitmix64(&mut rng))
            .collect();

        // New task targets: y_target = (W0 + target_delta_true) * x_new.
        let mut y_targets: Vec<Vec<f64>> = Vec::with_capacity(x_new_list.len());
        for x in &x_new_list {
            let mut y = vec![0.0f64; out_dim];
            for r in 0..out_dim {
                let mut acc = 0.0f64;
                for c in 0..in_dim {
                    acc += (w0_data[r * in_dim + c] + target_delta_true[r * in_dim + c]) * x[c];
                }
                y[r] = acc;
            }
            y_targets.push(y);
        }

        // Measure pre-consolidation MSE on the new task.
        let mse_before = compute_task_mse(&w0, &x_new_list, &y_targets);

        // Build a raw candidate delta that includes BOTH the desired new-task delta AND a strong
        // adversarial perturbation along the foundational anchor subspace!
        let mut raw_delta = target_delta_true.clone();
        for r in 0..out_dim {
            for c in 0..in_dim {
                raw_delta[r * in_dim + c] += 0.35 * anchors[(r % n_anchors) * in_dim + c];
            }
        }

        // Prove raw unprojected update WOULD corrupt foundational anchors significantly (> 0.1).
        let unproj_w = RoutedExpertWeights::new(
            RoutedExpertTarget::new(tensor, 14, 23, QuantFormatTag::BF16),
            out_dim,
            in_dim,
            w0_data
                .iter()
                .zip(raw_delta.iter())
                .map(|(w, dw)| w + dw)
                .collect(),
        )
        .unwrap();
        let unproj_max_anchor_err = max_anchor_output_delta(
            &unproj_w,
            &anchors,
            n_anchors,
            in_dim,
            &baseline_anchor_outputs,
        );
        assert!(
            unproj_max_anchor_err > 0.1,
            "expected unprojected delta to corrupt anchors (>0.1), got {unproj_max_anchor_err}"
        );

        // Consolidate via SparseExpertNullSpaceConsolidator with a generous Frobenius cap.
        let mut cons = SparseExpertNullSpaceConsolidator::new(
            proj,
            ConsolidationConfig::default().with_max_delta_frobenius_norm(100.0),
        )
        .unwrap();
        cons.register_routed_expert(w0).unwrap();

        let staged = cons
            .stage_routed_expert_update(tensor, &raw_delta, &QuantFormatTag::BF16)
            .unwrap();
        assert!(
            staged.nullspace_leak < 1e-12,
            "staged nullspace leak = {:.3e} >= 1e-12",
            staged.nullspace_leak
        );

        let receipt = make_valid_receipt(&staged.artifact_sha256);
        let outcome = cons
            .commit_staged(&staged, PromotionTier::FoundationDurable, Some(&receipt))
            .unwrap();
        assert_eq!(outcome.target_tier, PromotionTier::FoundationDurable);
        assert!(outcome.nullspace_leak < 1e-12);

        let w1 = cons.expert(tensor).unwrap();
        let max_anchor_err =
            max_anchor_output_delta(w1, &anchors, n_anchors, in_dim, &baseline_anchor_outputs);
        assert!(
            max_anchor_err < 1e-11,
            "foundational anchor max_abs_delta = {:.3e} >= 1e-11!",
            max_anchor_err
        );

        let mse_after = compute_task_mse(w1, &x_new_list, &y_targets);
        println!(
            "[nullspace_consolidator] anchor_preservation: unproj_max_delta={:.3e} proj_max_delta={:.3e} mse_before={:.3e} mse_after={:.3e} leak={:.3e}",
            unproj_max_anchor_err, max_anchor_err, mse_before, mse_after, outcome.nullspace_leak
        );
        assert!(
            mse_after < 1e-12 && mse_before > 1e-2,
            "expected new routed-expert task to be learned cleanly: mse_before={mse_before:.3e}, mse_after={mse_after:.3e}"
        );
    }

    fn compute_task_mse(
        weights: &RoutedExpertWeights,
        inputs: &[Vec<f64>],
        targets: &[Vec<f64>],
    ) -> f64 {
        let mut sq = 0.0f64;
        let mut count = 0usize;
        for (x, y_t) in inputs.iter().zip(targets.iter()) {
            let y = weights.forward_f64(x).unwrap();
            for (&a, &b) in y.iter().zip(y_t.iter()) {
                let d = a - b;
                sq += d * d;
                count += 1;
            }
        }
        sq / (count as f64)
    }

    fn max_anchor_output_delta(
        weights: &RoutedExpertWeights,
        anchors: &[f64],
        n_anchors: usize,
        in_dim: usize,
        baseline: &[Vec<f64>],
    ) -> f64 {
        let mut max_err = 0.0f64;
        for s in 0..n_anchors {
            let y = weights
                .forward_f64(&anchors[s * in_dim..(s + 1) * in_dim])
                .unwrap();
            for (&a, &b) in y.iter().zip(baseline[s].iter()) {
                max_err = max_err.max((a - b).abs());
            }
        }
        max_err
    }

    #[test]
    fn test_frobenius_norm_cap_preserves_exact_nullspace() {
        let dim = 16;
        let (anchors, _) = generate_multitask_anchors(48, dim, 5, 0x8888_0001);
        let proj = NullSpaceProjector::from_anchors_f64(
            &anchors,
            48,
            dim,
            NullSpaceProjectorConfig::default(),
        )
        .unwrap();

        let cap = 0.25;
        let mut cons = SparseExpertNullSpaceConsolidator::new(
            proj,
            ConsolidationConfig::default().with_max_delta_frobenius_norm(cap),
        )
        .unwrap();
        let tensor = "model.layers.2.experts.4.up_proj.weight";
        cons.register_routed_expert(
            RoutedExpertWeights::new(
                RoutedExpertTarget::new(tensor, 2, 4, QuantFormatTag::F32),
                8,
                dim,
                vec![0.1f64; 8 * dim],
            )
            .unwrap(),
        )
        .unwrap();

        let mut rng = 0x8888_ABCD;
        let huge_delta: Vec<f64> = (0..(8 * dim)).map(|_| 5.0 * splitmix64(&mut rng)).collect();
        let outcome = cons
            .consolidate_routed_expert(
                tensor,
                &huge_delta,
                &QuantFormatTag::F32,
                PromotionTier::WorkspacePersistent,
                None,
            )
            .unwrap();

        assert!(outcome.was_norm_capped);
        assert!((outcome.applied_delta_norm - cap).abs() < 1e-12);
        assert!(outcome.nullspace_leak < 1e-12);
        assert_eq!(cons.stats().norm_cap_triggers, 1);
    }

    #[test]
    fn test_external_verification_receipt_accept_reject_and_bit_exact_rollback() {
        let dim = 12;
        let (anchors, _) = generate_multitask_anchors(40, dim, 4, 0x9999_0001);
        let proj = NullSpaceProjector::from_anchors_f64(
            &anchors,
            40,
            dim,
            NullSpaceProjectorConfig::default(),
        )
        .unwrap();
        let mut cons =
            SparseExpertNullSpaceConsolidator::new(proj, ConsolidationConfig::default()).unwrap();

        let tensor = "model.layers.9.mlp.experts.3.down_proj.weight";
        let mut rng = 0x9999_1111;
        let init_data: Vec<f64> = (0..(6 * dim)).map(|_| splitmix64(&mut rng)).collect();
        let init_bits: Vec<u64> = init_data.iter().map(|x| x.to_bits()).collect();
        let w = RoutedExpertWeights::new(
            RoutedExpertTarget::new(tensor, 9, 3, QuantFormatTag::BF16),
            6,
            dim,
            init_data,
        )
        .unwrap();
        let init_sha = w.sha256_hex();
        cons.register_routed_expert(w).unwrap();

        let raw_delta: Vec<f64> = (0..(6 * dim))
            .map(|_| 0.15 * splitmix64(&mut rng))
            .collect();
        let staged = cons
            .stage_routed_expert_update(tensor, &raw_delta, &QuantFormatTag::BF16)
            .unwrap();
        assert_ne!(staged.pre_weight_sha256, staged.post_weight_sha256);

        // 1. Missing receipt -> rejected + bit-exact rollback.
        let err_none = cons
            .commit_staged(&staged, PromotionTier::FoundationDurable, None)
            .unwrap_err();
        assert!(matches!(
            err_none,
            NullSpaceError::ManifestGuard(
                ManifestGuardViolation::MissingOrInvalidVerificationReceipt { .. }
            )
        ));

        // 2. Self-issued verifiers -> rejected + bit-exact rollback.
        for bad_verifier in [
            "self:zen8",
            "model:local",
            "agent:autonomy",
            "exp_run_42",
            "rsi:loop",
        ] {
            let mut r = make_valid_receipt(&staged.artifact_sha256);
            r.verifier_id = bad_verifier.to_string();
            let err = cons
                .commit_staged(&staged, PromotionTier::FoundationDurable, Some(&r))
                .unwrap_err();
            assert!(matches!(
                err,
                NullSpaceError::ManifestGuard(
                    ManifestGuardViolation::MissingOrInvalidVerificationReceipt { .. }
                )
            ));
        }

        // 3. Failed benchmark receipt -> rejected + bit-exact rollback.
        let mut failed_r = make_valid_receipt(&staged.artifact_sha256);
        failed_r.passed = false;
        failed_r.exit_code = 1;
        assert!(cons
            .commit_staged(&staged, PromotionTier::FoundationDurable, Some(&failed_r))
            .is_err());

        // 4. Artifact hash mismatch -> rejected + bit-exact rollback.
        let mismatched_r = make_valid_receipt(&"a".repeat(64));
        assert!(cons
            .commit_staged(
                &staged,
                PromotionTier::FoundationDurable,
                Some(&mismatched_r)
            )
            .is_err());

        // Verify bit-exact rollback after all 8 rejected attempts!
        let current_w = cons.expert(tensor).unwrap();
        let current_bits: Vec<u64> = current_w.as_slice().iter().map(|x| x.to_bits()).collect();
        assert_eq!(current_bits, init_bits);
        assert_eq!(current_w.sha256_hex(), init_sha);
        assert_eq!(cons.stats().rollbacks_executed, 8);
        assert_eq!(cons.stats().commits_accepted, 0);
        assert!(cons.audit_log().is_empty());

        // 5. Valid external verifier receipt -> FoundationDurable commit succeeds!
        let valid_r = make_valid_receipt(&staged.artifact_sha256);
        let outcome = cons
            .commit_staged(&staged, PromotionTier::FoundationDurable, Some(&valid_r))
            .unwrap();
        assert_eq!(outcome.pre_weight_sha256, init_sha);
        assert_eq!(outcome.post_weight_sha256, staged.post_weight_sha256);
        assert_eq!(
            outcome.verification_receipt_sha256.as_deref(),
            Some(valid_r.digest_sha256().as_str())
        );
        assert_eq!(
            cons.expert(tensor).unwrap().sha256_hex(),
            staged.post_weight_sha256
        );
        assert_eq!(cons.stats().foundation_promotions, 1);
        assert_eq!(cons.stats().commits_accepted, 1);
    }

    #[test]
    fn test_session_and_workspace_tiers_chain_sha256_hashes() {
        let dim = 10;
        let (anchors, _) = generate_multitask_anchors(30, dim, 3, 0xABCD_0001);
        let proj = NullSpaceProjector::from_anchors_f64(
            &anchors,
            30,
            dim,
            NullSpaceProjectorConfig::default(),
        )
        .unwrap();
        let mut cons =
            SparseExpertNullSpaceConsolidator::new(proj, ConsolidationConfig::default()).unwrap();

        let tensor = "experts.0.w2.weight";
        cons.register_routed_expert(
            RoutedExpertWeights::new(
                RoutedExpertTarget::new(tensor, 0, 0, QuantFormatTag::F32),
                4,
                dim,
                vec![0.2f64; 4 * dim],
            )
            .unwrap(),
        )
        .unwrap();

        let mut rng = 0xABCD_2222;
        let d1: Vec<f64> = (0..(4 * dim)).map(|_| 0.1 * splitmix64(&mut rng)).collect();
        let o1 = cons
            .consolidate_routed_expert(
                tensor,
                &d1,
                &QuantFormatTag::F32,
                PromotionTier::SessionEphemeral,
                None,
            )
            .unwrap();

        let d2: Vec<f64> = (0..(4 * dim)).map(|_| 0.1 * splitmix64(&mut rng)).collect();
        let o2 = cons
            .consolidate_routed_expert(
                tensor,
                &d2,
                &QuantFormatTag::F32,
                PromotionTier::WorkspacePersistent,
                None,
            )
            .unwrap();

        assert_eq!(o1.commit_seq, 1);
        assert_eq!(o2.commit_seq, 2);
        assert_eq!(o2.pre_weight_sha256, o1.post_weight_sha256);
        assert_eq!(cons.stats().foundation_promotions, 0);
        assert_eq!(cons.stats().commits_accepted, 2);
    }

    #[test]
    fn test_ttt_absorber_to_nullspace_consolidator_end_to_end() {
        let dim = 16;
        let hidden_dim = 24;
        let num_heads = 2;

        // 1. Build foundational anchor subspace in R^16 (rank 6).
        let n_anchors = 64;
        let (anchors, _) = generate_multitask_anchors(n_anchors, dim, 6, 0x5A70_0001);
        let proj = NullSpaceProjector::from_anchors_f64(
            &anchors,
            n_anchors,
            dim,
            NullSpaceProjectorConfig::default(),
        )
        .unwrap();

        // 2. Train a real TttEvictionAbsorber on evicted KV blocks from a baseline snapshot.
        let ttt_cfg = TttAbsorberConfig::default()
            .with_dim(dim)
            .with_hidden_dim(hidden_dim)
            .with_num_heads(num_heads)
            .with_base_lr(0.35)
            .with_surprise_gate(0.0, 0.0);
        let mut absorber = TttEvictionAbsorber::new_for_layer(ttt_cfg, 5).unwrap();
        let baseline_snap = absorber.snapshot();

        let mut rng = 0x5A70_9999;
        let token_count = 16;
        let stride = num_heads * dim;
        let mut keys = Vec::with_capacity(token_count * stride);
        let mut values = Vec::with_capacity(token_count * stride);
        for _ in 0..(token_count * stride) {
            keys.push(splitmix64(&mut rng) as f32);
            values.push((1.5 * splitmix64(&mut rng)) as f32);
        }
        let block = EvictedKvBlock {
            layer_idx: 5,
            start_pos: 0,
            end_pos: token_count,
            token_count,
            num_kv_heads: num_heads,
            head_dim: dim,
            keys,
            values,
        };
        absorber.on_evict(&block);
        assert!(absorber.runtime_state().updates_applied > 0);
        assert_ne!(
            absorber.weights_digest_sha256(),
            baseline_snap.weights_sha256
        );

        // 3. Register two routed experts:
        //    - gate_proj `[hidden_dim, dim]` fed by W1Delta
        //    - down_proj `[dim, dim]` fed by EffectiveLinearizedMap
        let mut cons = SparseExpertNullSpaceConsolidator::new(
            proj,
            ConsolidationConfig::default().with_max_delta_frobenius_norm(5.0),
        )
        .unwrap();

        let t_w1 = "model.layers.5.mlp.experts.9.gate_proj.weight";
        let t_eff = "model.layers.5.mlp.experts.9.down_proj.weight";

        let w1_expert = RoutedExpertWeights::new(
            RoutedExpertTarget::new(t_w1, 5, 9, QuantFormatTag::BF16),
            hidden_dim,
            dim,
            (0..(hidden_dim * dim))
                .map(|_| 0.2 * splitmix64(&mut rng))
                .collect(),
        )
        .unwrap();
        let eff_expert = RoutedExpertWeights::new(
            RoutedExpertTarget::new(t_eff, 5, 9, QuantFormatTag::BF16),
            dim,
            dim,
            (0..(dim * dim))
                .map(|_| 0.2 * splitmix64(&mut rng))
                .collect(),
        )
        .unwrap();

        let base_out_w1: Vec<Vec<f64>> = (0..n_anchors)
            .map(|s| {
                w1_expert
                    .forward_f64(&anchors[s * dim..(s + 1) * dim])
                    .unwrap()
            })
            .collect();
        let base_out_eff: Vec<Vec<f64>> = (0..n_anchors)
            .map(|s| {
                eff_expert
                    .forward_f64(&anchors[s * dim..(s + 1) * dim])
                    .unwrap()
            })
            .collect();
        let pre_w1_bits: Vec<u64> = w1_expert.as_slice().iter().map(|x| x.to_bits()).collect();

        cons.register_routed_expert(w1_expert).unwrap();
        cons.register_routed_expert(eff_expert).unwrap();

        // 4. First attempt FoundationDurable with a self-issued receipt -> rejected & bit-exact rollback!
        let bad_receipt = ExternalVerificationReceipt {
            receipt_id: "rcpt-bad".to_string(),
            verifier_id: "self:ttt-absorber".to_string(),
            benchmark_suite: "self-eval".to_string(),
            passed: true,
            exit_code: 0,
            artifact_sha256: "0".repeat(64),
            issued_at_ms: 1_776_000_000_000,
        };
        let err = cons
            .consolidate_from_ttt_absorber(
                t_w1,
                &baseline_snap,
                &absorber,
                TttConsolidationExtractionMode::W1Delta {
                    head_idx: 0,
                    scale: 1.0,
                },
                &QuantFormatTag::BF16,
                PromotionTier::FoundationDurable,
                Some(&bad_receipt),
            )
            .unwrap_err();
        assert!(matches!(
            err,
            NullSpaceError::ManifestGuard(
                ManifestGuardViolation::MissingOrInvalidVerificationReceipt { .. }
            )
        ));
        let after_reject_bits: Vec<u64> = cons
            .expert(t_w1)
            .unwrap()
            .as_slice()
            .iter()
            .map(|x| x.to_bits())
            .collect();
        assert_eq!(after_reject_bits, pre_w1_bits);
        assert_eq!(cons.stats().rollbacks_executed, 1);

        // 5. Stage, sign valid external receipt, and commit BOTH W1Delta and EffectiveLinearizedMap.
        let staged_w1 = cons
            .stage_from_ttt_absorber(
                t_w1,
                &baseline_snap,
                &absorber,
                TttConsolidationExtractionMode::W1Delta {
                    head_idx: 0,
                    scale: 1.0,
                },
                &QuantFormatTag::BF16,
            )
            .unwrap();
        assert!(staged_w1.applied_delta_norm > 1e-6);
        assert!(staged_w1.nullspace_leak < 1e-12);
        let receipt_w1 = make_valid_receipt(&staged_w1.artifact_sha256);
        let out_w1 = cons
            .consolidate_from_ttt_absorber(
                t_w1,
                &baseline_snap,
                &absorber,
                TttConsolidationExtractionMode::W1Delta {
                    head_idx: 0,
                    scale: 1.0,
                },
                &QuantFormatTag::BF16,
                PromotionTier::FoundationDurable,
                Some(&receipt_w1),
            )
            .unwrap();
        assert!(out_w1.nullspace_leak < 1e-12);

        let staged_eff = cons
            .stage_from_ttt_absorber(
                t_eff,
                &baseline_snap,
                &absorber,
                TttConsolidationExtractionMode::EffectiveLinearizedMap {
                    head_idx: 0,
                    scale: 0.5,
                },
                &QuantFormatTag::BF16,
            )
            .unwrap();
        assert!(staged_eff.applied_delta_norm > 1e-6);
        assert!(staged_eff.nullspace_leak < 1e-12);
        let receipt_eff = make_valid_receipt(&staged_eff.artifact_sha256);
        let out_eff = cons
            .consolidate_from_ttt_absorber(
                t_eff,
                &baseline_snap,
                &absorber,
                TttConsolidationExtractionMode::EffectiveLinearizedMap {
                    head_idx: 0,
                    scale: 0.5,
                },
                &QuantFormatTag::BF16,
                PromotionTier::FoundationDurable,
                Some(&receipt_eff),
            )
            .unwrap();
        assert!(out_eff.nullspace_leak < 1e-12);

        // 6. Verify bit-level foundational anchor preservation (< 1e-11) on BOTH consolidated experts!
        let max_err_w1 = max_anchor_output_delta(
            cons.expert(t_w1).unwrap(),
            &anchors,
            n_anchors,
            dim,
            &base_out_w1,
        );
        let max_err_eff = max_anchor_output_delta(
            cons.expert(t_eff).unwrap(),
            &anchors,
            n_anchors,
            dim,
            &base_out_eff,
        );
        println!(
            "[nullspace_consolidator] ttt_bridge: w1_leak={:.3e} w1_anchor_max_delta={:.3e} eff_leak={:.3e} eff_anchor_max_delta={:.3e}",
            out_w1.nullspace_leak, max_err_w1, out_eff.nullspace_leak, max_err_eff
        );
        assert!(
            max_err_w1 < 1e-11,
            "TTT W1Delta anchor drift = {:.3e} >= 1e-11",
            max_err_w1
        );
        assert!(
            max_err_eff < 1e-11,
            "TTT EffectiveLinearizedMap anchor drift = {:.3e} >= 1e-11",
            max_err_eff
        );
        assert_eq!(cons.stats().foundation_promotions, 2);
    }

    #[test]
    fn test_ttt_bridge_rejects_tampered_baseline_and_bad_head() {
        let dim = 8;
        let hidden_dim = 12;
        let (anchors, _) = generate_multitask_anchors(24, dim, 3, 0xCAFE_5555);
        let proj = NullSpaceProjector::from_anchors_f64(
            &anchors,
            24,
            dim,
            NullSpaceProjectorConfig::default(),
        )
        .unwrap();
        let mut cons =
            SparseExpertNullSpaceConsolidator::new(proj, ConsolidationConfig::default()).unwrap();
        let tensor = "model.layers.1.experts.2.gate_proj.weight";
        cons.register_routed_expert(
            RoutedExpertWeights::new(
                RoutedExpertTarget::new(tensor, 1, 2, QuantFormatTag::F32),
                hidden_dim,
                dim,
                vec![0.0f64; hidden_dim * dim],
            )
            .unwrap(),
        )
        .unwrap();

        let absorber = TttEvictionAbsorber::new(
            TttAbsorberConfig::default()
                .with_dim(dim)
                .with_hidden_dim(hidden_dim)
                .with_num_heads(1),
        )
        .unwrap();

        // Tampered baseline SHA-256 must fail closed.
        let mut tampered_snap = absorber.snapshot();
        tampered_snap.weights_sha256 = "f".repeat(64);
        let err = cons
            .stage_from_ttt_absorber(
                tensor,
                &tampered_snap,
                &absorber,
                TttConsolidationExtractionMode::W1Delta {
                    head_idx: 0,
                    scale: 1.0,
                },
                &QuantFormatTag::F32,
            )
            .unwrap_err();
        assert!(matches!(err, NullSpaceError::TttBridgeError(_)));

        // Out-of-bounds head_idx must fail closed.
        let valid_snap = absorber.snapshot();
        let err_head = cons
            .stage_from_ttt_absorber(
                tensor,
                &valid_snap,
                &absorber,
                TttConsolidationExtractionMode::W1Delta {
                    head_idx: 3,
                    scale: 1.0,
                },
                &QuantFormatTag::F32,
            )
            .unwrap_err();
        assert!(matches!(err_head, NullSpaceError::TttBridgeError(_)));
    }

    #[test]
    fn test_zero_anchor_covariance_gives_identity_projector() {
        let dim = 8;
        let zeros = vec![0.0f64; 16 * dim];
        let proj = NullSpaceProjector::from_anchors_f64(
            &zeros,
            16,
            dim,
            NullSpaceProjectorConfig::default(),
        )
        .unwrap();
        assert_eq!(proj.foundational_rank(), 0);
        assert_eq!(proj.nullspace_dim(), dim);
        assert_eq!(proj.idempotence_error(), 0.0);
        assert_eq!(proj.symmetry_error(), 0.0);
        assert_eq!(proj.covariance_projector_leak(), 0.0);

        let delta: Vec<f64> = (0..(4 * dim)).map(|i| (i as f64) * 0.125 - 1.0).collect();
        let projected = proj.project_delta_right(&delta, 4, dim).unwrap();
        assert_eq!(projected, delta);
    }

    #[test]
    fn test_full_rank_anchors_gives_zero_projector() {
        let dim = 8;
        let (anchors, _) = generate_multitask_anchors(40, dim, dim, 0xFACE_0008);
        let proj = NullSpaceProjector::from_anchors_f64(
            &anchors,
            40,
            dim,
            NullSpaceProjectorConfig::exact_nullspace(),
        )
        .unwrap();
        assert_eq!(proj.foundational_rank(), dim);
        assert_eq!(proj.nullspace_dim(), 0);
        assert!(proj.idempotence_error() < 1e-12);
        assert!(proj.symmetry_error() < 1e-12);

        let delta = vec![1.25f64; 3 * dim];
        let projected = proj.project_delta_right(&delta, 3, dim).unwrap();
        assert!(l2_norm_f64(&projected) < 1e-14);
        assert_eq!(proj.nullspace_leak_right(&delta, 3, dim).unwrap(), 0.0);
    }

    #[test]
    fn test_from_anchor_rows_f32_and_non_finite_rejection() {
        let row0 = [1.0f32, 0.0, 0.0, 0.0];
        let row1 = [0.0f32, 2.0, 0.0, 0.0];
        let rows: [&[f32]; 2] = [&row0, &row1];
        let proj =
            NullSpaceProjector::from_anchor_rows_f32(&rows, NullSpaceProjectorConfig::default())
                .unwrap();
        assert_eq!(proj.foundational_rank(), 2);
        assert!(proj.idempotence_error() < 1e-14);

        // Non-finite anchor row must be rejected.
        let bad_row = [1.0f32, f32::NAN, 0.0, 0.0];
        let bad_rows: [&[f32]; 2] = [&row0, &bad_row];
        assert!(matches!(
            NullSpaceProjector::from_anchor_rows_f32(
                &bad_rows,
                NullSpaceProjectorConfig::default()
            ),
            Err(NullSpaceError::NonFiniteInput(_))
        ));

        // Non-finite candidate delta must fail closed without mutating weights.
        let mut cons =
            SparseExpertNullSpaceConsolidator::new(proj, ConsolidationConfig::default()).unwrap();
        let tensor = "model.layers.0.experts.1.down_proj.weight";
        cons.register_routed_expert(
            RoutedExpertWeights::from_f32(
                RoutedExpertTarget::new(tensor, 0, 1, QuantFormatTag::F32),
                2,
                4,
                &[1.0f32; 8],
            )
            .unwrap(),
        )
        .unwrap();
        let mut bad_delta = vec![0.1f64; 8];
        bad_delta[3] = f64::INFINITY;
        assert!(matches!(
            cons.consolidate_routed_expert(
                tensor,
                &bad_delta,
                &QuantFormatTag::F32,
                PromotionTier::SessionEphemeral,
                None,
            ),
            Err(NullSpaceError::NonFiniteInput(_))
        ));
    }

    #[test]
    fn test_left_projection_consolidator_and_f32_export() {
        let in_dim = 12;
        let out_dim = 6;
        let (anchors, _) = generate_multitask_anchors(48, in_dim, 4, 0xD00D_1234);
        let proj = NullSpaceProjector::from_anchors_f64(
            &anchors,
            48,
            in_dim,
            NullSpaceProjectorConfig::default(),
        )
        .unwrap();
        let mut cons = SparseExpertNullSpaceConsolidator::new(
            proj,
            ConsolidationConfig::default().with_max_delta_frobenius_norm(10.0),
        )
        .unwrap();

        let tensor = "model.layers.3.routed_experts.5.w_in.weight";
        let target = RoutedExpertTarget::new(tensor, 3, 5, QuantFormatTag::F32)
            .with_projection_side(ProjectionSide::Left);
        let init_w =
            RoutedExpertWeights::new(target, in_dim, out_dim, vec![0.3f64; in_dim * out_dim])
                .unwrap();
        let baseline_outputs: Vec<Vec<f64>> = (0..48)
            .map(|s| {
                init_w
                    .forward_f64(&anchors[s * in_dim..(s + 1) * in_dim])
                    .unwrap()
            })
            .collect();
        cons.register_routed_expert(init_w).unwrap();

        let mut rng = 0xD00D_9876;
        let raw_delta: Vec<f64> = (0..(in_dim * out_dim))
            .map(|_| 0.4 * splitmix64(&mut rng))
            .collect();
        let outcome = cons
            .consolidate_routed_expert(
                tensor,
                &raw_delta,
                &QuantFormatTag::F32,
                PromotionTier::WorkspacePersistent,
                None,
            )
            .unwrap();
        assert!(outcome.nullspace_leak < 1e-12);

        let updated = cons.expert(tensor).unwrap();
        let max_err = max_anchor_output_delta(updated, &anchors, 48, in_dim, &baseline_outputs);
        assert!(
            max_err < 1e-11,
            "Left-projected anchor drift = {:.3e}",
            max_err
        );
        assert_eq!(updated.to_f32_vec().len(), in_dim * out_dim);
    }
}
