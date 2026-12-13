//! Native fused low-bit residual linear operator for Zen 7:
//!
//! ```text
//! W_hat = Q_b(W H) H^T + U V^T + S
//! y     = x W_hat^T = (x H) Q_b(W H)^T + gain_lr * ((x V) U^T) + gain_sp * (x S^T) [+ b]
//! ```
//!
//! Key architectural invariants:
//! - **No dense full-matrix materialization:** `Q_b(W H)` executes directly via compressed `QMatMul`
//!   (`PQ2_0`, `PTQ1_0`, `Q4_K`, `Q3_K`, `Q2_K`, `Q8_0`, etc., including native Blackwell
//!   `SM120a`/`SM121a` packed `PQ2_0`/`PTQ1_0 -> FP4` Tensor Core MMA via `hanzo-ml` `d79a0ac8fd`).
//! - **Optional orthogonal rotation `H`:** Normalized block-Hadamard transform with per-channel
//!   Rademacher signs `s ∈ {-1, +1}^K`, executed on device via `hanzo_ml::quantized::hadamard_fwht`.
//! - **Independently writable residuals:** Both the low-rank correction `(U, V)` and the sparse
//!   high-precision outlier correction `S` (CSR format) are independently swappable / clearable at
//!   runtime without touching the immutable compressed foundation `Q_b(W H)`.
//! - **Cross-backend parity:** Shared FP32-accumulated mathematical semantics across CPU reference,
//!   native CUDA CSR kernel (`hanzo_csr_residual_add_{f32,f16,bf16}`), native Metal CSR kernel
//!   (`csr_residual_add_{f32,f16,bf16}`), and device-native ROCm gather-mul-`index_add`.

use std::sync::{Arc, RwLock};

#[cfg(any(feature = "cuda", feature = "metal"))]
use hanzo_ml::backend::BackendStorage;
use hanzo_ml::quantized::{GgmlDType, QMatMul, QStorage, QTensor};
use hanzo_ml::{bail, DType, Device, Module, Result, Tensor};

/// Optional orthogonal block-Hadamard rotation `H = diag(signs) · H_block`.
#[derive(Clone, Debug)]
pub struct HadamardRotation {
    pub block_size: usize,
    /// Per-input-channel Rademacher sign vector `[K]` on the operator's device (F32).
    pub signs: Tensor,
}

impl HadamardRotation {
    /// Deterministic Rademacher sign vector `±1` of length `k_in` seeded by `seed`.
    pub fn deterministic(k_in: usize, block_size: usize, seed: u64, dev: &Device) -> Result<Self> {
        if block_size == 0 || !block_size.is_power_of_two() {
            bail!("Hadamard block_size must be a power of two, got {block_size}");
        }
        if k_in == 0 || !k_in.is_multiple_of(block_size) {
            bail!("Hadamard k_in ({k_in}) must be divisible by block_size ({block_size})");
        }
        let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut signs_vec = Vec::with_capacity(k_in);
        for _ in 0..k_in {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            signs_vec.push(if (state >> 63) == 0 { 1.0f32 } else { -1.0f32 });
        }
        let signs = Tensor::from_vec(signs_vec, (k_in,), dev)?;
        Ok(Self { block_size, signs })
    }

    pub fn from_signs(block_size: usize, signs: Tensor) -> Result<Self> {
        if block_size == 0 || !block_size.is_power_of_two() {
            bail!("Hadamard block_size must be a power of two, got {block_size}");
        }
        let k_in = signs.elem_count();
        if k_in == 0 || !k_in.is_multiple_of(block_size) {
            bail!("Hadamard signs len ({k_in}) must be divisible by block_size ({block_size})");
        }
        Ok(Self {
            block_size,
            signs: signs.flatten_all()?.to_dtype(DType::F32)?,
        })
    }

    /// Apply forward (`inverse = false`, `x -> x H`) or inverse (`inverse = true`, `x -> x H^T`)
    /// normalized block-Hadamard transform on device.
    pub fn apply(&self, x: &Tensor, inverse: bool) -> Result<Tensor> {
        let signs = if self.signs.device().same_device(x.device()) {
            self.signs.clone()
        } else {
            self.signs.to_device(x.device())?
        };
        hanzo_ml::quantized::hadamard_fwht(x, Some(&signs), self.block_size, inverse)
    }
}

/// Independently writable low-rank residual `ΔW_lr = gain * (U V^T)` with `U [N, r]`, `V [K, r]`.
///
/// Stored transposed as `u_t [r, N]` and `v [K, r]` in F32 on device so `(x @ V) @ U^T` executes
/// in two compact GEMMs without ever materializing `U V^T ∈ R^{N × K}`.
#[derive(Clone, Debug)]
pub struct LowRankResidual {
    pub n_out: usize,
    pub k_in: usize,
    pub rank: usize,
    pub gain: f32,
    /// `[rank, n_out]` contiguous on device (F32).
    pub u_t: Tensor,
    /// `[k_in, rank]` contiguous on device (F32).
    pub v: Tensor,
}

impl LowRankResidual {
    /// Construct from `u [n_out, rank]` and `v [k_in, rank]` (any float dtype/device).
    pub fn new(u: &Tensor, v: &Tensor, gain: f32, dev: &Device) -> Result<Self> {
        let (n_out, r_u) = u.dims2()?;
        let (k_in, r_v) = v.dims2()?;
        if r_u != r_v || r_u == 0 {
            bail!("LowRankResidual rank mismatch or zero: U=({n_out},{r_u}), V=({k_in},{r_v})");
        }
        if !gain.is_finite() {
            bail!("LowRankResidual gain must be finite, got {gain}");
        }
        let u_t = u.to_dtype(DType::F32)?.t()?.contiguous()?.to_device(dev)?;
        let v_dev = v.to_dtype(DType::F32)?.contiguous()?.to_device(dev)?;
        Ok(Self {
            n_out,
            k_in,
            rank: r_u,
            gain,
            u_t,
            v: v_dev,
        })
    }

    pub fn from_slices(
        u: &[f32],
        v: &[f32],
        n_out: usize,
        k_in: usize,
        rank: usize,
        gain: f32,
        dev: &Device,
    ) -> Result<Self> {
        if u.len() != n_out * rank || v.len() != k_in * rank || rank == 0 {
            bail!(
                "LowRankResidual slice length mismatch: u={} (expected {}), v={} (expected {})",
                u.len(),
                n_out * rank,
                v.len(),
                k_in * rank
            );
        }
        let u_t = Tensor::from_slice(u, (n_out, rank), &Device::Cpu)?
            .t()?
            .contiguous()?
            .to_device(dev)?;
        let v_dev = Tensor::from_slice(v, (k_in, rank), &Device::Cpu)?.to_device(dev)?;
        Ok(Self {
            n_out,
            k_in,
            rank,
            gain,
            u_t,
            v: v_dev,
        })
    }

    pub fn param_count(&self) -> usize {
        self.rank * (self.n_out + self.k_in)
    }

    /// Evaluate `gain * ((x @ V) @ U^T)` for `x [M, K]` -> `[M, N]` in `out_dtype`.
    pub fn forward_2d(&self, x_2d: &Tensor, out_dtype: DType) -> Result<Tensor> {
        let x_f32 = x_2d.to_dtype(DType::F32)?;
        let prod = x_f32.matmul(&self.v)?.matmul(&self.u_t)?;
        let scaled = if (self.gain - 1.0).abs() > 1e-7 {
            prod.affine(f64::from(self.gain), 0.0)?
        } else {
            prod
        };
        if out_dtype != DType::F32 {
            scaled.to_dtype(out_dtype)
        } else {
            Ok(scaled)
        }
    }
}

/// Independently writable sparse high-precision outlier residual `S ∈ R^{N × K}` in CSR format.
///
/// Stores only non-zero entries `(row_ptr [N+1], col_idx [nnz], values [nnz])` plus device mirrors
/// for zero-copy CUDA / Metal / ROCm execution.
#[derive(Clone, Debug)]
pub struct SparseCsrResidual {
    pub n_out: usize,
    pub k_in: usize,
    pub gain: f32,
    /// Host CSR arrays (exact reference & inspection/serialization).
    pub row_ptr: Vec<u32>,
    pub col_idx: Vec<u32>,
    pub values: Vec<f32>,
    /// Device-resident CSR buffers (`U32`, `U32`, `F32`) + expanded `row_idx [nnz]` for ROCm/generic.
    #[cfg_attr(not(any(feature = "cuda", feature = "metal")), allow(dead_code))]
    row_ptr_dev: Tensor,
    col_idx_dev: Tensor,
    values_dev: Tensor,
    row_idx_dev: Tensor,
}

impl SparseCsrResidual {
    pub fn new(
        n_out: usize,
        k_in: usize,
        row_ptr: Vec<u32>,
        col_idx: Vec<u32>,
        values: Vec<f32>,
        gain: f32,
        dev: &Device,
    ) -> Result<Self> {
        if row_ptr.len() != n_out + 1 {
            bail!(
                "SparseCsrResidual row_ptr len {} != n_out + 1 ({})",
                row_ptr.len(),
                n_out + 1
            );
        }
        if col_idx.len() != values.len() {
            bail!(
                "SparseCsrResidual col_idx len {} != values len {}",
                col_idx.len(),
                values.len()
            );
        }
        if !gain.is_finite() {
            bail!("SparseCsrResidual gain must be finite, got {gain}");
        }
        let nnz = values.len();
        if row_ptr[0] != 0 || row_ptr[n_out] as usize != nnz {
            bail!(
                "SparseCsrResidual invalid row_ptr endpoints: start={}, end={}, nnz={nnz}",
                row_ptr[0],
                row_ptr[n_out]
            );
        }
        let mut row_idx = Vec::with_capacity(nnz);
        for r in 0..n_out {
            let s = row_ptr[r];
            let e = row_ptr[r + 1];
            if e < s || e as usize > nnz {
                bail!("SparseCsrResidual non-monotone row_ptr at row {r}: {s}..{e}");
            }
            for p in s..e {
                let c = col_idx[p as usize] as usize;
                if c >= k_in {
                    bail!("SparseCsrResidual col_idx {c} >= k_in {k_in}");
                }
                if !values[p as usize].is_finite() {
                    bail!("SparseCsrResidual contains non-finite value at {p}");
                }
                row_idx.push(r as u32);
            }
        }
        let row_ptr_dev =
            Tensor::from_slice(&row_ptr, (row_ptr.len(),), &Device::Cpu)?.to_device(dev)?;
        // Handle nnz == 0 cleanly with 1-element dummy device buffers (never read when row_ptr is all 0).
        let (col_idx_dev, values_dev, row_idx_dev) = if nnz == 0 {
            (
                Tensor::zeros((1,), DType::U32, dev)?,
                Tensor::zeros((1,), DType::F32, dev)?,
                Tensor::zeros((1,), DType::U32, dev)?,
            )
        } else {
            (
                Tensor::from_slice(&col_idx, (nnz,), &Device::Cpu)?.to_device(dev)?,
                Tensor::from_slice(&values, (nnz,), &Device::Cpu)?.to_device(dev)?,
                Tensor::from_slice(&row_idx, (nnz,), &Device::Cpu)?.to_device(dev)?,
            )
        };
        Ok(Self {
            n_out,
            k_in,
            gain,
            row_ptr,
            col_idx,
            values,
            row_ptr_dev,
            col_idx_dev,
            values_dev,
            row_idx_dev,
        })
    }

    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Add `gain * (x_2d @ S^T)` into `y_2d [M, N]` without materializing dense `S [N, K]`.
    pub fn add_to_output_2d(&self, x_2d: &Tensor, y_2d: &Tensor) -> Result<Tensor> {
        if self.values.is_empty() || self.gain == 0.0 {
            return Ok(y_2d.clone());
        }
        let (m_rows, k_in) = x_2d.dims2()?;
        let (m_y, n_out) = y_2d.dims2()?;
        if m_rows != m_y || k_in != self.k_in || n_out != self.n_out {
            bail!(
                "SparseCsrResidual shape mismatch: x=({m_rows},{k_in}), y=({m_y},{n_out}), S=({},{})",
                self.n_out,
                self.k_in
            );
        }
        if m_rows == 0 {
            return Ok(y_2d.clone());
        }
        match y_2d.device() {
            Device::Cpu => self.add_cpu(x_2d, y_2d),
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => self.add_cuda(x_2d, y_2d),
            #[cfg(feature = "metal")]
            Device::Metal(_) => self.add_metal(x_2d, y_2d),
            // ROCm (and any other GPU backend): pure device-native gather-mul-index_add!
            _ => self.add_device_generic(x_2d, y_2d),
        }
    }

    /// Exact deterministic FP32 CPU CSR reference implementation.
    fn add_cpu(&self, x_2d: &Tensor, y_2d: &Tensor) -> Result<Tensor> {
        let (m_rows, k_in) = x_2d.dims2()?;
        let orig_dtype = y_2d.dtype();
        let x_f32 = x_2d
            .to_dtype(DType::F32)?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut y_f32 = y_2d
            .to_dtype(DType::F32)?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for m in 0..m_rows {
            let x_row = &x_f32[m * k_in..(m + 1) * k_in];
            let y_row = &mut y_f32[m * self.n_out..(m + 1) * self.n_out];
            for n in 0..self.n_out {
                let start = self.row_ptr[n] as usize;
                let end = self.row_ptr[n + 1] as usize;
                if start >= end {
                    continue;
                }
                let mut acc = 0.0f32;
                for p in start..end {
                    acc += x_row[self.col_idx[p] as usize] * self.values[p];
                }
                y_row[n] += self.gain * acc;
            }
        }
        let out = Tensor::from_vec(y_f32, (m_rows, self.n_out), &Device::Cpu)?;
        if orig_dtype != DType::F32 {
            out.to_dtype(orig_dtype)
        } else {
            Ok(out)
        }
    }

    /// Pure device-native gather-mul-scatter (`ROCm` / generic GPU fallback — zero host syncs,
    /// zero dense `[N, K]` materialization, FP32 accumulation).
    fn add_device_generic(&self, x_2d: &Tensor, y_2d: &Tensor) -> Result<Tensor> {
        let (m_rows, _) = x_2d.dims2()?;
        let orig_dtype = y_2d.dtype();
        let dev = y_2d.device();
        let x_f32 = x_2d.to_dtype(DType::F32)?.contiguous()?;
        // Gather X[:, col_idx] -> [M, nnz], scale by gain * values -> [M, nnz],
        // transpose to [nnz, M] and index_add into [N, M], then transpose to [M, N].
        let gathered = x_f32.index_select(&self.col_idx_dev, 1)?;
        let vals = if (self.gain - 1.0).abs() > 1e-7 {
            self.values_dev.affine(f64::from(self.gain), 0.0)?
        } else {
            self.values_dev.clone()
        };
        let weighted_t = gathered
            .broadcast_mul(&vals.unsqueeze(0)?)?
            .t()?
            .contiguous()?;
        let acc_t = Tensor::zeros((self.n_out, m_rows), DType::F32, dev)?.index_add(
            &self.row_idx_dev,
            &weighted_t,
            0,
        )?;
        let delta = acc_t.t()?.contiguous()?;
        let out = y_2d.to_dtype(DType::F32)?.add(&delta)?;
        if orig_dtype != DType::F32 {
            out.to_dtype(orig_dtype)
        } else {
            Ok(out)
        }
    }

    /// Native fused CUDA CSR SpMM + in-place add (`F32` / `F16` / `BF16`).
    #[cfg(feature = "cuda")]
    fn add_cuda(&self, x_2d: &Tensor, y_2d: &Tensor) -> Result<Tensor> {
        use hanzo_ml::cuda_backend::cudarc::driver::DevicePtr;
        use hanzo_ml::Storage;

        let dtype = y_2d.dtype();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return self.add_device_generic(x_2d, y_2d);
        }
        let x_c = if x_2d.dtype() == dtype {
            x_2d.contiguous()?
        } else {
            x_2d.to_dtype(dtype)?.contiguous()?
        };
        // Clone output buffer so callers holding another alias to y_2d stay pure.
        let y_out = y_2d.contiguous()?.copy()?;
        let (m_rows, k_in) = x_c.dims2()?;
        let n_out = self.n_out;

        let (x_st, x_l) = x_c.storage_and_layout();
        let (rp_st, rp_l) = self.row_ptr_dev.storage_and_layout();
        let (ci_st, ci_l) = self.col_idx_dev.storage_and_layout();
        let (val_st, val_l) = self.values_dev.storage_and_layout();
        let (y_st, y_l) = y_out.storage_and_layout();

        let (
            Storage::Cuda(x_cs),
            Storage::Cuda(rp_cs),
            Storage::Cuda(ci_cs),
            Storage::Cuda(val_cs),
            Storage::Cuda(y_cs),
        ) = (&*x_st, &*rp_st, &*ci_st, &*val_st, &*y_st)
        else {
            bail!("SparseCsrResidual::add_cuda expected CUDA storages");
        };
        let dev = x_cs.device();
        let stream = dev.cuda_stream();
        let cu_stream = stream.cu_stream() as *mut std::ffi::c_void;

        let rp_s = rp_cs.as_cuda_slice::<u32>()?.slice(rp_l.start_offset()..);
        let ci_s = ci_cs.as_cuda_slice::<u32>()?.slice(ci_l.start_offset()..);
        let val_s = val_cs.as_cuda_slice::<f32>()?.slice(val_l.start_offset()..);
        let (rp_ptr, _rp_g) = rp_s.device_ptr(&stream);
        let (ci_ptr, _ci_g) = ci_s.device_ptr(&stream);
        let (val_ptr, _val_g) = val_s.device_ptr(&stream);

        match dtype {
            DType::F32 => {
                let xs = x_cs.as_cuda_slice::<f32>()?.slice(x_l.start_offset()..);
                let ys = y_cs.as_cuda_slice::<f32>()?.slice(y_l.start_offset()..);
                let (x_ptr, _xg) = xs.device_ptr(&stream);
                let (y_ptr, _yg) = ys.device_ptr(&stream);
                unsafe {
                    cuda_ffi::hanzo_csr_residual_add_f32(
                        x_ptr as *const f32,
                        rp_ptr as *const u32,
                        ci_ptr as *const u32,
                        val_ptr as *const f32,
                        y_ptr as *mut f32,
                        m_rows as i32,
                        n_out as i32,
                        k_in as i32,
                        self.gain,
                        cu_stream,
                    );
                }
            }
            DType::F16 => {
                let xs = x_cs
                    .as_cuda_slice::<half::f16>()?
                    .slice(x_l.start_offset()..);
                let ys = y_cs
                    .as_cuda_slice::<half::f16>()?
                    .slice(y_l.start_offset()..);
                let (x_ptr, _xg) = xs.device_ptr(&stream);
                let (y_ptr, _yg) = ys.device_ptr(&stream);
                unsafe {
                    cuda_ffi::hanzo_csr_residual_add_f16(
                        x_ptr as *const std::ffi::c_void,
                        rp_ptr as *const u32,
                        ci_ptr as *const u32,
                        val_ptr as *const f32,
                        y_ptr as *mut std::ffi::c_void,
                        m_rows as i32,
                        n_out as i32,
                        k_in as i32,
                        self.gain,
                        cu_stream,
                    );
                }
            }
            DType::BF16 => {
                let xs = x_cs
                    .as_cuda_slice::<half::bf16>()?
                    .slice(x_l.start_offset()..);
                let ys = y_cs
                    .as_cuda_slice::<half::bf16>()?
                    .slice(y_l.start_offset()..);
                let (x_ptr, _xg) = xs.device_ptr(&stream);
                let (y_ptr, _yg) = ys.device_ptr(&stream);
                unsafe {
                    cuda_ffi::hanzo_csr_residual_add_bf16(
                        x_ptr as *const std::ffi::c_void,
                        rp_ptr as *const u32,
                        ci_ptr as *const u32,
                        val_ptr as *const f32,
                        y_ptr as *mut std::ffi::c_void,
                        m_rows as i32,
                        n_out as i32,
                        k_in as i32,
                        self.gain,
                        cu_stream,
                    );
                }
            }
            _ => unreachable!(),
        }
        drop((_rp_g, _ci_g, _val_g));
        drop((x_st, rp_st, ci_st, val_st, y_st));
        Ok(y_out)
    }

    /// Native fused Metal CSR SpMM + in-place add (`F32` / `F16` / `BF16`).
    #[cfg(feature = "metal")]
    fn add_metal(&self, x_2d: &Tensor, y_2d: &Tensor) -> Result<Tensor> {
        use hanzo_ml::Storage;

        let dtype = y_2d.dtype();
        if !matches!(dtype, DType::F32 | DType::F16 | DType::BF16) {
            return self.add_device_generic(x_2d, y_2d);
        }
        let x_c = if x_2d.dtype() == dtype {
            x_2d.contiguous()?
        } else {
            x_2d.to_dtype(dtype)?.contiguous()?
        };
        let y_out = y_2d.contiguous()?.copy()?;
        let (m_rows, k_in) = x_c.dims2()?;
        let n_out = self.n_out;

        let (x_st, x_l) = x_c.storage_and_layout();
        let (rp_st, rp_l) = self.row_ptr_dev.storage_and_layout();
        let (ci_st, ci_l) = self.col_idx_dev.storage_and_layout();
        let (val_st, val_l) = self.values_dev.storage_and_layout();
        let (y_st, y_l) = y_out.storage_and_layout();

        let (
            Storage::Metal(x_ms),
            Storage::Metal(rp_ms),
            Storage::Metal(ci_ms),
            Storage::Metal(val_ms),
            Storage::Metal(y_ms),
        ) = (&*x_st, &*rp_st, &*ci_st, &*val_st, &*y_st)
        else {
            bail!("SparseCsrResidual::add_metal expected Metal storages");
        };
        let dev = x_ms.device();
        let encoder = dev.command_encoder()?;
        crate::metal_kernels::call_csr_residual_add(
            dev.device(),
            &encoder,
            &crate::metal_kernels::Kernels::new(),
            dtype,
            (x_ms.buffer(), x_l.start_offset() * dtype.size_in_bytes()),
            (
                rp_ms.buffer(),
                rp_l.start_offset() * std::mem::size_of::<u32>(),
            ),
            (
                ci_ms.buffer(),
                ci_l.start_offset() * std::mem::size_of::<u32>(),
            ),
            (
                val_ms.buffer(),
                val_l.start_offset() * std::mem::size_of::<f32>(),
            ),
            (y_ms.buffer(), y_l.start_offset() * dtype.size_in_bytes()),
            m_rows,
            n_out,
            k_in,
            self.gain,
        )
        .map_err(hanzo_ml::Error::wrap)?;
        drop(encoder);
        drop((x_st, rp_st, ci_st, val_st, y_st));
        Ok(y_out)
    }
}

#[cfg(feature = "cuda")]
mod cuda_ffi {
    use std::ffi::c_void;

    extern "C" {
        pub fn hanzo_csr_residual_add_f32(
            x: *const f32,
            row_ptr: *const u32,
            col_idx: *const u32,
            values: *const f32,
            y: *mut f32,
            m_rows: i32,
            n_out: i32,
            k_in: i32,
            gain: f32,
            stream: *mut c_void,
        );
        pub fn hanzo_csr_residual_add_f16(
            x: *const c_void,
            row_ptr: *const u32,
            col_idx: *const u32,
            values: *const f32,
            y: *mut c_void,
            m_rows: i32,
            n_out: i32,
            k_in: i32,
            gain: f32,
            stream: *mut c_void,
        );
        pub fn hanzo_csr_residual_add_bf16(
            x: *const c_void,
            row_ptr: *const u32,
            col_idx: *const u32,
            values: *const f32,
            y: *mut c_void,
            m_rows: i32,
            n_out: i32,
            k_in: i32,
            gain: f32,
            stream: *mut c_void,
        );
    }
}

/// Offline numerical decomposition telemetry for `LowBitResidualLinear::from_weight`.
#[derive(Clone, Debug)]
pub struct LowBitCompressionReport {
    pub qdtype: GgmlDType,
    pub n_out: usize,
    pub k_in: usize,
    pub hadamard_block: usize,
    pub low_rank: usize,
    pub sparse_nnz: usize,
    pub sqnr_quant_only_db: f64,
    pub sqnr_with_sparse_db: f64,
    pub sqnr_total_db: f64,
    pub effective_bpw: f64,
}

/// Native fused low-bit residual linear operator:
///
/// ```text
/// W_hat = Q_b(W H) H^T + U V^T + S
/// ```
///
/// Executes compressed matmul + device Hadamard + independently writable low-rank `(U, V)` +
/// independently writable sparse CSR `S` without materializing the dense `[N, K]` matrix.
pub struct LowBitResidualLinear {
    n_out: usize,
    k_in: usize,
    qdtype: GgmlDType,
    device: Device,
    /// Immutable packed low-bit foundation `Q_b(W H)`.
    qweight: QMatMul,
    /// Optional orthogonal block-Hadamard input rotation `H`.
    hadamard: Option<HadamardRotation>,
    /// Independently writable low-rank residual `U V^T`.
    low_rank: Arc<RwLock<Option<LowRankResidual>>>,
    /// Independently writable sparse CSR residual `S`.
    sparse: Arc<RwLock<Option<SparseCsrResidual>>>,
    /// Optional additive bias `[N]`.
    bias: Option<Tensor>,
}

impl LowBitResidualLinear {
    pub fn new(
        qweight: QTensor,
        hadamard: Option<HadamardRotation>,
        low_rank: Option<LowRankResidual>,
        sparse: Option<SparseCsrResidual>,
        bias: Option<Tensor>,
    ) -> Result<Self> {
        let dims = qweight.shape().dims();
        if dims.len() != 2 {
            bail!("LowBitResidualLinear expects 2D QTensor, got shape {dims:?}");
        }
        let (n_out, k_in) = (dims[0], dims[1]);
        let qdtype = qweight.dtype();
        let device = qweight.device();
        if let Some(ref lr) = low_rank {
            if lr.n_out != n_out || lr.k_in != k_in {
                bail!(
                    "LowRankResidual dims ({},{}) != weight ({n_out},{k_in})",
                    lr.n_out,
                    lr.k_in
                );
            }
        }
        if let Some(ref sp) = sparse {
            if sp.n_out != n_out || sp.k_in != k_in {
                bail!(
                    "SparseCsrResidual dims ({},{}) != weight ({n_out},{k_in})",
                    sp.n_out,
                    sp.k_in
                );
            }
        }
        if let Some(ref h) = hadamard {
            if h.signs.elem_count() != k_in {
                bail!(
                    "HadamardRotation signs len {} != k_in {k_in}",
                    h.signs.elem_count()
                );
            }
        }
        let qweight = QMatMul::from_qtensor(qweight)?;
        Ok(Self {
            n_out,
            k_in,
            qdtype,
            device,
            qweight,
            hadamard,
            low_rank: Arc::new(RwLock::new(low_rank)),
            sparse: Arc::new(RwLock::new(sparse)),
            bias,
        })
    }

    /// Construct `W_hat = Q_b(W H) H^T + U V^T + S` from a dense weight matrix `W [N, K]` using
    /// exact production `QTensor::quantize`, top-`sparse_fraction` outlier extraction into CSR `S`,
    /// and numerical subspace-iteration SVD into `(U, V)` (no training).
    #[allow(clippy::too_many_arguments)]
    pub fn from_weight(
        weight: &Tensor,
        qdtype: GgmlDType,
        hadamard_block: usize,
        hadamard_seed: u64,
        low_rank: usize,
        sparse_fraction: f32,
        bias: Option<Tensor>,
        target_dev: &Device,
    ) -> Result<(Self, LowBitCompressionReport)> {
        let (n_out, k_in) = weight.dims2()?;
        let w_cpu = weight
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?
            .contiguous()?;
        let w_vec = w_cpu.flatten_all()?.to_vec1::<f32>()?;
        let sig_energy: f64 = w_vec.iter().map(|&v| f64::from(v) * f64::from(v)).sum();

        // 1. Optional forward Hadamard rotation W_H = W H.
        let (hadamard_cpu, hadamard_target, w_rot_cpu) = if hadamard_block > 0 {
            let h_cpu =
                HadamardRotation::deterministic(k_in, hadamard_block, hadamard_seed, &Device::Cpu)?;
            let w_rot = h_cpu.apply(&w_cpu, false)?;
            let h_tgt =
                HadamardRotation::from_signs(hadamard_block, h_cpu.signs.to_device(target_dev)?)?;
            (Some(h_cpu), Some(h_tgt), w_rot)
        } else {
            (None, None, w_cpu.clone())
        };

        // 2. Exact production low-bit quantization Q_b(W H).
        let qt_cpu = QTensor::quantize(&w_rot_cpu, qdtype)?;
        let q_deq_rot = qt_cpu.dequantize(&Device::Cpu)?;
        let q_recon_cpu = if let Some(ref h_cpu) = hadamard_cpu {
            h_cpu.apply(&q_deq_rot, true)?
        } else {
            q_deq_rot
        };
        let q_recon_vec = q_recon_cpu.flatten_all()?.to_vec1::<f32>()?;

        // 3. Quantization error E = W - Q_b(W H) H^T.
        let mut err: Vec<f32> = w_vec
            .iter()
            .zip(&q_recon_vec)
            .map(|(&a, &b)| a - b)
            .collect();
        let err_q_energy: f64 = err.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let sqnr_quant_only_db = sqnr_db(sig_energy, err_q_energy);

        // 4. Top-p sparse outlier extraction into CSR S.
        let total = n_out * k_in;
        let nnz_target = if sparse_fraction > 0.0 {
            ((total as f32) * sparse_fraction).ceil() as usize
        } else {
            0
        }
        .min(total);
        let sparse_res = if nnz_target > 0 {
            let mut ranked: Vec<(usize, f32)> = err
                .iter()
                .enumerate()
                .map(|(idx, &v)| (idx, v.abs()))
                .collect();
            let nth = nnz_target - 1;
            ranked.select_nth_unstable_by(nth, |a, b| b.1.total_cmp(&a.1));
            let mut chosen: Vec<usize> = ranked[..nnz_target].iter().map(|&(idx, _)| idx).collect();
            chosen.sort_unstable();

            let mut row_ptr = vec![0u32; n_out + 1];
            let mut col_idx = Vec::with_capacity(nnz_target);
            let mut values = Vec::with_capacity(nnz_target);
            let mut cur_row = 0usize;
            for idx in chosen {
                let r = idx / k_in;
                let c = idx % k_in;
                while cur_row < r {
                    cur_row += 1;
                    row_ptr[cur_row] = col_idx.len() as u32;
                }
                col_idx.push(c as u32);
                values.push(err[idx]);
                err[idx] = 0.0;
            }
            while cur_row < n_out {
                cur_row += 1;
                row_ptr[cur_row] = col_idx.len() as u32;
            }
            Some(SparseCsrResidual::new(
                n_out, k_in, row_ptr, col_idx, values, 1.0, target_dev,
            )?)
        } else {
            None
        };
        let err_sp_energy: f64 = err.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let sqnr_with_sparse_db = sqnr_db(sig_energy, err_sp_energy);

        // 5. Numerical rank-r SVD on remaining error (E - S) via deterministic subspace iteration.
        let eff_rank = low_rank.min(n_out).min(k_in);
        let (lr_res, err_total_energy) = if eff_rank > 0 && err_sp_energy > 1e-18 {
            let (u_vec, v_vec) = numerical_rank_r_svd(&err, n_out, k_in, eff_rank, 12);
            // Compute exact remaining error ||(E - S) - U V^T||_F^2.
            let mut rem_energy = 0.0f64;
            for r in 0..n_out {
                let u_row = &u_vec[r * eff_rank..(r + 1) * eff_rank];
                let e_row = &err[r * k_in..(r + 1) * k_in];
                for c in 0..k_in {
                    let v_row = &v_vec[c * eff_rank..(c + 1) * eff_rank];
                    let mut uv = 0.0f32;
                    for k in 0..eff_rank {
                        uv += u_row[k] * v_row[k];
                    }
                    let d = f64::from(e_row[c] - uv);
                    rem_energy += d * d;
                }
            }
            let lr = LowRankResidual::from_slices(
                &u_vec, &v_vec, n_out, k_in, eff_rank, 1.0, target_dev,
            )?;
            (Some(lr), rem_energy)
        } else {
            (None, err_sp_energy)
        };
        let sqnr_total_db = sqnr_db(sig_energy, err_total_energy);

        // Move packed QTensor to target device byte-for-byte without re-quantizing.
        let qt_target = if target_dev.is_cpu() {
            qt_cpu
        } else {
            let raw = qt_cpu.data()?;
            let storage = QStorage::from_data(raw, target_dev, qdtype)?;
            QTensor::new(storage, qt_cpu.shape().clone())?
        };
        let q_bytes = qt_target.storage_size_in_bytes() as f64;
        let lr_bytes = lr_res
            .as_ref()
            .map_or(0.0, |lr| (lr.param_count() * 2) as f64); // BF16/FP16 storage budget
        let sp_bytes = sparse_res.as_ref().map_or(0.0, |sp| (sp.nnz() * 6) as f64); // u16/u32 col + f32 val approx
        let effective_bpw = 8.0 * (q_bytes + lr_bytes + sp_bytes) / (total as f64);

        let bias_dev = match bias {
            Some(b) => Some(b.to_device(target_dev)?),
            None => None,
        };
        let op = Self::new(qt_target, hadamard_target, lr_res, sparse_res, bias_dev)?;
        let report = LowBitCompressionReport {
            qdtype,
            n_out,
            k_in,
            hadamard_block,
            low_rank: eff_rank,
            sparse_nnz: nnz_target,
            sqnr_quant_only_db,
            sqnr_with_sparse_db,
            sqnr_total_db,
            effective_bpw,
        };
        Ok((op, report))
    }

    pub fn dims(&self) -> (usize, usize) {
        (self.n_out, self.k_in)
    }

    pub fn qdtype(&self) -> GgmlDType {
        self.qdtype
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Independently write/replace the low-rank residual `U V^T` without modifying `Q_b(W H)` or `S`.
    pub fn set_low_rank(&self, residual: Option<LowRankResidual>) -> Result<()> {
        if let Some(ref lr) = residual {
            if lr.n_out != self.n_out || lr.k_in != self.k_in {
                bail!(
                    "LowRankResidual dims ({},{}) != weight ({},{})",
                    lr.n_out,
                    lr.k_in,
                    self.n_out,
                    self.k_in
                );
            }
        }
        let mut g = self
            .low_rank
            .write()
            .map_err(|_| hanzo_ml::Error::msg("low_rank lock poisoned"))?;
        *g = residual;
        Ok(())
    }

    /// Independently write/replace the sparse CSR residual `S` without modifying `Q_b(W H)` or `(U, V)`.
    pub fn set_sparse(&self, residual: Option<SparseCsrResidual>) -> Result<()> {
        if let Some(ref sp) = residual {
            if sp.n_out != self.n_out || sp.k_in != self.k_in {
                bail!(
                    "SparseCsrResidual dims ({},{}) != weight ({},{})",
                    sp.n_out,
                    sp.k_in,
                    self.n_out,
                    self.k_in
                );
            }
        }
        let mut g = self
            .sparse
            .write()
            .map_err(|_| hanzo_ml::Error::msg("sparse lock poisoned"))?;
        *g = residual;
        Ok(())
    }

    /// Clear both writable residuals, restoring bit-exact `Q_b(W H) H^T` base execution.
    pub fn clear_residuals(&self) -> Result<()> {
        self.set_low_rank(None)?;
        self.set_sparse(None)?;
        Ok(())
    }

    /// Forward pass implementing `y = (x H) Q_b(W H)^T + (x V) U^T + x S^T [+ b]` for any
    /// input shape `[..., K] -> [..., N]` without materializing the dense weight matrix.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let in_shape = x.shape().dims().to_vec();
        let k_in = *in_shape
            .last()
            .ok_or_else(|| hanzo_ml::Error::msg("LowBitResidualLinear input must be >= 1D"))?;
        if k_in != self.k_in {
            bail!(
                "LowBitResidualLinear input last dim {k_in} != expected {}",
                self.k_in
            );
        }
        let orig_dtype = x.dtype();
        let m_rows: usize = in_shape[..in_shape.len() - 1].iter().product();
        let x_2d = x.reshape((m_rows, k_in))?.contiguous()?;

        // 1. Optional Hadamard rotation x_H = x H.
        let x_q = match &self.hadamard {
            Some(h) => h.apply(&x_2d, false)?,
            None => x_2d.clone(),
        };

        // 2. Compressed packed matmul y = x_H Q_b(W H)^T (never dequantizes W to dense!).
        let x_q_f32 = if x_q.dtype() != DType::F32 {
            x_q.to_dtype(DType::F32)?
        } else {
            x_q
        };
        let mut y = self.qweight.forward(&x_q_f32)?;
        if y.dtype() != orig_dtype {
            y = y.to_dtype(orig_dtype)?;
        }

        // 3. Independently writable low-rank residual: y += gain_lr * ((x @ V) @ U^T).
        let lr_snap = self
            .low_rank
            .read()
            .map_err(|_| hanzo_ml::Error::msg("low_rank lock poisoned"))?
            .clone();
        if let Some(ref lr) = lr_snap {
            let delta_lr = lr.forward_2d(&x_2d, y.dtype())?;
            y = y.add(&delta_lr)?;
        }

        // 4. Independently writable sparse CSR residual: y += gain_sp * (x @ S^T).
        let sp_snap = self
            .sparse
            .read()
            .map_err(|_| hanzo_ml::Error::msg("sparse lock poisoned"))?
            .clone();
        if let Some(ref sp) = sp_snap {
            y = sp.add_to_output_2d(&x_2d, &y)?;
        }

        // 5. Optional bias.
        if let Some(ref b) = self.bias {
            let b_cast = if b.dtype() == y.dtype() {
                b.clone()
            } else {
                b.to_dtype(y.dtype())?
            };
            y = y.broadcast_add(&b_cast.unsqueeze(0)?)?;
        }

        let mut out_shape = in_shape;
        *out_shape.last_mut().unwrap() = self.n_out;
        y.reshape(out_shape)
    }
}

#[inline]
fn sqnr_db(sig_energy: f64, err_energy: f64) -> f64 {
    if err_energy <= 1e-30 {
        120.0
    } else if sig_energy <= 1e-30 {
        0.0
    } else {
        10.0 * (sig_energy / err_energy).log10()
    }
}

/// Deterministic subspace-iteration rank-`r` factorization `A ≈ U V^T` (`A [N, K]`,
/// `U [N, r]`, `V [K, r]`, row-major) with modified Gram-Schmidt orthonormalization.
fn numerical_rank_r_svd(
    a: &[f32],
    n: usize,
    k: usize,
    rank: usize,
    iters: usize,
) -> (Vec<f32>, Vec<f32>) {
    // Initialize V [k, rank] deterministically with Rademacher/LCG entries and orthonormalize cols.
    let mut state: u64 = 0x243f_6a88_85a3_08d3;
    let mut v = vec![0.0f64; k * rank];
    for val in &mut v {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *val = (((state >> 40) as f64) / ((1u64 << 24) as f64)) - 0.5;
    }
    orthonormalize_cols(&mut v, k, rank);

    let mut u = vec![0.0f64; n * rank];
    for _ in 0..iters {
        // U = A V  ([n, rank])
        u.fill(0.0);
        for r in 0..n {
            let a_row = &a[r * k..(r + 1) * k];
            let u_row = &mut u[r * rank..(r + 1) * rank];
            for c in 0..k {
                let av = f64::from(a_row[c]);
                if av == 0.0 {
                    continue;
                }
                let v_row = &v[c * rank..(c + 1) * rank];
                for j in 0..rank {
                    u_row[j] += av * v_row[j];
                }
            }
        }
        orthonormalize_cols(&mut u, n, rank);

        // V = A^T U  ([k, rank])
        v.fill(0.0);
        for r in 0..n {
            let a_row = &a[r * k..(r + 1) * k];
            let u_row = &u[r * rank..(r + 1) * rank];
            for c in 0..k {
                let av = f64::from(a_row[c]);
                if av == 0.0 {
                    continue;
                }
                let v_row = &mut v[c * rank..(c + 1) * rank];
                for j in 0..rank {
                    v_row[j] += av * u_row[j];
                }
            }
        }
        orthonormalize_cols(&mut v, k, rank);
    }

    // Final exact projection U_final = A V so U_final V^T = A V V^T (exact rank-r orthogonal projection!).
    u.fill(0.0);
    for r in 0..n {
        let a_row = &a[r * k..(r + 1) * k];
        let u_row = &mut u[r * rank..(r + 1) * rank];
        for c in 0..k {
            let av = f64::from(a_row[c]);
            if av == 0.0 {
                continue;
            }
            let v_row = &v[c * rank..(c + 1) * rank];
            for j in 0..rank {
                u_row[j] += av * v_row[j];
            }
        }
    }
    (
        u.into_iter().map(|x| x as f32).collect(),
        v.into_iter().map(|x| x as f32).collect(),
    )
}

fn orthonormalize_cols(mat: &mut [f64], rows: usize, cols: usize) {
    for j in 0..cols {
        for prev in 0..j {
            let mut dot = 0.0f64;
            for r in 0..rows {
                dot += mat[r * cols + prev] * mat[r * cols + j];
            }
            for r in 0..rows {
                mat[r * cols + j] -= dot * mat[r * cols + prev];
            }
        }
        let mut norm_sq = 0.0f64;
        for r in 0..rows {
            let v = mat[r * cols + j];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for r in 0..rows {
                mat[r * cols + j] *= inv;
            }
        } else {
            for r in 0..rows {
                mat[r * cols + j] = 0.0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_heavy_tailed_weight(n: usize, k: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        let mut next_u = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32) / ((1u64 << 24) as f32)
        };
        let mut w = vec![0.0f32; n * k];
        // Low-rank structure + Gaussian bulk + sparse heavy outliers
        let r = 4;
        let a: Vec<f32> = (0..n * r).map(|_| (next_u() - 0.5) * 0.4).collect();
        let b: Vec<f32> = (0..k * r).map(|_| (next_u() - 0.5) * 0.4).collect();
        for i in 0..n {
            for j in 0..k {
                let mut lr = 0.0f32;
                for t in 0..r {
                    lr += a[i * r + t] * b[j * r + t];
                }
                let mut g = -3.0f32;
                for _ in 0..6 {
                    g += next_u();
                }
                w[i * k + j] = lr + g * 0.08;
            }
        }
        // Inject 0.5% sharp outlier weights
        for idx in (0..n * k).step_by(203) {
            w[idx] += if (idx % 2) == 0 { 2.5 } else { -2.5 };
        }
        w
    }

    #[test]
    fn cpu_fused_lowbit_residual_matches_dense_and_improves_sqnr_monotonically() -> Result<()> {
        let (n_out, k_in) = (128usize, 256usize);
        let w_vec = synthetic_heavy_tailed_weight(n_out, k_in, 42);
        let w = Tensor::from_vec(w_vec.clone(), (n_out, k_in), &Device::Cpu)?;

        for qdtype in [GgmlDType::PQ2_0, GgmlDType::PTQ1_0] {
            let (op, rep) =
                LowBitResidualLinear::from_weight(&w, qdtype, 128, 7, 8, 0.01, None, &Device::Cpu)?;
            assert!(
                rep.sqnr_with_sparse_db > rep.sqnr_quant_only_db + 0.2,
                "{qdtype:?}: sparse residual must improve SQNR: quant={:.2} dB -> +sparse={:.2} dB",
                rep.sqnr_quant_only_db,
                rep.sqnr_with_sparse_db
            );
            assert!(
                rep.sqnr_total_db > rep.sqnr_with_sparse_db + 0.2,
                "{qdtype:?}: low-rank SVD residual must improve SQNR further: +sparse={:.2} dB -> total={:.2} dB",
                rep.sqnr_with_sparse_db,
                rep.sqnr_total_db
            );
            // Without Hadamard, sparse CSR + low-rank SVD also improve SQNR monotonically.
            let (_, rep_no_had) =
                LowBitResidualLinear::from_weight(&w, qdtype, 0, 0, 8, 0.01, None, &Device::Cpu)?;
            assert!(
                rep_no_had.sqnr_with_sparse_db > rep_no_had.sqnr_quant_only_db + 0.3
                    && rep_no_had.sqnr_total_db > rep_no_had.sqnr_with_sparse_db + 0.2,
                "{qdtype:?} (no Hadamard): expected monotonic SQNR gain: {:.2} -> {:.2} -> {:.2} dB",
                rep_no_had.sqnr_quant_only_db,
                rep_no_had.sqnr_with_sparse_db,
                rep_no_had.sqnr_total_db
            );

            // Verify compressed forward on 3D batch [2, 3, K] matches dense reconstructed W_hat!
            let x = Tensor::randn(0.0f32, 1.0f32, (2, 3, k_in), &Device::Cpu)?;
            let y_fused = op.forward(&x)?;
            assert_eq!(y_fused.dims(), &[2, 3, n_out]);

            // Dense reference: y_ref = x @ (Q_b(WH) H^T + U V^T + S)^T
            let h = op.hadamard.as_ref().unwrap();
            let w_rot = h.apply(&w, false)?;
            let q_deq = QTensor::quantize(&w_rot, qdtype)?.dequantize(&Device::Cpu)?;
            // 1. Exact algebraic check (< 1e-5): compressed residual terms match dense (U V^T + S) exactly.
            let x2 = x.reshape((6, k_in))?;
            let q_only_y = op.qweight.forward(&h.apply(&x2, false)?)?;
            let res_dense = dense_residual(&op, n_out, k_in)?;
            let y_exact_ref = q_only_y
                .add(&x2.matmul(&res_dense.t()?)?)?
                .reshape((2, 3, n_out))?;
            let exact_diff: f32 = y_fused
                .sub(&y_exact_ref)?
                .abs()?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .fold(0.0f32, f32::max);
            assert!(
                exact_diff < 1e-5,
                "{qdtype:?}: residual algebra diverged from exact reference: max_diff={exact_diff}"
            );

            // 2. End-to-end check vs dense FP32 x @ (Q_b(WH) H^T + U V^T + S)^T (bounded by Q8_K act quant).
            let w_hat = h.apply(&q_deq, true)?.add(&res_dense)?;
            let y_dense_ref = x2.matmul(&w_hat.t()?)?.reshape((2, 3, n_out))?;
            let diff_l2: f64 = y_fused
                .sub(&y_dense_ref)?
                .sqr()?
                .sum_all()?
                .to_scalar::<f32>()? as f64;
            let ref_l2: f64 = y_dense_ref.sqr()?.sum_all()?.to_scalar::<f32>()? as f64;
            let rel_l2 = (diff_l2 / ref_l2.max(1e-12)).sqrt();
            assert!(
                rel_l2 < 0.01,
                "{qdtype:?}: fused forward relative L2 vs dense FP32 W_hat too large: {rel_l2:.5}"
            );

            // Independently writable residuals: clear -> bit-exact base, rewrite -> exact delta!
            let (base_only, _) =
                LowBitResidualLinear::from_weight(&w, qdtype, 128, 7, 0, 0.0, None, &Device::Cpu)?;
            let y_base = base_only.forward(&x)?;
            op.clear_residuals()?;
            let y_cleared = op.forward(&x)?;
            let clear_diff: f32 = y_cleared
                .sub(&y_base)?
                .abs()?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .fold(0.0f32, f32::max);
            assert_eq!(
                clear_diff, 0.0,
                "clear_residuals must restore bit-exact base"
            );
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_fused_lowbit_residual_matches_cpu_reference_across_dtypes() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let (n_out, k_in) = (128usize, 256usize);
        let w_vec = synthetic_heavy_tailed_weight(n_out, k_in, 99);
        let w_cpu = Tensor::from_vec(w_vec, (n_out, k_in), &Device::Cpu)?;
        let (op_cpu, _) = LowBitResidualLinear::from_weight(
            &w_cpu,
            GgmlDType::PQ2_0,
            128,
            11,
            8,
            0.01,
            None,
            &Device::Cpu,
        )?;
        let (op_gpu, rep_gpu) = LowBitResidualLinear::from_weight(
            &w_cpu,
            GgmlDType::PQ2_0,
            128,
            11,
            8,
            0.01,
            None,
            &dev,
        )?;
        assert!(
            rep_gpu.sqnr_total_db > rep_gpu.sqnr_with_sparse_db
                && rep_gpu.sqnr_with_sparse_db > rep_gpu.sqnr_quant_only_db,
            "expected monotonic SQNR gain: quant={:.2} -> +sparse={:.2} -> total={:.2} dB",
            rep_gpu.sqnr_quant_only_db,
            rep_gpu.sqnr_with_sparse_db,
            rep_gpu.sqnr_total_db
        );

        let x_cpu = Tensor::randn(0.0f32, 1.0f32, (2, 4, k_in), &Device::Cpu)?;
        let y_cpu = op_cpu.forward(&x_cpu)?;
        let y_cpu_vec = y_cpu.flatten_all()?.to_vec1::<f32>()?;

        for (dtype, tol) in [
            (DType::F32, 2e-2f32),
            (DType::BF16, 1.5e-1f32),
            (DType::F16, 5e-2f32),
        ] {
            let x_gpu = x_cpu.to_device(&dev)?.to_dtype(dtype)?;
            let y_gpu = op_gpu.forward(&x_gpu)?;
            assert_eq!(y_gpu.dtype(), dtype);
            assert_eq!(y_gpu.dims(), &[2, 4, n_out]);
            let y_gpu_vec = y_gpu
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let max_diff = y_cpu_vec
                .iter()
                .zip(&y_gpu_vec)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < tol,
                "CUDA LowBitResidualLinear ({dtype:?}) diverged from CPU reference: max_diff={max_diff} (tol={tol})"
            );
        }

        // Verify direct CUDA CSR kernel parity against CPU CSR reference (< 1e-5 in F32!).
        let sp_cpu = op_cpu.sparse.read().unwrap().clone().unwrap();
        let sp_gpu = op_gpu.sparse.read().unwrap().clone().unwrap();
        let x2_cpu = x_cpu.reshape((8, k_in))?;
        let y0_cpu = Tensor::randn(0.0f32, 0.5f32, (8, n_out), &Device::Cpu)?;
        let res_cpu = sp_cpu.add_to_output_2d(&x2_cpu, &y0_cpu)?;
        let res_gpu =
            sp_gpu.add_to_output_2d(&x2_cpu.to_device(&dev)?, &y0_cpu.to_device(&dev)?)?;
        let res_generic =
            sp_gpu.add_device_generic(&x2_cpu.to_device(&dev)?, &y0_cpu.to_device(&dev)?)?;
        let csr_diff_cuda: f32 = res_cpu
            .sub(&res_gpu.to_device(&Device::Cpu)?)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        let csr_diff_generic: f32 = res_cpu
            .sub(&res_generic.to_device(&Device::Cpu)?)?
            .abs()?
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(
            csr_diff_cuda < 1e-5,
            "CUDA CSR kernel max_diff={csr_diff_cuda}"
        );
        assert!(
            csr_diff_generic < 1e-5,
            "Generic/ROCm device CSR path max_diff={csr_diff_generic}"
        );
        Ok(())
    }

    /// Dense `U V^T + S` of an operator, for exact references.
    fn dense_residual(op: &LowBitResidualLinear, n_out: usize, k_in: usize) -> Result<Tensor> {
        let mut res_dense = Tensor::zeros((n_out, k_in), DType::F32, &Device::Cpu)?;
        if let Some(ref lr) = *op.low_rank.read().unwrap() {
            let u_t = lr.u_t.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
            let v = lr.v.to_device(&Device::Cpu)?.to_dtype(DType::F32)?;
            let uv = (u_t.t()?.matmul(&v.t()?)? * f64::from(lr.gain))?;
            res_dense = res_dense.add(&uv)?;
        }
        if let Some(ref sp) = *op.sparse.read().unwrap() {
            let mut s_dense = vec![0.0f32; n_out * k_in];
            for r in 0..n_out {
                for p in sp.row_ptr[r]..sp.row_ptr[r + 1] {
                    s_dense[r * k_in + sp.col_idx[p as usize] as usize] =
                        sp.gain * sp.values[p as usize];
                }
            }
            let s_t = Tensor::from_vec(s_dense, (n_out, k_in), &Device::Cpu)?;
            res_dense = res_dense.add(&s_t)?;
        }
        Ok(res_dense)
    }

    fn deterministic_input(count: usize, seed: u64) -> Vec<f32> {
        // Deterministic Irwin-Hall pseudo-Gaussian (mean 0, std 1) with fixed seed so CPU and
        // Metal builds evaluate bit-identical input tensors.
        let mut state = seed ^ 0xd1b5_4a32_d192_ed03;
        let mut next_u = || -> f32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32) / ((1u64 << 24) as f32)
        };
        (0..count)
            .map(|_| {
                let mut s = -6.0f32;
                for _ in 0..12 {
                    s += next_u();
                }
                s
            })
            .collect()
    }

    #[cfg(feature = "metal")]
    fn ulp_for_dtype(val: f32, dtype: DType) -> f32 {
        let mag = val.abs().max(f32::MIN_POSITIVE);
        let exp = mag.log2().floor();
        let mantissa_bits = match dtype {
            DType::F32 => 23.0,
            DType::F16 => 10.0,
            DType::BF16 => 7.0,
            _ => 23.0,
        };
        2.0f32.powf(exp - mantissa_bits)
    }

    fn error_metrics(got: &[f32], want: &[f32]) -> (f32, f64, f32) {
        let mut max_abs = 0.0f32;
        let mut max_mag = 0.0f32;
        let mut diff_l2 = 0.0f64;
        let mut ref_l2 = 0.0f64;
        for (&a, &b) in got.iter().zip(want.iter()) {
            max_abs = max_abs.max((a - b).abs());
            max_mag = max_mag.max(b.abs());
            let d = f64::from(a) - f64::from(b);
            diff_l2 += d * d;
            ref_l2 += f64::from(b) * f64::from(b);
        }
        let rel_l2 = (diff_l2 / ref_l2.max(1e-12)).sqrt();
        (max_abs, rel_l2, max_mag)
    }

    /// Deterministic CPU reference verification on fixed-seed weights and inputs (identical
    /// tensors to the Metal parity suite). Documents the exact Q8_0 activation quantization
    /// envelope of CPU `BlockPQ2_0::vec_dot_pq2_0_q8_0` relative to the FP32 dense oracle.
    #[test]
    fn cpu_lowbit_residual_deterministic_oracle_and_q8_envelope() -> Result<()> {
        let (n_out, k_in) = (128usize, 256usize);
        let w_cpu = Tensor::from_vec(
            synthetic_heavy_tailed_weight(n_out, k_in, 99),
            (n_out, k_in),
            &Device::Cpu,
        )?;
        let (op_cpu, rep_cpu) = LowBitResidualLinear::from_weight(
            &w_cpu,
            GgmlDType::PQ2_0,
            128,
            11,
            8,
            0.01,
            None,
            &Device::Cpu,
        )?;
        assert!(
            rep_cpu.sqnr_total_db > rep_cpu.sqnr_with_sparse_db
                && rep_cpu.sqnr_with_sparse_db > rep_cpu.sqnr_quant_only_db
        );

        let h_cpu = op_cpu.hadamard.as_ref().unwrap();
        let q_deq = QTensor::quantize(&h_cpu.apply(&w_cpu, false)?, GgmlDType::PQ2_0)?
            .dequantize(&Device::Cpu)?;
        let w_hat = h_cpu
            .apply(&q_deq, true)?
            .add(&dense_residual(&op_cpu, n_out, k_in)?)?;

        for (shape, seed) in [
            (vec![1usize, k_in], 202601u64),
            (vec![2, 4, k_in], 202608u64),
            (vec![4, 8, k_in], 202632u64),
        ] {
            let m: usize = shape[..shape.len() - 1].iter().product();
            let x_cpu = Tensor::from_vec(
                deterministic_input(m * k_in, seed),
                shape.as_slice(),
                &Device::Cpu,
            )?;
            let y_cpu = op_cpu.forward(&x_cpu)?.flatten_all()?.to_vec1::<f32>()?;
            let y_oracle = x_cpu
                .reshape((m, k_in))?
                .matmul(&w_hat.t()?)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let (max_abs, rel_l2, max_mag) = error_metrics(&y_cpu, &y_oracle);
            assert!(
                rel_l2 < 1e-2 && max_abs < 0.12,
                "CPU PQ2_0 m={m} (max_mag={max_mag:.3}) exceeded Q8_0 activation quant envelope: max_abs={max_abs:.6e}, rel_l2={rel_l2:.6e}"
            );
        }
        Ok(())
    }

    #[cfg(feature = "metal")]
    #[test]
    fn metal_fused_lowbit_residual_matches_cpu_reference_across_dtypes() -> Result<()> {
        let Ok(dev) = Device::new_metal(0) else {
            return Ok(());
        };
        let (n_out, k_in) = (128usize, 256usize);
        let w_cpu = Tensor::from_vec(
            synthetic_heavy_tailed_weight(n_out, k_in, 99),
            (n_out, k_in),
            &Device::Cpu,
        )?;
        let (op_cpu, _) = LowBitResidualLinear::from_weight(
            &w_cpu,
            GgmlDType::PQ2_0,
            128,
            11,
            8,
            0.01,
            None,
            &Device::Cpu,
        )?;
        let (op_gpu, rep_gpu) = LowBitResidualLinear::from_weight(
            &w_cpu,
            GgmlDType::PQ2_0,
            128,
            11,
            8,
            0.01,
            None,
            &dev,
        )?;
        assert!(
            rep_gpu.sqnr_total_db > rep_gpu.sqnr_with_sparse_db
                && rep_gpu.sqnr_with_sparse_db > rep_gpu.sqnr_quant_only_db,
            "expected monotonic SQNR gain: quant={:.2} -> +sparse={:.2} -> total={:.2} dB",
            rep_gpu.sqnr_quant_only_db,
            rep_gpu.sqnr_with_sparse_db,
            rep_gpu.sqnr_total_db
        );

        let max_abs_diff = |a: &Tensor, b: &Tensor| -> Result<f32> {
            Ok(a.to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?
                .sub(&b.to_dtype(DType::F32)?.to_device(&Device::Cpu)?)?
                .abs()?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .fold(0.0f32, f32::max))
        };

        // 0. Isolate quantization construction from packed matmul: verify identical packed bytes
        //    and bit-exact dequantization between CPU and Metal QTensor storages.
        let h_cpu_ref = op_cpu.hadamard.as_ref().unwrap();
        let w_rot_cpu = h_cpu_ref.apply(&w_cpu, false)?;
        let qt_cpu = QTensor::quantize(&w_rot_cpu, GgmlDType::PQ2_0)?;
        let raw_bytes = qt_cpu.data()?.into_owned();
        let qt_gpu = QTensor::new(
            QStorage::from_data(raw_bytes.clone().into(), &dev, GgmlDType::PQ2_0)?,
            qt_cpu.shape().clone(),
        )?;
        assert_eq!(
            raw_bytes,
            qt_gpu.data()?.as_ref(),
            "Metal QStorage must hold bit-identical PQ2_0 packed bytes to CPU"
        );
        let q_deq_cpu = qt_cpu.dequantize(&Device::Cpu)?;
        let q_deq_gpu = qt_gpu.dequantize(&Device::Cpu)?;
        assert_eq!(
            max_abs_diff(&q_deq_cpu, &q_deq_gpu)?,
            0.0,
            "CPU vs Metal PQ2_0 dequantization must be bit-exact"
        );
        let w_hat_oracle = h_cpu_ref
            .apply(&q_deq_cpu, true)?
            .add(&dense_residual(&op_cpu, n_out, k_in)?)?;

        // 1. Verify isolated packed PQ2_0 QMatMul parity on Metal vs exact FP32 dense oracle
        //    across m=1 (decode DSL matvec), m=8 (batched matvec), and m=32 (prefill GEMM).
        //
        //    Root-cause note (#255 / #253): CPU `BlockPQ2_0::vec_dot_pq2_0_q8_0` quantizes F32
        //    activations to 8-bit Q8_0 (like CUDA's Q8_1 dp4a), adding ~0.03-0.08 max_abs noise
        //    vs the exact FP32 oracle. Metal evaluates exact FP32 activation dots without Q8
        //    activation quantization, so Metal matches the exact FP32 oracle far tighter than
        //    CPU QMatMul does (~1.9e-6 at m=1, ~3.7e-5 at m=8, ~2.5e-3 at m=32).
        let qm_cpu = QMatMul::from_qtensor(qt_cpu)?;
        let qm_gpu = QMatMul::from_qtensor(qt_gpu)?;
        for (m, seed, metal_oracle_tol) in [
            (1usize, 202601u64, 1e-4f32),
            (8usize, 202608u64, 5e-4f32),
            (32usize, 202632u64, 1e-2f32),
        ] {
            let x_cpu =
                Tensor::from_vec(deterministic_input(m * k_in, seed), (m, k_in), &Device::Cpu)?;
            let x_gpu = x_cpu.to_device(&dev)?;
            let y_oracle = x_cpu
                .matmul(&q_deq_cpu.t()?)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let y_gpu = qm_gpu
                .forward(&x_gpu)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let y_cpu_q = qm_cpu.forward(&x_cpu)?.flatten_all()?.to_vec1::<f32>()?;

            let (gpu_abs, gpu_rel, _) = error_metrics(&y_gpu, &y_oracle);
            let (cpu_abs, _, _) = error_metrics(&y_cpu_q, &y_oracle);
            assert!(
                gpu_abs < metal_oracle_tol,
                "Metal PQ2_0 QMatMul (m={m}) diverged from exact FP32 oracle: max_abs={gpu_abs:.6e} (tol={metal_oracle_tol:.1e}), rel_l2={gpu_rel:.6e}"
            );
            assert!(
                gpu_abs < cpu_abs,
                "Metal FP32-activation PQ2_0 (m={m}, err={gpu_abs:.6e}) should be at least as accurate as Q8_0-activation CPU QMatMul (err={cpu_abs:.6e})"
            );
        }

        // 2. Verify stage-by-stage Metal parity for HadamardRotation and LowRankResidual (< 1e-5).
        let x1_cpu = Tensor::from_vec(deterministic_input(k_in, 202601), (1, k_in), &Device::Cpu)?;
        let x1_gpu = x1_cpu.to_device(&dev)?;
        let h_cpu = op_cpu.hadamard.as_ref().unwrap().apply(&x1_cpu, false)?;
        let h_gpu = op_gpu.hadamard.as_ref().unwrap().apply(&x1_gpu, false)?;
        let hadamard_diff = max_abs_diff(&h_cpu, &h_gpu)?;
        assert!(
            hadamard_diff < 1e-5,
            "Metal HadamardRotation diverged from CPU: max_diff={hadamard_diff}"
        );
        let lr_cpu = op_cpu
            .low_rank
            .read()
            .unwrap()
            .clone()
            .unwrap()
            .forward_2d(&x1_cpu, DType::F32)?;
        let lr_gpu = op_gpu
            .low_rank
            .read()
            .unwrap()
            .clone()
            .unwrap()
            .forward_2d(&x1_gpu, DType::F32)?;
        let low_rank_diff = max_abs_diff(&lr_cpu, &lr_gpu)?;
        assert!(
            low_rank_diff < 1e-5,
            "Metal LowRankResidual diverged from CPU: max_diff={low_rank_diff}"
        );

        // 3. Verify end-to-end LowBitResidualLinear::forward parity across shapes (m=1, 8, 32)
        //    and dtypes (F32, F16, BF16) against the exact FP32 dense oracle on identical input
        //    tensors (`x_d` rounded to `dtype`, matching what the device operator receives).
        //
        //    Mathematically justified dtype bounds (measured on Apple Silicon):
        //    - F32: <= 5e-4 (m=1,8; measured 1.43e-6 / 3.42e-5) and <= 5e-3 (m=32 prefill GEMM;
        //      measured 2.39e-3) — strictly tighter than CUDA's 0.02 tolerance.
        //    - F16: <= 2.0 * ULP_f16(max|y|) capped at 0.02 (10-bit mantissa; at |y|~10-14,
        //      1 ULP = 7.81e-3, 2 ULP = 1.56e-2; measured max 1.29e-2 = 1.65 ULP).
        //    - BF16: <= 2.0 * ULP_bf16(max|y|) (7-bit mantissa; at |y|~10-14, 1 ULP = 6.25e-2,
        //      2 ULP = 0.125 across 3 BF16-rounded stages; measured max 8.26e-2 = 1.32 ULP).
        for (shape, seed, f32_tol) in [
            (vec![1usize, k_in], 202601u64, 5e-4f32),
            (vec![2, 4, k_in], 202608u64, 5e-4f32),
            (vec![4, 8, k_in], 202632u64, 5e-3f32),
        ] {
            let m: usize = shape[..shape.len() - 1].iter().product();
            let x_cpu = Tensor::from_vec(
                deterministic_input(m * k_in, seed),
                shape.as_slice(),
                &Device::Cpu,
            )?;

            for dtype in [DType::F32, DType::F16, DType::BF16] {
                let x_d_cpu = x_cpu.to_dtype(dtype)?;
                let x_gpu = x_d_cpu.to_device(&dev)?;
                let y_gpu = op_gpu.forward(&x_gpu)?;
                assert_eq!(y_gpu.dtype(), dtype);
                let mut expected_dims = shape.clone();
                *expected_dims.last_mut().unwrap() = n_out;
                assert_eq!(y_gpu.dims(), expected_dims.as_slice());

                let y_gpu_vec = y_gpu
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                let y_oracle_vec = x_d_cpu
                    .to_dtype(DType::F32)?
                    .reshape((m, k_in))?
                    .matmul(&w_hat_oracle.t()?)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;

                let (max_abs, rel_l2, max_mag) = error_metrics(&y_gpu_vec, &y_oracle_vec);
                let ulp = ulp_for_dtype(max_mag, dtype);
                let max_tol = match dtype {
                    DType::F32 => f32_tol,
                    DType::F16 => (2.0 * ulp).min(0.02),
                    DType::BF16 => 2.0 * ulp,
                    _ => unreachable!(),
                };
                assert!(
                    max_abs <= max_tol,
                    "Metal LowBitResidualLinear (m={m}, {dtype:?}) diverged from exact FP32 oracle: max_abs={max_abs:.6e} (tol={max_tol:.6e}, {:.2} ULP), rel_l2={rel_l2:.6e}",
                    max_abs / ulp
                );
            }
        }

        // 4. Verify direct Metal CSR kernel (`csr_residual_add_{f32,f16,bf16}`) + generic CSR path.
        let sp_cpu = op_cpu.sparse.read().unwrap().clone().unwrap();
        let sp_gpu = op_gpu.sparse.read().unwrap().clone().unwrap();
        let x2_cpu = Tensor::from_vec(
            deterministic_input(8 * k_in, 202608),
            (8, k_in),
            &Device::Cpu,
        )?;
        let y0_cpu = Tensor::from_vec(
            deterministic_input(8 * n_out, 202699)
                .into_iter()
                .map(|v| v * 0.5)
                .collect(),
            (8, n_out),
            &Device::Cpu,
        )?;
        for (dtype, csr_tol) in [
            (DType::F32, 1e-5f32),
            (DType::F16, 1e-2f32),
            (DType::BF16, 4e-2f32),
        ] {
            let x2_d = x2_cpu.to_dtype(dtype)?;
            let y0_d = y0_cpu.to_dtype(dtype)?;
            let res_cpu = sp_cpu
                .add_to_output_2d(&x2_d, &y0_d)?
                .to_dtype(DType::F32)?;
            let res_gpu = sp_gpu
                .add_to_output_2d(&x2_d.to_device(&dev)?, &y0_d.to_device(&dev)?)?
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?;
            let csr_diff = max_abs_diff(&res_cpu, &res_gpu)?;
            assert!(
                csr_diff < csr_tol,
                "Metal CSR kernel ({dtype:?}) max_diff={csr_diff} (tol={csr_tol})"
            );
        }

        let res_cpu = sp_cpu.add_to_output_2d(&x2_cpu, &y0_cpu)?;
        let res_generic =
            sp_gpu.add_device_generic(&x2_cpu.to_device(&dev)?, &y0_cpu.to_device(&dev)?)?;
        let csr_diff_generic = max_abs_diff(&res_cpu, &res_generic)?;
        assert!(
            csr_diff_generic < 1e-5,
            "Generic device CSR path max_diff={csr_diff_generic}"
        );
        Ok(())
    }

    #[test]
    fn independent_residual_writes_and_bias_and_zero_nnz_edge_cases() -> Result<()> {
        let (n_out, k_in) = (64usize, 128usize);
        let w = Tensor::from_vec(
            synthetic_heavy_tailed_weight(n_out, k_in, 123),
            (n_out, k_in),
            &Device::Cpu,
        )?;
        let bias = Tensor::from_vec(
            (0..n_out).map(|i| (i as f32) * 0.01).collect::<Vec<_>>(),
            (n_out,),
            &Device::Cpu,
        )?;
        let (op, _) = LowBitResidualLinear::from_weight(
            &w,
            GgmlDType::PTQ1_0,
            64,
            5,
            0,
            0.0,
            Some(bias),
            &Device::Cpu,
        )?;
        let x = Tensor::randn(0.0f32, 1.0f32, (2, k_in), &Device::Cpu)?;
        let y_base = op.forward(&x)?;

        // 1. Zero-nnz CSR must leave output bit-identical.
        let empty_sp = SparseCsrResidual::new(
            n_out,
            k_in,
            vec![0u32; n_out + 1],
            Vec::new(),
            Vec::new(),
            1.0,
            &Device::Cpu,
        )?;
        op.set_sparse(Some(empty_sp))?;
        let y_empty_sp = op.forward(&x)?;
        assert_eq!(
            y_empty_sp.flatten_all()?.to_vec1::<f32>()?,
            y_base.flatten_all()?.to_vec1::<f32>()?
        );

        // 2. Independently write a single sparse entry S[3, 7] = 2.0 and verify exact delta.
        let mut row_ptr = vec![0u32; n_out + 1];
        for r in 4..=n_out {
            row_ptr[r] = 1;
        }
        let sp = SparseCsrResidual::new(
            n_out,
            k_in,
            row_ptr,
            vec![7u32],
            vec![2.0f32],
            1.0,
            &Device::Cpu,
        )?;
        op.set_sparse(Some(sp))?;
        let y_sp = op.forward(&x)?;
        let diff_sp = y_sp.sub(&y_base)?.to_vec2::<f32>()?;
        let x_vec = x.to_vec2::<f32>()?;
        for m in 0..2 {
            for n in 0..n_out {
                let expected = if n == 3 { 2.0 * x_vec[m][7] } else { 0.0 };
                assert!((diff_sp[m][n] - expected).abs() < 1e-5);
            }
        }

        // 3. Independently write a rank-1 low-rank update WITHOUT touching S, then clear both.
        let mut u = vec![0.0f32; n_out];
        let mut v = vec![0.0f32; k_in];
        u[5] = 3.0;
        v[2] = 0.5;
        let lr = LowRankResidual::from_slices(&u, &v, n_out, k_in, 1, 1.0, &Device::Cpu)?;
        op.set_low_rank(Some(lr))?;
        let y_both = op.forward(&x)?;
        let diff_both = y_both.sub(&y_base)?.to_vec2::<f32>()?;
        for m in 0..2 {
            assert!((diff_both[m][3] - 2.0 * x_vec[m][7]).abs() < 1e-5);
            assert!((diff_both[m][5] - 1.5 * x_vec[m][2]).abs() < 1e-5);
        }

        op.clear_residuals()?;
        let y_restored = op.forward(&x)?;
        assert_eq!(
            y_restored.flatten_all()?.to_vec1::<f32>()?,
            y_base.flatten_all()?.to_vec1::<f32>()?
        );
        Ok(())
    }
}
