use std::{
    borrow::Cow,
    collections::HashSet,
    sync::{atomic::AtomicUsize, Arc, Mutex, OnceLock},
};

use hanzo_ml::{DType, Device, Result, Tensor};
use hanzo_nn::Linear;

#[cfg(all(feature = "cuda", has_nvfp4_cutlass_kernels))]
pub mod cutlass;
#[cfg(feature = "cuda")]
pub(crate) mod ffi;
pub mod ops;

#[cfg(feature = "cuda")]
use crate::dispatch::{
    gpu_caps, log_audit_once, select_plan, CompiledKernelSet, DispatchOverrides, GemmShape,
    KernelPlan, QuantOp,
};
use crate::{
    utils::{serialize_tensor, UQFF_VERSION},
    IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde, QuantizedSerdeType,
    ShardedVarBuilder, UnquantLinear,
};

pub use ops::{nvfp4_dequantize, FP4_E2M1_LUT, NVFP4_BLOCK_SIZE};

/// A packed row is read by the kernel two blocks at a time, one uint4 per load.
#[cfg(feature = "cuda")]
const KERNEL_K_GRANULE: usize = NVFP4_BLOCK_SIZE * 2;

#[derive(Debug)]
enum Weight {
    Dense(Tensor),
    /// A stacked expert bank: E2M1 [E, N, K/2], E4M3 block scales [E, N, K/16] in linear
    /// layout, `global` the experts' FP32 `weight_scale_2` [E], and `alpha` = input_scale x
    /// weight_scale_2 [E]. Activations quantize with `gs` = 1 / input_scale (the largest over
    /// the experts) and multiply in the scaled domain (W4A4).
    Stacked {
        q: Tensor,
        scale: Tensor,
        global: Tensor,
        alpha: Tensor,
        gs: f32,
        dtype: DType,
    },
    /// E2M1 [N, K/2] with fp8 e4m3 per-16 block scales [N, K/16] and the checkpoint's
    /// global FP32 multiplier. `dtype` is what activations run in, not what `q` holds.
    #[cfg(feature = "cuda")]
    Packed {
        q: Tensor,
        scale: Tensor,
        global: f32,
        dtype: DType,
        /// The checkpoint's activation `input_scale`: when present the layer is W4A4 at every M,
        /// quantizing activations as the server does.
        input_scale: Option<f32>,
        /// Pre-uploaded `[1]` F32 device tensor holding `input_scale * global` for the W4A4
        /// non-CUTLASS fallback (eliminates a synchronous HtoD copy on every decode step).
        w4a4_alpha: Option<Tensor>,
        /// Present when the device and the checkpoint both allow FP4 activations.
        #[cfg(has_nvfp4_cutlass_kernels)]
        blockscaled: Option<cutlass::Weights>,
    },
}

/// Checkpoint tensor naming & global-scale convention for NVFP4 weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Nvfp4Layout {
    /// NVIDIA ModelOpt: `weight` (U8), `weight_scale` (F8E4M3), `weight_scale_2` (F32, direct
    /// multiplier `amax / (448 * 6)`), `input_scale` (F32, direct multiplier).
    ModelOpt,
    /// `compressed-tensors` (`nvfp4-pack-quantized`): `weight_packed` (U8), `weight_scale`
    /// (F8E4M3), `weight_global_scale` (F32, reciprocal `1.0 / weight_scale_2`),
    /// `input_global_scale` (F32, reciprocal `1.0 / input_scale`).
    CompressedTensors,
}

impl Nvfp4Layout {
    /// Detect layout from a linear projection VarBuilder.
    pub fn detect(vb: &ShardedVarBuilder) -> Self {
        if vb.contains_tensor("weight_packed") {
            Self::CompressedTensors
        } else {
            Self::ModelOpt
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::ModelOpt => "modelopt",
            Self::CompressedTensors => "compressed-tensors",
        }
    }

    pub fn weight_key(self) -> &'static str {
        match self {
            Self::ModelOpt => "weight",
            Self::CompressedTensors => "weight_packed",
        }
    }

    pub fn weight_global_key(self) -> &'static str {
        match self {
            Self::ModelOpt => "weight_scale_2",
            Self::CompressedTensors => "weight_global_scale",
        }
    }

    pub fn input_global_key(self) -> &'static str {
        match self {
            Self::ModelOpt => "input_scale",
            Self::CompressedTensors => "input_global_scale",
        }
    }
}

/// Read an F32 scalar stored as either 0-D `[]` (ModelOpt) or 1-D `[1]` (`compressed-tensors`).
fn read_f32_scalar(vb: &ShardedVarBuilder, name: &str) -> Result<f32> {
    let t = vb.get_unchecked_dtype(name, DType::F32)?;
    let vals = t.flatten_all()?.to_vec1::<f32>()?;
    if vals.len() != 1 {
        hanzo_ml::bail!(
            "{}.{name}: expected scalar or [1] F32 tensor, got {:?}",
            vb.prefix(),
            t.shape()
        );
    }
    Ok(vals[0])
}

/// Read a global scale and normalize it to ModelOpt's multiplicative convention (`weight_scale_2` /
/// `input_scale`). `compressed-tensors` stores the reciprocal `(448 * 6) / amax`, so we invert it.
fn read_global_multiplier(
    vb: &ShardedVarBuilder,
    layout: Nvfp4Layout,
    key: &str,
) -> Result<Option<f32>> {
    if !vb.contains_tensor(key) {
        return Ok(None);
    }
    let raw = read_f32_scalar(vb, key)?;
    match layout {
        Nvfp4Layout::ModelOpt => Ok(Some(raw)),
        Nvfp4Layout::CompressedTensors => {
            if !raw.is_finite() || raw <= 0.0 {
                hanzo_ml::bail!(
                    "{}.{key}: compressed-tensors global scale must be finite and > 0, got {raw}",
                    vb.prefix()
                );
            }
            Ok(Some(1.0 / raw))
        }
    }
}

fn log_nvfp4_backend_once(kind: &'static str, backend: &'static str, layout: Option<Nvfp4Layout>) {
    static SEEN: OnceLock<Mutex<HashSet<(&'static str, &'static str, &'static str)>>> =
        OnceLock::new();
    let layout_name = layout.map_or("unknown", Nvfp4Layout::name);
    let mut guard = SEEN
        .get_or_init(|| Mutex::new(HashSet::new()))
        .lock()
        .expect("nvfp4 backend log lock poisoned");
    if guard.insert((kind, backend, layout_name)) {
        if backend == "dequant_dense_fallback" {
            tracing::warn!(
                "NVFP4 {kind} backend: {backend} (layout={layout_name}) — weights dequantized to dense float; native packed NVFP4 kernel not active"
            );
        } else {
            tracing::info!("NVFP4 {kind} backend: {backend} (layout={layout_name})");
        }
    }
}

/// Minimal zero-dependency SHA-256 (FIPS 180-4) used to content-address GPU NVFP4 expert banks
/// across multi-model slots (e.g. `zen7`, `zen7-coder`, `zen7-cyber`) without adding crate deps.
#[derive(Debug)]
struct Sha256Mini {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256Mini {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(Self::K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                Self::compress(&mut self.state, &blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let blk: [u8; 64] = data[..64].try_into().unwrap();
            Self::compress(&mut self.state, &blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let pad = [0u8; 64];
            self.update(&pad[..64 - self.buf_len]);
        }
        let pad = [0u8; 56];
        self.update(&pad[..56 - self.buf_len]);
        self.update(&bit_len.to_be_bytes());
        let mut out = [0u8; 32];
        for (i, w) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }
}

#[derive(Clone, Hash, PartialEq, Eq)]
struct Nvfp4ExpertBankKey {
    device_key: String,
    dtype_tag: u8,
    experts: usize,
    n: usize,
    k: usize,
    digest: [u8; 32],
}

#[cfg(all(feature = "cuda", has_nvfp4_cutlass_kernels))]
fn fused_experts_registry(
) -> &'static crate::resident_registry::ResidentRegistry<Nvfp4ExpertBankKey, Nvfp4FusedExperts> {
    static REGISTRY: OnceLock<
        crate::resident_registry::ResidentRegistry<Nvfp4ExpertBankKey, Nvfp4FusedExperts>,
    > = OnceLock::new();
    REGISTRY.get_or_init(crate::resident_registry::ResidentRegistry::new)
}

fn stacked_experts_registry(
) -> &'static crate::resident_registry::ResidentRegistry<Nvfp4ExpertBankKey, NVFP4Layer> {
    static REGISTRY: OnceLock<
        crate::resident_registry::ResidentRegistry<Nvfp4ExpertBankKey, NVFP4Layer>,
    > = OnceLock::new();
    REGISTRY.get_or_init(crate::resident_registry::ResidentRegistry::new)
}

/// Snapshot runtime statistics for the canonical NVFP4 fused-expert resident registry.
pub fn fused_experts_registry_stats() -> crate::resident_registry::RegistryStats {
    #[cfg(all(feature = "cuda", has_nvfp4_cutlass_kernels))]
    {
        fused_experts_registry().stats()
    }
    #[cfg(not(all(feature = "cuda", has_nvfp4_cutlass_kernels)))]
    {
        crate::resident_registry::RegistryStats::default()
    }
}

/// Snapshot runtime statistics for the canonical NVFP4 stacked-expert resident registry.
pub fn stacked_experts_registry_stats() -> crate::resident_registry::RegistryStats {
    stacked_experts_registry().stats()
}

fn dtype_tag(dt: DType) -> u8 {
    match dt {
        DType::BF16 => 1,
        DType::F16 => 2,
        DType::F32 => 3,
        _ => 0,
    }
}

/// Resolve per-expert `w13` global weight scales (`[E]` shared or `[E, 2]` interleaved
/// `[gw_0, uw_0, gw_1, uw_1, ...]`) into `(gate_scales, up_scale_ratio)`.
///
/// When all experts already have `uw[e] == gw[e]` (or input is `[E]`), returns `None` for
/// `up_scale_ratio` so `act_kernel` takes the zero-overhead null-pointer fast path.
/// Otherwise returns `Some(up_ratios)` where `up_ratios[e] = uw[e] / gw[e]`.
#[cfg_attr(not(all(feature = "cuda", has_nvfp4_cutlass_kernels)), allow(dead_code))]
pub(crate) fn resolve_w13_global_scales(
    raw: &[f32],
    experts: usize,
) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
    if raw.len() == experts {
        for (e, &g) in raw.iter().enumerate() {
            if !g.is_finite() || g == 0.0 {
                hanzo_ml::bail!(
                    "expert {e}: w13 weight_scale_2 must be finite and nonzero, got {g}"
                );
            }
        }
        return Ok((raw.to_vec(), None));
    }
    if raw.len() != 2 * experts {
        hanzo_ml::bail!(
            "w13 weight_scale_2: expected {experts} or {} elements, got {}",
            2 * experts,
            raw.len()
        );
    }
    let mut gate_scales = Vec::with_capacity(experts);
    let mut up_ratios = Vec::with_capacity(experts);
    let mut any_mismatch = false;
    for e in 0..experts {
        let (gw, uw) = (raw[2 * e], raw[2 * e + 1]);
        if !gw.is_finite() || gw == 0.0 || !uw.is_finite() || uw == 0.0 {
            hanzo_ml::bail!(
                "expert {e}: gate/up weight_scale_2 must be finite and nonzero, got gate={gw} up={uw}"
            );
        }
        let ratio = if gw.to_bits() == uw.to_bits() {
            1.0
        } else {
            any_mismatch = true;
            let r = uw / gw;
            if !r.is_finite() {
                hanzo_ml::bail!(
                    "expert {e}: gate/up weight_scale_2 ratio overflow ({uw} / {gw})"
                );
            }
            r
        };
        gate_scales.push(gw);
        up_ratios.push(ratio);
    }
    Ok((gate_scales, any_mismatch.then_some(up_ratios)))
}

/// Native Blackwell `sm_120a`/`sm_121a` CUTLASS block-scaled NVFP4 fused MoE experts
/// (`kernels/moe/nvfp4.cu`), loaded directly from either ModelOpt or `compressed-tensors`
/// checkpoints.
#[derive(Debug)]
pub struct Nvfp4FusedExperts {
    #[cfg(all(feature = "cuda", has_nvfp4_cutlass_kernels))]
    inner: crate::experts::nvfp4::Experts,
    #[cfg(all(feature = "cuda", has_nvfp4_cutlass_kernels))]
    backend: &'static str,
    #[cfg(not(all(feature = "cuda", has_nvfp4_cutlass_kernels)))]
    _uninhabited: std::convert::Infallible,
}

impl Nvfp4FusedExperts {
    /// Attempt to load routed MoE experts (`{0..experts-1}.{gate_proj,up_proj,down_proj}`) into
    /// the Blackwell `sm_120a`/`sm_121a` CUTLASS block-scaled fused MoE kernel (`kernels/moe/nvfp4.cu`).
    ///
    /// Returns `Ok(None)` when the device is not `sm_12x`, the binary lacks `sm_12x` CUTLASS
    /// kernels, or shapes/dtype/scales are unsupported — allowing callers to fall back to stacked
    /// `NVFP4Layer::experts`. Independent gate/up `weight_scale_2` values per expert are supported
    /// directly via per-expert `up_ratio[e] = uw[e] / gw[e]` in the fused SwiGLU activation stage.
    /// Load or reuse a content-addressed `Arc<Nvfp4FusedExperts>` bank across multiple models in
    /// the same unified process (`zen7`, `zen7-coder`, `zen7-cyber`). Returns `(bank, saved_bytes)`
    /// where `saved_bytes > 0` when an identical GPU bank was reused with zero new VRAM allocation.
    pub fn try_load_shared(
        vb: &ShardedVarBuilder,
        experts: usize,
        hidden: usize,
        inter: usize,
        dtype: DType,
    ) -> Result<Option<(Arc<Self>, usize)>> {
        #[cfg(all(feature = "cuda", has_nvfp4_cutlass_kernels))]
        {
            let Device::Cuda(cuda_dev) = vb.device() else {
                return Ok(None);
            };
            log_audit_once(cuda_dev, QuantOp::Nvfp4Moe);
            let plan = select_plan(
                gpu_caps(cuda_dev),
                QuantOp::Nvfp4Moe,
                GemmShape::new(1, inter, hidden),
                DispatchOverrides::from_env(),
            );
            if !matches!(plan, KernelPlan::CutlassNvfp4Moe { .. })
                || dtype != DType::BF16
                || experts == 0
                || experts > 1024
            {
                return Ok(None);
            }
            let backend = plan.backend_name();
            let host = vb.clone().set_device(Device::Cpu);
            let dev = vb.device().clone();
            let layout = Nvfp4Layout::detect(&host.pp(0).pp("gate_proj"));
            let w_key = layout.weight_key();
            let wg_key = layout.weight_global_key();
            let ig_key = layout.input_global_key();

            // Collect per-expert gate/up global weight scales `[gw, uw]` and input scales.
            // Independent gate/up global scales are handled inside `act_kernel` via
            // `up_ratio[e] = uw[e] / gw[e]` without aborting fused CUTLASS MoE.
            let mut g13 = Vec::with_capacity(2 * experts);
            let mut i13 = Vec::with_capacity(2 * experts);
            let mut g2 = Vec::with_capacity(experts);
            let mut i2 = Vec::with_capacity(experts);
            for e in 0..experts {
                let gate_vb = host.pp(e).pp("gate_proj");
                let up_vb = host.pp(e).pp("up_proj");
                let down_vb = host.pp(e).pp("down_proj");

                let Some(gw) = read_global_multiplier(&gate_vb, layout, wg_key)? else {
                    return Ok(None);
                };
                let Some(uw) = read_global_multiplier(&up_vb, layout, wg_key)? else {
                    return Ok(None);
                };
                let Some(dw) = read_global_multiplier(&down_vb, layout, wg_key)? else {
                    return Ok(None);
                };
                let Some(gi) = read_global_multiplier(&gate_vb, layout, ig_key)? else {
                    return Ok(None);
                };
                let Some(ui) = read_global_multiplier(&up_vb, layout, ig_key)? else {
                    return Ok(None);
                };
                let Some(di) = read_global_multiplier(&down_vb, layout, ig_key)? else {
                    return Ok(None);
                };
                if !(gw.is_finite()
                    && gw != 0.0
                    && uw.is_finite()
                    && uw != 0.0
                    && (uw / gw).is_finite()
                    && dw.is_finite()
                    && gi.is_finite()
                    && ui.is_finite()
                    && di.is_finite()
                    && gi > 0.0
                    && ui > 0.0
                    && di > 0.0)
                {
                    return Ok(None);
                }
                g13.push(gw);
                g13.push(uw);
                i13.push(gi);
                i13.push(ui);
                g2.push(dw);
                i2.push(di);
            }

            // Assemble w13 [E, 2I, H/2] (gate rows then up rows), w13_scale [E, 2I, H/16],
            // w2 [E, H, I/2], w2_scale [E, H, I/16] on host and upload once.
            let mut w13_buf: Vec<u8> = Vec::with_capacity(experts * 2 * inter * (hidden / 2));
            let mut w13_sc_buf: Vec<float8::F8E4M3> =
                Vec::with_capacity(experts * 2 * inter * (hidden / NVFP4_BLOCK_SIZE));
            let mut w2_buf: Vec<u8> = Vec::with_capacity(experts * hidden * (inter / 2));
            let mut w2_sc_buf: Vec<float8::F8E4M3> =
                Vec::with_capacity(experts * hidden * (inter / NVFP4_BLOCK_SIZE));

            for e in 0..experts {
                for proj in ["gate_proj", "up_proj"] {
                    let p = host.pp(e).pp(proj);
                    let q = p.get_with_hints_dtype(
                        (inter, hidden / 2),
                        w_key,
                        Default::default(),
                        DType::U8,
                    )?;
                    w13_buf.extend(q.flatten_all()?.to_vec1::<u8>()?);
                    let sc = p.get_with_hints_dtype(
                        (inter, hidden / NVFP4_BLOCK_SIZE),
                        "weight_scale",
                        Default::default(),
                        DType::F8E4M3,
                    )?;
                    w13_sc_buf.extend(sc.flatten_all()?.to_vec1::<float8::F8E4M3>()?);
                }
                let p = host.pp(e).pp("down_proj");
                let q = p.get_with_hints_dtype(
                    (hidden, inter / 2),
                    w_key,
                    Default::default(),
                    DType::U8,
                )?;
                w2_buf.extend(q.flatten_all()?.to_vec1::<u8>()?);
                let sc = p.get_with_hints_dtype(
                    (hidden, inter / NVFP4_BLOCK_SIZE),
                    "weight_scale",
                    Default::default(),
                    DType::F8E4M3,
                )?;
                w2_sc_buf.extend(sc.flatten_all()?.to_vec1::<float8::F8E4M3>()?);
            }

            // Content-address the assembled expert bank BEFORE GPU upload & CUTLASS scale swizzle
            // so identical routed-expert layers across `zen7`, `zen7-coder`, `zen7-cyber` share
            // ONE resident GPU bank via the canonical single-flight `Weak<Nvfp4FusedExperts>`
            // registry (0 bytes extra VRAM, zero TOCTOU double-upload race).
            let bank_bytes = w13_buf.len() + w13_sc_buf.len() + w2_buf.len() + w2_sc_buf.len();
            let mut hasher = Sha256Mini::new();
            hasher.update(&w13_buf);
            let w13_sc_bytes: Vec<u8> = w13_sc_buf.iter().map(|v| v.to_bits()).collect();
            hasher.update(&w13_sc_bytes);
            hasher.update(&w2_buf);
            let w2_sc_bytes: Vec<u8> = w2_sc_buf.iter().map(|v| v.to_bits()).collect();
            hasher.update(&w2_sc_bytes);
            for v in g13.iter().chain(&i13).chain(&g2).chain(&i2) {
                hasher.update(&v.to_bits().to_le_bytes());
            }
            let key = Nvfp4ExpertBankKey {
                device_key: format!("{:?}", dev.location()),
                dtype_tag: dtype_tag(dtype),
                experts,
                n: inter,
                k: hidden,
                digest: hasher.finalize(),
            };

            let (arc, hit) = fused_experts_registry().get_or_try_init(key, || {
                let w13 =
                    Tensor::from_vec(w13_buf, (experts, 2 * inter, hidden / 2), &Device::Cpu)?
                        .to_device(&dev)?;
                let w13_scale = Tensor::from_vec(
                    w13_sc_buf,
                    (experts, 2 * inter, hidden / NVFP4_BLOCK_SIZE),
                    &Device::Cpu,
                )?
                .to_device(&dev)?;
                let w2 = Tensor::from_vec(w2_buf, (experts, hidden, inter / 2), &Device::Cpu)?
                    .to_device(&dev)?;
                let w2_scale = Tensor::from_vec(
                    w2_sc_buf,
                    (experts, hidden, inter / NVFP4_BLOCK_SIZE),
                    &Device::Cpu,
                )?
                .to_device(&dev)?;
                let w13_global = Tensor::from_vec(g13, (experts, 2), &Device::Cpu)?;
                let w13_input = Tensor::from_vec(i13, (experts, 2), &Device::Cpu)?;
                let w2_global = Tensor::from_vec(g2, experts, &Device::Cpu)?;
                let w2_input = Tensor::from_vec(i2, experts, &Device::Cpu)?;

                let inner = crate::experts::nvfp4::Experts::new(
                    &w13,
                    &w13_scale,
                    &w13_global,
                    &w13_input,
                    &w2,
                    &w2_scale,
                    &w2_global,
                    &w2_input,
                )?;
                log_nvfp4_backend_once("moe", backend, Some(layout));
                Ok(Self { inner, backend })
            })?;
            if hit {
                tracing::debug!(
                    prefix = vb.prefix(),
                    saved_mib = bank_bytes / (1024 * 1024),
                    "NVFP4 fused expert bank dedup hit: reusing GPU weights"
                );
                return Ok(Some((arc, bank_bytes)));
            }
            Ok(Some((arc, 0)))
        }
        #[cfg(not(all(feature = "cuda", has_nvfp4_cutlass_kernels)))]
        {
            let _ = (experts, hidden, inter, dtype);
            #[cfg(feature = "cuda")]
            if let Device::Cuda(cuda_dev) = vb.device() {
                log_audit_once(cuda_dev, QuantOp::Nvfp4Moe);
            }
            let _ = vb;
            Ok(None)
        }
    }

    pub fn try_load(
        vb: &ShardedVarBuilder,
        experts: usize,
        hidden: usize,
        inter: usize,
        dtype: DType,
    ) -> Result<Option<Arc<Self>>> {
        Ok(Self::try_load_shared(vb, experts, hidden, inter, dtype)?.map(|(bank, _)| bank))
    }

    pub fn backend_name(&self) -> &'static str {
        #[cfg(all(feature = "cuda", has_nvfp4_cutlass_kernels))]
        {
            self.backend
        }
        #[cfg(not(all(feature = "cuda", has_nvfp4_cutlass_kernels)))]
        {
            match self._uninhabited {}
        }
    }

    /// Run all 6 stages of Blackwell CUTLASS NVFP4 fused MoE (route, expand/FP4-quant, GEMM1,
    /// SwiGLU+FP4-quant, GEMM2, weighted combine + optional fused shared-expert addend).
    pub fn forward(
        &self,
        x: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        addend: Option<&Tensor>,
    ) -> Result<Tensor> {
        #[cfg(all(feature = "cuda", has_nvfp4_cutlass_kernels))]
        {
            let x = if x.dtype() == DType::BF16 {
                x.contiguous()?
            } else {
                x.to_dtype(DType::BF16)?.contiguous()?
            };
            let ids = match ids.dtype() {
                DType::I32 | DType::U32 => ids.contiguous()?,
                _ => ids.to_dtype(DType::U32)?.contiguous()?,
            };
            let weights = if weights.dtype() == DType::F32 {
                weights.contiguous()?
            } else {
                weights.to_dtype(DType::F32)?.contiguous()?
            };
            let addend_buf = match addend {
                Some(a) if a.dtype() == DType::BF16 => Some(a.contiguous()?),
                Some(a) => Some(a.to_dtype(DType::BF16)?.contiguous()?),
                None => None,
            };
            self.inner.forward(&x, &ids, &weights, addend_buf.as_ref())
        }
        #[cfg(not(all(feature = "cuda", has_nvfp4_cutlass_kernels)))]
        {
            let _ = (x, ids, weights, addend);
            match self._uninhabited {}
        }
    }
}

/// NVIDIA ModelOpt / `compressed-tensors` NVFP4 linear layer.
///
/// Packed 4-bit weights (E2M1, 2 values per byte) with block scales
/// (FP8 E4M3, 16 weights per scale) and an optional global FP32 scalar multiplier.
#[derive(Debug)]
pub struct NVFP4Layer {
    weight: Weight,
    bias: Option<Tensor>,
}

#[cfg(feature = "cuda")]
fn global_scale(w_s2: Option<&Tensor>) -> Result<f32> {
    match w_s2 {
        Some(s) => Ok(s.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?[0]),
        None => Ok(1.0),
    }
}

/// Block-scaled weights when the device carries the MMA, the shape meets its
/// alignment, and the checkpoint calibrated an activation scale. Any of those
/// missing leaves the layer on the dequantizing kernel.
#[cfg(all(feature = "cuda", has_nvfp4_cutlass_kernels))]
fn blockscaled_weights(
    weight: &Tensor,
    weight_scale: &Tensor,
    global: f32,
    input_scale: Option<&Tensor>,
    dtype: DType,
) -> Result<Option<cutlass::Weights>> {
    let Device::Cuda(dev) = weight.device() else {
        return Ok(None);
    };
    let Some(input_scale) = input_scale else {
        return Ok(None);
    };
    let n = weight.dims()[0];
    let k = weight.dims()[1] * 2;
    let plan = select_plan(
        gpu_caps(dev),
        QuantOp::Nvfp4Dense,
        GemmShape::new(1, n, k),
        DispatchOverrides::from_env(),
    );
    if !matches!(dtype, DType::BF16 | DType::F16)
        || !matches!(plan, KernelPlan::CutlassNvfp4 { .. })
    {
        return Ok(None);
    }
    let activation_scale = input_scale
        .flatten_all()?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()?[0];
    cutlass::Weights::new(weight_scale, global, activation_scale, n, k, dtype).map(Some)
}

impl QuantMethod for NVFP4Layer {
    fn new(method: QuantMethodConfig) -> Result<Self> {
        match method {
            QuantMethodConfig::NVFP4 {
                weight,
                weight_scale,
                weight_scale_2,
                input_scale,
                bias,
                dequant_dtype,
            } => {
                // Only the block-scaled path reads the activation scale.
                #[cfg(not(has_nvfp4_cutlass_kernels))]
                let _ = input_scale;

                // Dequantizing at load inflates a 15 GB checkpoint past what the box holds, and
                // decode then reads bf16 bytes it never needed, so CUDA keeps the weights packed.
                #[cfg(feature = "cuda")]
                if let Device::Cuda(cuda_dev) = weight.device() {
                    if CompiledKernelSet::current().nvfp4_lut
                        && weight.rank() == 2
                        && (weight.dims()[1] * 2) % KERNEL_K_GRANULE == 0
                    {
                        log_audit_once(cuda_dev, QuantOp::Nvfp4Dense);
                        let global = global_scale(weight_scale_2.as_ref())?;
                        let activation = match input_scale.as_ref() {
                            Some(s) => {
                                Some(s.flatten_all()?.to_dtype(DType::F32)?.to_vec1::<f32>()?[0])
                            }
                            None => None,
                        };
                        let w4a4_alpha = match activation {
                            Some(s) => Some(Tensor::new(&[s * global], weight.device())?),
                            None => None,
                        };
                        #[cfg(has_nvfp4_cutlass_kernels)]
                        let blockscaled = blockscaled_weights(
                            &weight,
                            &weight_scale,
                            global,
                            input_scale.as_ref(),
                            dequant_dtype,
                        )?;
                        let layer = Self {
                            weight: Weight::Packed {
                                q: weight,
                                scale: weight_scale,
                                global,
                                dtype: dequant_dtype,
                                input_scale: activation,
                                w4a4_alpha,
                                #[cfg(has_nvfp4_cutlass_kernels)]
                                blockscaled,
                            },
                            bias,
                        };
                        log_nvfp4_backend_once("linear", layer.active_backend_name(), None);
                        return Ok(layer);
                    }
                }

                let dense = ops::nvfp4_dequantize(
                    &weight,
                    &weight_scale,
                    weight_scale_2.as_ref(),
                    dequant_dtype,
                )?;
                let layer = Self {
                    weight: Weight::Dense(dense),
                    bias,
                };
                if matches!(weight.device(), Device::Cuda(_)) {
                    log_nvfp4_backend_once("linear", layer.active_backend_name(), None);
                }
                Ok(layer)
            }
            _ => hanzo_ml::bail!("Invalid QuantMethodConfig for NVFP4Layer"),
        }
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        match &self.weight {
            Weight::Dense(w) => Ok(w.clone()),
            Weight::Stacked {
                q,
                scale,
                global,
                dtype,
                ..
            } => ops::nvfp4_dequantize(q, scale, None, DType::F32)?
                .broadcast_mul(&global.reshape(((), 1, 1))?)?
                .to_dtype(*dtype),
            #[cfg(feature = "cuda")]
            Weight::Packed {
                q,
                scale,
                global,
                dtype,
                ..
            } => {
                let s2 = Tensor::new(*global, q.device())?;
                ops::nvfp4_dequantize(q, scale, Some(&s2), *dtype)
            }
        }
    }

    fn forward_raw(&self, x: &Tensor) -> Result<Tensor> {
        match &self.weight {
            Weight::Stacked { .. } => {
                hanzo_ml::bail!("a stacked NVFP4 expert bank runs through gather_forward")
            }
            Weight::Dense(w) => {
                let unquant = UnquantLinear::new(QuantMethodConfig::Unquantized(Linear::new(
                    w.clone(),
                    self.bias.clone(),
                )))?;
                unquant.forward(x)
            }
            #[cfg(feature = "cuda")]
            Weight::Packed {
                q,
                scale,
                global,
                input_scale,
                ..
            } => {
                let dims = x.dims().to_vec();
                let x_2d = if dims.len() > 2 {
                    let tokens: usize = dims[..dims.len() - 1].iter().product();
                    x.reshape((tokens, dims[dims.len() - 1]))?
                } else {
                    x.clone()
                };

                let out = match input_scale {
                    Some(input_scale) => self.w4a4(&x_2d, q, scale, *global, *input_scale)?,
                    None => ops::nvfp4_matmul(&x_2d, q, scale, *global, self.bias.as_ref())?,
                };

                if dims.len() > 2 {
                    let mut out_dims = dims[..dims.len() - 1].to_vec();
                    out_dims.push(out.dim(1)?);
                    return out.reshape(out_dims);
                }
                Ok(out)
            }
        }
    }

    /// `x` [T, 1|topk, K] (or [T, K]) through the experts `indices` [T, topk] picks: activations
    /// quantized per row with the bank's global scale, W4A4 in the scaled domain, alpha per
    /// expert, [T, topk, N] in the input's dtype.
    fn gather_forward_raw(&self, x: &Tensor, indices: &Tensor) -> Result<Tensor> {
        let Weight::Stacked {
            q,
            scale,
            alpha,
            gs,
            ..
        } = &self.weight
        else {
            hanzo_ml::bail!("NVFP4 gather_forward needs a stacked expert bank");
        };
        let k = x.dim(hanzo_ml::D::Minus1)?;
        let tokens = indices.dim(0)?;
        let rows = x.elem_count() / k;
        let input_has_topk_dim = rows > tokens;
        let (codes, scales) = crate::quantize::nvfp4(&x.reshape((rows, k))?, *gs)?;
        let y = match x.device() {
            #[cfg(feature = "cuda")]
            Device::Cuda(_) => ops::nvfp4_moe_gemm(
                &codes,
                &scales,
                q,
                scale,
                alpha,
                indices,
                input_has_topk_dim,
                x.dtype(),
            )?,
            _ => ops::nvfp4_moe_reference(
                &codes,
                &scales,
                q,
                scale,
                alpha,
                indices,
                input_has_topk_dim,
                x.dtype(),
            )?,
        };
        match &self.bias {
            Some(bias) => y.broadcast_add(bias),
            None => Ok(y),
        }
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn add_delta_w(&self, _delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        hanzo_ml::bail!("NVFP4Layer does not support add_delta_w")
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        match &self.weight {
            Weight::Dense(w) => (w.dtype(), w.device().clone()),
            Weight::Stacked { q, dtype, .. } => (*dtype, q.device().clone()),
            #[cfg(feature = "cuda")]
            Weight::Packed { q, dtype, .. } => (*dtype, q.device().clone()),
        }
    }

    fn apply_isq(
        self: Arc<Self>,
        _dtype: Option<IsqType>,
        _device: Device,
        _n_quantized: &AtomicUsize,
        _imatrix_weight: Option<Vec<f32>>,
        _guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        Ok(self)
    }
}

impl QuantizedSerde for NVFP4Layer {
    fn isq_serde_supported(&self) -> bool {
        true
    }
    fn name(&self) -> &'static str {
        "nvfp4-layer"
    }
    fn serialize(&self) -> Result<Cow<'_, [u8]>> {
        self.serialize_with_bias(self.bias.clone())
    }
    fn serialize_with_bias(&self, bias: Option<Tensor>) -> Result<Cow<'_, [u8]>> {
        let mut buffer = Vec::new();
        buffer.extend(&UQFF_VERSION.to_le_bytes());
        buffer.push(QuantizedSerdeType::Unquant as u8);
        buffer.push(bias.is_some() as u8);
        serialize_tensor(&mut buffer, &self.dequantize_w()?)?;
        if let Some(bias) = &bias {
            serialize_tensor(&mut buffer, bias)?;
        }
        Ok(Cow::from(buffer))
    }
}

impl NVFP4Layer {
    /// Active execution backend for this NVFP4 layer (for diagnostics and qualification logs).
    pub fn active_backend_name(&self) -> &'static str {
        match &self.weight {
            Weight::Dense(_) => "dequant_dense_fallback",
            Weight::Stacked { q, .. } => {
                if matches!(q.device(), Device::Cuda(_)) {
                    "cuda_stacked_nvfp4_moe_wmma_vecmat"
                } else {
                    "cpu_stacked_nvfp4_moe_ref"
                }
            }
            #[cfg(feature = "cuda")]
            Weight::Packed {
                q,
                input_scale,
                #[cfg(has_nvfp4_cutlass_kernels)]
                blockscaled,
                ..
            } => {
                let Device::Cuda(dev) = q.device() else {
                    return "dequant_dense_fallback";
                };
                let (n, half_k) = q.dims2().unwrap_or((0, 0));
                let k = half_k * 2;
                #[cfg(has_nvfp4_cutlass_kernels)]
                if blockscaled.is_some() {
                    return select_plan(
                        gpu_caps(dev),
                        QuantOp::Nvfp4Dense,
                        GemmShape::new(1, n, k),
                        DispatchOverrides::from_env(),
                    )
                    .backend_name();
                }
                if input_scale.is_some() {
                    "cuda_nvfp4_w4a4_wmma_vecmat"
                } else {
                    select_plan(
                        gpu_caps(dev),
                        QuantOp::Nvfp4Dense,
                        GemmShape::new(1, n, k),
                        DispatchOverrides {
                            disable_cutlass_nvfp4: true,
                            ..DispatchOverrides::from_env()
                        },
                    )
                    .backend_name()
                }
            }
        }
    }

    /// W4A4 for a dense layer with an activation scale: the served quantizer, then the block-
    /// scaled tensor cores where they exist, else the scaled-domain kernels with the layer as
    /// a bank of one.
    #[cfg(feature = "cuda")]
    fn w4a4(
        &self,
        x: &Tensor,
        q: &Tensor,
        scale: &Tensor,
        global: f32,
        input_scale: f32,
    ) -> Result<Tensor> {
        #[cfg(has_nvfp4_cutlass_kernels)]
        if let Weight::Packed {
            blockscaled: Some(blockscaled),
            ..
        } = &self.weight
        {
            // CUTLASS dispatches weight-first `DECODE_DP32` (`128x32x256`) for M <= 32 and
            // cooperative `PREFILL` (`128x128x128`) for M > 32, keeping all M on Blackwell
            // block-scaled FP4 tensor cores.
            let out = cutlass::matmul(x, q, blockscaled)?;
            return match &self.bias {
                Some(bias) => out.broadcast_add(bias),
                None => Ok(out),
            };
        }
        let m = x.dim(0)?;
        let gs = 1.0 / input_scale;
        let (codes, scales) = crate::quantize::nvfp4(x, gs)?;
        let alpha = match &self.weight {
            Weight::Packed {
                w4a4_alpha: Some(a),
                ..
            } => a.clone(),
            _ => Tensor::new(&[input_scale * global], x.device())?,
        };
        let ids = Tensor::zeros((m, 1), DType::U32, x.device())?;
        let out = ops::nvfp4_moe_gemm(
            &codes,
            &scales,
            &q.unsqueeze(0)?,
            &scale.unsqueeze(0)?,
            &alpha,
            &ids,
            false,
            x.dtype(),
        )?
        .squeeze(1)?;
        match &self.bias {
            Some(bias) => out.broadcast_add(bias),
            None => Ok(out),
        }
    }

    /// A stacked bank of `experts` NVFP4 experts, projection `proj` of `vb` = `...experts`:
    /// supports both ModelOpt (`{e}.{proj}.{weight, weight_scale, weight_scale_2, input_scale}`)
    /// and `compressed-tensors` (`{e}.{proj}.{weight_packed, weight_scale, weight_global_scale,
    /// input_global_scale}`) for e in 0..experts, each `[n, k]`.
    ///
    /// The activation scale is the largest `input_scale` over the experts and over the
    /// projections named in `share` (gate and up quantize one input). Each tensor is gathered on
    /// the host and uploaded once.
    pub fn experts(
        vb: ShardedVarBuilder,
        proj: &str,
        share: &[&str],
        experts: usize,
        n: usize,
        k: usize,
        dtype: DType,
    ) -> Result<Self> {
        let host = vb.clone().set_device(Device::Cpu);
        let dev = vb.device().clone();
        let layout = Nvfp4Layout::detect(&host.pp(0).pp(proj));
        let w_key = layout.weight_key();
        let wg_key = layout.weight_global_key();
        let ig_key = layout.input_global_key();

        let mut input_scale = 0f32;
        let mut saw_input_scale = false;
        for e in 0..experts {
            for p in share.iter().chain(std::iter::once(&proj)) {
                let pvb = host.pp(e).pp(*p);
                if let Some(s) = read_global_multiplier(&pvb, layout, ig_key)? {
                    saw_input_scale = true;
                    input_scale = input_scale.max(s);
                }
            }
        }
        if !saw_input_scale {
            if layout == Nvfp4Layout::CompressedTensors {
                // Purely dynamic local activations without calibrated input_global_scale.
                input_scale = 1.0;
            } else {
                hanzo_ml::bail!("{}: NVFP4 experts missing required `{ig_key}`", vb.prefix());
            }
        }
        if input_scale <= 0.0 {
            hanzo_ml::bail!("{}: NVFP4 experts need a positive input_scale", vb.prefix());
        }
        let mut global = Vec::with_capacity(experts);
        let mut alpha = Vec::with_capacity(experts);
        for e in 0..experts {
            let pvb = host.pp(e).pp(proj);
            let g = read_global_multiplier(&pvb, layout, wg_key)?.ok_or_else(|| {
                hanzo_ml::Error::Msg(format!("{}.{e}.{proj}.{wg_key} missing", vb.prefix()))
            })?;
            global.push(g);
            alpha.push(input_scale * g);
        }
        // One host buffer per tensor, filled expert by expert, uploaded once and dropped.
        fn bank<T: hanzo_ml::WithDType>(
            host: &ShardedVarBuilder,
            dev: &Device,
            proj: &str,
            name: &str,
            (experts, n, cols): (usize, usize, usize),
            dt: DType,
        ) -> Result<Tensor> {
            let mut buf: Vec<T> = Vec::with_capacity(experts * n * cols);
            for e in 0..experts {
                let t = host.pp(e).pp(proj).get_with_hints_dtype(
                    (n, cols),
                    name,
                    Default::default(),
                    dt,
                )?;
                buf.extend(t.flatten_all()?.to_vec1::<T>()?);
            }
            Tensor::from_vec(buf, (experts, n, cols), &Device::Cpu)?.to_device(dev)
        }
        let q = bank::<u8>(&host, &dev, proj, w_key, (experts, n, k / 2), DType::U8)?;
        let scale = bank::<float8::F8E4M3>(
            &host,
            &dev,
            proj,
            "weight_scale",
            (experts, n, k / NVFP4_BLOCK_SIZE),
            DType::F8E4M3,
        )?;
        let layer = Self {
            weight: Weight::Stacked {
                q,
                scale,
                global: Tensor::from_vec(global, experts, &dev)?,
                alpha: Tensor::from_vec(alpha, experts, &dev)?,
                gs: 1.0 / input_scale,
                dtype,
            },
            bias: None,
        };
        log_nvfp4_backend_once("moe", layer.active_backend_name(), Some(layout));
        Ok(layer)
    }

    /// Content-addressed variant of [`Self::experts`]: shares a resident `Arc<NVFP4Layer>` across
    /// models in the same unified process whenever the packed weights, block scales, and global
    /// scales match bit-for-bit. Returns `(layer, dedup_saved_bytes)`.
    pub fn experts_shared(
        vb: ShardedVarBuilder,
        proj: &str,
        share: &[&str],
        experts: usize,
        n: usize,
        k: usize,
        dtype: DType,
    ) -> Result<(Arc<Self>, usize)> {
        let host = vb.clone().set_device(Device::Cpu);
        let dev = vb.device().clone();
        let layout = Nvfp4Layout::detect(&host.pp(0).pp(proj));
        let w_key = layout.weight_key();
        let wg_key = layout.weight_global_key();
        let ig_key = layout.input_global_key();

        let mut input_scale = 0f32;
        let mut saw_input_scale = false;
        for e in 0..experts {
            for p in share.iter().chain(std::iter::once(&proj)) {
                let pvb = host.pp(e).pp(*p);
                if let Some(s) = read_global_multiplier(&pvb, layout, ig_key)? {
                    saw_input_scale = true;
                    input_scale = input_scale.max(s);
                }
            }
        }
        if !saw_input_scale {
            if layout == Nvfp4Layout::CompressedTensors {
                input_scale = 1.0;
            } else {
                hanzo_ml::bail!("{}: NVFP4 experts missing required `{ig_key}`", vb.prefix());
            }
        }
        if input_scale <= 0.0 {
            hanzo_ml::bail!("{}: NVFP4 experts need a positive input_scale", vb.prefix());
        }
        let mut global = Vec::with_capacity(experts);
        let mut alpha = Vec::with_capacity(experts);
        for e in 0..experts {
            let pvb = host.pp(e).pp(proj);
            let g = read_global_multiplier(&pvb, layout, wg_key)?.ok_or_else(|| {
                hanzo_ml::Error::Msg(format!("{}.{e}.{proj}.{wg_key} missing", vb.prefix()))
            })?;
            global.push(g);
            alpha.push(input_scale * g);
        }

        let mut q_buf: Vec<u8> = Vec::with_capacity(experts * n * (k / 2));
        let mut sc_buf: Vec<float8::F8E4M3> =
            Vec::with_capacity(experts * n * (k / NVFP4_BLOCK_SIZE));
        for e in 0..experts {
            let pvb = host.pp(e).pp(proj);
            let qt = pvb.get_with_hints_dtype((n, k / 2), w_key, Default::default(), DType::U8)?;
            q_buf.extend(qt.flatten_all()?.to_vec1::<u8>()?);
            let st = pvb.get_with_hints_dtype(
                (n, k / NVFP4_BLOCK_SIZE),
                "weight_scale",
                Default::default(),
                DType::F8E4M3,
            )?;
            sc_buf.extend(st.flatten_all()?.to_vec1::<float8::F8E4M3>()?);
        }

        let bank_bytes = q_buf.len() + sc_buf.len();
        let mut hasher = Sha256Mini::new();
        hasher.update(&q_buf);
        let sc_bytes: Vec<u8> = sc_buf.iter().map(|v| v.to_bits()).collect();
        hasher.update(&sc_bytes);
        hasher.update(&input_scale.to_bits().to_le_bytes());
        for g in &global {
            hasher.update(&g.to_bits().to_le_bytes());
        }
        let key = Nvfp4ExpertBankKey {
            device_key: format!("{:?}", dev.location()),
            dtype_tag: dtype_tag(dtype),
            experts,
            n,
            k,
            digest: hasher.finalize(),
        };

        let (layer, hit) = stacked_experts_registry().get_or_try_init(key, || {
            let q = Tensor::from_vec(q_buf, (experts, n, k / 2), &Device::Cpu)?.to_device(&dev)?;
            let scale = Tensor::from_vec(sc_buf, (experts, n, k / NVFP4_BLOCK_SIZE), &Device::Cpu)?
                .to_device(&dev)?;
            let layer = Self {
                weight: Weight::Stacked {
                    q,
                    scale,
                    global: Tensor::from_vec(global, experts, &dev)?,
                    alpha: Tensor::from_vec(alpha, experts, &dev)?,
                    gs: 1.0 / input_scale,
                    dtype,
                },
                bias: None,
            };
            log_nvfp4_backend_once("moe", layer.active_backend_name(), Some(layout));
            Ok(layer)
        })?;
        Ok((layer, if hit { bank_bytes } else { 0 }))
    }

    /// Load an NVFP4 linear layer from the VarBuilder (ModelOpt or `compressed-tensors`).
    pub fn linear_b(
        in_dim: usize,
        out_dim: usize,
        bias: bool,
        vb: ShardedVarBuilder,
    ) -> Result<Arc<dyn QuantMethod>> {
        let layout = Nvfp4Layout::detect(&vb);
        let weight = vb.get_with_hints_dtype(
            (out_dim, in_dim / 2),
            layout.weight_key(),
            Default::default(),
            DType::U8,
        )?;

        let weight_scale = vb.get_with_hints_dtype(
            (out_dim, in_dim / NVFP4_BLOCK_SIZE),
            "weight_scale",
            Default::default(),
            DType::F8E4M3,
        )?;

        let host = vb.clone().set_device(Device::Cpu);
        let weight_scale_2 =
            match read_global_multiplier(&host, layout, layout.weight_global_key())? {
                Some(s2) => Some(Tensor::new(s2, vb.device())?),
                None => None,
            };

        let input_scale = match read_global_multiplier(&host, layout, layout.input_global_key())? {
            Some(s) => Some(Tensor::new(s, vb.device())?),
            None => None,
        };

        let bias = if bias && vb.contains_tensor("bias") {
            Some(vb.get((out_dim,), "bias")?)
        } else {
            None
        };

        let dequant_dtype = bias
            .as_ref()
            .map(|b| b.dtype())
            .unwrap_or_else(|| match vb.dtype() {
                DType::F16 | DType::BF16 | DType::F32 => vb.dtype(),
                _ => DType::BF16,
            });

        let layer = Self::new(QuantMethodConfig::NVFP4 {
            weight,
            weight_scale,
            weight_scale_2,
            input_scale,
            bias,
            dequant_dtype,
        })?;
        log_nvfp4_backend_once("linear", layer.active_backend_name(), Some(layout));
        Ok(Arc::new(layer))
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use hanzo_ml::{DType, Device, Result, Tensor};

    use super::*;

    /// A random bank: codes over the whole E2M1 range, E4M3 scales around real ones.
    fn bank(e: usize, n: usize, k: usize) -> Result<(Tensor, Tensor, Tensor)> {
        let codes: Vec<u8> = (0..e * n * k / 2)
            .map(|i| ((i * 2654435761usize) >> 7) as u8)
            .collect();
        let q = Tensor::from_vec(codes, (e, n, k / 2), &Device::Cpu)?;
        let s = Tensor::rand(0.002f32, 0.05f32, (e, n, k / 16), &Device::Cpu)?
            .to_dtype(DType::F8E4M3)?;
        let global = Tensor::rand(0.5f32, 2.0f32, e, &Device::Cpu)?;
        Ok((q, s, global))
    }

    fn stacked(
        q: &Tensor,
        s: &Tensor,
        global: &Tensor,
        input_scale: f32,
        dev: &Device,
    ) -> Result<NVFP4Layer> {
        Ok(NVFP4Layer {
            weight: Weight::Stacked {
                q: q.to_device(dev)?,
                scale: s.to_device(dev)?,
                global: global.to_device(dev)?,
                alpha: (global * input_scale as f64)?.to_device(dev)?,
                gs: 1.0 / input_scale,
                dtype: DType::BF16,
            },
            bias: None,
        })
    }

    fn assert_within_ulp(what: &str, got: &Tensor, want: &Tensor) -> Result<()> {
        let cols = *want.dims().last().unwrap();
        let g = got
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let w = want
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(g.len(), w.len(), "{what}");
        for (r, (gr, wr)) in g.chunks(cols).zip(w.chunks(cols)).enumerate() {
            let rms = (wr.iter().map(|v| v * v).sum::<f32>() / cols as f32).sqrt();
            for (i, (a, b)) in gr.iter().zip(wr).enumerate() {
                let bound = f32::from_bits(b.abs().to_bits() & 0x7f80_0000) / 128.0 + rms / 1024.0;
                assert!(
                    (a - b).abs() <= bound,
                    "{what}: row {r} col {i}: {a} vs {b}"
                );
            }
        }
        Ok(())
    }

    /// CUDA (vecmat at decode sizes, grouped WMMA above) equals the CPU W4A4 reference.
    #[cfg(feature = "cuda")]
    #[test]
    fn stacked_gather_matches_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let e = 16;
        for (n, k) in [(640, 2560), (2560, 640)] {
            let (q, s, global) = bank(e, n, k)?;
            let input_scale = 0.013f32;
            let gpu = stacked(&q, &s, &global, input_scale, &dev)?;
            let cpu = stacked(&q, &s, &global, input_scale, &Device::Cpu)?;
            for (t, topk) in [
                (1usize, 1usize),
                (8, 1),
                (1, 10),
                (7, 10),
                (16, 10),
                (256, 10),
            ] {
                let ids: Vec<u32> = (0..t * topk)
                    .map(|i| ((i * 7 + i / topk) % e) as u32)
                    .collect();
                let ids = Tensor::from_vec(ids, (t, topk), &Device::Cpu)?;
                for rows in [1, topk] {
                    let x = (Tensor::randn(0f32, 1f32, (t, rows, k), &Device::Cpu)? * 3.0)?
                        .to_dtype(DType::BF16)?;
                    let want = cpu.gather_forward_raw(&x, &ids)?;
                    let got = gpu.gather_forward_raw(&x.to_device(&dev)?, &ids.to_device(&dev)?)?;
                    assert_eq!(got.dims(), &[t, topk, n]);
                    assert_within_ulp(
                        &format!("({n},{k}) t={t} topk={topk} rows={rows}"),
                        &got,
                        &want,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Bank row e is expert e's bytes; alpha[e] and the activation scale come from the scalars.
    #[test]
    fn experts_loader_stacks_in_order() -> Result<()> {
        let (e, n, k) = (3usize, 16usize, 32usize);
        let mut st = HashMap::new();
        let mut want_q = Vec::new();
        let mut want_s = Vec::new();
        for x in 0..e {
            for proj in ["gate_proj", "up_proj"] {
                let q: Vec<u8> = (0..n * k / 2)
                    .map(|i| (i + 31 * x + proj.len()) as u8)
                    .collect();
                let s = Tensor::full(0.25f32 * (x + 1) as f32, (n, k / 16), &Device::Cpu)?
                    .to_dtype(DType::F8E4M3)?;
                if proj == "gate_proj" {
                    want_q.push(q.clone());
                    want_s.push(s.clone());
                }
                let p = format!("{x}.{proj}");
                st.insert(
                    format!("{p}.weight"),
                    Tensor::from_vec(q, (n, k / 2), &Device::Cpu)?,
                );
                st.insert(format!("{p}.weight_scale"), s);
                st.insert(
                    format!("{p}.weight_scale_2"),
                    Tensor::new(0.5f32 + x as f32, &Device::Cpu)?,
                );
                let input = if proj == "up_proj" && x == 1 {
                    0.3f32
                } else {
                    0.1
                };
                st.insert(
                    format!("{p}.input_scale"),
                    Tensor::new(input, &Device::Cpu)?,
                );
            }
        }
        let path = std::env::temp_dir().join(format!(
            "hanzo-nvfp4-experts-{}.safetensors",
            std::process::id()
        ));
        hanzo_ml::safetensors::save(&st, &path)?;
        let vb = unsafe {
            crate::ShardedSafeTensors::sharded(
                &[&path],
                DType::BF16,
                &Device::Cpu,
                None,
                Arc::new(|_| true),
            )?
        };
        let layer = NVFP4Layer::experts(vb, "gate_proj", &["up_proj"], e, n, k, DType::BF16)?;
        let Weight::Stacked {
            q,
            scale,
            global,
            alpha,
            gs,
            ..
        } = &layer.weight
        else {
            panic!("not a stacked bank")
        };
        let qv = q.to_vec3::<u8>()?;
        for x in 0..e {
            let flat: Vec<u8> = qv[x].iter().flatten().copied().collect();
            assert_eq!(flat, want_q[x], "expert {x} codes");
            assert_eq!(
                scale.get(x)?.to_dtype(DType::F32)?.to_vec2::<f32>()?,
                want_s[x].to_dtype(DType::F32)?.to_vec2::<f32>()?
            );
        }
        // up's 0.3 is the largest activation scale over gate and up
        assert_eq!(*gs, 1.0 / 0.3f32);
        assert_eq!(global.to_vec1::<f32>()?, [0.5, 1.5, 2.5]);
        assert_eq!(
            alpha.to_vec1::<f32>()?,
            [0.3 * 0.5f32, 0.3 * 1.5, 0.3 * 2.5]
        );
        Ok(())
    }

    /// ModelOpt (`weight` + `weight_scale_2` direct scalar) and `compressed-tensors`
    /// (`weight_packed` + `weight_global_scale` reciprocal `[1]`) dequantize and forward to
    /// identical results, including at real NVFP4 global scale magnitudes
    /// (`weight_global_scale = 4587.52`, `weight_scale_2 = 1 / 4587.52`).
    #[test]
    fn nvfp4_modelopt_and_compressed_tensors_linear_dequant_parity() -> Result<()> {
        let (out_dim, in_dim) = (32usize, 64usize);
        let packed: Vec<u8> = (0..out_dim * in_dim / 2)
            .map(|i| ((i * 53 + 17) % 256) as u8)
            .collect();
        let scales: Vec<f32> = (0..out_dim * (in_dim / NVFP4_BLOCK_SIZE))
            .map(|i| [0.5f32, 1.0, 2.0, 4.0][i % 4])
            .collect();
        let w_q = Tensor::from_vec(packed, (out_dim, in_dim / 2), &Device::Cpu)?;
        let w_s = Tensor::from_vec(scales, (out_dim, in_dim / NVFP4_BLOCK_SIZE), &Device::Cpu)?
            .to_dtype(DType::F8E4M3)?;

        // Real RadixArk vs primitive-ai expert 0 gate_proj global scales (reciprocals).
        let w_global_ct = 4587.52f32;
        let w_scale_2_mo = 1.0f32 / w_global_ct;
        let i_global_ct = 688.128f32;
        let i_scale_mo = 1.0f32 / i_global_ct;

        let mut st_mo = HashMap::new();
        st_mo.insert("m.weight".to_string(), w_q.clone());
        st_mo.insert("m.weight_scale".to_string(), w_s.clone());
        st_mo.insert(
            "m.weight_scale_2".to_string(),
            Tensor::new(w_scale_2_mo, &Device::Cpu)?,
        );
        st_mo.insert(
            "m.input_scale".to_string(),
            Tensor::new(i_scale_mo, &Device::Cpu)?,
        );

        let mut st_ct = HashMap::new();
        st_ct.insert("m.weight_packed".to_string(), w_q.clone());
        st_ct.insert("m.weight_scale".to_string(), w_s.clone());
        st_ct.insert(
            "m.weight_global_scale".to_string(),
            Tensor::from_vec(vec![w_global_ct], (1,), &Device::Cpu)?,
        );
        st_ct.insert(
            "m.input_global_scale".to_string(),
            Tensor::from_vec(vec![i_global_ct], (1,), &Device::Cpu)?,
        );

        let p_mo =
            std::env::temp_dir().join(format!("hanzo-nvfp4-mo-{}.safetensors", std::process::id()));
        let p_ct =
            std::env::temp_dir().join(format!("hanzo-nvfp4-ct-{}.safetensors", std::process::id()));
        hanzo_ml::safetensors::save(&st_mo, &p_mo)?;
        hanzo_ml::safetensors::save(&st_ct, &p_ct)?;

        let vb_mo = unsafe {
            crate::ShardedSafeTensors::sharded(
                &[&p_mo],
                DType::F32,
                &Device::Cpu,
                None,
                Arc::new(|_| true),
            )?
        };
        let vb_ct = unsafe {
            crate::ShardedSafeTensors::sharded(
                &[&p_ct],
                DType::F32,
                &Device::Cpu,
                None,
                Arc::new(|_| true),
            )?
        };

        let layer_mo = NVFP4Layer::linear_b(in_dim, out_dim, false, vb_mo.pp("m"))?;
        let layer_ct = NVFP4Layer::linear_b(in_dim, out_dim, false, vb_ct.pp("m"))?;

        let dq_mo = layer_mo.dequantize_w()?.to_dtype(DType::F32)?;
        let dq_ct = layer_ct.dequantize_w()?.to_dtype(DType::F32)?;
        let max_w_diff = (dq_mo - &dq_ct)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            max_w_diff <= 1e-7,
            "ModelOpt vs compressed-tensors dequant weight diff {max_w_diff:e}"
        );

        let x = Tensor::randn(0f32, 1f32, (4, in_dim), &Device::Cpu)?;
        let y_mo = layer_mo.forward(&x)?;
        let y_ct = layer_ct.forward(&x)?;
        let max_y_diff = (y_mo - &y_ct)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            max_y_diff <= 1e-6,
            "ModelOpt vs compressed-tensors forward diff {max_y_diff:e}"
        );
        let _ = std::fs::remove_file(&p_mo);
        let _ = std::fs::remove_file(&p_ct);
        Ok(())
    }

    /// `NVFP4Layer::experts` loads `compressed-tensors` (`weight_packed`, `weight_scale`,
    /// reciprocal `[1]` `weight_global_scale` and `input_global_scale`) and matches ModelOpt
    /// `gather_forward_raw` bit-for-bit.
    #[test]
    fn experts_loader_compressed_tensors_matches_modelopt() -> Result<()> {
        let (e, n, k) = (3usize, 16usize, 32usize);
        let mut st_mo = HashMap::new();
        let mut st_ct = HashMap::new();
        for x in 0..e {
            for proj in ["gate_proj", "up_proj"] {
                let q_vec: Vec<u8> = (0..n * k / 2)
                    .map(|i| (i * 19 + 31 * x + proj.len()) as u8)
                    .collect();
                let q = Tensor::from_vec(q_vec, (n, k / 2), &Device::Cpu)?;
                let s = Tensor::full(0.25f32 * (x + 1) as f32, (n, k / 16), &Device::Cpu)?
                    .to_dtype(DType::F8E4M3)?;
                let w_global_ct = 4000.0f32 + x as f32 * 250.0;
                let w_scale_2_mo = 1.0f32 / w_global_ct;
                let i_global_ct = if proj == "up_proj" && x == 1 {
                    500.0f32
                } else {
                    1000.0f32
                };
                let i_scale_mo = 1.0f32 / i_global_ct;

                let p = format!("{x}.{proj}");
                st_mo.insert(format!("{p}.weight"), q.clone());
                st_mo.insert(format!("{p}.weight_scale"), s.clone());
                st_mo.insert(
                    format!("{p}.weight_scale_2"),
                    Tensor::new(w_scale_2_mo, &Device::Cpu)?,
                );
                st_mo.insert(
                    format!("{p}.input_scale"),
                    Tensor::new(i_scale_mo, &Device::Cpu)?,
                );

                st_ct.insert(format!("{p}.weight_packed"), q);
                st_ct.insert(format!("{p}.weight_scale"), s);
                st_ct.insert(
                    format!("{p}.weight_global_scale"),
                    Tensor::from_vec(vec![w_global_ct], (1,), &Device::Cpu)?,
                );
                st_ct.insert(
                    format!("{p}.input_global_scale"),
                    Tensor::from_vec(vec![i_global_ct], (1,), &Device::Cpu)?,
                );
            }
        }
        let p_mo = std::env::temp_dir().join(format!(
            "hanzo-nvfp4-exp-mo-{}.safetensors",
            std::process::id()
        ));
        let p_ct = std::env::temp_dir().join(format!(
            "hanzo-nvfp4-exp-ct-{}.safetensors",
            std::process::id()
        ));
        hanzo_ml::safetensors::save(&st_mo, &p_mo)?;
        hanzo_ml::safetensors::save(&st_ct, &p_ct)?;

        let vb_mo = unsafe {
            crate::ShardedSafeTensors::sharded(
                &[&p_mo],
                DType::BF16,
                &Device::Cpu,
                None,
                Arc::new(|_| true),
            )?
        };
        let vb_ct = unsafe {
            crate::ShardedSafeTensors::sharded(
                &[&p_ct],
                DType::BF16,
                &Device::Cpu,
                None,
                Arc::new(|_| true),
            )?
        };

        let l_mo = NVFP4Layer::experts(vb_mo, "gate_proj", &["up_proj"], e, n, k, DType::BF16)?;
        let l_ct = NVFP4Layer::experts(vb_ct, "gate_proj", &["up_proj"], e, n, k, DType::BF16)?;

        let x = Tensor::randn(0f32, 1f32, (2, 1, k), &Device::Cpu)?.to_dtype(DType::BF16)?;
        let ids = Tensor::from_vec(vec![0u32, 2, 1, 0], (2, 2), &Device::Cpu)?;
        let y_mo = l_mo.gather_forward_raw(&x, &ids)?.to_dtype(DType::F32)?;
        let y_ct = l_ct.gather_forward_raw(&x, &ids)?.to_dtype(DType::F32)?;
        let diff = (y_mo - &y_ct)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(
            diff <= 1e-6,
            "compressed-tensors vs ModelOpt experts gather_forward diff {diff:e}"
        );
        let _ = std::fs::remove_file(&p_mo);
        let _ = std::fs::remove_file(&p_ct);
        Ok(())
    }

    /// Mixed-precision linear loader test: under a `compressed-tensors` config, routed expert
    /// loads as NVFP4 (`weight_packed`) while ignored `self_attn.q_proj` and `lm_head` load as
    /// unquantized float layers.
    #[test]
    fn compressed_tensors_mixed_precision_linear_routing() -> Result<()> {
        let qcfg: crate::QuantizedConfig = serde_json::from_str(
            r#"{
                "quant_method": "compressed-tensors",
                "format": "nvfp4-pack-quantized",
                "config_groups": {
                    "group_0": {
                        "targets": ["re:.*\\.mlp\\.experts\\.\\d+\\.(gate_proj|up_proj|down_proj)$"],
                        "weights": {"num_bits": 4, "type": "float", "group_size": 16}
                    }
                },
                "ignore": ["re:.*\\.self_attn\\..*", "lm_head"]
            }"#,
        )
        .unwrap();
        let (n, k) = (16usize, 32usize);
        let mut st = HashMap::new();
        st.insert(
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_packed".to_string(),
            Tensor::zeros((n, k / 2), DType::U8, &Device::Cpu)?,
        );
        st.insert(
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale".to_string(),
            Tensor::full(1.0f32, (n, k / 16), &Device::Cpu)?.to_dtype(DType::F8E4M3)?,
        );
        st.insert(
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_global_scale".to_string(),
            Tensor::from_vec(vec![2.0f32], (1,), &Device::Cpu)?,
        );
        st.insert(
            "model.language_model.layers.3.self_attn.q_proj.weight".to_string(),
            Tensor::ones((n, k), DType::BF16, &Device::Cpu)?,
        );
        st.insert(
            "lm_head.weight".to_string(),
            Tensor::ones((n, k), DType::BF16, &Device::Cpu)?,
        );

        let path =
            std::env::temp_dir().join(format!("hanzo-ct-mixed-{}.safetensors", std::process::id()));
        hanzo_ml::safetensors::save(&st, &path)?;
        let vb = unsafe {
            crate::ShardedSafeTensors::sharded(
                &[&path],
                DType::BF16,
                &Device::Cpu,
                None,
                Arc::new(|_| true),
            )?
        };
        let cfg = Some(qcfg);
        let exp = crate::linear_no_bias(
            k,
            n,
            &cfg,
            vb.pp("model.language_model.layers.0.mlp.experts.0.gate_proj"),
        )?;
        let attn = crate::linear_no_bias(
            k,
            n,
            &cfg,
            vb.pp("model.language_model.layers.3.self_attn.q_proj"),
        )?;
        let head = crate::linear_no_bias(k, n, &cfg, vb.pp("lm_head"))?;
        assert_eq!(exp.name(), "nvfp4-layer");
        assert_eq!(attn.name(), "unquant-linear");
        assert_eq!(head.name(), "unquant-linear");
        let _ = std::fs::remove_file(&path);
        Ok(())
    }

    /// A dense layer with an activation scale is W4A4 at every M: CUDA equals the CPU reference
    /// (quantize with the served formula, exact dequant, f32 dot, alpha).
    #[cfg(feature = "cuda")]
    #[test]
    fn dense_w4a4_matches_reference() -> Result<()> {
        let Ok(dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let (n, k) = (256usize, 1024usize);
        let (q, s, _) = bank(1, n, k)?;
        let (q, s) = (q.squeeze(0)?, s.squeeze(0)?);
        let (global, input_scale) = (0.75f32, 0.021f32);
        let layer = NVFP4Layer::new(QuantMethodConfig::NVFP4 {
            weight: q.to_device(&dev)?,
            weight_scale: s.to_device(&dev)?,
            weight_scale_2: Some(Tensor::new(global, &dev)?),
            input_scale: Some(Tensor::new(input_scale, &dev)?),
            bias: None,
            dequant_dtype: DType::BF16,
        })?;
        let cpu = stacked(
            &q.unsqueeze(0)?,
            &s.unsqueeze(0)?,
            &Tensor::new(&[global], &Device::Cpu)?,
            input_scale,
            &Device::Cpu,
        )?;
        for m in [1usize, 3, 4, 5, 64] {
            let x =
                (Tensor::randn(0f32, 1f32, (m, k), &Device::Cpu)? * 2.0)?.to_dtype(DType::BF16)?;
            let got = layer.forward_raw(&x.to_device(&dev)?)?;
            let want = cpu
                .gather_forward_raw(&x, &Tensor::zeros((m, 1), DType::U32, &Device::Cpu)?)?
                .squeeze(1)?;
            // the block-scaled tensor cores add one more summation order past decode sizes
            assert_within_ulp(&format!("m={m}"), &got, &want)?;
        }
        Ok(())
    }

    #[test]
    fn experts_shared_deduplicates_identical_banks() -> Result<()> {
        let e = 2usize;
        let n = 16usize;
        let k = 32usize;
        let mut st = HashMap::new();
        for i in 0..e {
            let p = format!("experts.{i}.gate_proj");
            let q_vals: Vec<u8> = (0..n * (k / 2))
                .map(|j| ((j + i * 7) % 256) as u8)
                .collect();
            let s_vals: Vec<f32> = (0..n * (k / 16))
                .map(|j| 0.01 * ((j % 5) + 1) as f32)
                .collect();
            st.insert(
                format!("{p}.weight"),
                Tensor::from_vec(q_vals, (n, k / 2), &Device::Cpu)?,
            );
            st.insert(
                format!("{p}.weight_scale"),
                Tensor::from_vec(s_vals, (n, k / 16), &Device::Cpu)?.to_dtype(DType::F8E4M3)?,
            );
            st.insert(
                format!("{p}.weight_scale_2"),
                Tensor::new(0.25f32, &Device::Cpu)?,
            );
            st.insert(
                format!("{p}.input_scale"),
                Tensor::new(0.5f32, &Device::Cpu)?,
            );
        }
        let dir = std::env::temp_dir().join(format!("hanzo-nvfp4-dedup-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let f1 = dir.join("model_a.safetensors");
        let f2 = dir.join("model_b.safetensors");
        hanzo_ml::safetensors::save(&st, &f1)?;
        hanzo_ml::safetensors::save(&st, &f2)?;
        let vb1 = unsafe {
            crate::ShardedSafeTensors::sharded(
                &[&f1],
                DType::BF16,
                &Device::Cpu,
                None,
                Arc::new(|_| true),
            )?
        };
        let vb2 = unsafe {
            crate::ShardedSafeTensors::sharded(
                &[&f2],
                DType::BF16,
                &Device::Cpu,
                None,
                Arc::new(|_| true),
            )?
        };
        let (b1, saved1) =
            NVFP4Layer::experts_shared(vb1.pp("experts"), "gate_proj", &[], e, n, k, DType::BF16)?;
        let (b2, saved2) =
            NVFP4Layer::experts_shared(vb2.pp("experts"), "gate_proj", &[], e, n, k, DType::BF16)?;
        assert_eq!(saved1, 0);
        assert!(
            saved2 > 0,
            "second identical bank must report deduplicated bytes"
        );
        assert!(
            Arc::ptr_eq(&b1, &b2),
            "second identical bank must reuse exact Arc<NVFP4Layer>"
        );
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[cfg(all(feature = "cuda", has_nvfp4_cutlass_kernels))]
    #[test]
    fn fused_nvfp4_experts_dedup_and_reusable_workspace_on_blackwell() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let Device::Cuda(cuda_dev) = &dev else {
            unreachable!()
        };
        if !cutlass::device_supported(cuda_dev) {
            return Ok(());
        }
        let e = 4usize;
        let h = 128usize;
        let inter = 128usize;
        let mut st = HashMap::new();
        for i in 0..e {
            for (proj, rows, cols) in [
                ("gate_proj", inter, h),
                ("up_proj", inter, h),
                ("down_proj", h, inter),
            ] {
                let p = format!("experts.{i}.{proj}");
                let q_vals: Vec<u8> = (0..rows * (cols / 2))
                    .map(|j| ((j * 17 + i * 31 + rows) % 256) as u8)
                    .collect();
                let s_vals: Vec<f32> = (0..rows * (cols / 16))
                    .map(|j| 0.01 * ((j % 7) + 1) as f32)
                    .collect();
                st.insert(
                    format!("{p}.weight"),
                    Tensor::from_vec(q_vals, (rows, cols / 2), &Device::Cpu)?,
                );
                st.insert(
                    format!("{p}.weight_scale"),
                    Tensor::from_vec(s_vals, (rows, cols / 16), &Device::Cpu)?
                        .to_dtype(DType::F8E4M3)?,
                );
                st.insert(
                    format!("{p}.weight_scale_2"),
                    Tensor::new(0.25f32, &Device::Cpu)?,
                );
                st.insert(
                    format!("{p}.input_scale"),
                    Tensor::new(0.5f32, &Device::Cpu)?,
                );
            }
        }
        let dir =
            std::env::temp_dir().join(format!("hanzo-nvfp4-fused-dedup-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let f1 = dir.join("m1.safetensors");
        let f2 = dir.join("m2.safetensors");
        hanzo_ml::safetensors::save(&st, &f1)?;
        hanzo_ml::safetensors::save(&st, &f2)?;
        let vb1 = unsafe {
            crate::ShardedSafeTensors::sharded(&[&f1], DType::BF16, &dev, None, Arc::new(|_| true))?
        };
        let vb2 = unsafe {
            crate::ShardedSafeTensors::sharded(&[&f2], DType::BF16, &dev, None, Arc::new(|_| true))?
        };
        let (bank1, saved1) =
            Nvfp4FusedExperts::try_load_shared(&vb1.pp("experts"), e, h, inter, DType::BF16)?
                .expect("Blackwell SM12x must load Nvfp4FusedExperts");
        let (bank2, saved2) =
            Nvfp4FusedExperts::try_load_shared(&vb2.pp("experts"), e, h, inter, DType::BF16)?
                .expect("Blackwell SM12x must reuse Nvfp4FusedExperts");
        assert_eq!(saved1, 0);
        assert!(
            saved2 > 0,
            "second model must deduplicate GPU fused expert bank"
        );
        assert!(
            Arc::ptr_eq(&bank1, &bank2),
            "must share exact Arc<Nvfp4FusedExperts>"
        );

        // Run multiple forward passes (m=1 decode and m=8 prefill) to exercise reusable workspace cache.
        for m in [1usize, 8, 1] {
            let x = Tensor::randn(0f32, 0.5f32, (m, h), &dev)?.to_dtype(DType::BF16)?;
            let ids = Tensor::from_vec(vec![0u32, 2u32].repeat(m), (m, 2), &dev)?;
            let weights = Tensor::from_vec(vec![0.6f32, 0.4f32].repeat(m), (m, 2), &dev)?;
            let y1 = bank1.forward(&x, &ids, &weights, None)?;
            let y2 = bank2.forward(&x, &ids, &weights, None)?;
            let diff = (y1.to_dtype(DType::F32)? - y2.to_dtype(DType::F32)?)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert_eq!(
                diff, 0.0,
                "shared fused bank outputs must be bit-identical (m={m})"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn resolve_w13_global_scales_accepts_mismatched_and_computes_exact_up_ratio() -> Result<()> {
        // Shared [E] layout -> fast-path None up_ratio.
        let (gates, ratios) = resolve_w13_global_scales(&[0.25, 0.5, 0.125], 3)?;
        assert_eq!(gates, vec![0.25, 0.5, 0.125]);
        assert!(ratios.is_none());

        // Interleaved [E, 2] where all experts match -> fast-path None up_ratio.
        let (gates, ratios) =
            resolve_w13_global_scales(&[0.25, 0.25, 0.5, 0.5, 0.125, 0.125], 3)?;
        assert_eq!(gates, vec![0.25, 0.5, 0.125]);
        assert!(ratios.is_none());

        // Interleaved [E, 2] where even 1 expert differs -> exact up_ratio[e] = uw[e] / gw[e].
        let raw = [0.12f32, 0.36, 0.25, 0.25, 0.08, 0.20, 0.40, 0.15];
        let (gates, ratios) = resolve_w13_global_scales(&raw, 4)?;
        assert_eq!(gates, vec![0.12, 0.25, 0.08, 0.40]);
        let ratios = ratios.expect("mismatched experts must produce up_ratio");
        let expected = [0.36f32 / 0.12, 1.0, 0.20 / 0.08, 0.15 / 0.40];
        for (e, (&got, &want)) in ratios.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                got.to_bits(),
                want.to_bits(),
                "expert {e}: up_ratio mismatch {got} vs {want}"
            );
        }

        // Verify exact SwiGLU scale algebra:
        // silu(gate_acc * gw) * ((up_acc * gw) * (uw / gw)) == silu(gate_acc * gw) * (up_acc * uw)
        let silu = |x: f32| x / (1.0 + (-x).exp());
        for (e, &ratio) in ratios.iter().enumerate() {
            let gw = raw[2 * e];
            let uw = raw[2 * e + 1];
            for (g_acc, u_acc) in [(1.25f32, -0.75f32), (-2.1, 3.4), (0.5, 0.5)] {
                let lhs = silu(g_acc * gw) * ((u_acc * gw) * ratio);
                let rhs = silu(g_acc * gw) * (u_acc * uw);
                assert!(
                    (lhs - rhs).abs() < 1e-6,
                    "expert {e}: scale algebra mismatch {lhs} vs {rhs}"
                );
            }
        }

        // Reject zero, NaN, Inf, and overflowed ratio.
        assert!(resolve_w13_global_scales(&[0.0, 0.5], 1).is_err());
        assert!(resolve_w13_global_scales(&[0.5, 0.0], 1).is_err());
        assert!(resolve_w13_global_scales(&[f32::NAN, 0.5], 1).is_err());
        assert!(resolve_w13_global_scales(&[0.5, f32::INFINITY], 1).is_err());
        assert!(resolve_w13_global_scales(&[1e-38, 1e38], 1).is_err());
        assert!(resolve_w13_global_scales(&[0.25, 0.25, 0.25], 2).is_err());
        Ok(())
    }

    #[cfg(all(feature = "cuda", has_nvfp4_cutlass_kernels))]
    #[test]
    fn fused_nvfp4_experts_mismatched_gate_up_scale_parity_and_cuda_graph() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let Device::Cuda(cuda_dev) = &dev else {
            unreachable!()
        };
        if !cutlass::device_supported(cuda_dev) {
            return Ok(());
        }
        let e = 4usize;
        let h = 128usize;
        let inter = 128usize;
        // Independent ModelOpt gate vs up weight_scale_2 per expert (both non-power-of-2 and matched).
        let gw = [0.12f32, 0.25, 0.08, 0.40];
        let uw = [0.36f32, 0.10, 0.20, 0.40];
        let dw = [0.18f32, 0.22, 0.15, 0.30];
        let mut st = HashMap::new();
        for i in 0..e {
            for (proj, rows, cols, w_scale2) in [
                ("gate_proj", inter, h, gw[i]),
                ("up_proj", inter, h, uw[i]),
                ("down_proj", h, inter, dw[i]),
            ] {
                let p = format!("experts.{i}.{proj}");
                let q_vals: Vec<u8> = (0..rows * (cols / 2))
                    .map(|j| ((j * 17 + i * 31 + rows + proj.len() * 13) % 256) as u8)
                    .collect();
                let s_vals: Vec<f32> = (0..rows * (cols / 16))
                    .map(|j| 0.004 * ((j % 7) + 1) as f32)
                    .collect();
                st.insert(
                    format!("{p}.weight"),
                    Tensor::from_vec(q_vals, (rows, cols / 2), &Device::Cpu)?,
                );
                st.insert(
                    format!("{p}.weight_scale"),
                    Tensor::from_vec(s_vals, (rows, cols / 16), &Device::Cpu)?
                        .to_dtype(DType::F8E4M3)?,
                );
                st.insert(
                    format!("{p}.weight_scale_2"),
                    Tensor::new(w_scale2, &Device::Cpu)?,
                );
                st.insert(
                    format!("{p}.input_scale"),
                    Tensor::new(0.25f32, &Device::Cpu)?,
                );
            }
        }
        let dir = std::env::temp_dir().join(format!(
            "hanzo-nvfp4-fused-up-ratio-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;
        let f = dir.join("modelopt_mismatch.safetensors");
        hanzo_ml::safetensors::save(&st, &f)?;
        let vb = unsafe {
            crate::ShardedSafeTensors::sharded(&[&f], DType::BF16, &dev, None, Arc::new(|_| true))?
        };
        let (fused, _) =
            Nvfp4FusedExperts::try_load_shared(&vb.pp("experts"), e, h, inter, DType::BF16)?
                .expect("Blackwell SM12x must accept mismatched gate/up weight_scale_2");

        // Load exact 3-bank reference with independent gate/up/down scales.
        let gate_bank =
            NVFP4Layer::experts(vb.pp("experts"), "gate_proj", &[], e, inter, h, DType::BF16)?;
        let up_bank =
            NVFP4Layer::experts(vb.pp("experts"), "up_proj", &[], e, inter, h, DType::BF16)?;
        let down_bank =
            NVFP4Layer::experts(vb.pp("experts"), "down_proj", &[], e, h, inter, DType::BF16)?;

        for m in [1usize, 8] {
            let x_vals: Vec<f32> = (0..m * h)
                .map(|j| (((j * 37) % 101) as f32 - 50.0) * 0.01)
                .collect();
            let x = Tensor::from_vec(x_vals, (m, h), &dev)?.to_dtype(DType::BF16)?;
            let ids_vec: Vec<u32> = (0..m)
                .flat_map(|r| [(r % e) as u32, ((r + 1) % e) as u32])
                .collect();
            let ids = Tensor::from_vec(ids_vec, (m, 2), &dev)?;
            let weights = Tensor::from_vec(vec![0.65f32, 0.35f32].repeat(m), (m, 2), &dev)?;

            let got = fused
                .forward(&x, &ids, &weights, None)?
                .to_dtype(DType::F32)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let g = gate_bank.gather_forward_raw(&x.unsqueeze(1)?, &ids)?;
            let u = up_bank.gather_forward_raw(&x.unsqueeze(1)?, &ids)?;
            let act = (hanzo_nn::ops::silu(&g.to_dtype(DType::F32)?)?
                * u.to_dtype(DType::F32)?)?
            .to_dtype(DType::BF16)?;
            let y2 = down_bank.gather_forward_raw(&act, &ids)?;
            let want = y2
                .to_dtype(DType::F32)?
                .broadcast_mul(&weights.unsqueeze(2)?)?
                .sum(1)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let max_abs = got
                .iter()
                .zip(want.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let dot: f64 = got
                .iter()
                .zip(want.iter())
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            let na: f64 = got.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
            let nb: f64 = want.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
            let cos = dot / (na * nb).max(1e-12);
            assert!(
                max_abs < 1e-3 && cos >= 0.9999,
                "m={m}: mismatched gate/up parity failed: max_abs={max_abs}, cos={cos}"
            );
        }

        // Verify CUDA graph capture and replay succeed cleanly with up_scale_ratio active.
        let m = 4usize;
        let x = Tensor::randn(0f32, 0.25f32, (m, h), &dev)?.to_dtype(DType::BF16)?;
        let ids = Tensor::from_vec(vec![0u32, 1, 1, 2, 2, 3, 3, 0], (m, 2), &dev)?;
        let weights = Tensor::from_vec(vec![0.6f32, 0.4].repeat(m), (m, 2), &dev)?;
        let layout = fused.inner.layout(m, 2)?;
        let ws = Tensor::zeros(layout.total, DType::U8, &dev)?;
        let out = Tensor::zeros((m, h), DType::BF16, &dev)?;
        let bound = fused.inner.bind(&x, &ids, &weights, None, &ws, &out)?;
        let stream = cuda_dev.cuda_stream();
        stream.synchronize().unwrap();
        use hanzo_ml::cuda::cudarc::driver::sys;
        stream
            .begin_capture(sys::CUstreamCaptureMode_enum::CU_STREAM_CAPTURE_MODE_RELAXED)
            .unwrap();
        fused
            .inner
            .exec(
                &bound,
                crate::experts::nvfp4::Stage::Route,
                crate::experts::nvfp4::Stage::Combine,
            )?;
        let graph = stream
            .end_capture(
                sys::CUgraphInstantiate_flags_enum::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
            )
            .unwrap()
            .expect("captured mismatched-scale NVFP4 MoE graph");
        graph.launch().unwrap();
        stream.synchronize().unwrap();
        let replay = out
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let eager = fused
            .forward(&x, &ids, &weights, None)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert_eq!(replay, eager, "CUDA graph replay must match eager bit-for-bit");

        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }
}
