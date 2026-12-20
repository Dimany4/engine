//! NVFP4 routed experts (Flash-Next E1): FlashInfer's `cutlass_fused_moe` as it is served on
//! sm_121, in six launches with no host synchronization.

use std::ffi::c_void;

use half::bf16;
use hanzo_ml::{DType, Result, Tensor};

use crate::dispatch::CutlassSm12x;
use crate::nvfp4::cutlass::{ffi_swizzle_cuda, require_target};

use super::ffi::{self, check, Stream};
use super::{Layout, Shape, Tile};

#[repr(C)]
struct Launch {
    shape: Shape,
    x: *const c_void,
    ids: *const i32,
    weights: *const f32,
    addend: *const c_void,
    w13: *const u8,
    w13_sf: *const u8,
    alpha1: *const f32,
    up_ratio: *const f32,
    gs1: f32,
    w2: *const u8,
    w2_sf: *const u8,
    alpha2: *const f32,
    gs2: f32,
    out: *mut c_void,
    workspace: *mut c_void,
    stream: Stream,
}

#[cfg(has_nvfp4_cutlass_sm120)]
extern "C" {
    fn hanzo_moe_nvfp4_prepare_sm120a(device: i32) -> i32;
    fn hanzo_moe_nvfp4_layout_sm120a(shape: *const Shape, layout: *mut Layout) -> i32;
    fn hanzo_moe_nvfp4_run_sm120a(launch: *const Launch, first: i32, last: i32) -> i32;
}

#[cfg(has_nvfp4_cutlass_sm121)]
extern "C" {
    fn hanzo_moe_nvfp4_prepare_sm121a(device: i32) -> i32;
    fn hanzo_moe_nvfp4_layout_sm121a(shape: *const Shape, layout: *mut Layout) -> i32;
    fn hanzo_moe_nvfp4_run_sm121a(launch: *const Launch, first: i32, last: i32) -> i32;
}

#[inline]
unsafe fn ffi_prepare(target: CutlassSm12x, device: i32) -> i32 {
    match target {
        #[cfg(has_nvfp4_cutlass_sm120)]
        CutlassSm12x::Sm120a => hanzo_moe_nvfp4_prepare_sm120a(device),
        #[cfg(not(has_nvfp4_cutlass_sm120))]
        CutlassSm12x::Sm120a => unreachable!("sm_120a CUTLASS NVFP4 MoE cubin not compiled"),
        #[cfg(has_nvfp4_cutlass_sm121)]
        CutlassSm12x::Sm121a => hanzo_moe_nvfp4_prepare_sm121a(device),
        #[cfg(not(has_nvfp4_cutlass_sm121))]
        CutlassSm12x::Sm121a => unreachable!("sm_121a CUTLASS NVFP4 MoE cubin not compiled"),
    }
}

#[inline]
unsafe fn ffi_layout(target: CutlassSm12x, shape: *const Shape, layout: *mut Layout) -> i32 {
    match target {
        #[cfg(has_nvfp4_cutlass_sm120)]
        CutlassSm12x::Sm120a => hanzo_moe_nvfp4_layout_sm120a(shape, layout),
        #[cfg(not(has_nvfp4_cutlass_sm120))]
        CutlassSm12x::Sm120a => unreachable!("sm_120a CUTLASS NVFP4 MoE cubin not compiled"),
        #[cfg(has_nvfp4_cutlass_sm121)]
        CutlassSm12x::Sm121a => hanzo_moe_nvfp4_layout_sm121a(shape, layout),
        #[cfg(not(has_nvfp4_cutlass_sm121))]
        CutlassSm12x::Sm121a => unreachable!("sm_121a CUTLASS NVFP4 MoE cubin not compiled"),
    }
}

#[inline]
unsafe fn ffi_run(target: CutlassSm12x, launch: *const Launch, first: i32, last: i32) -> i32 {
    match target {
        #[cfg(has_nvfp4_cutlass_sm120)]
        CutlassSm12x::Sm120a => hanzo_moe_nvfp4_run_sm120a(launch, first, last),
        #[cfg(not(has_nvfp4_cutlass_sm120))]
        CutlassSm12x::Sm120a => unreachable!("sm_120a CUTLASS NVFP4 MoE cubin not compiled"),
        #[cfg(has_nvfp4_cutlass_sm121)]
        CutlassSm12x::Sm121a => hanzo_moe_nvfp4_run_sm121a(launch, first, last),
        #[cfg(not(has_nvfp4_cutlass_sm121))]
        CutlassSm12x::Sm121a => unreachable!("sm_121a CUTLASS NVFP4 MoE cubin not compiled"),
    }
}

/// The stages of a forward, in launch order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stage {
    Route = 0,
    Expand = 1,
    Gemm1 = 2,
    Act = 3,
    Gemm2 = 4,
    Combine = 5,
}

/// One layer's NVFP4 routed experts, prepared once at load.
#[derive(Debug)]
pub struct Experts {
    w13: Tensor,
    w13_sf: Tensor,
    alpha1: Tensor,
    /// Per-expert `uw[e] / gw[e]` when any expert has distinct gate/up `weight_scale_2`;
    /// `None` when all experts match (fast-path null pointer in `act_kernel`).
    up_scale_ratio: Option<Tensor>,
    gs1: f32,
    w2: Tensor,
    w2_sf: Tensor,
    alpha2: Tensor,
    gs2: f32,
    experts: usize,
    hidden: usize,
    inter: usize,
    sm_count: i32,
    tile: Option<Tile>,
    target: CutlassSm12x,
}

fn per_expert(t: &Tensor, e: usize, what: &str) -> Result<Vec<f32>> {
    let v = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    if v.len() != e && v.len() != 2 * e {
        hanzo_ml::bail!("{what}: expected [{e}] or [{e},2], got {:?}", t.shape());
    }
    Ok(v)
}

fn swizzle(scale: &Tensor, rows: usize, k: usize, target: CutlassSm12x) -> Result<Tensor> {
    let dev = ffi::cuda(scale.device())?;
    let scale = scale.contiguous()?;
    let bytes = rows * k / 16;
    let out = ffi::empty::<u8>(&dev, bytes)?;
    check(
        unsafe {
            ffi_swizzle_cuda(
                target,
                ffi::ptr(&scale)? as *const c_void,
                ffi::ptr(&out)? as *mut c_void,
                rows as i32,
                k as i32,
                bytes,
                ffi::stream(&dev),
            )
        },
        "weight scale swizzle",
    )?;
    Ok(out)
}

impl Experts {
    /// `w13` U8 `[E, 2I, H/2]` (gate rows then up rows), `w13_scale` F8E4M3 `[E, 2I, H/16]`,
    /// `w13_global` (weight_scale_2) and `w13_input` (input_scale) F32 `[E]` or `[E, 2]`;
    /// `w2` U8 `[E, H, I/2]`, `w2_scale` F8E4M3 `[E, H, I/16]`, `w2_global` and `w2_input` F32
    /// `[E]`. Scales are the checkpoint's linear E4M3 bytes.
    ///
    /// One activation scale per GEMM, the max `input_scale` over every expert;
    /// `alpha1 = gate_weight_scale_2 * max_input`, `gs = 1 / max_input`, both f32 RN.
    /// Independent gate/up `weight_scale_2` values per expert are supported via a
    /// per-expert `up_scale_ratio[e] = uw[e] / gw[e]` applied to the up half in `act`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        w13: &Tensor,
        w13_scale: &Tensor,
        w13_global: &Tensor,
        w13_input: &Tensor,
        w2: &Tensor,
        w2_scale: &Tensor,
        w2_global: &Tensor,
        w2_input: &Tensor,
    ) -> Result<Self> {
        let dev = ffi::cuda(w13.device())?;
        let target = require_target(&dev)?;
        ffi::prepare(&dev)?;
        prepare(&dev, target)?;
        let (e, n13, h2) = w13.dims3()?;
        let hidden = h2 * 2;
        if n13 % 2 != 0 {
            hanzo_ml::bail!("w13 rows {n13} are not gate + up");
        }
        let inter = n13 / 2;
        if hidden % 128 != 0 || inter % 128 != 0 {
            hanzo_ml::bail!(
                "NVFP4 experts need H and I multiples of 128, got H={hidden} I={inter}"
            );
        }
        if w2.dims3()? != (e, hidden, inter / 2) {
            hanzo_ml::bail!("w2 {:?} does not match w13 {:?}", w2.shape(), w13.shape());
        }
        if w13_scale.dims3()? != (e, n13, hidden / 16)
            || w2_scale.dims3()? != (e, hidden, inter / 16)
        {
            hanzo_ml::bail!("NVFP4 expert scales have the wrong shape");
        }
        if e > 1024 {
            hanzo_ml::bail!("at most 1024 experts, got {e}");
        }
        let raw_g13 = per_expert(w13_global, e, "w13 weight_scale_2")?;
        let (g13, up_ratios) = crate::nvfp4::resolve_w13_global_scales(&raw_g13, e)?;
        let g2 = per_expert(w2_global, e, "w2 weight_scale_2")?;
        if g2.len() != e {
            hanzo_ml::bail!("w2 weight_scale_2 must be [{e}]");
        }
        let a13 = per_expert(w13_input, e, "w13 input_scale")?
            .into_iter()
            .fold(f32::MIN, f32::max);
        let a2 = per_expert(w2_input, e, "w2 input_scale")?
            .into_iter()
            .fold(f32::MIN, f32::max);
        if !(a13 > 0.0 && a2 > 0.0) {
            hanzo_ml::bail!("NVFP4 experts need positive input scales");
        }
        let alpha1: Vec<f32> = g13.iter().map(|w| w * a13).collect();
        let alpha2: Vec<f32> = g2.iter().map(|w| w * a2).collect();
        let device = w13.device();
        let bytes = |t: &Tensor| -> Result<Tensor> {
            match t.dtype() {
                DType::F8E4M3 | DType::U8 => Ok(t.contiguous()?),
                d => hanzo_ml::bail!("NVFP4 scales must be F8E4M3 bytes, got {d:?}"),
            }
        };
        let w13_sf = swizzle(&bytes(w13_scale)?, e * n13, hidden, target)?;
        let w2_sf = swizzle(&bytes(w2_scale)?, e * hidden, inter, target)?;
        let up_scale_ratio = match up_ratios {
            Some(ratios) => Some(Tensor::from_vec(ratios, e, device)?),
            None => None,
        };
        let experts_obj = Self {
            w13: w13.contiguous()?,
            w13_sf,
            alpha1: Tensor::from_vec(alpha1, e, device)?,
            up_scale_ratio,
            gs1: 1.0 / a13,
            w2: w2.contiguous()?,
            w2_sf,
            alpha2: Tensor::from_vec(alpha2, e, device)?,
            gs2: 1.0 / a2,
            experts: e,
            hidden,
            inter,
            sm_count: ffi::sm_count(&dev)?,
            tile: None,
            target,
        };
        // Pre-warm the per-(device, stream) persistent fixed-address decode workspace outside
        // capture so even the very first CUDA decode graph capture across all 40 layers emits
        // zero `cuMemAllocAsync`/`cuMemFreeAsync` nodes.
        let warm_k = 8.min(e).max(1);
        let warm_m = 32usize;
        if let Ok(layout) = experts_obj.layout(warm_m, warm_k) {
            let _ = prewarm_decode_workspace(&dev, layout.total.min(DECODE_WORKSPACE_MAX_BYTES));
        }
        Ok(experts_obj)
    }

    /// Family-specific SM architecture selected for these experts (`"sm_120a"` or `"sm_121a"`).
    pub fn arch_name(&self) -> &'static str {
        self.target.as_str()
    }

    /// Pins the GEMM tile (benchmarks and tests); `None` picks it from the rows per expert.
    pub fn set_tile(&mut self, tile: Option<Tile>) {
        self.tile = tile;
    }

    pub fn experts(&self) -> usize {
        self.experts
    }

    pub fn hidden(&self) -> usize {
        self.hidden
    }

    pub fn inter(&self) -> usize {
        self.inter
    }

    pub(crate) fn shape(&self, m: usize, k: usize) -> Shape {
        let tile = self.tile.unwrap_or_else(|| Tile::pick(m * k, self.experts));
        Shape {
            m: m as i32,
            k: k as i32,
            e: self.experts as i32,
            h: self.hidden as i32,
            i: self.inter as i32,
            tile: tile as i32,
            sm_count: self.sm_count,
        }
    }

    /// Byte layout of the transient workspace a forward of `m` tokens at top-`k` uses.
    pub fn layout(&self, m: usize, k: usize) -> Result<Layout> {
        let shape = self.shape(m, k);
        let mut l = Layout::default();
        check(
            unsafe { ffi_layout(self.target, &shape, &mut l) },
            "nvfp4 layout",
        )?;
        Ok(l)
    }

    /// `x` BF16 `[M, H]`, `ids` U32/I32 `[M, k]`, `weights` F32 `[M, k]`, `addend` BF16
    /// `[M, H]` (the shared expert, added as `bf16(f32(bf16(s)) + f32(addend))`). Returns BF16
    /// `[M, H]`.
    pub fn forward(
        &self,
        x: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        addend: Option<&Tensor>,
    ) -> Result<Tensor> {
        use hanzo_ml::cuda::cudarc::driver::sys::CUstreamCaptureStatus;
        let dev = ffi::cuda(x.device())?;
        let (m, k) = ids.dims2()?;
        let need = self.layout(m, k)?.total;
        let out = ffi::empty::<bf16>(&dev, (m, self.hidden))?;
        let capturing = matches!(
            dev.cuda_stream().capture_status(),
            Ok(status) if status != CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
        );
        if capturing {
            // Reuse the persistent fixed-address per-(device, stream) decode workspace whenever
            // it covers `need`, eliminating all 40× `cuMemAllocAsync`/`cuMemFreeAsync` nodes
            // inside CUDA decode graph capture. Fall back to a capture-local allocation only if
            // capture requests more bytes than the pre-warmed workspace holds.
            let used_persistent = try_with_persistent_graph_workspace(&dev, need, |ws| {
                let b = self.bind(x, ids, weights, addend, ws, &out)?;
                self.exec(&b, Stage::Route, Stage::Combine)
            })?;
            if !used_persistent {
                let ws = ffi::empty::<u8>(&dev, need)?;
                let b = self.bind(x, ids, weights, addend, &ws, &out)?;
                self.exec(&b, Stage::Route, Stage::Combine)?;
            }
        } else {
            // Outside capture, reuse a per-(device, stream) transient workspace across all MoE
            // layers (decode sizes share the persistent decode buffer; large prefill sizes use a
            // separate buffer so prefill growth never invalidates graph-captured decode pointers).
            with_reusable_workspace(&dev, need, |ws| {
                let b = self.bind(x, ids, weights, addend, ws, &out)?;
                self.exec(&b, Stage::Route, Stage::Combine)
            })?;
        }
        Ok(out)
    }

    /// Binds a forward to caller-owned buffers: `ws` holds [`Self::layout`]`.total` bytes and
    /// `out` is BF16 `[M, H]`. The result can be run any number of times, and captured in a
    /// CUDA graph, as long as the buffers live and keep their addresses.
    pub fn bind(
        &self,
        x: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        addend: Option<&Tensor>,
        ws: &Tensor,
        out: &Tensor,
    ) -> Result<Bound> {
        let dev = ffi::cuda(x.device())?;
        let (m, h) = x.dims2()?;
        let (mi, k) = ids.dims2()?;
        if m != mi || h != self.hidden || weights.dims2()? != (m, k) || out.dims2()? != (m, h) {
            hanzo_ml::bail!(
                "nvfp4 experts: x {:?}, ids {:?}, weights {:?}, out {:?} for H={}",
                x.shape(),
                ids.shape(),
                weights.shape(),
                out.shape(),
                self.hidden
            );
        }
        if x.dtype() != DType::BF16 || weights.dtype() != DType::F32 || out.dtype() != DType::BF16 {
            hanzo_ml::bail!("nvfp4 experts take BF16 x and out, F32 router weights");
        }
        if !matches!(ids.dtype(), DType::U32 | DType::I32) {
            hanzo_ml::bail!("nvfp4 experts take U32 or I32 ids");
        }
        let shape = self.shape(m, k);
        let need = self.layout(m, k)?.total;
        if ws.dtype() != DType::U8 || ws.elem_count() < need {
            hanzo_ml::bail!("nvfp4 experts need a U8 workspace of {need} bytes");
        }
        let addend = match addend {
            Some(a) => {
                if a.dims2()? != (m, h) || a.dtype() != DType::BF16 {
                    hanzo_ml::bail!("nvfp4 experts addend must be BF16 [{m},{h}]");
                }
                ffi::ptr(a)? as *const c_void
            }
            None => std::ptr::null(),
        };
        let up_ratio = match &self.up_scale_ratio {
            Some(t) => ffi::ptr(t)? as *const f32,
            None => std::ptr::null(),
        };
        Ok(Bound(Launch {
            shape,
            x: ffi::ptr(x)? as *const c_void,
            ids: ffi::ptr(ids)? as *const i32,
            weights: ffi::ptr(weights)? as *const f32,
            addend,
            w13: ffi::ptr(&self.w13)? as *const u8,
            w13_sf: ffi::ptr(&self.w13_sf)? as *const u8,
            alpha1: ffi::ptr(&self.alpha1)? as *const f32,
            up_ratio,
            gs1: self.gs1,
            w2: ffi::ptr(&self.w2)? as *const u8,
            w2_sf: ffi::ptr(&self.w2_sf)? as *const u8,
            alpha2: ffi::ptr(&self.alpha2)? as *const f32,
            gs2: self.gs2,
            out: ffi::ptr(out)? as *mut c_void,
            workspace: ffi::ptr(ws)? as *mut c_void,
            stream: ffi::stream(&dev),
        }))
    }

    /// Enqueues stages `first..=last` of a bound forward on its stream.
    pub fn exec(&self, b: &Bound, first: Stage, last: Stage) -> Result<()> {
        check(
            unsafe { ffi_run(self.target, &b.0, first as i32, last as i32) },
            "nvfp4 forward",
        )
    }
}

/// A forward bound to its buffers' device addresses (see [`Experts::bind`]).
pub struct Bound(Launch);

/// Maximum decode workspace byte budget eligible for the persistent fixed-address graph pool
/// (32 MiB covers up to B=64+ on 256-expert Zen 7 without holding 220+ MiB prefill scratch).
const DECODE_WORKSPACE_MAX_BYTES: usize = 32 * 1024 * 1024;

#[derive(Default)]
struct StreamWorkspaces {
    /// Persistent fixed-address workspace shared by decode forwards and CUDA decode graphs.
    decode: Option<Tensor>,
    /// Set once `decode` has been bound inside a CUDA graph capture so its address is never freed.
    decode_pinned: bool,
    /// Previously graph-pinned decode workspaces retained alive if `decode` ever grows for a larger
    /// batch outside capture, preventing dangling pointers on replay of earlier captured graphs.
    retired_pinned: Vec<Tensor>,
    /// Separate reusable workspace for large prefill chunks (`need > decode_capacity`).
    prefill: Option<Tensor>,
}

fn workspace_cache(
) -> &'static std::sync::Mutex<std::collections::HashMap<(usize, usize), StreamWorkspaces>> {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<(usize, usize), StreamWorkspaces>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn workspace_key(dev: &hanzo_ml::CudaDevice) -> (usize, usize) {
    let ordinal = dev.cuda_stream().context().ordinal();
    let stream = dev.cuda_stream().cu_stream() as usize;
    (ordinal, stream)
}

static GRAPH_WS_HITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Number of CUDA graph captures that reused the persistent fixed-address NVFP4 MoE workspace
/// with zero `cuMemAllocAsync`/`cuMemFreeAsync` nodes.
pub fn persistent_graph_workspace_hits() -> u64 {
    GRAPH_WS_HITS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Pre-allocates the persistent fixed-address decode workspace for `(dev, stream)` outside graph
/// capture so subsequent CUDA decode graph captures emit zero allocation/free nodes.
pub fn prewarm_decode_workspace(dev: &hanzo_ml::CudaDevice, need: usize) -> Result<()> {
    use hanzo_ml::cuda::cudarc::driver::sys::CUstreamCaptureStatus;
    if need == 0 {
        return Ok(());
    }
    let capturing = matches!(
        dev.cuda_stream().capture_status(),
        Ok(status) if status != CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
    );
    if capturing {
        return Ok(());
    }
    let key = workspace_key(dev);
    let mut cache = workspace_cache()
        .lock()
        .expect("nvfp4 moe workspace cache poisoned");
    let entry = cache.entry(key).or_default();
    if entry.decode.as_ref().is_none_or(|t| t.elem_count() < need) {
        let ws = ffi::empty::<u8>(dev, need)?;
        if let Some(old) = entry.decode.replace(ws) {
            if entry.decode_pinned {
                entry.retired_pinned.push(old);
            }
        }
        entry.decode_pinned = false;
    }
    Ok(())
}

fn try_with_persistent_graph_workspace(
    dev: &hanzo_ml::CudaDevice,
    need: usize,
    f: impl FnOnce(&Tensor) -> Result<()>,
) -> Result<bool> {
    let key = workspace_key(dev);
    let mut cache = workspace_cache()
        .lock()
        .expect("nvfp4 moe workspace cache poisoned");
    let Some(entry) = cache.get_mut(&key) else {
        return Ok(false);
    };
    if entry
        .decode
        .as_ref()
        .is_some_and(|t| t.elem_count() >= need)
    {
        entry.decode_pinned = true;
        GRAPH_WS_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let ws = entry.decode.as_ref().expect("decode workspace checked");
        f(ws)?;
        return Ok(true);
    }
    Ok(false)
}

fn with_reusable_workspace<R>(
    dev: &hanzo_ml::CudaDevice,
    need: usize,
    f: impl FnOnce(&Tensor) -> Result<R>,
) -> Result<R> {
    let key = workspace_key(dev);
    let mut cache = workspace_cache()
        .lock()
        .expect("nvfp4 moe workspace cache poisoned");
    let entry = cache.entry(key).or_default();
    if need <= DECODE_WORKSPACE_MAX_BYTES {
        if entry.decode.as_ref().is_none_or(|t| t.elem_count() < need) {
            let ws = ffi::empty::<u8>(dev, need)?;
            if let Some(old) = entry.decode.replace(ws) {
                if entry.decode_pinned {
                    entry.retired_pinned.push(old);
                }
            }
            entry.decode_pinned = false;
        }
        let ws = entry
            .decode
            .as_ref()
            .expect("decode workspace just inserted");
        return f(ws);
    }
    if entry.prefill.as_ref().is_none_or(|t| t.elem_count() < need) {
        let ws = ffi::empty::<u8>(dev, need)?;
        entry.prefill = Some(ws);
    }
    let ws = entry
        .prefill
        .as_ref()
        .expect("prefill workspace just inserted");
    f(ws)
}

fn prepare(dev: &hanzo_ml::CudaDevice, target: CutlassSm12x) -> Result<()> {
    use std::sync::{Mutex, OnceLock};
    static DONE: OnceLock<Mutex<Vec<usize>>> = OnceLock::new();
    let ordinal = dev.cuda_stream().context().ordinal();
    let mut done = DONE.get_or_init(|| Mutex::new(Vec::new())).lock().unwrap();
    if !done.contains(&ordinal) {
        check(
            unsafe { ffi_prepare(target, ordinal as i32) },
            "nvfp4 prepare",
        )?;
        done.push(ordinal);
    }
    Ok(())
}

/// Linear E4M3 scale bytes as the MMA wants them, for tests: `rows x k/16`, 128x4 atoms.
pub(crate) fn sf_offset(row: usize, col: usize, cols: usize) -> usize {
    (((row / 128) * (cols / 4) + col / 4) * 32 + row % 32) * 16 + (row % 128) / 32 * 4 + col % 4
}

/// First swizzled scale row of compact group `g` whose rows start at sorted position `offset`.
pub(crate) fn sf_base_row(offset: usize, g: usize) -> usize {
    (offset + g * 127).div_ceil(128) * 128
}
