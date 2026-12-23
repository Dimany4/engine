//! Production Compiled Graph Runtime bridging `hanzo_kernel::compiler::GraphCompiler`
//! to live Zen 7 model execution in `hanzo-engine`.
//!
//! Connects:
//! 1. **SHA-256 Collision-Verified Plan Cache (`GraphCompiler`)**: Compiles live Zen 7
//!    layer IR (shapes, quantization formats, hardware profile, driver caps, MVCC `overlay_rev`,
//!    and transactional speculative state-effect contracts) into immutable [`CompiledPlan`]s.
//! 2. **Physical Reusable Scratch Buffer Arena (`PhysicalScratchArena`)**: Allocates a single
//!    persistent 256-byte-aligned device scratch tensor per `(device, dtype)` sized to
//!    `plan.memory.planned_scratch_bytes` and serves zero-allocation views across layers and
//!    forward steps, eliminating per-layer intermediate churn in steady-state inference.
//! 3. **Compiled Schedule Execution**: Drives live `FusedMoe` (AFQ/GGUF) and paged attention
//!    Split-KV dispatch directly from the compiled plan's `MoeSchedule`, `split_kv`, and
//!    fail-closed speculative `StateEffect` verification.
//!
//! Controlled by `HANZO_COMPILED_GRAPH=0` for matched A/B benchmarking and immediate rollback.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use hanzo_kernel::compiler::{
    CompileError, CompiledPlan, ExecPhase, GraphCompiler, GraphIr, HwProfile, MoeSchedule, OpKind,
    PlanCacheStats, QuantFormat, StateEffect, StateKind,
};
use hanzo_ml::{DType, Device, DeviceLocation, Result, Tensor};
use serde::{Deserialize, Serialize};

pub const ENV_HANZO_COMPILED_GRAPH: &str = "HANZO_COMPILED_GRAPH";

static COMPILED_GRAPH_OVERRIDE: OnceLock<Mutex<Option<bool>>> = OnceLock::new();
static COMPILED_GRAPH_ENV_DEFAULT: OnceLock<bool> = OnceLock::new();

/// Override compiled-graph execution in tests/benchmarks (`None` restores env/default).
pub fn set_compiled_graph_override(enabled: Option<bool>) {
    let mtx = COMPILED_GRAPH_OVERRIDE.get_or_init(|| Mutex::new(None));
    *mtx.lock().expect("compiled graph override lock") = enabled;
}

/// Whether the live compiled-graph executor + physical scratch arena is active (default `true`).
#[inline]
pub fn compiled_graph_enabled() -> bool {
    if let Some(mtx) = COMPILED_GRAPH_OVERRIDE.get() {
        if let Some(v) = *mtx.lock().expect("compiled graph override lock") {
            return v;
        }
    }
    *COMPILED_GRAPH_ENV_DEFAULT.get_or_init(|| {
        match std::env::var(ENV_HANZO_COMPILED_GRAPH).ok().as_deref() {
            Some("0" | "false" | "FALSE" | "no" | "off") => false,
            Some("1" | "true" | "TRUE" | "yes" | "on") => true,
            _ => true,
        }
    })
}

/// Map a probed [`crate::VulkanDeviceInfo`] to its compiler [`HwProfile`] and plan-cache tag.
pub fn detect_hw_profile_for_vulkan_info(
    info: &crate::VulkanDeviceInfo,
) -> (HwProfile, &'static str) {
    let profile = if info.is_amd_gfx1013() {
        HwProfile::AmdRdna2Console
    } else if info.is_amd_rdna35_handheld() {
        HwProfile::AmdRdna35Handheld
    } else if info.is_amd_strix_halo() {
        HwProfile::AmdRadeon8060S
    } else if info.subgroup_size == 64 {
        HwProfile::VulkanWave64
    } else {
        HwProfile::VulkanWave32
    };
    (profile, info.compiled_graph_driver_tag())
}

/// Map a probed [`crate::RocmDeviceInfo`] to its compiler [`HwProfile`] and plan-cache tag.
pub fn detect_hw_profile_for_rocm_info(info: &crate::RocmDeviceInfo) -> (HwProfile, &'static str) {
    let profile = if info.is_instinct() {
        HwProfile::AmdInstinct
    } else {
        HwProfile::AmdRadeon8060S
    };
    (profile, info.compiled_graph_driver_tag())
}

/// Map a runtime CUDA compute capability (`major * 10 + minor`, e.g. `80`..`121`) to its
/// compiler [`HwProfile`] and distinct SM driver capability tag so compiled plans never collide
/// or hardcode a single SM across Ampere (`sm_80`/`sm_86`), Ada (`sm_89`), Hopper (`sm_90`),
/// and Blackwell (`sm_100`/`sm_120`/`sm_121`).
pub fn cuda_hw_profile_for_sm(sm: Option<u32>) -> (HwProfile, &'static str) {
    match sm {
        Some(121) => (HwProfile::NvidiaGb10, "cuda-sm121"),
        Some(120) => (HwProfile::NvidiaDatacenter, "cuda-sm120"),
        Some(100) => (HwProfile::NvidiaDatacenter, "cuda-sm100"),
        Some(90) => (HwProfile::NvidiaDatacenter, "cuda-sm90"),
        Some(89) => (HwProfile::NvidiaDatacenter, "cuda-sm89"),
        Some(86) => (HwProfile::NvidiaDatacenter, "cuda-sm86"),
        Some(80) => (HwProfile::NvidiaDatacenter, "cuda-sm80"),
        Some(cap) if cap >= 121 => (HwProfile::NvidiaGb10, "cuda-sm12x-plus"),
        Some(cap) if cap >= 100 => (HwProfile::NvidiaDatacenter, "cuda-sm10x-plus"),
        Some(cap) if cap >= 90 => (HwProfile::NvidiaDatacenter, "cuda-sm9x"),
        Some(_) => (HwProfile::NvidiaDatacenter, "cuda-sm8x-or-older"),
        None => (HwProfile::NvidiaDatacenter, "cuda-generic"),
    }
}

/// Detect the compiler [`HwProfile`] and static driver capability tag for a live runtime [`Device`].
pub fn detect_hw_profile(device: &Device) -> (HwProfile, &'static str) {
    if device.is_cuda() {
        cuda_hw_profile_for_sm(crate::utils::normal::cuda_device_compute_cap(device))
    } else if device.is_metal() {
        (HwProfile::AppleM1Max, "metal-apple-silicon")
    } else if device.is_rocm() {
        if let Some(info) = crate::rocm_device_info(device) {
            detect_hw_profile_for_rocm_info(&info)
        } else {
            (HwProfile::AmdRadeon8060S, "rocm-hip-w64")
        }
    } else if device.is_vulkan() {
        if let Some(info) = crate::vulkan_device_info(device) {
            detect_hw_profile_for_vulkan_info(&info)
        } else {
            #[cfg(feature = "vulkan")]
            if let Device::Vulkan(vk) = device {
                if vk.subgroup_size() == 64 {
                    return (HwProfile::VulkanWave64, "vulkan-spirv-w64");
                }
            }
            (HwProfile::VulkanWave32, "vulkan-spirv-w32")
        }
    } else if device.is_cpu() {
        #[cfg(target_arch = "aarch64")]
        {
            (HwProfile::Arm64Neon, "cpu-arm64-neon")
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            (HwProfile::X86Avx512, "cpu-x86_64-avx512")
        }
    } else {
        (HwProfile::VulkanWave32, "generic-gpu")
    }
}

/// Convert a runtime activation [`DType`] to the compiler's [`QuantFormat`].
#[inline]
pub fn dtype_to_quant_format(dtype: DType) -> QuantFormat {
    match dtype {
        DType::F32 => QuantFormat::Fp32,
        DType::F16 => QuantFormat::Fp16,
        DType::BF16 => QuantFormat::Bf16,
        DType::F8E4M3 => QuantFormat::Fp8E4M3,
        _ => QuantFormat::Fp32,
    }
}

/// Physical scratch buffer arena telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScratchArenaStats {
    pub physical_alloc_calls: u64,
    pub slot_reuses: u64,
    pub peak_physical_scratch_bytes: usize,
    pub cumulative_naive_bytes: u64,
    pub cumulative_planned_bytes: u64,
}

impl ScratchArenaStats {
    /// Measured fractional reduction of planned vs naive intermediate bytes across live forwards.
    pub fn measured_reduction_ratio(&self) -> f64 {
        if self.cumulative_naive_bytes == 0
            || self.cumulative_planned_bytes >= self.cumulative_naive_bytes
        {
            return 0.0;
        }
        1.0 - (self.cumulative_planned_bytes as f64 / self.cumulative_naive_bytes as f64)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ArenaKey {
    device: DeviceLocation,
    dtype: DType,
}

struct ArenaPool {
    buffers: HashMap<ArenaKey, Tensor>,
    stats: ScratchArenaStats,
}

impl Default for ArenaPool {
    fn default() -> Self {
        Self {
            buffers: HashMap::new(),
            stats: ScratchArenaStats::default(),
        }
    }
}

/// Persistent reusable device scratch buffer pool driven by [`CompiledPlan::memory`].
///
/// Allocates at most one 256-byte-aligned backing buffer per `(device, dtype)` and grows it only
/// when a larger high-water mark is encountered. Steady-state inference reuses the same physical
/// device allocation with zero new `malloc`/`cuMemAlloc` calls.
#[derive(Default)]
pub struct PhysicalScratchArena {
    pool: Mutex<ArenaPool>,
}

impl PhysicalScratchArena {
    pub fn new() -> Self {
        Self::default()
    }

    /// Ensure the backing scratch arena for `(device, dtype)` can hold at least
    /// `planned_bytes` (aligned to 256 bytes), and return a zero-copy 1-D view of `elems`.
    pub fn acquire_view(
        &self,
        device: &Device,
        dtype: DType,
        elems: usize,
        planned_bytes: usize,
        naive_bytes: usize,
    ) -> Result<Tensor> {
        let elem_bytes = dtype.size_in_bytes().max(1);
        let required_bytes = planned_bytes.max(elems * elem_bytes).div_ceil(256) * 256;
        let required_elems = required_bytes.div_ceil(elem_bytes).max(elems.max(1));
        let key = ArenaKey {
            device: device.location(),
            dtype,
        };

        let mut pool = self.pool.lock().expect("physical scratch arena lock");
        pool.stats.cumulative_naive_bytes = pool
            .stats
            .cumulative_naive_bytes
            .saturating_add(naive_bytes as u64);
        pool.stats.cumulative_planned_bytes = pool
            .stats
            .cumulative_planned_bytes
            .saturating_add(planned_bytes as u64);

        let needs_alloc = match pool.buffers.get(&key) {
            Some(existing) => existing.elem_count() < required_elems,
            None => true,
        };

        if needs_alloc {
            let buf = Tensor::zeros((required_elems,), dtype, device)?;
            let alloc_bytes = required_elems * elem_bytes;
            pool.stats.physical_alloc_calls += 1;
            if alloc_bytes > pool.stats.peak_physical_scratch_bytes {
                pool.stats.peak_physical_scratch_bytes = alloc_bytes;
            }
            pool.buffers.insert(key.clone(), buf);
        } else {
            pool.stats.slot_reuses += 1;
        }

        let buf = pool.buffers.get(&key).expect("just inserted");
        if elems == 0 {
            buf.narrow(0, 0, 0)
        } else {
            buf.narrow(0, 0, elems)
        }
    }

    pub fn stats(&self) -> ScratchArenaStats {
        self.pool.lock().expect("physical scratch arena lock").stats
    }

    pub fn clear(&self) {
        let mut pool = self.pool.lock().expect("physical scratch arena lock");
        pool.buffers.clear();
        pool.stats = ScratchArenaStats::default();
    }
}

/// Live Zen 7 MoE layer descriptor lowered into [`GraphIr`] for compilation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Zen7MoeLayerSpec {
    pub num_tokens: usize,
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub num_experts: usize,
    pub topk: usize,
    pub weight_fmt: QuantFormat,
    pub act_dtype: DType,
    pub has_shared: bool,
    pub ctx_len: usize,
    pub overlay_rev: u32,
    pub speculative: bool,
    pub checkpointed: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct FastMoePlanKey {
    device: DeviceLocation,
    spec: Zen7MoeLayerSpec,
}

/// Combined live telemetry from [`CompiledGraphRuntime`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct CompiledRuntimeStats {
    pub compiled_moe_dispatches: u64,
    pub compiled_attn_dispatches: u64,
    pub speculative_verify_rejections: u64,
    pub plan_cache_hits: u64,
    pub plan_cache_misses: u64,
    pub plan_cache_entries: usize,
    pub plan_cache_hash_collisions: u64,
    pub scratch: ScratchArenaStats,
}

/// Process-wide or per-model compiled execution runtime connecting `GraphCompiler`,
/// `PhysicalScratchArena`, and live `hanzo-engine` model layers.
#[derive(Default)]
pub struct CompiledGraphRuntime {
    compiler: GraphCompiler,
    arena: PhysicalScratchArena,
    fast_moe_cache: RwLock<HashMap<FastMoePlanKey, Arc<CompiledPlan>>>,
    fast_plan_hits: AtomicU64,
    moe_dispatches: AtomicU64,
    attn_dispatches: AtomicU64,
    spec_rejections: AtomicU64,
}

impl CompiledGraphRuntime {
    pub fn new() -> Self {
        Self::default()
    }

    /// Zero-allocation steady-state lookup for a compiled Zen 7 MoE layer plan.
    ///
    /// On cache hit (shared `RwLock` read), avoids rebuilding `GraphIr`, avoids heap `String`
    /// allocations, and avoids re-running SHA-256 on every layer/token. On first encounter of a
    /// `(device, spec)` tuple, compiles through the full SHA-256 collision-verified
    /// [`GraphCompiler`] pipeline and caches the immutable [`Arc<CompiledPlan>`].
    pub fn fast_compile_zen7_moe_layer(
        &self,
        device: &Device,
        spec: &Zen7MoeLayerSpec,
    ) -> std::result::Result<(Arc<CompiledPlan>, bool), CompileError> {
        let key = FastMoePlanKey {
            device: device.location(),
            spec: *spec,
        };
        if let Ok(cache) = self.fast_moe_cache.read() {
            if let Some(plan) = cache.get(&key) {
                self.fast_plan_hits.fetch_add(1, Ordering::Relaxed);
                return Ok((Arc::clone(plan), true));
            }
        }
        let (plan, hit) = self.compile_zen7_moe_layer(device, spec)?;
        let arc = Arc::new(plan);
        if let Ok(mut cache) = self.fast_moe_cache.write() {
            // Bound fast-cache growth for arbitrary prefill lengths while keeping all steady-state
            // decode and common prefill shapes hot.
            if cache.len() >= 1024 {
                cache.clear();
            }
            cache.insert(key, Arc::clone(&arc));
        }
        Ok((arc, hit))
    }

    /// Record a GGUF MoE dispatch using a cached compiled plan without locking the scratch arena
    /// when the native GGUF kernel manages its own internal Q8_1 staging.
    #[inline]
    pub fn record_gguf_moe_dispatch(&self) {
        self.moe_dispatches.fetch_add(1, Ordering::Relaxed);
    }

    /// Build and compile the [`CompiledPlan`] for a live Zen 7 MoE layer.
    pub fn compile_zen7_moe_layer(
        &self,
        device: &Device,
        spec: &Zen7MoeLayerSpec,
    ) -> std::result::Result<(CompiledPlan, bool), CompileError> {
        let (hw, driver_tag) = detect_hw_profile(device);
        let act_fmt = dtype_to_quant_format(spec.act_dtype);

        let mut ir = GraphIr::new().with_driver_caps(driver_tag);
        ir.overlay_rev = spec.overlay_rev;

        if spec.checkpointed {
            ir.push_op(
                OpKind::StateBarrier,
                vec![],
                vec![],
                vec![
                    StateEffect::Checkpoint(StateKind::GdnRecurrent),
                    StateEffect::Checkpoint(StateKind::GdnConv),
                    StateEffect::Checkpoint(StateKind::KvPages),
                    StateEffect::Checkpoint(StateKind::PleHistory),
                ],
                false,
            );
        }

        let x_in = ir.add_external_shaped("moe_x", vec![spec.num_tokens, spec.hidden_dim], act_fmt);
        let shared_in = if spec.has_shared {
            Some(ir.add_external_shaped(
                "moe_shared",
                vec![spec.num_tokens, spec.hidden_dim],
                act_fmt,
            ))
        } else {
            None
        };

        let bins = ir.add_temp_shaped(
            "moe_csr_bins",
            vec![spec.num_experts + 1 + 2 * spec.num_tokens * spec.topk],
            QuantFormat::Fp32,
        );
        ir.push_op(
            OpKind::MoeRouteBin {
                num_experts: spec.num_experts,
                topk: spec.topk,
            },
            vec![x_in],
            vec![bins],
            vec![],
            false,
        );

        let gate_t = ir.add_temp_shaped(
            "moe_gate",
            vec![spec.num_tokens, spec.topk, spec.inter_dim],
            act_fmt,
        );
        ir.push_op(
            OpKind::MoeGate {
                weight_fmt: spec.weight_fmt,
                num_experts: spec.num_experts,
            },
            vec![x_in, bins],
            vec![gate_t],
            vec![],
            false,
        );

        let up_t = ir.add_temp_shaped(
            "moe_up",
            vec![spec.num_tokens, spec.topk, spec.inter_dim],
            act_fmt,
        );
        ir.push_op(
            OpKind::MoeUp {
                weight_fmt: spec.weight_fmt,
                num_experts: spec.num_experts,
            },
            vec![x_in, bins],
            vec![up_t],
            vec![],
            false,
        );

        let act_t = ir.add_temp_shaped(
            "moe_act",
            vec![spec.num_tokens, spec.topk, spec.inter_dim],
            act_fmt,
        );
        ir.push_op(
            OpKind::SwiGlu,
            vec![gate_t, up_t],
            vec![act_t],
            vec![],
            false,
        );

        let down_t = ir.add_temp_shaped(
            "moe_down",
            vec![spec.num_tokens, spec.topk, spec.hidden_dim],
            act_fmt,
        );
        ir.push_op(
            OpKind::MoeDown {
                weight_fmt: spec.weight_fmt,
                num_experts: spec.num_experts,
            },
            vec![act_t, bins],
            vec![down_t],
            vec![],
            false,
        );

        let mut combine_inputs = vec![down_t];
        if let Some(sh) = shared_in {
            combine_inputs.push(sh);
        }
        let out_t = ir.add_temp_shaped("moe_out", vec![spec.num_tokens, spec.hidden_dim], act_fmt);
        ir.push_op(
            OpKind::MoeWeightedCombine,
            combine_inputs,
            vec![out_t],
            vec![],
            false,
        );
        ir.mark_output(out_t);

        let phase = if spec.speculative {
            ExecPhase::SpecVerify {
                batch: 1,
                draft_len: spec.num_tokens.max(1),
                ctx_len: spec.ctx_len,
            }
        } else if spec.num_tokens <= 16 {
            ExecPhase::Decode {
                batch: spec.num_tokens.max(1),
                ctx_len: spec.ctx_len,
            }
        } else {
            ExecPhase::Prefill {
                tokens: spec.num_tokens,
                ctx_len: spec.ctx_len,
            }
        };

        let res = self.compiler.compile(&ir, hw, phase, None);
        if res.is_err() {
            self.spec_rejections.fetch_add(1, Ordering::Relaxed);
        }
        res
    }

    /// Build and compile an attention/hybrid-state layer plan to obtain the hardware-specialized
    /// Split-KV factor and enforce fail-closed speculative state-effect verification.
    #[allow(clippy::too_many_arguments)]
    pub fn compile_zen7_attention_layer(
        &self,
        device: &Device,
        num_tokens: usize,
        ctx_len: usize,
        head_dim: usize,
        gqa_ratio: usize,
        act_dtype: DType,
        overlay_rev: u32,
        speculative: bool,
        checkpointed: bool,
    ) -> std::result::Result<(CompiledPlan, bool), CompileError> {
        let (hw, driver_tag) = detect_hw_profile(device);
        let act_fmt = dtype_to_quant_format(act_dtype);

        let mut ir = GraphIr::new().with_driver_caps(driver_tag);
        ir.overlay_rev = overlay_rev;
        if checkpointed {
            ir.push_op(
                OpKind::StateBarrier,
                vec![],
                vec![],
                vec![
                    StateEffect::Checkpoint(StateKind::KvPages),
                    StateEffect::Checkpoint(StateKind::GdnRecurrent),
                    StateEffect::Checkpoint(StateKind::GdnConv),
                    StateEffect::Checkpoint(StateKind::PleHistory),
                ],
                false,
            );
        }
        let q = ir.add_external_shaped("attn_q", vec![num_tokens, head_dim * gqa_ratio], act_fmt);
        let y = ir.add_temp_shaped("attn_out", vec![num_tokens, head_dim * gqa_ratio], act_fmt);
        ir.push_op(
            OpKind::QsaLsaAttn {
                head_dim,
                gqa_ratio,
            },
            vec![q],
            vec![y],
            vec![
                StateEffect::Read(StateKind::KvPages),
                StateEffect::Write(StateKind::KvPages),
            ],
            false,
        );
        ir.mark_output(y);

        let phase = if speculative {
            ExecPhase::SpecVerify {
                batch: 1,
                draft_len: num_tokens.max(1),
                ctx_len,
            }
        } else if num_tokens <= 4 {
            ExecPhase::Decode {
                batch: num_tokens.max(1),
                ctx_len,
            }
        } else {
            ExecPhase::Prefill {
                tokens: num_tokens,
                ctx_len,
            }
        };

        let res = self.compiler.compile(&ir, hw, phase, None);
        match &res {
            Ok(_) => {
                self.attn_dispatches.fetch_add(1, Ordering::Relaxed);
            }
            Err(_) => {
                self.spec_rejections.fetch_add(1, Ordering::Relaxed);
            }
        }
        res
    }

    /// Extract the compiled MoE schedule selected by `GraphCompiler` from a [`CompiledPlan`].
    pub fn moe_schedule(plan: &CompiledPlan) -> MoeSchedule {
        plan.steps
            .iter()
            .find_map(|s| s.moe_schedule)
            .unwrap_or(MoeSchedule::FusedDecodeWeighted)
    }

    /// Whether the compiled plan fused `MoeDown + MoeWeightedCombine` into a single pass.
    pub fn uses_fused_down_combine(plan: &CompiledPlan) -> bool {
        plan.steps
            .iter()
            .any(|s| matches!(s.op, OpKind::FusedMoeDownCombine { .. }))
    }

    /// Reserve/reuse the physical scratch backing view for a compiled plan and record a live
    /// MoE dispatch. Returns a zero-copy view sized to the plan's planned scratch bytes.
    pub fn record_moe_execution(
        &self,
        device: &Device,
        dtype: DType,
        plan: &CompiledPlan,
    ) -> Result<Tensor> {
        self.moe_dispatches.fetch_add(1, Ordering::Relaxed);
        let elem_bytes = dtype.size_in_bytes().max(1);
        let elems = plan.memory.planned_scratch_bytes.div_ceil(elem_bytes);
        self.arena.acquire_view(
            device,
            dtype,
            elems,
            plan.memory.planned_scratch_bytes,
            plan.memory.naive_intermediate_bytes,
        )
    }

    /// Access the underlying physical scratch arena.
    pub fn arena(&self) -> &PhysicalScratchArena {
        &self.arena
    }

    /// Snapshot live compiler + physical scratch arena telemetry.
    pub fn stats(&self) -> CompiledRuntimeStats {
        let pc: PlanCacheStats = self.compiler.stats();
        CompiledRuntimeStats {
            compiled_moe_dispatches: self.moe_dispatches.load(Ordering::Relaxed),
            compiled_attn_dispatches: self.attn_dispatches.load(Ordering::Relaxed),
            speculative_verify_rejections: self.spec_rejections.load(Ordering::Relaxed),
            plan_cache_hits: pc.hits + self.fast_plan_hits.load(Ordering::Relaxed),
            plan_cache_misses: pc.misses,
            plan_cache_entries: pc.entries,
            plan_cache_hash_collisions: pc.hash_collisions,
            scratch: self.arena.stats(),
        }
    }
}

static GLOBAL_COMPILED_RUNTIME: OnceLock<CompiledGraphRuntime> = OnceLock::new();

/// Process-wide compiled graph runtime shared across Zen 7 layers.
pub fn global_compiled_graph_runtime() -> &'static CompiledGraphRuntime {
    GLOBAL_COMPILED_RUNTIME.get_or_init(CompiledGraphRuntime::new)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compiled_graph_runtime_plans_fuses_and_reuses_physical_scratch_arena() -> Result<()> {
        let rt = CompiledGraphRuntime::new();
        let dev = Device::Cpu;
        let decode_spec = Zen7MoeLayerSpec {
            num_tokens: 1,
            hidden_dim: 2048,
            inter_dim: 512,
            num_experts: 128,
            topk: 8,
            weight_fmt: QuantFormat::Afq {
                bits: 4,
                group_size: 64,
            },
            act_dtype: DType::BF16,
            has_shared: true,
            ctx_len: 8192,
            overlay_rev: 1,
            speculative: false,
            checkpointed: false,
        };

        // 1. First decode compile is a miss; fuses Gate+Up+SwiGLU and Down+Combine (6 -> 3 ops)
        let (plan1, hit1) = rt.compile_zen7_moe_layer(&dev, &decode_spec).unwrap();
        assert!(!hit1);
        assert_eq!(plan1.original_op_count, 6);
        assert_eq!(plan1.fused_op_count, 3);
        assert!(CompiledGraphRuntime::uses_fused_down_combine(&plan1));
        assert!(plan1.memory.reduction_ratio() >= 0.70);

        // 2. Simulate 48 layers of steady-state decode: 1 physical alloc, 47 zero-alloc reuses!
        for _ in 0..48 {
            let (p, _) = rt.compile_zen7_moe_layer(&dev, &decode_spec).unwrap();
            let view = rt.record_moe_execution(&dev, DType::BF16, &p)?;
            assert!(view.elem_count() > 0);
        }
        let st = rt.stats();
        assert_eq!(st.compiled_moe_dispatches, 48);
        assert_eq!(st.plan_cache_hits, 48);
        assert_eq!(st.plan_cache_misses, 1);
        assert_eq!(st.plan_cache_hash_collisions, 0);
        assert_eq!(st.scratch.physical_alloc_calls, 1);
        assert_eq!(st.scratch.slot_reuses, 47);
        assert!(st.scratch.measured_reduction_ratio() >= 0.70);

        // 3. Prefill (T=32) compiles CSR-grouped BM=4 schedule with Down separated from Combine
        let prefill_spec = Zen7MoeLayerSpec {
            num_tokens: 32,
            ..decode_spec
        };
        let (pf_plan, pf_hit) = rt.compile_zen7_moe_layer(&dev, &prefill_spec).unwrap();
        assert!(!pf_hit);
        assert!(!CompiledGraphRuntime::uses_fused_down_combine(&pf_plan));
        assert!(matches!(
            CompiledGraphRuntime::moe_schedule(&pf_plan),
            MoeSchedule::CsrGroupedPrefill { .. }
        ));

        // 4. Speculative attention verification fails closed without checkpoint, passes with it
        let err = rt
            .compile_zen7_attention_layer(&dev, 8, 16_384, 128, 8, DType::BF16, 1, true, false)
            .unwrap_err();
        assert!(matches!(
            err,
            CompileError::UncheckpointedSpeculativeMutation(StateKind::KvPages)
        ));
        let (attn_plan, _) = rt
            .compile_zen7_attention_layer(&dev, 8, 16_384, 128, 8, DType::BF16, 1, true, true)
            .unwrap();
        assert!(attn_plan.steps.iter().any(|s| s.split_kv.is_some()));
        assert_eq!(rt.stats().speculative_verify_rejections, 1);
        Ok(())
    }

    #[test]
    fn fast_moe_plan_cache_serves_steady_state_without_recompilation() -> Result<()> {
        let rt = CompiledGraphRuntime::new();
        let dev = Device::Cpu;
        let spec = Zen7MoeLayerSpec {
            num_tokens: 1,
            hidden_dim: 2048,
            inter_dim: 512,
            num_experts: 256,
            topk: 8,
            weight_fmt: QuantFormat::Q4K,
            act_dtype: DType::BF16,
            has_shared: true,
            ctx_len: 4096,
            overlay_rev: 0,
            speculative: false,
            checkpointed: false,
        };

        let (p0, hit0) = rt.fast_compile_zen7_moe_layer(&dev, &spec).unwrap();
        assert!(!hit0);
        for _ in 0..40 {
            let (p, hit) = rt.fast_compile_zen7_moe_layer(&dev, &spec).unwrap();
            assert!(hit);
            assert!(Arc::ptr_eq(&p0, &p));
            rt.record_gguf_moe_dispatch();
        }
        let st = rt.stats();
        assert_eq!(st.plan_cache_misses, 1);
        assert_eq!(st.plan_cache_hits, 40);
        assert_eq!(st.compiled_moe_dispatches, 40);
        assert_eq!(st.scratch.physical_alloc_calls, 0);
        Ok(())
    }

    #[test]
    fn detect_hw_profile_for_rocm_distinguishes_instinct_and_rdna_generations() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let cases = [
            (
                "AMD Instinct MI355X",
                "gfx950",
                288 * GIB,
                HwProfile::AmdInstinct,
                "rocm-cdna4-w64",
            ),
            (
                "AMD Instinct MI300X",
                "gfx942:sramecc+:xnack-",
                192 * GIB,
                HwProfile::AmdInstinct,
                "rocm-cdna3-w64",
            ),
            (
                "AMD Instinct MI250X",
                "gfx90a",
                64 * GIB,
                HwProfile::AmdInstinct,
                "rocm-cdna2-w64",
            ),
            (
                "AMD Radeon RX 9070 XT",
                "gfx1201",
                16 * GIB,
                HwProfile::AmdRadeon8060S,
                "rocm-rdna4-w32",
            ),
            (
                "AMD Radeon 8060S Graphics",
                "gfx1151",
                128 * GIB,
                HwProfile::AmdRadeon8060S,
                "rocm-rdna35-w32",
            ),
            (
                "AMD Radeon RX 7900 XTX",
                "gfx1100",
                24 * GIB,
                HwProfile::AmdRadeon8060S,
                "rocm-rdna3-w32",
            ),
        ];
        for (name, arch, vram, expected_hw, expected_tag) in cases {
            let info = crate::classify_rocm_device(
                0, name, arch, vram, None, None, None, None, None, None,
            );
            let (hw, tag) = detect_hw_profile_for_rocm_info(&info);
            assert_eq!(hw, expected_hw, "hw profile mismatch for {name}");
            assert_eq!(tag, expected_tag, "driver tag mismatch for {name}");
        }
    }

    #[test]
    fn cuda_hw_profile_distinguishes_all_supported_sms() {
        let cases = [
            (Some(80), HwProfile::NvidiaDatacenter, "cuda-sm80"),
            (Some(86), HwProfile::NvidiaDatacenter, "cuda-sm86"),
            (Some(89), HwProfile::NvidiaDatacenter, "cuda-sm89"),
            (Some(90), HwProfile::NvidiaDatacenter, "cuda-sm90"),
            (Some(100), HwProfile::NvidiaDatacenter, "cuda-sm100"),
            (Some(120), HwProfile::NvidiaDatacenter, "cuda-sm120"),
            (Some(121), HwProfile::NvidiaGb10, "cuda-sm121"),
            (None, HwProfile::NvidiaDatacenter, "cuda-generic"),
        ];
        let mut seen_tags = std::collections::HashSet::new();
        for (sm, expected_hw, expected_tag) in cases {
            let (hw, tag) = cuda_hw_profile_for_sm(sm);
            assert_eq!(hw, expected_hw, "SM {sm:?} HwProfile mismatch");
            assert_eq!(tag, expected_tag, "SM {sm:?} driver tag mismatch");
            assert!(
                seen_tags.insert(tag),
                "duplicate driver tag {tag} for SM {sm:?}"
            );
        }
    }
}
