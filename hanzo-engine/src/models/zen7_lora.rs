//! LoRA over Zen 7's serving projections: a `QuantMethod` wrapper with a frozen quantized base.
//! Dense: A [r,in], B [out,r]. Switch (routed experts): A [E,r,in], B [E,out,r]. delta = scale * (x A^T) B^T.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::ops::RangeInclusive;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use hanzo_ml::{CpuStorage, CustomOp1, DType, Device, Layout, Result, Shape, Tensor, Var};
use hanzo_quant::projection::{self, Hook};
use hanzo_quant::{
    IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde, UnquantLinear,
};
use serde_json::json;

pub const ADAPTER_FILE: &str = "adapters.safetensors";
pub const CONFIG_FILE: &str = "adapter_config.json";

/// Which modules get factors.
#[derive(Clone, Debug, PartialEq)]
pub struct LoraSpec {
    pub rank: usize,
    pub alpha: f64,
    /// Layer-range mask.
    pub layers: RangeInclusive<usize>,
    pub attention: bool,
    pub shared: bool,
    pub routed: bool,
}

impl LoraSpec {
    pub fn scale(&self) -> f64 {
        self.alpha / self.rank as f64
    }

    pub fn covers(&self, layer: usize) -> bool {
        self.layers.contains(&layer)
    }
}

#[derive(Clone, Debug)]
pub struct Factors {
    pub a: Var,
    pub b: Var,
}

impl Factors {
    /// A uniform in +-1/sqrt(in), B zero, so the adapter starts as the base. `experts` is Some(E) for the switch shape.
    pub fn init(
        experts: Option<usize>,
        rank: usize,
        in_dim: usize,
        out_dim: usize,
        device: &Device,
    ) -> Result<Self> {
        let bound = 1.0 / (in_dim as f64).sqrt();
        let (a_shape, b_shape) = match experts {
            None => (vec![rank, in_dim], vec![out_dim, rank]),
            Some(e) => (vec![e, rank, in_dim], vec![e, out_dim, rank]),
        };
        let a = Tensor::rand(-bound, bound, a_shape, device)?.to_dtype(DType::F32)?;
        Ok(Self {
            a: Var::from_tensor(&a)?,
            b: Var::zeros(b_shape, DType::F32, device)?,
        })
    }

    pub fn from_tensors(a: &Tensor, b: &Tensor) -> Result<Self> {
        Ok(Self {
            a: Var::from_tensor(&a.to_dtype(DType::F32)?)?,
            b: Var::from_tensor(&b.to_dtype(DType::F32)?)?,
        })
    }

    pub fn experts(&self) -> Option<usize> {
        (self.a.rank() == 3).then(|| self.a.dims()[0])
    }
}

/// dx = dy W, with W dequantized on demand so no layer keeps a dense copy between forward and backward.
struct DenseBwd(Arc<dyn QuantMethod>);

impl CustomOp1 for DenseBwd {
    fn name(&self) -> &'static str {
        "zen7-lora-frozen-dense"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        hanzo_ml::bail!("the frozen base forward runs outside autograd")
    }
    fn bwd(&self, _arg: &Tensor, _res: &Tensor, grad: &Tensor) -> Result<Option<Tensor>> {
        let w = self.0.dequantize_w()?.to_dtype(grad.dtype())?;
        Ok(Some(grad.broadcast_matmul(&w)?))
    }
}

/// dx = dy W_e per routed expert, summed over slots when the input was shared across them.
struct GatherBwd {
    base: Arc<dyn QuantMethod>,
    ids: Tensor,
}

impl CustomOp1 for GatherBwd {
    fn name(&self) -> &'static str {
        "zen7-lora-frozen-gather"
    }
    fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
        hanzo_ml::bail!("the frozen base forward runs outside autograd")
    }
    fn bwd(&self, arg: &Tensor, _res: &Tensor, grad: &Tensor) -> Result<Option<Tensor>> {
        let (t, k, _) = grad.dims3()?;
        let in_dim = arg.dim(2)?;
        let w = self.base.dequantize_w()?.to_dtype(grad.dtype())?;
        let rows = by_expert(&self.ids)?;
        let g = grad.reshape((t * k, ()))?;
        let mut dx = Tensor::zeros((t * k, in_dim), grad.dtype(), grad.device())?;
        for (e, pos) in &rows {
            let rows_e = g.index_select(pos, 0)?.matmul(&w.get(*e)?)?;
            dx = dx.index_add(pos, &rows_e, 0)?;
        }
        let dx = dx.reshape((t, k, in_dim))?;
        Ok(Some(if arg.dim(1)? == 1 {
            dx.sum_keepdim(1)?
        } else {
            dx
        }))
    }
}

/// (expert, positions in the flattened [t*k] routing) for each routed expert.
fn by_expert(ids: &Tensor) -> Result<Vec<(usize, Tensor)>> {
    let flat = ids.to_dtype(DType::U32)?.flatten_all()?.to_vec1::<u32>()?;
    let mut rows: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    for (i, &e) in flat.iter().enumerate() {
        rows.entry(e as usize).or_default().push(i as u32);
    }
    rows.into_iter()
        .map(|(e, pos)| Ok((e, Tensor::new(pos, ids.device())?)))
        .collect()
}

#[derive(Debug)]
pub struct LoraQuant {
    base: Arc<dyn QuantMethod>,
    factors: Option<Factors>,
    scale: f64,
}

impl LoraQuant {
    pub fn new(base: Arc<dyn QuantMethod>, factors: Factors, scale: f64) -> Arc<dyn QuantMethod> {
        Arc::new(Self {
            base,
            factors: Some(factors),
            scale,
        })
    }

    /// A frozen base that passes its input gradient through, with no factors.
    pub fn frozen(base: Arc<dyn QuantMethod>) -> Arc<dyn QuantMethod> {
        Arc::new(Self {
            base,
            factors: None,
            scale: 0.0,
        })
    }

    /// scale * (x A^T) B^T, dense shape.
    fn delta(&self, f: &Factors, x: &Tensor) -> Result<Tensor> {
        let a = f.a.as_tensor().to_dtype(x.dtype())?;
        let b = f.b.as_tensor().to_dtype(x.dtype())?;
        x.broadcast_matmul(&a.t()?)?.broadcast_matmul(&b.t()?)? * self.scale
    }
}

impl QuantizedSerde for LoraQuant {
    fn name(&self) -> &'static str {
        "zen7-lora"
    }
}

impl QuantMethod for LoraQuant {
    fn new(_: QuantMethodConfig) -> Result<Self> {
        hanzo_ml::bail!("a LoraQuant wraps a loaded projection; build it with LoraQuant::new")
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        let w = self.base.dequantize_w()?;
        match &self.factors {
            Some(f) => w.clone() + merged_delta(f, self.scale)?.to_dtype(w.dtype())?,
            None => Ok(w),
        }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if self.factors.as_ref().is_some_and(|f| f.experts().is_some()) {
            hanzo_ml::bail!("a switch LoRA runs through gather_forward");
        }
        let y = if x.track_op() {
            let y = self.base.forward(&x.detach())?;
            x.with_bwd(&y, Arc::new(Box::new(DenseBwd(self.base.clone()))))?
        } else {
            self.base.forward(x)?
        };
        match &self.factors {
            Some(f) => {
                let d = self.delta(f, x)?.to_dtype(y.dtype())?;
                y + d
            }
            None => Ok(y),
        }
    }

    fn forward_raw(&self, x: &Tensor) -> Result<Tensor> {
        QuantMethod::forward(self, x)
    }

    fn gather_forward(&self, x: &Tensor, ids: &Tensor) -> Result<Tensor> {
        if self.factors.as_ref().is_some_and(|f| f.experts().is_none()) {
            hanzo_ml::bail!("a dense LoRA runs through forward");
        }
        let y = if x.track_op() {
            let y = self.base.gather_forward(&x.detach(), ids)?;
            let bwd = GatherBwd {
                base: self.base.clone(),
                ids: ids.clone(),
            };
            x.with_bwd(&y, Arc::new(Box::new(bwd)))?
        } else {
            self.base.gather_forward(x, ids)?
        };
        let Some(f) = &self.factors else {
            return Ok(y);
        };
        let (t, k) = ids.dims2()?;
        let in_dim = x.dim(2)?;
        let out_dim = y.dim(2)?;
        let xs = x
            .broadcast_as((t, k, in_dim))?
            .contiguous()?
            .reshape((t * k, in_dim))?;
        let a = f.a.as_tensor().to_dtype(x.dtype())?;
        let b = f.b.as_tensor().to_dtype(x.dtype())?;
        let mut delta = Tensor::zeros((t * k, out_dim), x.dtype(), x.device())?;
        for (e, pos) in by_expert(ids)? {
            let rows = xs.index_select(&pos, 0)?;
            let d = rows.matmul(&a.get(e)?.t()?)?.matmul(&b.get(e)?.t()?)?;
            delta = delta.index_add(&pos, &d, 0)?;
        }
        y.clone() + (delta.reshape((t, k, out_dim))? * self.scale)?.to_dtype(y.dtype())?
    }

    fn quantized_act_type(&self) -> Option<DType> {
        None
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        self.base.dtype_and_device()
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        self.base.add_delta_w(delta)
    }

    fn apply_isq(
        self: Arc<Self>,
        _dtype: Option<IsqType>,
        _device: Device,
        _n_quantized: &std::sync::atomic::AtomicUsize,
        _imatrix_weight: Option<Vec<f32>>,
        _guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        hanzo_ml::bail!("a LoRA-wrapped projection is not re-quantized")
    }
}

/// scale * B A: [out,in], or [E,out,in] for the switch shape.
pub fn merged_delta(f: &Factors, scale: f64) -> Result<Tensor> {
    let (a, b) = (f.a.as_tensor(), f.b.as_tensor());
    b.matmul(a)? * scale
}

/// W + scale * B A in W's dtype, the merge-out of one module.
pub fn merge_weight(w: &Tensor, f: &Factors, scale: f64) -> Result<Tensor> {
    let delta = merged_delta(f, scale)?;
    if delta.dims() != w.dims() {
        hanzo_ml::bail!(
            "adapter delta {:?} does not fit weight {:?}",
            delta.dims(),
            w.dims()
        );
    }
    (w.to_dtype(DType::F32)? + delta)?.to_dtype(w.dtype())
}

/// Builds the hook a model load runs under so its projections come out trainable.
pub struct Training {
    spec: LoraSpec,
    experts: usize,
    device: Device,
    exact: bool,
    linear_attn_out: bool,
    moe_gate: bool,
    ple_value: bool,
    ple_key: bool,
    modules: Rc<RefCell<BTreeMap<String, Factors>>>,
    bases: Rc<RefCell<BTreeMap<String, Tensor>>>,
}

impl Training {
    pub fn new(spec: LoraSpec, experts: usize, device: Device) -> Self {
        Self {
            spec,
            experts,
            device,
            exact: false,
            linear_attn_out: false,
            moe_gate: false,
            ple_value: false,
            ple_key: false,
            modules: Rc::default(),
            bases: Rc::default(),
        }
    }

    /// Dequantizes every frozen base once to dense F32, so the forward is smooth and carries no
    /// activation quantization: the model a finite-difference check can differentiate.
    pub fn exact(mut self) -> Self {
        self.exact = true;
        self
    }

    /// Also adapt `layers.{L}.linear_attn.out_proj` inside `spec.layers` (dense target supported
    /// directly by [`hanzo_quant::CompressedDeltaBundle`]).
    pub fn with_linear_attn_out(mut self, enabled: bool) -> Self {
        self.linear_attn_out = enabled;
        self
    }

    /// Also adapt `layers.{L}.mlp.gate` inside `spec.layers` (dense target supported directly by
    /// [`hanzo_quant::CompressedDeltaBundle`]).
    pub fn with_moe_gate(mut self, enabled: bool) -> Self {
        self.moe_gate = enabled;
        self
    }

    /// Also adapt the Layer-1 PLE `ple.value_proj` projection directly via autograd so trained
    /// low-rank factors can be exported directly into a [`crate::memory::MemoryBank`].
    pub fn with_ple_value(mut self, enabled: bool) -> Self {
        self.ple_value = enabled;
        self
    }

    /// Also adapt the Layer-1 PLE `ple.key_proj` projection directly via autograd.
    pub fn with_ple_key(mut self, enabled: bool) -> Self {
        self.ple_key = enabled;
        self
    }

    /// Runs `load` with every projection wrapped: adapted ones get factors, the rest pass gradients.
    pub fn load<R>(&self, load: impl FnOnce() -> R) -> R {
        let (spec, experts, device) = (self.spec.clone(), self.experts, self.device.clone());
        let (modules, exact, bases) = (self.modules.clone(), self.exact, self.bases.clone());
        let (linear_attn_out, moe_gate, ple_value, ple_key) = (
            self.linear_attn_out,
            self.moe_gate,
            self.ple_value,
            self.ple_key,
        );
        let hook: Hook = Rc::new(move |prefix, in_dim, out_dim, base| {
            let base = if exact && base.unquant_weight_bias().is_none() {
                let w = base
                    .dequantize_w()
                    .and_then(|w| w.to_dtype(DType::F32))
                    .expect("a frozen base dequantizes");
                if let Some((_, rest)) = prefix.split_once("layers.") {
                    bases
                        .borrow_mut()
                        .insert(format!("layers.{rest}"), w.clone());
                }
                UnquantLinear::new(QuantMethodConfig::Unquantized(hanzo_nn::Linear::new(
                    w, None,
                )))
                .map(|l| Arc::new(l) as Arc<dyn QuantMethod>)
                .expect("a dense base builds")
            } else {
                base
            };
            let adapted = prefix.split_once("layers.").and_then(|(_, rest)| {
                let (l, module) = rest.split_once('.')?;
                let l: usize = l.parse().ok()?;
                let switch = module.starts_with("mlp.switch_mlp.");
                let in_mask = spec.covers(l);
                let on = (in_mask
                    && ((spec.attention
                        && module.starts_with("self_attn.")
                        && module.ends_with("_proj"))
                        || (linear_attn_out && module == "linear_attn.out_proj")
                        || (spec.shared && module.starts_with("mlp.shared_expert."))
                        || (moe_gate && module == "mlp.gate")
                        || (spec.routed && switch)))
                    || (ple_value && module == "ple.value_proj")
                    || (ple_key && module == "ple.key_proj");
                on.then(|| (format!("layers.{l}.{module}"), switch))
            });
            match adapted {
                Some((key, switch)) => {
                    let f = Factors::init(
                        switch.then_some(experts),
                        spec.rank,
                        in_dim,
                        out_dim,
                        &device,
                    )
                    .expect("LoRA factors allocate");
                    let first = modules.borrow_mut().insert(key.clone(), f.clone());
                    assert!(
                        first.is_none(),
                        "{key} was built twice under one training scope"
                    );
                    LoraQuant::new(base, f, spec.scale())
                }
                None if base.unquant_weight_bias().is_some() => base,
                None => LoraQuant::frozen(base),
            }
        });
        projection::scope(hook, load)
    }

    /// The dense F32 bases an [`Self::exact`] load built, keyed `layers.{L}.{module}`.
    pub fn bases(&self) -> BTreeMap<String, Tensor> {
        self.bases.borrow().clone()
    }

    pub fn adapter(&self) -> Adapter {
        Adapter {
            spec: self.spec.clone(),
            modules: self.modules.borrow().clone(),
        }
    }
}

/// Options controlling zero-materialization [`hanzo_quant::CompressedDeltaBundle`] export.
#[derive(Clone, Debug)]
pub struct CompressedDeltaExportOptions {
    /// Target on-disk factor encoding (`FactorEncoding::Bf16` or `FactorEncoding::Int8PerRow`).
    pub encoding: hanzo_quant::FactorEncoding,
    /// Optional 64-hex SHA-256 of the parent base checkpoint embedded in safetensors `__metadata__`.
    pub parent_base_sha256: Option<String>,
    /// Optional human-readable base model identifier embedded in `__metadata__`.
    pub base_model: Option<String>,
    /// When `linear_attn.out_proj` was trained on a GGUF checkpoint (`out_v_grouped == false`),
    /// supply `(num_k_heads, num_v_heads, head_v_dim)` so exported `V` columns are transposed from
    /// tiled GGUF order into HuggingFace grouped V-head order expected by `CompressedDeltaBundle`.
    pub gdn_tiled_v_heads: Option<(usize, usize, usize)>,
}

impl Default for CompressedDeltaExportOptions {
    fn default() -> Self {
        Self {
            encoding: hanzo_quant::FactorEncoding::Bf16,
            parent_base_sha256: None,
            base_model: None,
            gdn_tiled_v_heads: None,
        }
    }
}

/// Receipt returned by [`export_lora_to_compressed_delta_bundle`].
#[derive(Clone, Debug)]
pub struct CompressedDeltaExportReport {
    pub path: std::path::PathBuf,
    pub modules_exported: usize,
    pub skipped_modules: Vec<String>,
    pub file_bytes: usize,
    pub encoding: hanzo_quant::FactorEncoding,
    pub content_sha256: String,
    pub parent_base_sha256: Option<String>,
}

/// Symmetric per-row INT8 quantization matching `hanzo_quant::compressed_delta::decode_factor`
/// (`val ≈ q_i8 * f16_scale`), returning `(raw_i8_as_u8, scales_f16)`.
pub fn quantize_factor_per_row_i8(
    vals: &[f32],
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<half::f16>) {
    let mut q_out = Vec::with_capacity(rows * cols);
    let mut scales = Vec::with_capacity(rows);
    for r in 0..rows {
        let row = &vals[r * cols..(r + 1) * cols];
        let max_abs = row.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let raw_scale = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
        let scale_f16 = half::f16::from_f32(raw_scale);
        let eff_scale = scale_f16.to_f32();
        scales.push(scale_f16);
        if eff_scale <= 0.0 {
            q_out.resize(q_out.len() + cols, 0u8);
        } else {
            let inv = 1.0 / eff_scale;
            for &v in row {
                let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                q_out.push(q as u8);
            }
        }
    }
    (q_out, scales)
}

/// Detached quantization-aware target tensor `Q(t)` in F32 on `t.device()` matching `encoding`,
/// used by `L_quantization = ||t - stop_grad(Q(t))||^2`.
pub fn fake_quantize_factor(t: &Tensor, encoding: hanzo_quant::FactorEncoding) -> Result<Tensor> {
    let det = t.detach().to_dtype(DType::F32)?;
    match encoding {
        hanzo_quant::FactorEncoding::Bf16 => det.to_dtype(DType::BF16)?.to_dtype(DType::F32),
        hanzo_quant::FactorEncoding::Int8PerRow => {
            let (rows, cols) = det.dims2()?;
            let dev = det.device().clone();
            let host = det
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            let (q, scales) = quantize_factor_per_row_i8(&host, rows, cols);
            let mut dq = Vec::with_capacity(rows * cols);
            for r in 0..rows {
                let sc = scales[r].to_f32();
                let row = &q[r * cols..(r + 1) * cols];
                for &b in row {
                    dq.push(f32::from(b as i8) * sc);
                }
            }
            Tensor::from_vec(dq, (rows, cols), &dev)
        }
        hanzo_quant::FactorEncoding::Fp8E4M3PerRow => {
            det.to_dtype(DType::BF16)?.to_dtype(DType::F32)
        }
    }
}

/// Permutes `V` (`[rank, value_dim]`) columns from GGUF tiled `[v_per_group, num_k_heads, head_v_dim]`
/// into HuggingFace grouped `[num_k_heads, v_per_group, head_v_dim]` order.
fn reorder_gdn_tiled_to_grouped(
    v: &[f32],
    rank: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    head_v_dim: usize,
) -> Result<Vec<f32>> {
    let value_dim = num_v_heads * head_v_dim;
    if v.len() != rank * value_dim || num_k_heads == 0 || !num_v_heads.is_multiple_of(num_k_heads) {
        hanzo_ml::bail!(
            "invalid GDN V-head reorder shape: len={}, rank={rank}, k={num_k_heads}, v={num_v_heads}, d={head_v_dim}",
            v.len()
        );
    }
    let v_per_group = num_v_heads / num_k_heads;
    if v_per_group == 1 {
        return Ok(v.to_vec());
    }
    let mut out = vec![0.0f32; v.len()];
    for r in 0..rank {
        let src_row = &v[r * value_dim..(r + 1) * value_dim];
        let dst_row = &mut out[r * value_dim..(r + 1) * value_dim];
        for kh in 0..num_k_heads {
            for g in 0..v_per_group {
                let src_h = g * num_k_heads + kh;
                let dst_h = kh * v_per_group + g;
                dst_row[dst_h * head_v_dim..(dst_h + 1) * head_v_dim]
                    .copy_from_slice(&src_row[src_h * head_v_dim..(src_h + 1) * head_v_dim]);
            }
        }
    }
    Ok(out)
}

/// Converts a trained Zen 7 LoRA [`Adapter`] directly into a zero-materialization
/// [`hanzo_quant::CompressedDeltaBundle`] `.safetensors` file (`U = scale * B` `[N, r]`,
/// `V = A` `[r, K]`) with `parent_base_sha256` provenance in `__metadata__`.
///
/// Supports both `FactorEncoding::Bf16` and `FactorEncoding::Int8PerRow`. Only dense projections
/// recognized by [`hanzo_quant::CompressedDeltaTarget`] (`self_attn.*_proj`,
/// `linear_attn.out_proj`, `mlp.shared_expert.*`, `mlp.gate`) are exported; any routed-expert or
/// PLE modules are listed in [`CompressedDeltaExportReport::skipped_modules`].
pub fn export_lora_to_compressed_delta_bundle(
    adapter: &Adapter,
    out_path: &Path,
    opts: &CompressedDeltaExportOptions,
) -> Result<CompressedDeltaExportReport> {
    use ::safetensors::tensor::{Dtype as StDtype, TensorView};
    use half::bf16;
    use sha2::{Digest, Sha256};

    if matches!(opts.encoding, hanzo_quant::FactorEncoding::Fp8E4M3PerRow) {
        hanzo_ml::bail!(
            "export_lora_to_compressed_delta_bundle supports Bf16 and Int8PerRow encodings"
        );
    }

    let scale = adapter.spec.scale() as f32;
    let mut owned: Vec<(String, StDtype, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut exported = 0usize;
    let mut skipped = Vec::new();

    for (key, factors) in &adapter.modules {
        if factors.experts().is_some() {
            skipped.push(key.clone());
            continue;
        }
        let Some((_layer_idx, target)) = hanzo_quant::CompressedDeltaTarget::parse_module_name(key)
        else {
            skipped.push(key.clone());
            continue;
        };

        let a_t = factors
            .a
            .as_tensor()
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        let b_t = factors
            .b
            .as_tensor()
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        let (rank_a, k_in) = a_t.dims2()?;
        let (n_out, rank_b) = b_t.dims2()?;
        if rank_a != rank_b || rank_a == 0 {
            hanzo_ml::bail!(
                "export_lora_to_compressed_delta_bundle: rank mismatch in {key}: A=({rank_a},{k_in}), B=({n_out},{rank_b})"
            );
        }

        // Exact zero-materialization algebraic identity:
        // LoRA delta(x) = scale * (x @ A^T) @ B^T = (x @ V^T) @ U^T where U = scale * B, V = A.
        let u_vals: Vec<f32> = b_t
            .flatten_all()?
            .to_vec1::<f32>()?
            .into_iter()
            .map(|v| v * scale)
            .collect();
        let mut v_vals: Vec<f32> = a_t.flatten_all()?.to_vec1::<f32>()?;
        if target == hanzo_quant::CompressedDeltaTarget::LinearAttnOut {
            if let Some((nk, nv, hd)) = opts.gdn_tiled_v_heads {
                v_vals = reorder_gdn_tiled_to_grouped(&v_vals, rank_a, nk, nv, hd)?;
            }
        }

        let mod_prefix = format!("model.{key}.delta");
        match opts.encoding {
            hanzo_quant::FactorEncoding::Bf16 => {
                let to_bf16 = |src: &[f32]| -> Vec<u8> {
                    let mut bytes = Vec::with_capacity(src.len() * 2);
                    for &x in src {
                        bytes.extend_from_slice(&bf16::from_f32(x).to_le_bytes());
                    }
                    bytes
                };
                owned.push((
                    format!("{mod_prefix}.u.data"),
                    StDtype::BF16,
                    vec![n_out, rank_a],
                    to_bf16(&u_vals),
                ));
                owned.push((
                    format!("{mod_prefix}.v.data"),
                    StDtype::BF16,
                    vec![rank_a, k_in],
                    to_bf16(&v_vals),
                ));
            }
            hanzo_quant::FactorEncoding::Int8PerRow => {
                let to_f16_bytes = |src: &[half::f16]| -> Vec<u8> {
                    let mut bytes = Vec::with_capacity(src.len() * 2);
                    for &s in src {
                        bytes.extend_from_slice(&s.to_le_bytes());
                    }
                    bytes
                };
                let (u_q, u_sc) = quantize_factor_per_row_i8(&u_vals, n_out, rank_a);
                let (v_q, v_sc) = quantize_factor_per_row_i8(&v_vals, rank_a, k_in);
                owned.push((
                    format!("{mod_prefix}.u.q"),
                    StDtype::I8,
                    vec![n_out, rank_a],
                    u_q,
                ));
                owned.push((
                    format!("{mod_prefix}.u.scale"),
                    StDtype::F16,
                    vec![n_out],
                    to_f16_bytes(&u_sc),
                ));
                owned.push((
                    format!("{mod_prefix}.v.q"),
                    StDtype::I8,
                    vec![rank_a, k_in],
                    v_q,
                ));
                owned.push((
                    format!("{mod_prefix}.v.scale"),
                    StDtype::F16,
                    vec![rank_a],
                    to_f16_bytes(&v_sc),
                ));
            }
            hanzo_quant::FactorEncoding::Fp8E4M3PerRow => unreachable!(),
        }
        exported += 1;
    }

    if exported == 0 {
        hanzo_ml::bail!(
            "export_lora_to_compressed_delta_bundle: adapter has no dense CompressedDeltaTarget modules (skipped: {:?})",
            skipped
        );
    }

    let mut metadata: HashMap<String, String> = HashMap::new();
    metadata.insert("format".into(), "hanzo-compressed-delta-v1".into());
    metadata.insert(
        "encoding".into(),
        match opts.encoding {
            hanzo_quant::FactorEncoding::Bf16 => "bf16".into(),
            hanzo_quant::FactorEncoding::Int8PerRow => "int8_per_row".into(),
            hanzo_quant::FactorEncoding::Fp8E4M3PerRow => "fp8_e4m3_per_row".into(),
        },
    );
    metadata.insert("rank".into(), adapter.spec.rank.to_string());
    metadata.insert("alpha".into(), format!("{}", adapter.spec.alpha));
    metadata.insert("scale".into(), format!("{}", adapter.spec.scale()));
    metadata.insert(
        "adapted_layer_range".into(),
        format!(
            "L{}..L{}",
            adapter.spec.layers.start(),
            adapter.spec.layers.end()
        ),
    );
    if let Some(ref sha) = opts.parent_base_sha256 {
        metadata.insert("parent_base_sha256".into(), sha.clone());
    }
    if let Some(ref bm) = opts.base_model {
        metadata.insert("base_model".into(), bm.clone());
    }

    let views: Vec<(&str, TensorView<'_>)> = owned
        .iter()
        .map(|(k, dt, sh, data)| {
            Ok((
                k.as_str(),
                TensorView::new(*dt, sh.clone(), data).map_err(hanzo_ml::Error::msg)?,
            ))
        })
        .collect::<Result<_>>()?;
    let bytes = ::safetensors::serialize(views, Some(metadata)).map_err(hanzo_ml::Error::msg)?;

    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(hanzo_ml::Error::msg)?;
    }
    std::fs::write(out_path, &bytes).map_err(hanzo_ml::Error::msg)?;

    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let content_sha256 = hex::encode(hasher.finalize());

    Ok(CompressedDeltaExportReport {
        path: out_path.to_path_buf(),
        modules_exported: exported,
        skipped_modules: skipped,
        file_bytes: bytes.len(),
        encoding: opts.encoding,
        content_sha256,
        parent_base_sha256: opts.parent_base_sha256.clone(),
    })
}

/// Converts any trained Layer-1 `ple.value_proj` LoRA factors in `adapter` into a
/// [`crate::memory::LowRankWeightDelta`] (`u: [d_out, r]`, `v: [d_in, r]`) mountable onto a
/// [`crate::memory::MemoryBank`] (`.hmem`).
pub fn export_ple_value_lora_to_low_rank_delta(
    adapter: &Adapter,
) -> Result<Option<crate::memory::LowRankWeightDelta>> {
    let Some((_, factors)) = adapter
        .modules
        .iter()
        .find(|(k, _)| k.ends_with(".ple.value_proj"))
    else {
        return Ok(None);
    };
    let scale = adapter.spec.scale() as f32;
    let a = factors
        .a
        .as_tensor()
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?;
    let b = factors
        .b
        .as_tensor()
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)?;
    let (rank, embed_dim) = a.dims2()?;
    let (hidden, rank_b) = b.dims2()?;
    if rank != rank_b || rank == 0 {
        hanzo_ml::bail!(
            "ple.value_proj rank mismatch: A=({rank},{embed_dim}), B=({hidden},{rank_b})"
        );
    }
    let u: Vec<f32> = b
        .flatten_all()?
        .to_vec1::<f32>()?
        .into_iter()
        .map(|x| x * scale)
        .collect();
    // LowRankWeightDelta expects V row-major [d_in, rank] (= A^T).
    let v = a.t()?.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
    let lr = crate::memory::LowRankWeightDelta {
        d_out: hidden,
        d_in: embed_dim,
        rank,
        u,
        v,
    };
    lr.validate()?;
    Ok(Some(lr))
}

/// Trained modules keyed `layers.{L}.{module}`, e.g. `layers.24.mlp.switch_mlp.down_proj`.
#[derive(Debug, Clone)]
pub struct Adapter {
    pub spec: LoraSpec,
    pub modules: BTreeMap<String, Factors>,
}

impl Adapter {
    pub fn params(&self) -> Vec<Var> {
        self.modules
            .values()
            .flat_map(|f| [f.a.clone(), f.b.clone()])
            .collect()
    }

    pub fn trainable_params(&self) -> usize {
        self.params().iter().map(|v| v.elem_count()).sum()
    }

    /// Exports dense modules of this adapter directly into a zero-materialization
    /// [`hanzo_quant::CompressedDeltaBundle`] safetensors file.
    pub fn export_compressed_delta_bundle(
        &self,
        out_path: &Path,
        opts: &CompressedDeltaExportOptions,
    ) -> Result<CompressedDeltaExportReport> {
        export_lora_to_compressed_delta_bundle(self, out_path, opts)
    }

    /// Writes BF16 `adapters.safetensors` and an mlx_lm-shaped `adapter_config.json`.
    pub fn save(&self, dir: &Path, base_model: &str) -> Result<()> {
        std::fs::create_dir_all(dir).map_err(hanzo_ml::Error::msg)?;
        let mut tensors = HashMap::new();
        for (key, f) in &self.modules {
            tensors.insert(
                format!("{key}.lora_a"),
                f.a.as_tensor().to_dtype(DType::BF16)?,
            );
            tensors.insert(
                format!("{key}.lora_b"),
                f.b.as_tensor().to_dtype(DType::BF16)?,
            );
        }
        hanzo_ml::safetensors::save(&tensors, dir.join(ADAPTER_FILE))?;
        let keys: Vec<String> = self
            .modules
            .keys()
            .filter_map(|k| k.split_once('.').and_then(|(_, rest)| rest.split_once('.')))
            .map(|(_, module)| module.to_string())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let cfg = json!({
            "fine_tune_type": "lora",
            "num_layers": self.spec.layers.end() - self.spec.layers.start() + 1,
            "adapted_layer_range": format!("L{}..L{}", self.spec.layers.start(), self.spec.layers.end()),
            "lora_parameters": {
                "rank": self.spec.rank,
                "scale": self.spec.scale(),
                "dropout": 0.0,
                "keys": keys,
            },
            "base_model": base_model,
            "trainable_params": self.trainable_params(),
            "adapter_dtype": "bfloat16",
        });
        let text = serde_json::to_string_pretty(&cfg).map_err(hanzo_ml::Error::msg)?;
        std::fs::write(dir.join(CONFIG_FILE), text).map_err(hanzo_ml::Error::msg)
    }

    /// Reads an adapter back as trainable F32 factors.
    pub fn load(dir: &Path, device: &Device) -> Result<Self> {
        let text = std::fs::read_to_string(dir.join(CONFIG_FILE)).map_err(hanzo_ml::Error::msg)?;
        let cfg: serde_json::Value = serde_json::from_str(&text).map_err(hanzo_ml::Error::msg)?;
        let p = &cfg["lora_parameters"];
        let rank = p["rank"]
            .as_u64()
            .ok_or_else(|| hanzo_ml::Error::msg("no rank"))? as usize;
        let scale = p["scale"]
            .as_f64()
            .ok_or_else(|| hanzo_ml::Error::msg("no scale"))?;
        let range = cfg["adapted_layer_range"]
            .as_str()
            .and_then(|r| r.strip_prefix('L')?.split_once("..L"))
            .and_then(|(a, b)| Some(a.parse().ok()?..=b.parse().ok()?))
            .ok_or_else(|| hanzo_ml::Error::msg("no adapted_layer_range"))?;
        let tensors = hanzo_ml::safetensors::load(dir.join(ADAPTER_FILE), device)?;
        let mut modules = BTreeMap::new();
        for (name, a) in &tensors {
            let Some(key) = name.strip_suffix(".lora_a") else {
                continue;
            };
            let b = tensors
                .get(&format!("{key}.lora_b"))
                .ok_or_else(|| hanzo_ml::Error::msg(format!("{key} has no lora_b")))?;
            modules.insert(key.to_string(), Factors::from_tensors(a, b)?);
        }
        Ok(Self {
            spec: LoraSpec {
                rank,
                alpha: scale * rank as f64,
                layers: range,
                attention: modules.keys().any(|k| k.contains("self_attn")),
                shared: modules.keys().any(|k| k.contains("shared_expert")),
                routed: modules.keys().any(|k| k.contains("switch_mlp")),
            },
            modules,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_quant::{QuantMethodConfig, UnquantLinear};

    fn dense_base(out: usize, inp: usize, dev: &Device) -> Arc<dyn QuantMethod> {
        let w = Tensor::randn(0f32, 0.5, (out, inp), dev).unwrap();
        Arc::new(
            UnquantLinear::new(QuantMethodConfig::Unquantized(hanzo_nn::Linear::new(
                w, None,
            )))
            .unwrap(),
        )
    }

    fn rand_factors(experts: Option<usize>, r: usize, i: usize, o: usize) -> Factors {
        let dev = Device::Cpu;
        let (a, b) = match experts {
            None => (vec![r, i], vec![o, r]),
            Some(e) => (vec![e, r, i], vec![e, o, r]),
        };
        Factors::from_tensors(
            &Tensor::randn(0f32, 0.5, a, &dev).unwrap(),
            &Tensor::randn(0f32, 0.5, b, &dev).unwrap(),
        )
        .unwrap()
    }

    /// d(loss)/d(A, B, x) against central differences, through the frozen base's own backward.
    #[test]
    fn dense_gradients_match_finite_differences() -> Result<()> {
        let dev = Device::Cpu;
        let (inp, out, r) = (6, 5, 3);
        let base = dense_base(out, inp, &dev);
        let f = rand_factors(None, r, inp, out);
        let layer = LoraQuant::new(base, f.clone(), 2.0);
        let x = Var::from_tensor(&Tensor::randn(0f32, 1.0, (4, inp), &dev)?)?;
        let loss = |layer: &Arc<dyn QuantMethod>| -> Result<f32> {
            layer
                .forward(x.as_tensor())?
                .sqr()?
                .sum_all()?
                .to_scalar::<f32>()
        };
        let grads = layer.forward(x.as_tensor())?.sqr()?.sum_all()?.backward()?;
        for (name, var) in [("a", &f.a), ("b", &f.b), ("x", &x)] {
            let g = grads
                .get(var.as_tensor())
                .expect("grad")
                .flatten_all()?
                .to_vec1::<f32>()?;
            let base_vals = var.as_tensor().flatten_all()?.to_vec1::<f32>()?;
            for i in [0, base_vals.len() / 2, base_vals.len() - 1] {
                let eps = 1e-2f32;
                let set = |d: f32| -> Result<()> {
                    let mut v = base_vals.clone();
                    v[i] += d;
                    var.set(&Tensor::from_vec(v, var.shape().clone(), &dev)?)
                };
                set(eps)?;
                let up = loss(&layer)?;
                set(-eps)?;
                let down = loss(&layer)?;
                set(0.0)?;
                let fd = (up - down) / (2.0 * eps);
                assert!(
                    (g[i] - fd).abs() <= 2e-2 * (1.0 + fd.abs()),
                    "{name}[{i}]: analytic {} vs finite difference {fd}",
                    g[i]
                );
            }
        }
        Ok(())
    }

    fn switch_base(e: usize, out: usize, inp: usize, dev: &Device) -> Arc<dyn QuantMethod> {
        let w = Tensor::randn(0f32, 0.5, (e, out, inp), dev).unwrap();
        Arc::new(
            UnquantLinear::new(QuantMethodConfig::Unquantized(hanzo_nn::Linear::new(
                w, None,
            )))
            .unwrap(),
        )
    }

    fn gather_reference(
        w: &Tensor,
        f: &Factors,
        scale: f64,
        x: &Tensor,
        ids: &[Vec<u32>],
    ) -> Result<Vec<f32>> {
        let mut out = vec![];
        for (t, row) in ids.iter().enumerate() {
            for (k, &e) in row.iter().enumerate() {
                let xi = if x.dim(1)? == 1 {
                    x.get(t)?.get(0)?
                } else {
                    x.get(t)?.get(k)?
                };
                let xi = xi.unsqueeze(0)?;
                let e = e as usize;
                let base = xi.matmul(&w.get(e)?.t()?)?;
                let d = xi
                    .matmul(&f.a.as_tensor().get(e)?.t()?)?
                    .matmul(&f.b.as_tensor().get(e)?.t()?)?;
                out.extend((base + (d * scale)?)?.flatten_all()?.to_vec1::<f32>()?);
            }
        }
        Ok(out)
    }

    #[test]
    fn switch_forward_equals_per_expert_reference_and_its_gradients_flow() -> Result<()> {
        let dev = Device::Cpu;
        let (e, inp, out, r) = (4, 6, 5, 2);
        let base = switch_base(e, out, inp, &dev);
        let w = base.dequantize_w()?;
        let f = rand_factors(Some(e), r, inp, out);
        let layer = LoraQuant::new(base, f.clone(), 1.5);
        let ids = vec![vec![0u32, 2], vec![2, 3], vec![1, 1]];
        let idt = Tensor::new(ids.clone(), &dev)?;
        let x = Var::from_tensor(&Tensor::randn(0f32, 1.0, (3, 1, inp), &dev)?)?;
        let y = layer.gather_forward(x.as_tensor(), &idt)?;
        let got = y.flatten_all()?.to_vec1::<f32>()?;
        let want = gather_reference(&w, &f, 1.5, x.as_tensor(), &ids)?;
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-4, "{g} vs {w}");
        }
        let loss = || -> Result<f32> {
            layer
                .gather_forward(x.as_tensor(), &idt)?
                .sqr()?
                .sum_all()?
                .to_scalar::<f32>()
        };
        let grads = layer
            .gather_forward(x.as_tensor(), &idt)?
            .sqr()?
            .sum_all()?
            .backward()?;
        for var in [&x, &f.b] {
            let g = grads
                .get(var.as_tensor())
                .expect("grad")
                .flatten_all()?
                .to_vec1::<f32>()?;
            let vals = var.as_tensor().flatten_all()?.to_vec1::<f32>()?;
            for i in [1, vals.len() / 2, vals.len() - 2] {
                let eps = 1e-2f32;
                let set = |d: f32| -> Result<()> {
                    let mut v = vals.clone();
                    v[i] += d;
                    var.set(&Tensor::from_vec(v, var.shape().clone(), &dev)?)
                };
                set(eps)?;
                let up = loss()?;
                set(-eps)?;
                let down = loss()?;
                set(0.0)?;
                let fd = (up - down) / (2.0 * eps);
                assert!(
                    (g[i] - fd).abs() <= 2e-2 * (1.0 + fd.abs()),
                    "[{i}] {} vs {fd}",
                    g[i]
                );
            }
        }
        Ok(())
    }

    /// Merged weights give the adapter-applied forward, dense and switch.
    #[test]
    fn merged_weights_equal_adapter_applied_forward() -> Result<()> {
        let dev = Device::Cpu;
        let (inp, out, r) = (6, 5, 3);
        let base = dense_base(out, inp, &dev);
        let f = rand_factors(None, r, inp, out);
        let layer = LoraQuant::new(base.clone(), f.clone(), 2.0);
        let x = Tensor::randn(0f32, 1.0, (4, inp), &dev)?;
        let merged = merge_weight(&base.dequantize_w()?, &f, 2.0)?;
        let want = layer.forward(&x)?;
        let got = x.matmul(&merged.t()?)?;
        let d = (want - got)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(d < 1e-4, "dense merge differs by {d}");

        let (e, inp, out, r) = (3, 4, 5, 2);
        let base = switch_base(e, out, inp, &dev);
        let f = rand_factors(Some(e), r, inp, out);
        let layer = LoraQuant::new(base.clone(), f.clone(), 0.5);
        let merged = merge_weight(&base.dequantize_w()?, &f, 0.5)?;
        let ids = vec![vec![0u32, 2], vec![1, 2]];
        let idt = Tensor::new(ids.clone(), &dev)?;
        let x = Tensor::randn(0f32, 1.0, (2, 1, inp), &dev)?;
        let got = layer
            .gather_forward(&x, &idt)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let plain = switch_base_from(merged);
        let want = plain
            .gather_forward(&x, &idt)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 1e-4, "{g} vs {w}");
        }
        Ok(())
    }

    fn switch_base_from(w: Tensor) -> Arc<dyn QuantMethod> {
        Arc::new(
            UnquantLinear::new(QuantMethodConfig::Unquantized(hanzo_nn::Linear::new(
                w, None,
            )))
            .unwrap(),
        )
    }

    #[test]
    fn adapter_round_trips_in_the_served_layout() -> Result<()> {
        let dev = Device::Cpu;
        let spec = LoraSpec {
            rank: 2,
            alpha: 4.0,
            layers: 24..=25,
            attention: false,
            shared: false,
            routed: true,
        };
        let mut modules = BTreeMap::new();
        for l in 24..=25 {
            for p in ["gate_proj", "up_proj", "down_proj"] {
                modules.insert(
                    format!("layers.{l}.mlp.switch_mlp.{p}"),
                    rand_factors(Some(4), 2, 8, 6),
                );
            }
        }
        let adapter = Adapter { spec, modules };
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::msg)?;
        adapter.save(dir.path(), "zen7-35b-a3b-bf16")?;
        let served = crate::models::zen7_adapters::LoadedSwitchLinearAdapter::load_safetensors(
            crate::models::zen7_adapters::SwitchLinearAdapterSpec {
                name: "t".into(),
                sku: "zen7".into(),
                safetensors_path: dir.path().join(ADAPTER_FILE),
                rank: 2,
                scale: 2.0,
                layers: 24..=25,
                num_experts: 4,
                parent_base_sha256: None,
                content_sha256: None,
            },
            &dev,
            DType::F32,
        )?;
        assert_eq!(served.module_count(), 6);
        let back = Adapter::load(dir.path(), &dev)?;
        assert_eq!(back.spec.rank, 2);
        assert_eq!(back.spec.scale(), 2.0);
        assert_eq!(back.spec.layers, 24..=25);
        assert_eq!(back.trainable_params(), adapter.trainable_params());
        let key = "layers.25.mlp.switch_mlp.down_proj";
        let (x, y) = (&adapter.modules[key].a, &back.modules[key].a);
        let want = x.as_tensor().to_dtype(DType::BF16)?.to_dtype(DType::F32)?;
        let d = (want - y.as_tensor())?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(d, 0.0);
        Ok(())
    }
}
