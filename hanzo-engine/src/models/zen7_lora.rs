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

    /// Runs `load` with every projection wrapped: adapted ones get factors, the rest pass gradients.
    pub fn load<R>(&self, load: impl FnOnce() -> R) -> R {
        let (spec, experts, device) = (self.spec.clone(), self.experts, self.device.clone());
        let (modules, exact, bases) = (self.modules.clone(), self.exact, self.bases.clone());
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
                let on = spec.covers(l)
                    && ((spec.attention
                        && module.starts_with("self_attn.")
                        && module.ends_with("_proj"))
                        || (spec.shared && module.starts_with("mlp.shared_expert."))
                        || (spec.routed && switch));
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
