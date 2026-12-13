//! Named SwitchLinear MoE LoRA adapter registry and lazy LRU pool for Zen 7 multi-SKU serving.
//!
//! `zen7`, `zen7-coder`, and `zen7-cyber` share ~90%+ identical base weights (layers `L0..23`,
//! embeddings, vision, MTP, and the 21.7 GiB `Zen7-35B-A3B-PLE-Q8_0.gguf` table). Only the
//! `L24..39` routed-expert SwitchLinear LoRA deltas (`coder_multiteacher_l24_39_qlora` and
//! `cyber_l24_39_qlora_isis`) differ.
//!
//! This module provides:
//! - [`SwitchLinearAdapterSpec`]: declarative metadata for a named `L24..39` routed-expert LoRA.
//! - [`SwitchLinearExpertDelta`]: per-layer, per-projection (`gate_proj`, `up_proj`, `down_proj`)
//!   low-rank `(lora_a, lora_b, scale)` tensors with exact residual math
//!   `delta(x) = scale * (x @ A_e^T) @ B_e^T`.
//! - [`SwitchLinearAdapterRegistry`] & [`LazyAdapterPool`]: SKU-keyed registry (`zen7`,
//!   `zen7-coder`, `zen7-cyber`) with byte-budgeted LRU eviction and RAII [`AdapterPin`] guards
//!   so in-flight requests are never evicted while sharing one immutable resident backbone + PLE.

use std::collections::{HashMap, VecDeque};
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use hanzo_ml::{DType, Device, Result, Tensor};

/// Canonical routed-expert projection targeted by Zen 7 SwitchLinear QLoRA adapters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SwitchLinearProjection {
    Gate,
    Up,
    Down,
}

impl SwitchLinearProjection {
    pub fn suffix(self) -> &'static str {
        match self {
            Self::Gate => "gate_proj",
            Self::Up => "up_proj",
            Self::Down => "down_proj",
        }
    }
}

/// Declarative descriptor for a named SwitchLinear MoE LoRA adapter (e.g. `L24..=39`).
#[derive(Clone, Debug, PartialEq)]
pub struct SwitchLinearAdapterSpec {
    pub name: String,
    pub sku: String,
    pub safetensors_path: PathBuf,
    pub rank: usize,
    pub scale: f32,
    pub layers: RangeInclusive<usize>,
    pub num_experts: usize,
}

impl SwitchLinearAdapterSpec {
    /// Canonical `zen7-coder` (`coder_multiteacher_l24_39_qlora`, rank 16, scale 2.0, L24..=39).
    pub fn zen7_coder(path: impl Into<PathBuf>) -> Self {
        Self {
            name: "coder_multiteacher_l24_39_qlora".to_string(),
            sku: "zen7-coder".to_string(),
            safetensors_path: path.into(),
            rank: 16,
            scale: 2.0,
            layers: 24..=39,
            num_experts: 256,
        }
    }

    /// Canonical `zen7-cyber` (`cyber_l24_39_qlora_isis`, rank 4, scale 4.0, L24..=39).
    pub fn zen7_cyber(path: impl Into<PathBuf>) -> Self {
        Self {
            name: "cyber_l24_39_qlora_isis".to_string(),
            sku: "zen7-cyber".to_string(),
            safetensors_path: path.into(),
            rank: 4,
            scale: 4.0,
            layers: 24..=39,
            num_experts: 256,
        }
    }
}

/// Low-rank routed-expert delta for one `(layer_idx, projection)` SwitchLinear module.
///
/// Shapes:
/// - `lora_a`: `[num_experts, rank, in_dim]`
/// - `lora_b`: `[num_experts, out_dim, rank]`
#[derive(Clone, Debug)]
pub struct SwitchLinearExpertDelta {
    pub lora_a: Tensor,
    pub lora_b: Tensor,
    pub scale: f32,
}

impl SwitchLinearExpertDelta {
    pub fn new(lora_a: Tensor, lora_b: Tensor, scale: f32) -> Result<Self> {
        let a_dims = lora_a.dims3()?;
        let b_dims = lora_b.dims3()?;
        if a_dims.0 != b_dims.0 || a_dims.1 != b_dims.2 {
            hanzo_ml::bail!(
                "SwitchLinearExpertDelta shape mismatch: lora_a={:?} vs lora_b={:?}",
                a_dims,
                b_dims
            );
        }
        Ok(Self {
            lora_a,
            lora_b,
            scale,
        })
    }

    /// Exact resident byte footprint of `(lora_a, lora_b)` on its target device.
    pub fn resident_bytes(&self) -> usize {
        let a = self.lora_a.elem_count() * self.lora_a.dtype().size_in_bytes();
        let b = self.lora_b.elem_count() * self.lora_b.dtype().size_in_bytes();
        a.saturating_add(b)
    }

    /// Computes `scale * (x @ A_e^T) @ B_e^T` for a batch of tokens `x: [tokens, in_dim]`
    /// routed to expert `expert_idx`.
    pub fn apply_expert_delta(&self, x: &Tensor, expert_idx: usize) -> Result<Tensor> {
        let a_e = self.lora_a.get(expert_idx)?; // [rank, in_dim]
        let b_e = self.lora_b.get(expert_idx)?; // [out_dim, rank]
        let x_f = if x.dtype() != a_e.dtype() {
            x.to_dtype(a_e.dtype())?
        } else {
            x.clone()
        };
        let hidden = x_f.matmul(&a_e.t()?)?; // [tokens, rank]
        let delta = hidden.matmul(&b_e.t()?)?; // [tokens, out_dim]
        let scaled = (delta * f64::from(self.scale))?;
        if scaled.dtype() != x.dtype() {
            scaled.to_dtype(x.dtype())
        } else {
            Ok(scaled)
        }
    }
}

/// Fully materialized SwitchLinear MoE LoRA adapter covering a subset of layers (e.g. `L24..=39`).
#[derive(Clone, Debug)]
pub struct LoadedSwitchLinearAdapter {
    pub spec: SwitchLinearAdapterSpec,
    deltas: HashMap<(usize, SwitchLinearProjection), SwitchLinearExpertDelta>,
    total_bytes: usize,
}

impl LoadedSwitchLinearAdapter {
    pub fn from_deltas(
        spec: SwitchLinearAdapterSpec,
        deltas: HashMap<(usize, SwitchLinearProjection), SwitchLinearExpertDelta>,
    ) -> Self {
        let total_bytes = deltas
            .values()
            .map(SwitchLinearExpertDelta::resident_bytes)
            .fold(0usize, usize::saturating_add);
        Self {
            spec,
            deltas,
            total_bytes,
        }
    }

    /// Loads `L24..=39` SwitchLinear LoRA tensors from a `.safetensors` file onto `device`.
    ///
    /// Accepts both MLX-style (`layers.{L}.mlp.switch_mlp.{proj}.lora_a`) and HuggingFace/PEFT
    /// (`model.language_model.layers.{L}.mlp.experts.{proj}.lora_a`) tensor naming.
    pub fn load_safetensors(
        spec: SwitchLinearAdapterSpec,
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let tensors = hanzo_ml::safetensors::load(&spec.safetensors_path, device)?;
        let mut deltas = HashMap::new();
        for layer in spec.layers.clone() {
            for proj in [
                SwitchLinearProjection::Gate,
                SwitchLinearProjection::Up,
                SwitchLinearProjection::Down,
            ] {
                let sfx = proj.suffix();
                let candidates = [
                    (
                        format!("layers.{layer}.mlp.switch_mlp.{sfx}.lora_a"),
                        format!("layers.{layer}.mlp.switch_mlp.{sfx}.lora_b"),
                    ),
                    (
                        format!("model.language_model.layers.{layer}.mlp.switch_mlp.{sfx}.lora_a"),
                        format!("model.language_model.layers.{layer}.mlp.switch_mlp.{sfx}.lora_b"),
                    ),
                    (
                        format!("model.language_model.layers.{layer}.mlp.experts.{sfx}.lora_a"),
                        format!("model.language_model.layers.{layer}.mlp.experts.{sfx}.lora_b"),
                    ),
                ];
                if let Some((a, b)) = candidates
                    .iter()
                    .find_map(|(ka, kb)| Some((tensors.get(ka)?, tensors.get(kb)?)))
                {
                    let delta = SwitchLinearExpertDelta::new(
                        a.to_dtype(dtype)?,
                        b.to_dtype(dtype)?,
                        spec.scale,
                    )?;
                    deltas.insert((layer, proj), delta);
                }
            }
        }
        Ok(Self::from_deltas(spec, deltas))
    }

    pub fn get(
        &self,
        layer_idx: usize,
        proj: SwitchLinearProjection,
    ) -> Option<&SwitchLinearExpertDelta> {
        self.deltas.get(&(layer_idx, proj))
    }

    pub fn resident_bytes(&self) -> usize {
        self.total_bytes
    }

    pub fn module_count(&self) -> usize {
        self.deltas.len()
    }
}

/// SKU-to-adapter registry mapping `zen7`, `zen7-coder`, `zen7-cyber` onto one shared base model.
#[derive(Clone, Debug, Default)]
pub struct SwitchLinearAdapterRegistry {
    specs: HashMap<String, SwitchLinearAdapterSpec>,
}

impl SwitchLinearAdapterRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, spec: SwitchLinearAdapterSpec) {
        let key = normalize_sku(&spec.sku);
        self.specs.insert(key, spec);
    }

    pub fn resolve(&self, sku: &str) -> Option<&SwitchLinearAdapterSpec> {
        self.specs.get(&normalize_sku(sku))
    }

    pub fn list_skus(&self) -> Vec<String> {
        let mut keys: Vec<String> = self.specs.keys().cloned().collect();
        keys.sort();
        keys
    }
}

fn normalize_sku(sku: &str) -> String {
    let lower = sku.trim().to_ascii_lowercase();
    lower
        .rsplit_once('/')
        .map_or(lower.as_str(), |(_, tail)| tail)
        .to_string()
}

struct ResidentEntry {
    adapter: Arc<LoadedSwitchLinearAdapter>,
    pins: usize,
}

struct PoolState {
    resident: HashMap<String, ResidentEntry>,
    lru: VecDeque<String>,
    resident_bytes: usize,
    evictions: usize,
}

/// RAII pin keeping a loaded SwitchLinear adapter resident for the duration of an in-flight request.
pub struct AdapterPin {
    key: String,
    adapter: Arc<LoadedSwitchLinearAdapter>,
    pool: Arc<Mutex<PoolState>>,
}

impl AdapterPin {
    pub fn adapter(&self) -> &LoadedSwitchLinearAdapter {
        &self.adapter
    }
}

impl Drop for AdapterPin {
    fn drop(&mut self) {
        let mut state = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = state.resident.get_mut(&self.key) {
            entry.pins = entry.pins.saturating_sub(1);
        }
    }
}

/// Byte-budgeted lazy LRU pool for SwitchLinear MoE LoRA adapters over a single resident base.
pub struct LazyAdapterPool {
    registry: SwitchLinearAdapterRegistry,
    max_resident_bytes: usize,
    state: Arc<Mutex<PoolState>>,
}

impl LazyAdapterPool {
    pub fn new(registry: SwitchLinearAdapterRegistry, max_resident_bytes: usize) -> Self {
        Self {
            registry,
            max_resident_bytes,
            state: Arc::new(Mutex::new(PoolState {
                resident: HashMap::new(),
                lru: VecDeque::new(),
                resident_bytes: 0,
                evictions: 0,
            })),
        }
    }

    /// Acquires and pins the adapter for `sku`, loading lazily via `loader` if not resident and
    /// evicting unpinned LRU adapters to stay within `max_resident_bytes`.
    /// Returns `Ok(None)` for base SKUs (e.g. `zen7`) with no registered SwitchLinear adapter.
    pub fn acquire_with<F>(&self, sku: &str, loader: F) -> Result<Option<AdapterPin>>
    where
        F: FnOnce(&SwitchLinearAdapterSpec) -> Result<LoadedSwitchLinearAdapter>,
    {
        let key = normalize_sku(sku);
        let Some(spec) = self.registry.resolve(&key) else {
            return Ok(None);
        };

        {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = st.resident.get_mut(&key) {
                entry.pins += 1;
                let adapter = entry.adapter.clone();
                touch_lru(&mut st.lru, &key);
                return Ok(Some(AdapterPin {
                    key,
                    adapter,
                    pool: self.state.clone(),
                }));
            }
        }

        let loaded = Arc::new(loader(spec)?);
        let need_bytes = loaded.resident_bytes();

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = st.resident.get_mut(&key) {
            entry.pins += 1;
            let adapter = entry.adapter.clone();
            touch_lru(&mut st.lru, &key);
            return Ok(Some(AdapterPin {
                key,
                adapter,
                pool: self.state.clone(),
            }));
        }

        // Evict unpinned LRU entries until the new adapter fits inside `max_resident_bytes`.
        while st.resident_bytes.saturating_add(need_bytes) > self.max_resident_bytes {
            let victim = st
                .lru
                .iter()
                .find(|k| st.resident.get(*k).is_some_and(|e| e.pins == 0))
                .cloned();
            let Some(victim_key) = victim else {
                break;
            };
            st.lru.retain(|k| k != &victim_key);
            if let Some(removed) = st.resident.remove(&victim_key) {
                st.resident_bytes = st
                    .resident_bytes
                    .saturating_sub(removed.adapter.resident_bytes());
                st.evictions += 1;
            }
        }

        st.resident_bytes = st.resident_bytes.saturating_add(need_bytes);
        st.resident.insert(
            key.clone(),
            ResidentEntry {
                adapter: loaded.clone(),
                pins: 1,
            },
        );
        touch_lru(&mut st.lru, &key);

        Ok(Some(AdapterPin {
            key,
            adapter: loaded,
            pool: self.state.clone(),
        }))
    }

    /// Convenience loader reading from each spec's `.safetensors` file on disk.
    pub fn acquire(&self, sku: &str, device: &Device, dtype: DType) -> Result<Option<AdapterPin>> {
        self.acquire_with(sku, |spec| {
            LoadedSwitchLinearAdapter::load_safetensors(spec.clone(), device, dtype)
        })
    }

    pub fn resident_bytes(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resident_bytes
    }

    pub fn eviction_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .evictions
    }

    pub fn is_resident(&self, sku: &str) -> bool {
        let key = normalize_sku(sku);
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resident
            .contains_key(&key)
    }

    pub fn has_spec_file(&self, sku: &str) -> bool {
        self.registry
            .resolve(sku)
            .is_some_and(|s| Path::new(&s.safetensors_path).is_file())
    }
}

fn touch_lru(lru: &mut VecDeque<String>, key: &str) {
    lru.retain(|k| k != key);
    lru.push_back(key.to_string());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_adapter(
        spec: SwitchLinearAdapterSpec,
        num_experts: usize,
        in_dim: usize,
        out_dim: usize,
        rank: usize,
        fill_a: f32,
        fill_b: f32,
    ) -> Result<LoadedSwitchLinearAdapter> {
        let dev = Device::Cpu;
        let a = Tensor::full(fill_a, (num_experts, rank, in_dim), &dev)?;
        let b = Tensor::full(fill_b, (num_experts, out_dim, rank), &dev)?;
        let delta = SwitchLinearExpertDelta::new(a, b, spec.scale)?;
        let mut map = HashMap::new();
        map.insert((*spec.layers.start(), SwitchLinearProjection::Down), delta);
        Ok(LoadedSwitchLinearAdapter::from_deltas(spec, map))
    }

    #[test]
    fn switch_linear_delta_matches_exact_low_rank_formula() -> Result<()> {
        let dev = Device::Cpu;
        // 2 experts, rank=2, in_dim=3, out_dim=2, scale=2.0
        let a = Tensor::from_vec(
            vec![
                // expert 0: [[1,0,0],[0,1,0]]
                1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, // expert 1: [[0,1,0],[0,0,1]]
                0.0, 1.0, 0.0, 0.0, 0.0, 1.0,
            ],
            (2, 2, 3),
            &dev,
        )?;
        let b = Tensor::from_vec(
            vec![
                // expert 0: [[1,1],[0,2]]
                1.0f32, 1.0, 0.0, 2.0, // expert 1: [[2,0],[1,1]]
                2.0, 0.0, 1.0, 1.0,
            ],
            (2, 2, 2),
            &dev,
        )?;
        let delta = SwitchLinearExpertDelta::new(a, b, 2.0)?;
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], (1, 3), &dev)?;

        // Expert 0: x @ A^T = [1, 2]; @ B^T = [3, 4]; * 2.0 = [6, 8]
        let y0 = delta.apply_expert_delta(&x, 0)?.to_vec2::<f32>()?;
        assert_eq!(y0, vec![vec![6.0, 8.0]]);

        // Expert 1: x @ A^T = [2, 3]; @ B^T = [4, 5]; * 2.0 = [8, 10]
        let y1 = delta.apply_expert_delta(&x, 1)?.to_vec2::<f32>()?;
        assert_eq!(y1, vec![vec![8.0, 10.0]]);
        Ok(())
    }

    #[test]
    fn lazy_adapter_pool_shares_base_and_evicts_unpinned_lru() -> Result<()> {
        let mut reg = SwitchLinearAdapterRegistry::new();
        reg.register(SwitchLinearAdapterSpec::zen7_coder(
            "/tmp/coder.safetensors",
        ));
        reg.register(SwitchLinearAdapterSpec::zen7_cyber(
            "/tmp/cyber.safetensors",
        ));

        // Budget holds one adapter at a time (each synthetic adapter is 4*4*8 + 4*8*4 = 256 elems = 1024 B).
        let pool = LazyAdapterPool::new(reg, 1200);

        // Base SKU `zen7` needs no adapter (0 bytes).
        assert!(pool
            .acquire_with("zen7", |_| unreachable!("base needs no adapter"))?
            .is_none());

        // Load coder (1024 B) and release pin.
        {
            let pin = pool
                .acquire_with("zenlm/zen7-coder", |s| {
                    synthetic_adapter(s.clone(), 4, 8, 8, 4, 0.5, 0.25)
                })?
                .expect("coder adapter must load");
            assert_eq!(pin.adapter().module_count(), 1);
            assert!(pool.is_resident("zen7-coder"));
        }
        assert_eq!(pool.resident_bytes(), 1024);

        // Load cyber (1024 B) -> evicts unpinned coder so total stays <= 1200 B.
        let cyber_pin = pool
            .acquire_with("zen7-cyber", |s| {
                synthetic_adapter(s.clone(), 4, 8, 8, 4, 0.1, 0.2)
            })?
            .expect("cyber adapter must load");
        assert_eq!(pool.eviction_count(), 1);
        assert!(!pool.is_resident("zen7-coder"));
        assert!(pool.is_resident("zen7-cyber"));
        assert_eq!(pool.resident_bytes(), 1024);

        // While cyber is pinned, loading coder must NOT evict pinned cyber.
        let coder_pin = pool
            .acquire_with("zen7-coder", |s| {
                synthetic_adapter(s.clone(), 4, 8, 8, 4, 0.5, 0.25)
            })?
            .expect("coder reload while cyber pinned");
        assert!(pool.is_resident("zen7-cyber"));
        assert!(pool.is_resident("zen7-coder"));
        assert_eq!(pool.eviction_count(), 1);
        drop(cyber_pin);
        drop(coder_pin);
        Ok(())
    }
}
