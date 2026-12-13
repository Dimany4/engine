//! Native Universal Recurrence (`zen7_loop`) for Zen 7 (`Qwen4-35B-A3B-Loop`) inside `hanzo-engine`.
//!
//! Matches `zen7_loop_weights.safetensors` tensor-for-tensor (55 tensors for `T=3`):
//! - **Open-Channel v4 `HCWorkspaceEntry`** at Core entry (`core_start`, default `L12`):
//!   - `zen7_loop.open_channel.workspace_entry.{norm_a.weight, norm_s.weight}` `[hc, d]` F32
//!   - `zen7_loop.open_channel.workspace_entry.{entry_a_t, entry_b_t}` `[2*hc*d, r]`, `[r, hc*d]` BF16/F32
//!   - `zen7_loop.open_channel.pass.{p}.workspace_entry.{gs_tanh, gm, gm_tanh}` `[hc, d]` F32
//! - **QSA-boundary `HCCrossPassMixer`** modules before `mixer_layers` (default `[15, 19, 23, 27]`):
//!   - `zen7_loop.open_channel.mixer.{lid}.{norm.weight, mix_a_t, mix_b_t}`
//!   - `zen7_loop.open_channel.pass.{p}.mixer.{lid}.{gamma, gamma_tanh, one_plus_dkappa, one_plus_dkappa_tanh}`
//! - **Zen 7 Pass-Specific Expert Router Bias (`zen7_loop.pass_bias`)**:
//!   - Shape `[num_extra_passes, core_end - core_start, num_experts]` F32, added to Core MoE router
//!     logits on recurrent passes `p = 1..num_loops-1`.
//!
//! Also accepts unprefixed `loop_adapter_mlx.safetensors` keys (`workspace_entry.*`, `mixer.*`,
//! `pass.*`, `pass_bias`) so both merged Zen 7 checkpoints and raw Open-Channel adapters load cleanly.
//!
//! **Single-pass parity guarantee:** `HANZO_ZEN7_LOOPS` / `--num-loops` defaults to `1`. When
//! `num_loops == 1`, the model skips `zen7_loop` entirely for bit-exact single-pass parity with
//! zero runtime overhead.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use hanzo_ml::{DType, Device, Result, Tensor, D};
use serde::{Deserialize, Serialize};

const RMS_EPS: f64 = 1e-6;
const DEFAULT_WEIGHTS_FILENAME: &str = "zen7_loop_weights.safetensors";

/// Process-wide CLI override set by `--num-loops <N>` (`0` = unset, fall back to `HANZO_ZEN7_LOOPS`
/// or default `1`).
static CLI_NUM_LOOPS_OVERRIDE: AtomicUsize = AtomicUsize::new(0);

/// Set the process-wide Zen 7 loop pass count override (called by CLI `--num-loops`).
pub fn set_zen7_num_loops_override(num_loops: usize) {
    CLI_NUM_LOOPS_OVERRIDE.store(num_loops.max(1), Ordering::Relaxed);
}

/// Clear the process-wide CLI loop override (mainly for deterministic unit tests).
pub fn clear_zen7_num_loops_override() {
    CLI_NUM_LOOPS_OVERRIDE.store(0, Ordering::Relaxed);
}

/// Resolve the active Zen 7 loop count: CLI `--num-loops` > `HANZO_ZEN7_LOOPS` env > default `1`.
pub fn resolve_zen7_num_loops() -> usize {
    let cli = CLI_NUM_LOOPS_OVERRIDE.load(Ordering::Relaxed);
    if cli >= 1 {
        return cli;
    }
    if let Ok(raw) = std::env::var("HANZO_ZEN7_LOOPS") {
        if let Ok(parsed) = raw.trim().parse::<usize>() {
            return parsed.max(1);
        }
    }
    1
}

/// Configuration block stored under `config.json["zen7_loop"]` (or constructed programmatically).
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Zen7LoopConfig {
    #[serde(default)]
    pub architecture: Option<String>,
    #[serde(default = "default_weights_file")]
    pub weights_file: String,
    #[serde(default = "default_num_passes")]
    pub num_passes: usize,
    #[serde(default = "default_core_start")]
    pub core_start: usize,
    #[serde(default = "default_core_end")]
    pub core_end: usize,
    #[serde(default = "default_mixer_layers")]
    pub mixer_layers: Vec<usize>,
    #[serde(default = "default_s_hat_mode")]
    pub s_hat_mode: String,
    #[serde(default = "default_true")]
    pub delta_rms_match: bool,
    #[serde(default)]
    pub pass_bias_shape: Option<Vec<usize>>,
}

fn default_weights_file() -> String {
    DEFAULT_WEIGHTS_FILENAME.to_string()
}
fn default_num_passes() -> usize {
    3
}
fn default_core_start() -> usize {
    12
}
fn default_core_end() -> usize {
    28
}
fn default_mixer_layers() -> Vec<usize> {
    vec![15, 19, 23, 27]
}
fn default_s_hat_mode() -> String {
    "rms_match".to_string()
}
fn default_true() -> bool {
    true
}

impl Default for Zen7LoopConfig {
    fn default() -> Self {
        Self {
            architecture: Some("Zen7-35B-A3B-Loop".to_string()),
            weights_file: default_weights_file(),
            num_passes: default_num_passes(),
            core_start: default_core_start(),
            core_end: default_core_end(),
            mixer_layers: default_mixer_layers(),
            s_hat_mode: default_s_hat_mode(),
            delta_rms_match: true,
            pass_bias_shape: None,
        }
    }
}

/// Per-stream FP32 RMSNorm with `(1.0 + weight)` parameterization matching Open-Channel v4.
/// Input `x4`: `[B, S, hc, d]` F32, `weight`: `[hc, d]` F32.
fn grouped_rms_norm_zero_centered(x4: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let sq = x4.sqr()?;
    let mean_sq = sq.mean_keepdim(D::Minus1)?;
    let inv_rms = (mean_sq + RMS_EPS)?.sqrt()?.recip()?;
    let scale = (weight.to_dtype(DType::F32)? + 1.0)?;
    x4.broadcast_mul(&inv_rms)?.broadcast_mul(&scale)
}

/// Match per-stream RMS of `src` (`[B, S, hc, d]` F32) to `ref_t` (`[B, S, hc, d]` F32) along `D::Minus1`.
fn rms_match(src: &Tensor, ref_t: &Tensor) -> Result<Tensor> {
    let src_rms = (src.sqr()?.mean_keepdim(D::Minus1)? + RMS_EPS)?.sqrt()?;
    let ref_rms = (ref_t.sqr()?.mean_keepdim(D::Minus1)? + RMS_EPS)?.sqrt()?;
    src.broadcast_mul(&ref_rms.broadcast_div(&src_rms)?)
}

/// Open-Channel v4 4-stream HyperConnection Workspace Entry applied before Core entry `core_start`.
pub struct HCWorkspaceEntry {
    hc: usize,
    d: usize,
    s_hat_mode: String,
    delta_rms_match: bool,
    norm_a_weight: Tensor,
    norm_s_weight: Tensor,
    entry_a_t: Tensor,
    entry_b_t: Tensor,
    gs_tanh: HashMap<usize, Tensor>,
    gm: HashMap<usize, Tensor>,
    gm_tanh: HashMap<usize, Tensor>,
}

impl HCWorkspaceEntry {
    /// Fuse `anchor` (Prelude exit) and `s_prev` (previous Core exit), both shaped `[B, S, hc, d]`,
    /// for 1-based recurrent pass `pass_id >= 1`.
    pub fn forward(&self, anchor: &Tensor, s_prev: &Tensor, pass_id: usize) -> Result<Tensor> {
        let Some(&max_p) = self.gs_tanh.keys().max() else {
            return Ok(anchor.clone());
        };
        let p_key = pass_id.clamp(1, max_p);
        let gs = &self.gs_tanh[&p_key];
        let gm = if self.delta_rms_match {
            &self.gm_tanh[&p_key]
        } else {
            &self.gm[&p_key]
        };

        let orig_dtype = anchor.dtype();
        let (b, s, hc, d) = anchor.dims4()?;
        if hc != self.hc || d != self.d {
            hanzo_ml::bail!(
                "zen7_loop workspace_entry shape mismatch: got ({hc}, {d}), expected ({}, {})",
                self.hc,
                self.d
            );
        }
        let sdim = hc * d;

        let af = anchor.to_dtype(DType::F32)?;
        let sf = s_prev.to_dtype(DType::F32)?;
        let na = grouped_rms_norm_zero_centered(&af, &self.norm_a_weight)?;
        let ns = grouped_rms_norm_zero_centered(&sf, &self.norm_s_weight)?;

        let s_hat = if self.s_hat_mode == "mul_ref_rms" {
            let ref_rms = (af.sqr()?.mean_keepdim(D::Minus1)? + RMS_EPS)?.sqrt()?;
            ns.broadcast_mul(&ref_rms)?
        } else {
            rms_match(&ns, &af)?
        };

        // Exact reference concatenation order: `[ns, na]` flattened to `[B*S, 2*hc*d]`.
        let ns_flat = ns.reshape((b * s, sdim))?;
        let na_flat = na.reshape((b * s, sdim))?;
        let cat_flat = Tensor::cat(&[&ns_flat, &na_flat], D::Minus1)?;

        let proj_dtype = self.entry_a_t.dtype();
        let delta = cat_flat
            .to_dtype(proj_dtype)?
            .matmul(&self.entry_a_t)?
            .matmul(&self.entry_b_t)?
            .to_dtype(DType::F32)?
            .reshape((b, s, hc, d))?;

        let delta = if self.delta_rms_match {
            rms_match(&delta, &af)?
        } else {
            delta
        };

        let diff = (&s_hat - &af)?;
        let out = ((&af + gs.broadcast_mul(&diff)?)? + gm.broadcast_mul(&delta)?)?;
        out.to_dtype(orig_dtype)
    }
}

/// Open-Channel v4 QSA-boundary cross-pass mixer inserted before `mixer_layers`.
pub struct HCCrossPassMixer {
    hc: usize,
    d: usize,
    delta_rms_match: bool,
    norm_weight: Tensor,
    mix_a_t: Tensor,
    mix_b_t: Tensor,
    gamma: HashMap<usize, Tensor>,
    gamma_tanh: HashMap<usize, Tensor>,
    one_plus_dkappa: HashMap<usize, Tensor>,
    one_plus_dkappa_tanh: HashMap<usize, Tensor>,
}

impl HCCrossPassMixer {
    /// Mix current stream `x` with previous-pass core exit `m_prev` (both `[B, S, hc, d]`).
    pub fn forward(&self, x: &Tensor, m_prev: &Tensor, pass_id: usize) -> Result<Tensor> {
        let Some(&max_p) = self.gamma_tanh.keys().max() else {
            return Ok(x.clone());
        };
        let p_key = pass_id.clamp(1, max_p);
        let g = if self.delta_rms_match {
            &self.gamma_tanh[&p_key]
        } else {
            &self.gamma[&p_key]
        };
        let scale = if self.delta_rms_match {
            &self.one_plus_dkappa_tanh[&p_key]
        } else {
            &self.one_plus_dkappa[&p_key]
        };

        let orig_dtype = x.dtype();
        let (b, s, hc, d) = x.dims4()?;
        if hc != self.hc || d != self.d {
            hanzo_ml::bail!(
                "zen7_loop mixer shape mismatch: got ({hc}, {d}), expected ({}, {})",
                self.hc,
                self.d
            );
        }
        let sdim = hc * d;

        let m4 = m_prev.to_dtype(DType::F32)?;
        let u_flat =
            grouped_rms_norm_zero_centered(&m4, &self.norm_weight)?.reshape((b * s, sdim))?;

        let proj_dtype = self.mix_a_t.dtype();
        let delta4 = u_flat
            .to_dtype(proj_dtype)?
            .matmul(&self.mix_a_t)?
            .matmul(&self.mix_b_t)?
            .to_dtype(DType::F32)?
            .reshape((b, s, hc, d))?;

        let x4 = x.to_dtype(DType::F32)?;
        let delta4 = if self.delta_rms_match {
            rms_match(&delta4, &x4)?
        } else {
            delta4
        };

        let out4 = (scale.broadcast_mul(&x4)? + g.broadcast_mul(&delta4)?)?;
        out4.to_dtype(orig_dtype)
    }
}

/// Complete native Zen 7 recurrence runtime loaded from `zen7_loop_weights.safetensors`.
pub struct Zen7LoopRuntime {
    pub cfg: Zen7LoopConfig,
    pub workspace_entry: HCWorkspaceEntry,
    pub mixers: HashMap<usize, HCCrossPassMixer>,
    /// Optional `[num_extra_passes, core_end - core_start, num_experts]` F32 router bias.
    pub pass_bias: Option<Tensor>,
}

fn take_tensor(
    tensors: &HashMap<String, Tensor>,
    prefixed_key: &str,
    fallback_key: &str,
    dev: &Device,
    force_f32: bool,
) -> Result<Tensor> {
    let t = tensors
        .get(prefixed_key)
        .or_else(|| tensors.get(fallback_key))
        .ok_or_else(|| {
            hanzo_ml::Error::Msg(format!(
                "zen7_loop weights missing required tensor `{prefixed_key}` (or `{fallback_key}`)"
            ))
        })?;
    let t = t.to_device(dev)?;
    if force_f32 {
        t.to_dtype(DType::F32)
    } else {
        Ok(t)
    }
}

impl Zen7LoopRuntime {
    /// Discover a sibling `zen7_loop_weights.safetensors` alongside model shard files.
    pub fn discover_weights_path(
        weights: &[PathBuf],
        cfg: Option<&Zen7LoopConfig>,
    ) -> Option<PathBuf> {
        let filename = cfg
            .map(|c| c.weights_file.as_str())
            .unwrap_or(DEFAULT_WEIGHTS_FILENAME);
        let dir = weights.first()?.parent()?;
        let candidate = dir.join(filename);
        if candidate.is_file() {
            Some(candidate)
        } else {
            None
        }
    }

    /// Load `zen7_loop_weights.safetensors` (or `loop_adapter_mlx.safetensors`) onto `dev`.
    pub fn load_from_safetensors(
        path: &Path,
        cfg: Zen7LoopConfig,
        hc: usize,
        d: usize,
        num_experts: usize,
        proj_dtype: DType,
        dev: &Device,
    ) -> Result<Self> {
        if cfg.core_start >= cfg.core_end {
            hanzo_ml::bail!(
                "invalid zen7_loop core range: {}..{}",
                cfg.core_start,
                cfg.core_end
            );
        }
        let raw = hanzo_ml::safetensors::load(path, &Device::Cpu)?;
        Self::from_tensor_map(&raw, cfg, hc, d, num_experts, proj_dtype, dev)
    }

    /// Build a [`Zen7LoopRuntime`] from an in-memory safetensors map.
    pub fn from_tensor_map(
        raw: &HashMap<String, Tensor>,
        cfg: Zen7LoopConfig,
        hc: usize,
        d: usize,
        num_experts: usize,
        proj_dtype: DType,
        dev: &Device,
    ) -> Result<Self> {
        let sdim = hc * d;
        // Detect how many trained passes exist in the safetensors file (1-based `pass.1`, `pass.2`, ...).
        let mut max_trained_p = 0usize;
        for p in 1..=cfg.num_passes.max(16) {
            let pk = format!("zen7_loop.open_channel.pass.{p}.workspace_entry.gs_tanh");
            let fk = format!("pass.{p}.workspace_entry.gs_tanh");
            if raw.contains_key(&pk) || raw.contains_key(&fk) {
                max_trained_p = p;
            } else if p >= cfg.num_passes {
                break;
            }
        }
        if max_trained_p == 0 {
            hanzo_ml::bail!(
                "zen7_loop weights contain no `pass.1.workspace_entry.gs_tanh` tensors"
            );
        }

        let norm_a_weight = take_tensor(
            raw,
            "zen7_loop.open_channel.workspace_entry.norm_a.weight",
            "workspace_entry.norm_a.weight",
            dev,
            true,
        )?;
        let norm_s_weight = take_tensor(
            raw,
            "zen7_loop.open_channel.workspace_entry.norm_s.weight",
            "workspace_entry.norm_s.weight",
            dev,
            true,
        )?;
        let entry_a_t = take_tensor(
            raw,
            "zen7_loop.open_channel.workspace_entry.entry_a_t",
            "workspace_entry.entry_a_t",
            dev,
            false,
        )?
        .to_dtype(proj_dtype)?;
        let entry_b_t = take_tensor(
            raw,
            "zen7_loop.open_channel.workspace_entry.entry_b_t",
            "workspace_entry.entry_b_t",
            dev,
            false,
        )?
        .to_dtype(proj_dtype)?;

        if norm_a_weight.dims() != [hc, d] || norm_s_weight.dims() != [hc, d] {
            hanzo_ml::bail!("zen7_loop workspace_entry norm shape mismatch: expected [{hc}, {d}]");
        }
        if entry_a_t.dim(0)? != 2 * sdim || entry_b_t.dim(1)? != sdim {
            hanzo_ml::bail!(
                "zen7_loop workspace_entry projection mismatch: a={:?}, b={:?}, sdim={sdim}",
                entry_a_t.dims(),
                entry_b_t.dims()
            );
        }

        let mut gs_tanh = HashMap::new();
        let mut gm = HashMap::new();
        let mut gm_tanh = HashMap::new();
        for p in 1..=max_trained_p {
            gs_tanh.insert(
                p,
                take_tensor(
                    raw,
                    &format!("zen7_loop.open_channel.pass.{p}.workspace_entry.gs_tanh"),
                    &format!("pass.{p}.workspace_entry.gs_tanh"),
                    dev,
                    true,
                )?,
            );
            gm.insert(
                p,
                take_tensor(
                    raw,
                    &format!("zen7_loop.open_channel.pass.{p}.workspace_entry.gm"),
                    &format!("pass.{p}.workspace_entry.gm"),
                    dev,
                    true,
                )?,
            );
            gm_tanh.insert(
                p,
                take_tensor(
                    raw,
                    &format!("zen7_loop.open_channel.pass.{p}.workspace_entry.gm_tanh"),
                    &format!("pass.{p}.workspace_entry.gm_tanh"),
                    dev,
                    true,
                )?,
            );
        }

        let workspace_entry = HCWorkspaceEntry {
            hc,
            d,
            s_hat_mode: cfg.s_hat_mode.clone(),
            delta_rms_match: cfg.delta_rms_match,
            norm_a_weight,
            norm_s_weight,
            entry_a_t,
            entry_b_t,
            gs_tanh,
            gm,
            gm_tanh,
        };

        let mut mixers = HashMap::new();
        for &lid in &cfg.mixer_layers {
            let norm_weight = take_tensor(
                raw,
                &format!("zen7_loop.open_channel.mixer.{lid}.norm.weight"),
                &format!("mixer.{lid}.norm.weight"),
                dev,
                true,
            )?;
            let mix_a_t = take_tensor(
                raw,
                &format!("zen7_loop.open_channel.mixer.{lid}.mix_a_t"),
                &format!("mixer.{lid}.mix_a_t"),
                dev,
                false,
            )?
            .to_dtype(proj_dtype)?;
            let mix_b_t = take_tensor(
                raw,
                &format!("zen7_loop.open_channel.mixer.{lid}.mix_b_t"),
                &format!("mixer.{lid}.mix_b_t"),
                dev,
                false,
            )?
            .to_dtype(proj_dtype)?;

            if norm_weight.dims() != [hc, d] || mix_a_t.dim(0)? != sdim || mix_b_t.dim(1)? != sdim {
                hanzo_ml::bail!(
                    "zen7_loop mixer.{lid} shape mismatch: norm={:?} a={:?} b={:?}",
                    norm_weight.dims(),
                    mix_a_t.dims(),
                    mix_b_t.dims()
                );
            }

            let mut gamma = HashMap::new();
            let mut gamma_tanh = HashMap::new();
            let mut one_plus_dkappa = HashMap::new();
            let mut one_plus_dkappa_tanh = HashMap::new();
            for p in 1..=max_trained_p {
                gamma.insert(
                    p,
                    take_tensor(
                        raw,
                        &format!("zen7_loop.open_channel.pass.{p}.mixer.{lid}.gamma"),
                        &format!("pass.{p}.mixer.{lid}.gamma"),
                        dev,
                        true,
                    )?,
                );
                gamma_tanh.insert(
                    p,
                    take_tensor(
                        raw,
                        &format!("zen7_loop.open_channel.pass.{p}.mixer.{lid}.gamma_tanh"),
                        &format!("pass.{p}.mixer.{lid}.gamma_tanh"),
                        dev,
                        true,
                    )?,
                );
                one_plus_dkappa.insert(
                    p,
                    take_tensor(
                        raw,
                        &format!("zen7_loop.open_channel.pass.{p}.mixer.{lid}.one_plus_dkappa"),
                        &format!("pass.{p}.mixer.{lid}.one_plus_dkappa"),
                        dev,
                        true,
                    )?,
                );
                one_plus_dkappa_tanh.insert(
                    p,
                    take_tensor(
                        raw,
                        &format!(
                            "zen7_loop.open_channel.pass.{p}.mixer.{lid}.one_plus_dkappa_tanh"
                        ),
                        &format!("pass.{p}.mixer.{lid}.one_plus_dkappa_tanh"),
                        dev,
                        true,
                    )?,
                );
            }

            mixers.insert(
                lid,
                HCCrossPassMixer {
                    hc,
                    d,
                    delta_rms_match: cfg.delta_rms_match,
                    norm_weight,
                    mix_a_t,
                    mix_b_t,
                    gamma,
                    gamma_tanh,
                    one_plus_dkappa,
                    one_plus_dkappa_tanh,
                },
            );
        }

        let pass_bias = raw
            .get("zen7_loop.pass_bias")
            .or_else(|| raw.get("pass_bias"))
            .map(|t| -> Result<Tensor> {
                let pb = t.to_device(dev)?.to_dtype(DType::F32)?;
                let expected_core = cfg.core_end - cfg.core_start;
                if pb.rank() != 3 || pb.dim(1)? != expected_core || pb.dim(2)? != num_experts {
                    hanzo_ml::bail!(
                        "zen7_loop pass_bias shape mismatch: got {:?}, expected [>=1, {expected_core}, {num_experts}]",
                        pb.dims()
                    );
                }
                Ok(pb)
            })
            .transpose()?;

        Ok(Self {
            cfg,
            workspace_entry,
            mixers,
            pass_bias,
        })
    }

    /// Return the `[num_experts]` F32 router bias slice for 1-based `pass_id` and `core_rel_idx`.
    pub fn pass_bias_for(&self, pass_id: usize, core_rel_idx: usize) -> Result<Option<Tensor>> {
        let Some(ref pb) = self.pass_bias else {
            return Ok(None);
        };
        if pass_id == 0 {
            return Ok(None);
        }
        let max_extra = pb.dim(0)?;
        let p_idx = (pass_id - 1).min(max_extra.saturating_sub(1));
        Ok(Some(pb.get(p_idx)?.get(core_rel_idx)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a synthetic `zen7_loop_weights.safetensors` tensor map matching the exact 55-tensor
    /// naming convention of `zen7_loop_weights.safetensors`.
    pub(crate) fn synthetic_loop_tensors(
        core_start: usize,
        core_end: usize,
        mixer_layers: &[usize],
        hc: usize,
        d: usize,
        rank: usize,
        num_experts: usize,
        num_extra_passes: usize,
        gate_scale: f32,
        dev: &Device,
    ) -> Result<HashMap<String, Tensor>> {
        let sdim = hc * d;
        let mut m = HashMap::new();
        m.insert(
            "zen7_loop.open_channel.workspace_entry.norm_a.weight".to_string(),
            Tensor::zeros((hc, d), DType::F32, dev)?,
        );
        m.insert(
            "zen7_loop.open_channel.workspace_entry.norm_s.weight".to_string(),
            Tensor::zeros((hc, d), DType::F32, dev)?,
        );
        let a_vals: Vec<f32> = (0..(2 * sdim * rank))
            .map(|i| ((i % 13) as f32 - 6.0) * 0.02)
            .collect();
        let b_vals: Vec<f32> = (0..(rank * sdim))
            .map(|i| ((i % 11) as f32 - 5.0) * 0.02)
            .collect();
        m.insert(
            "zen7_loop.open_channel.workspace_entry.entry_a_t".to_string(),
            Tensor::from_vec(a_vals, (2 * sdim, rank), dev)?,
        );
        m.insert(
            "zen7_loop.open_channel.workspace_entry.entry_b_t".to_string(),
            Tensor::from_vec(b_vals, (rank, sdim), dev)?,
        );
        for p in 1..=num_extra_passes {
            let gs = Tensor::full(gate_scale * (p as f32), (hc, d), dev)?;
            let gm = Tensor::full(gate_scale * 0.5 * (p as f32), (hc, d), dev)?;
            m.insert(
                format!("zen7_loop.open_channel.pass.{p}.workspace_entry.gs_tanh"),
                gs,
            );
            m.insert(
                format!("zen7_loop.open_channel.pass.{p}.workspace_entry.gm"),
                gm.clone(),
            );
            m.insert(
                format!("zen7_loop.open_channel.pass.{p}.workspace_entry.gm_tanh"),
                gm,
            );
        }
        for &lid in mixer_layers {
            m.insert(
                format!("zen7_loop.open_channel.mixer.{lid}.norm.weight"),
                Tensor::zeros((hc, d), DType::F32, dev)?,
            );
            let ma: Vec<f32> = (0..(sdim * rank))
                .map(|i| ((i % 7) as f32 - 3.0) * 0.03)
                .collect();
            let mb: Vec<f32> = (0..(rank * sdim))
                .map(|i| ((i % 5) as f32 - 2.0) * 0.03)
                .collect();
            m.insert(
                format!("zen7_loop.open_channel.mixer.{lid}.mix_a_t"),
                Tensor::from_vec(ma, (sdim, rank), dev)?,
            );
            m.insert(
                format!("zen7_loop.open_channel.mixer.{lid}.mix_b_t"),
                Tensor::from_vec(mb, (rank, sdim), dev)?,
            );
            for p in 1..=num_extra_passes {
                let g = Tensor::full(gate_scale * 0.25 * (p as f32), (hc, d), dev)?;
                let one = Tensor::ones((hc, d), DType::F32, dev)?;
                m.insert(
                    format!("zen7_loop.open_channel.pass.{p}.mixer.{lid}.gamma"),
                    g.clone(),
                );
                m.insert(
                    format!("zen7_loop.open_channel.pass.{p}.mixer.{lid}.gamma_tanh"),
                    g,
                );
                m.insert(
                    format!("zen7_loop.open_channel.pass.{p}.mixer.{lid}.one_plus_dkappa"),
                    one.clone(),
                );
                m.insert(
                    format!("zen7_loop.open_channel.pass.{p}.mixer.{lid}.one_plus_dkappa_tanh"),
                    one,
                );
            }
        }
        let pb_vals: Vec<f32> = (0..(num_extra_passes * (core_end - core_start) * num_experts))
            .map(|i| ((i % 9) as f32 - 4.0) * 0.05)
            .collect();
        m.insert(
            "zen7_loop.pass_bias".to_string(),
            Tensor::from_vec(
                pb_vals,
                (num_extra_passes, core_end - core_start, num_experts),
                dev,
            )?,
        );
        Ok(m)
    }

    #[test]
    fn zen7_loop_safetensors_roundtrip_and_zero_gate_identity() -> Result<()> {
        let dev = Device::Cpu;
        let (hc, d, rank, experts) = (4usize, 16usize, 8usize, 6usize);
        let cfg = Zen7LoopConfig {
            core_start: 1,
            core_end: 3,
            mixer_layers: vec![2],
            num_passes: 3,
            ..Default::default()
        };

        // Zero gates -> workspace_entry and mixer must be exact identity on anchor / x!
        let zero_map = synthetic_loop_tensors(1, 3, &[2], hc, d, rank, experts, 2, 0.0, &dev)?;
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let st_path = dir.path().join("zen7_loop_weights.safetensors");
        hanzo_ml::safetensors::save(&zero_map, &st_path)?;

        let rt = Zen7LoopRuntime::load_from_safetensors(
            &st_path,
            cfg.clone(),
            hc,
            d,
            experts,
            DType::F32,
            &dev,
        )?;
        let anchor = Tensor::arange(0f32, (hc * d) as f32, &dev)?.reshape((1, 1, hc, d))?;
        let s_prev = ((&anchor * 1.5)? + 0.25)?;
        let out_entry = rt.workspace_entry.forward(&anchor, &s_prev, 1)?;
        let diff_entry = (&out_entry - &anchor)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert!(diff_entry < 1e-6, "zero-gate entry diff={diff_entry}");

        let out_mix = rt.mixers[&2].forward(&anchor, &s_prev, 2)?;
        let diff_mix = (&out_mix - &anchor)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(diff_mix < 1e-6, "zero-gate mixer diff={diff_mix}");

        // Non-zero gates -> finite, distinct state progression across pass 1 vs pass 2.
        let active_map = synthetic_loop_tensors(1, 3, &[2], hc, d, rank, experts, 2, 0.2, &dev)?;
        let rt_active =
            Zen7LoopRuntime::from_tensor_map(&active_map, cfg, hc, d, experts, DType::F32, &dev)?;
        let p1 = rt_active.workspace_entry.forward(&anchor, &s_prev, 1)?;
        let p2 = rt_active.workspace_entry.forward(&anchor, &p1, 2)?;
        let p1_vec = p1.flatten_all()?.to_vec1::<f32>()?;
        let p2_vec = p2.flatten_all()?.to_vec1::<f32>()?;
        assert!(p1_vec.iter().all(|v| v.is_finite()));
        assert!(p2_vec.iter().all(|v| v.is_finite()));
        let delta_12 = (&p2 - &p1)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(delta_12 > 1e-4, "expected distinct multi-pass progression");
        assert!(rt_active.pass_bias_for(0, 0)?.is_none());
        assert_eq!(rt_active.pass_bias_for(1, 0)?.unwrap().dims(), &[experts]);
        assert_eq!(rt_active.pass_bias_for(2, 1)?.unwrap().dims(), &[experts]);
        Ok(())
    }
}
