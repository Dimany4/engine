//! The loop of zen7 (recurrent passes over layers `core_start..core_end`), from the checkpoint's
//! `zen7_loop_weights.safetensors`.
//!
//! Pass 0 is the stock network. On pass `p >= 1` the span is entered from the anchor `a` (the
//! prelude's output) and `s`, the exit state of pass `p - 1`, both `[b, s, n, h]` over `n` streams:
//!
//! ```text
//! na = norm_a(a)            ns = norm_s(s)            norm(x) = x / rms(x) * (1 + w)  per stream
//! s_hat = RMSMatch(ns, a)
//! d = RMSMatch(bf16([ns | na]) A B, a)                A: [2nh, r], B: [r, nh]
//! x_p = a + gs_p * (s_hat - a) + gm_p * d             gs = gs_tanh, gm = gm_tanh
//! ```
//!
//! and before each mixer layer `L` (15, 19, 23, 27) the state `x` is replaced by
//!
//! ```text
//! u = norm_L(s)             d = RMSMatch(bf16(u) A_L B_L, x)
//! x = kappa_p * x + gamma_p * d                       kappa = one_plus_dkappa_tanh, gamma = gamma_tanh
//! ```
//!
//! with `s` still the previous pass's exit state at the same token. Each pass has its own KV and
//! recurrent state ([`crate::recurrence::Unroll`]). Router logits of span layers get `pass_bias[p - 1,
//! layer - core_start]` on passes `p >= 1`. Pass 0 and `T = 1` touch none of it.
//!
//! Not implemented: contrastive decoding across passes (`loop_cd_omega`); a checkpoint that sets it
//! non-zero is refused.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use hanzo_ml::{DType, Device, Result, Tensor, D};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::recurrence::{rms_match, Mixer, RMS_EPS};

const PREFIX: &str = "zen7_loop.";
const OPEN_CHANNEL: &str = "zen7_loop.open_channel.";

/// Maximum number of recurrent span passes supported at inference time (trained or extrapolated
/// via fixed-point clamping of the deepest trained pass gates/mixers/router bias).
pub(crate) const MAX_LOOP_PASSES: usize = 9;

/// `config.json["zen7_loop"]`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub(crate) struct LoopConfig {
    pub(crate) weights_file: String,
    pub(crate) num_passes: usize,
    pub(crate) core_start: usize,
    pub(crate) core_end: usize,
    pub(crate) mixer_layers: Vec<usize>,
    #[serde(default = "rms_match_mode")]
    pub(crate) s_hat_mode: String,
    #[serde(default = "yes")]
    pub(crate) delta_rms_match: bool,
    pub(crate) pass_bias_shape: Vec<usize>,
    /// SHA-256 of the weights file, when the bake recorded it.
    #[serde(default)]
    pub(crate) sha256: Option<String>,
    #[serde(default)]
    pub(crate) loop_cd_omega: f64,
}

fn rms_match_mode() -> String {
    "rms_match".into()
}

fn yes() -> bool {
    true
}

/// What the loop weights must agree with.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Shape {
    pub(crate) streams: usize,
    pub(crate) hidden: usize,
    pub(crate) layers: usize,
    pub(crate) experts: usize,
}

struct Entry {
    norm_a: Tensor,
    norm_s: Tensor,
    a: Tensor,
    b: Tensor,
    gs: Vec<Tensor>,
    gm: Vec<Tensor>,
}

struct Mix {
    layer: usize,
    norm: Tensor,
    a: Tensor,
    b: Tensor,
    gamma: Vec<Tensor>,
    kappa: Vec<Tensor>,
}

/// Environment variable pointing to an optional calibrated Layer-27 hidden-state confidence probe
/// JSON artifact (`HiddenStateConfidenceProbe`) for `L=1` default → confidence-gated `L=2` routing.
pub const ENV_ZEN7_CONFIDENCE_PROBE_PATH: &str = "HANZO_CONFIDENCE_PROBE_PATH";

/// Calibrated linear ridge + Platt scaling hidden-state error-probability probe evaluated at
/// pass-0 core exit (`layer = core_end - 1`, Layer 27 on 40-layer Zen 7).
///
/// Computes `z = w · h_last + intercept`, `p_err = sigmoid(z / platt_temp + platt_bias)`, and
/// escalates from `L=1` to `L=2` iff `p_err >= tau`. Because `Passes::Auto` evaluates this once
/// at prefill-end, non-escalated prompts never run pass 1 (zero extra compute, zero KV/GDN skew,
/// streaming-safe).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HiddenStateConfidenceProbe {
    #[serde(default = "default_probe_schema")]
    pub schema_version: String,
    pub layer_idx: usize,
    pub hidden_size: usize,
    pub weights: Vec<f32>,
    #[serde(default)]
    pub intercept: f32,
    #[serde(default = "default_platt_temp")]
    pub platt_temp: f32,
    #[serde(default)]
    pub platt_bias: f32,
    #[serde(default = "default_probe_tau")]
    pub tau: f32,
    #[serde(default)]
    pub auroc: Option<f32>,
    #[serde(default)]
    pub ece: Option<f32>,
}

fn default_probe_schema() -> String {
    "zen7.hidden_state_confidence_probe.v1".to_string()
}

fn default_platt_temp() -> f32 {
    1.0
}

fn default_probe_tau() -> f32 {
    0.5
}

impl HiddenStateConfidenceProbe {
    /// Load and fail-closed validate a serialized JSON probe artifact.
    pub fn from_json_file(path: &Path, expected_hidden: usize) -> Result<Self> {
        let raw = std::fs::read_to_string(path).map_err(|e| {
            hanzo_ml::Error::Msg(format!("reading confidence probe {}: {e}", path.display()))
        })?;
        let probe: Self = serde_json::from_str(&raw).map_err(|e| {
            hanzo_ml::Error::Msg(format!("parsing confidence probe {}: {e}", path.display()))
        })?;
        probe.validate(expected_hidden)?;
        Ok(probe)
    }

    pub fn validate(&self, expected_hidden: usize) -> Result<()> {
        if self.hidden_size != expected_hidden || self.weights.len() != expected_hidden {
            hanzo_ml::bail!(
                "confidence probe hidden_size/weights ({}/{}) != model hidden ({expected_hidden})",
                self.hidden_size,
                self.weights.len()
            );
        }
        if !self.intercept.is_finite()
            || !self.platt_temp.is_finite()
            || self.platt_temp <= 0.0
            || !self.platt_bias.is_finite()
            || !self.tau.is_finite()
            || !(0.0 < self.tau && self.tau < 1.0)
            || !self.weights.iter().all(|w| w.is_finite())
        {
            hanzo_ml::bail!("confidence probe contains non-finite or out-of-range parameters");
        }
        Ok(())
    }

    /// Predict calibrated error probability `p_err in (0, 1)` from a single `[hidden]` state.
    pub fn predict_error_prob(&self, h: &[f32]) -> Result<f32> {
        if h.len() != self.weights.len() {
            hanzo_ml::bail!(
                "confidence probe input dim {} != weights dim {}",
                h.len(),
                self.weights.len()
            );
        }
        let mut z = f64::from(self.intercept);
        for (&w, &x) in self.weights.iter().zip(h.iter()) {
            z += f64::from(w) * f64::from(x);
        }
        let logit = z / f64::from(self.platt_temp) + f64::from(self.platt_bias);
        let p = 1.0 / (1.0 + (-logit.clamp(-40.0, 40.0)).exp());
        Ok(p as f32)
    }

    /// Returns `true` iff `predict_error_prob(h) >= tau` (should escalate `L=1 -> L=2`).
    pub fn should_escalate_l2(&self, h: &[f32]) -> Result<bool> {
        Ok(self.predict_error_prob(h)? >= self.tau)
    }
}

pub(crate) struct Zen7Loop {
    cfg: LoopConfig,
    /// Active pass ceiling (`cfg.num_passes..=MAX_LOOP_PASSES`); passes beyond `cfg.num_passes`
    /// reuse the deepest trained pass gates, mixers, and router bias with dedicated KV/GDN banks.
    max_passes: usize,
    shape: Shape,
    sha256: String,
    entry: Entry,
    mixers: Vec<Mix>,
    /// `[pass - 1][layer - core_start]`, `[experts]` f32.
    bias: Vec<Vec<Tensor>>,
    /// Optional calibrated Layer-27 pass-0 confidence probe for streaming-safe `L=1 -> L=2`.
    confidence_probe: Option<HiddenStateConfidenceProbe>,
}

/// What the file must hold: tensor name (without the prefix of the file) -> dtype and shape.
fn manifest(
    cfg: &LoopConfig,
    shape: &Shape,
    entry_rank: usize,
    mix_rank: usize,
) -> BTreeMap<String, (safetensors::Dtype, Vec<usize>)> {
    use safetensors::Dtype::{BF16, F32};
    let (n, h) = (shape.streams, shape.hidden);
    let nh = n * h;
    let mut m = BTreeMap::new();
    let mut put = |k: String, d, s: Vec<usize>| {
        m.insert(k, (d, s));
    };
    put(
        format!("{PREFIX}pass_bias"),
        F32,
        vec![
            cfg.num_passes - 1,
            cfg.core_end - cfg.core_start,
            shape.experts,
        ],
    );
    let oc = |k: &str| format!("{OPEN_CHANNEL}{k}");
    put(oc("workspace_entry.norm_a.weight"), F32, vec![n, h]);
    put(oc("workspace_entry.norm_s.weight"), F32, vec![n, h]);
    put(
        oc("workspace_entry.entry_a_t"),
        BF16,
        vec![2 * nh, entry_rank],
    );
    put(oc("workspace_entry.entry_b_t"), BF16, vec![entry_rank, nh]);
    for l in &cfg.mixer_layers {
        put(oc(&format!("mixer.{l}.norm.weight")), F32, vec![n, h]);
        put(oc(&format!("mixer.{l}.mix_a_t")), BF16, vec![nh, mix_rank]);
        put(oc(&format!("mixer.{l}.mix_b_t")), BF16, vec![mix_rank, nh]);
    }
    for p in 1..cfg.num_passes {
        for g in ["gs_tanh", "gm", "gm_tanh"] {
            put(
                oc(&format!("pass.{p}.workspace_entry.{g}")),
                F32,
                vec![n, h],
            );
        }
        for l in &cfg.mixer_layers {
            for g in [
                "gamma",
                "gamma_tanh",
                "one_plus_dkappa",
                "one_plus_dkappa_tanh",
            ] {
                put(oc(&format!("pass.{p}.mixer.{l}.{g}")), F32, vec![n, h]);
            }
        }
    }
    m
}

impl LoopConfig {
    fn check(&self, shape: &Shape) -> Result<()> {
        if self.num_passes < 2 || self.num_passes > MAX_LOOP_PASSES {
            hanzo_ml::bail!(
                "zen7_loop.num_passes {} is outside 2..={MAX_LOOP_PASSES}",
                self.num_passes
            );
        }
        if self.core_start >= self.core_end || self.core_end > shape.layers {
            hanzo_ml::bail!(
                "zen7_loop span {}..{} does not fit {} layers",
                self.core_start,
                self.core_end,
                shape.layers
            );
        }
        if let Some(l) = self
            .mixer_layers
            .iter()
            .find(|l| !(self.core_start..self.core_end).contains(l))
        {
            hanzo_ml::bail!("zen7_loop mixer layer {l} is outside the span");
        }
        if self.pass_bias_shape
            != [
                self.num_passes - 1,
                self.core_end - self.core_start,
                shape.experts,
            ]
        {
            hanzo_ml::bail!(
                "zen7_loop.pass_bias_shape {:?} disagrees with {} passes, span {}..{}, {} experts",
                self.pass_bias_shape,
                self.num_passes,
                self.core_start,
                self.core_end,
                shape.experts
            );
        }
        if !matches!(self.s_hat_mode.as_str(), "rms_match" | "mul_ref_rms") {
            hanzo_ml::bail!("zen7_loop.s_hat_mode `{}` is unknown", self.s_hat_mode);
        }
        if self.loop_cd_omega != 0.0 {
            hanzo_ml::bail!("zen7_loop.loop_cd_omega {} is not supported; contrastive decoding is not implemented", self.loop_cd_omega);
        }
        Ok(())
    }
}

/// First non-finite element `(flat_index, value)` in a validated `F32` or `BF16` tensor view.
fn first_non_finite(view: &safetensors::tensor::TensorView<'_>) -> Option<(usize, f32)> {
    let data = view.data();
    match view.dtype() {
        safetensors::Dtype::F32 => data.chunks_exact(4).enumerate().find_map(|(i, b)| {
            let v = f32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            (!v.is_finite()).then_some((i, v))
        }),
        safetensors::Dtype::BF16 => data.chunks_exact(2).enumerate().find_map(|(i, b)| {
            let v = half::bf16::from_le_bytes([b[0], b[1]]).to_f32();
            (!v.is_finite()).then_some((i, v))
        }),
        _ => None,
    }
}

/// Every problem of `header` against the manifest (including non-finite weights), or nothing.
fn validate(bytes: &[u8], cfg: &LoopConfig, shape: &Shape) -> Result<()> {
    let st = safetensors::SafeTensors::deserialize(bytes)
        .map_err(|e| hanzo_ml::Error::Msg(format!("zen7 loop weights: {e}")))?;
    let find = |name: &str| st.tensor(name).ok();
    // The ranks are the files's own; everything else is fixed by the config.
    let rank = |name: &str| {
        find(name)
            .and_then(|t| t.shape().get(1).copied())
            .unwrap_or(0)
    };
    let entry_rank = rank(&format!("{OPEN_CHANNEL}workspace_entry.entry_a_t"));
    let mix_rank = cfg
        .mixer_layers
        .first()
        .map_or(0, |l| rank(&format!("{OPEN_CHANNEL}mixer.{l}.mix_a_t")));
    let want = manifest(cfg, shape, entry_rank, mix_rank);
    let have: BTreeSet<String> = st.names().into_iter().map(|s| s.to_string()).collect();
    let mut problems: Vec<String> = Vec::new();
    for (name, (dtype, dims)) in &want {
        match find(name) {
            None => problems.push(format!("missing {name}")),
            Some(t) => {
                if t.dtype() != *dtype || t.shape() != dims.as_slice() {
                    problems.push(format!(
                        "{name}: {:?} {:?}, want {dtype:?} {dims:?}",
                        t.dtype(),
                        t.shape()
                    ));
                } else if let Some((idx, bad)) = first_non_finite(&t) {
                    problems.push(format!("{name}: non-finite value {bad} at index {idx}"));
                }
            }
        }
    }
    for name in have.iter().filter(|n| !want.contains_key(*n)) {
        problems.push(format!("unexpected {name}"));
    }
    if entry_rank == 0 || mix_rank == 0 {
        problems.push("entry or mixer rank is unreadable".into());
    }
    if problems.is_empty() {
        Ok(())
    } else {
        hanzo_ml::bail!(
            "zen7 loop weights do not match the manifest: {}",
            problems.join("; ")
        )
    }
}

pub(crate) fn hex(digest: &[u8]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// Default Zen 7 35B-A3B loop schema (40 layers, 256 experts, 3 passes over core `12..28`).
pub(crate) fn default_zen7_35b_config(weights_file: String) -> LoopConfig {
    LoopConfig {
        weights_file,
        num_passes: 3,
        core_start: 12,
        core_end: 28,
        mixer_layers: vec![15, 19, 23, 27],
        s_hat_mode: rms_match_mode(),
        delta_rms_match: true,
        pass_bias_shape: vec![2, 16, 256],
        sha256: None,
        loop_cd_omega: 0.0,
    }
}

/// Discover a sibling `zen7_loop` config in `dir` for checkpoints without an embedded config
/// (e.g., GGUF):
/// 1. `dir/config.json["zen7_loop"]`,
/// 2. `dir/zen7_loop.json`,
/// 3. Zen 7 35B default schema when `dir/zen7_loop_weights.safetensors` sits beside a 40-layer,
///    256-expert model.
pub(crate) fn discover_in_dir(dir: &Path, shape: &Shape) -> Result<Option<LoopConfig>> {
    let config_json = dir.join("config.json");
    if config_json.is_file() {
        let raw = std::fs::read_to_string(&config_json).map_err(|e| {
            hanzo_ml::Error::Msg(format!("zen7 loop config {}: {e}", config_json.display()))
        })?;
        let val: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
            hanzo_ml::Error::Msg(format!("zen7 loop config {}: {e}", config_json.display()))
        })?;
        if let Some(loop_val) = val.get("zen7_loop") {
            if !loop_val.is_null() {
                let cfg: LoopConfig = serde_json::from_value(loop_val.clone()).map_err(|e| {
                    hanzo_ml::Error::Msg(format!(
                        "zen7_loop section in {}: {e}",
                        config_json.display()
                    ))
                })?;
                return Ok(Some(cfg));
            }
        }
    }

    let sidecar_json = dir.join("zen7_loop.json");
    if sidecar_json.is_file() {
        let raw = std::fs::read_to_string(&sidecar_json).map_err(|e| {
            hanzo_ml::Error::Msg(format!("zen7 loop config {}: {e}", sidecar_json.display()))
        })?;
        let cfg: LoopConfig = serde_json::from_str(&raw).map_err(|e| {
            hanzo_ml::Error::Msg(format!("zen7 loop config {}: {e}", sidecar_json.display()))
        })?;
        return Ok(Some(cfg));
    }

    if dir.join("zen7_loop_weights.safetensors").is_file()
        && shape.layers == 40
        && shape.experts == 256
    {
        return Ok(Some(default_zen7_35b_config(
            "zen7_loop_weights.safetensors".into(),
        )));
    }

    Ok(None)
}

/// Discover a [`LoopConfig`] matching an explicit loop weights safetensors file path.
///
/// Checks sibling `config.json["zen7_loop"]` / `zen7_loop.json` in `weights_path`'s parent
/// directory first; when an explicit override filename differs from `cfg.weights_file`, keeps the
/// schema while clearing any hash pinned to a different filename. Falls back to the Zen 7 35B
/// default schema for 40-layer, 256-expert models when no sidecar JSON is present.
pub(crate) fn discover_for_weights_file(
    weights_path: &Path,
    shape: &Shape,
) -> Result<Option<LoopConfig>> {
    if weights_path.is_dir() {
        return discover_in_dir(weights_path, shape);
    }
    if !weights_path.is_file() {
        hanzo_ml::bail!(
            "zen7 loop weights file does not exist: {}",
            weights_path.display()
        );
    }
    let file_name = weights_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("zen7_loop_weights.safetensors")
        .to_string();
    if let Some(parent) = weights_path.parent() {
        if let Some(mut cfg) = discover_in_dir(parent, shape)? {
            if cfg.weights_file != file_name {
                cfg.weights_file = file_name;
                cfg.sha256 = None;
            }
            return Ok(Some(cfg));
        }
    }
    if shape.layers == 40 && shape.experts == 256 {
        return Ok(Some(default_zen7_35b_config(file_name)));
    }
    Ok(None)
}

impl Zen7Loop {
    /// Loads and validates `path` (names, dtypes, shapes, the closed set of tensors, and the
    /// recorded SHA-256 when the config carries one) onto `device`.
    pub(crate) fn load(
        path: &Path,
        cfg: &LoopConfig,
        shape: Shape,
        device: &Device,
    ) -> Result<Self> {
        cfg.check(&shape)?;
        let bytes = std::fs::read(path).map_err(|e| {
            hanzo_ml::Error::Msg(format!("zen7 loop weights {}: {e}", path.display()))
        })?;
        let sha256 = hex(&Sha256::digest(&bytes));
        if let Some(want) = &cfg.sha256 {
            if !want.eq_ignore_ascii_case(&sha256) {
                hanzo_ml::bail!("zen7 loop weights hash {sha256} differs from the recorded {want}");
            }
        }
        validate(&bytes, cfg, &shape)?;
        let mut t = hanzo_ml::safetensors::load_buffer(&bytes, device)?;
        let mut take = |k: &str| -> Result<Tensor> {
            t.remove(k)
                .ok_or_else(|| hanzo_ml::Error::Msg(format!("zen7 loop weights: missing {k}")))
        };
        let oc = |k: &str| format!("{OPEN_CHANNEL}{k}");
        let extra = 1..cfg.num_passes;
        let one_plus = |w: Tensor| w + 1.0;
        let entry = Entry {
            norm_a: one_plus(take(&oc("workspace_entry.norm_a.weight"))?)?,
            norm_s: one_plus(take(&oc("workspace_entry.norm_s.weight"))?)?,
            a: take(&oc("workspace_entry.entry_a_t"))?,
            b: take(&oc("workspace_entry.entry_b_t"))?,
            gs: extra
                .clone()
                .map(|p| take(&oc(&format!("pass.{p}.workspace_entry.gs_tanh"))))
                .collect::<Result<_>>()?,
            gm: extra
                .clone()
                .map(|p| {
                    let g = if cfg.delta_rms_match { "gm_tanh" } else { "gm" };
                    take(&oc(&format!("pass.{p}.workspace_entry.{g}")))
                })
                .collect::<Result<_>>()?,
        };
        let mut mixers = Vec::new();
        for &layer in &cfg.mixer_layers {
            let (gamma, kappa) = if cfg.delta_rms_match {
                ("gamma_tanh", "one_plus_dkappa_tanh")
            } else {
                ("gamma", "one_plus_dkappa")
            };
            mixers.push(Mix {
                layer,
                norm: one_plus(take(&oc(&format!("mixer.{layer}.norm.weight")))?)?,
                a: take(&oc(&format!("mixer.{layer}.mix_a_t")))?,
                b: take(&oc(&format!("mixer.{layer}.mix_b_t")))?,
                gamma: extra
                    .clone()
                    .map(|p| take(&oc(&format!("pass.{p}.mixer.{layer}.{gamma}"))))
                    .collect::<Result<_>>()?,
                kappa: extra
                    .clone()
                    .map(|p| take(&oc(&format!("pass.{p}.mixer.{layer}.{kappa}"))))
                    .collect::<Result<_>>()?,
            });
        }
        let pb = take(&format!("{PREFIX}pass_bias"))?;
        let bias = (0..cfg.num_passes - 1)
            .map(|p| {
                (0..cfg.core_end - cfg.core_start)
                    .map(|l| pb.get(p)?.get(l)?.contiguous())
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let probe_path = std::env::var(ENV_ZEN7_CONFIDENCE_PROBE_PATH)
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(std::path::PathBuf::from)
            .or_else(|| {
                path.parent()
                    .map(|p| p.join("zen7_confidence_probe.json"))
                    .filter(|p| p.is_file())
            });
        let confidence_probe = match probe_path {
            Some(ref p) => Some(HiddenStateConfidenceProbe::from_json_file(p, shape.hidden)?),
            None => None,
        };
        Ok(Self {
            max_passes: cfg.num_passes,
            cfg: cfg.clone(),
            shape,
            sha256,
            entry,
            mixers,
            bias,
            confidence_probe,
        })
    }

    /// Attach an in-memory calibrated [`HiddenStateConfidenceProbe`] (validating hidden dimension).
    #[allow(dead_code)]
    pub(crate) fn with_confidence_probe(
        mut self,
        probe: HiddenStateConfidenceProbe,
    ) -> Result<Self> {
        probe.validate(self.shape.hidden)?;
        self.confidence_probe = Some(probe);
        Ok(self)
    }

    /// Extend the active pass ceiling up to [`MAX_LOOP_PASSES`] (9x) by reusing the deepest
    /// trained pass gates/mixers/router-bias on extrapolated passes while keeping independent
    /// KV/GDN cache banks per lap via [`crate::recurrence::Unroll`].
    pub(crate) fn with_max_passes(mut self, max_passes: usize) -> Self {
        self.max_passes = max_passes.clamp(self.cfg.num_passes, MAX_LOOP_PASSES);
        self
    }

    pub(crate) fn trained_passes(&self) -> usize {
        self.cfg.num_passes
    }

    pub(crate) fn sha256(&self) -> &str {
        &self.sha256
    }

    pub(crate) fn span(&self) -> (usize, usize) {
        (self.cfg.core_start, self.cfg.core_end)
    }

    /// Number of decoder layers inside the looped core span (`core_end - core_start`).
    pub fn span_layers(&self) -> usize {
        self.cfg.core_end.saturating_sub(self.cfg.core_start)
    }

    /// Estimate additional decoder layer-tokens required to escalate from `from_passes` to
    /// `to_passes` across `tokens` tokens.
    pub fn estimate_extra_layer_tokens(
        &self,
        tokens: usize,
        from_passes: usize,
        to_passes: usize,
    ) -> u64 {
        let extra_passes = to_passes.saturating_sub(from_passes) as u64;
        extra_passes
            .saturating_mul(self.span_layers() as u64)
            .saturating_mul(tokens as u64)
    }

    /// Evaluate an adaptive recurrence escalation request against this loaded Zen 7 loop
    /// checkpoint, automatically enforcing the checkpoint's `trained_passes()` ceiling and
    /// span layer-token estimate.
    pub fn plan_adaptive_escalation(
        &self,
        policy: &AdaptiveRecurrencePolicy,
        from_passes: usize,
        requested_to_passes: usize,
        signal: &MeasurableEscalationSignal,
        tokens: usize,
        estimated_extra_latency_ms: Option<f64>,
    ) -> EscalationDecision {
        let est_layer_tokens =
            self.estimate_extra_layer_tokens(tokens, from_passes, requested_to_passes);
        policy.plan_escalation(
            from_passes,
            requested_to_passes,
            signal,
            self.trained_passes(),
            est_layer_tokens,
            estimated_extra_latency_ms,
        )
    }
}

// =============================================================================
// Conservative Selective Adaptive Recurrence (Zen 7)
//
// Strictly separate from:
// 1. Convergence-based early stopping (`Passes::Auto` / `auto_halt_threshold` in
//    `crate::recurrence`), which runs a multi-pass forward and halts early when
//    hidden-state `delta_rms` converges. Selective adaptive recurrence instead
//    ALWAYS starts at `L = 1` (`Passes::Count(1)`), detects a measurable operational
//    signal, allocates `L = 2` (or experimental `L = 3 <= trained_passes`) within
//    an explicit `EscalationBudget`, decides whether to retain the escalated result
//    or fall back to `L = 1`, and records a complete `EscalationTelemetryRecord`
//    (why, extra work, answer changed, measurable check improved, fallback).
// 2. Memory compilation tier escalation (`crate::memory::tier_policy`).
// =============================================================================

/// Conservative baseline pass count for all normal Zen 7 inference (`L = 1`).
pub const DEFAULT_ADAPTIVE_PASSES: usize = 1;

/// Maximum pass count permitted under experimental adaptive escalation (`L = 3`).
/// Always further capped at the checkpoint's `trained_passes`.
pub const MAX_ADAPTIVE_EXPERIMENTAL_PASSES: usize = 3;

/// Environment opt-in gate enabling selective `L = 2` escalation on measurable operational
/// signals (defaults to `false`).
pub const ENV_ZEN7_ADAPTIVE_L2: &str = "ENGINE_ZEN7_ADAPTIVE_L2";

/// Environment opt-in gate enabling experimental `L = 3` escalation (defaults to `false`;
/// still capped at `<= trained_passes`).
pub const ENV_ZEN7_ADAPTIVE_L3_EXPERIMENTAL: &str = "ENGINE_ZEN7_ADAPTIVE_L3_EXPERIMENTAL";

fn env_flag_enabled(var: &str) -> bool {
    std::env::var(var)
        .ok()
        .map(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
        .unwrap_or(false)
}

/// Returns `true` if `metric_name` refers to uncalibrated verbal / self-reported model
/// confidence, which is NEVER permitted to trigger adaptive recurrence escalation.
pub fn is_verbal_self_confidence_metric(metric_name: &str) -> bool {
    let lower = metric_name.trim().to_ascii_lowercase();
    const FORBIDDEN: [&str; 10] = [
        "verbal",
        "self_confidence",
        "self-confidence",
        "self_report",
        "self-report",
        "stated_confidence",
        "stated-confidence",
        "subjective",
        "prose_confidence",
        "llm_confidence",
    ];
    FORBIDDEN.iter().any(|tok| lower.contains(tok))
}

/// Measurable operational trigger that may justify gated selective adaptive recurrence.
///
/// Verbal model self-confidence strings are explicitly excluded and rejected.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum MeasurableEscalationSignal {
    /// Strict JSON, grammar, or tool-call schema validation failure.
    FailedSchemaValidation { detail: String },
    /// Executable verification failure (unit test, compiler, arithmetic/symbolic verifier).
    FailedExecutableCheck { detail: String },
    /// Conflicting retrieved evidence sources that remain unresolved at baseline `L = 1`.
    UnresolvedEvidenceConflict { detail: String },
    /// Separately calibrated numerical uncertainty metric (e.g. calibrated logit margin or
    /// calibrated token entropy) where `value >= threshold` indicates an active trigger.
    /// Uncalibrated verbal self-confidence metrics are explicitly rejected.
    CalibratedUncertainty {
        metric_name: String,
        value: f64,
        threshold: f64,
    },
}

impl MeasurableEscalationSignal {
    /// Canonical signal category name for logs and telemetry.
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::FailedSchemaValidation { .. } => "failed_schema_validation",
            Self::FailedExecutableCheck { .. } => "failed_executable_check",
            Self::UnresolvedEvidenceConflict { .. } => "unresolved_evidence_conflict",
            Self::CalibratedUncertainty { .. } => "calibrated_uncertainty",
        }
    }

    /// Validate that this signal is well-formed and operationally measurable (rejecting empty
    /// details, non-finite values, and any verbal self-confidence metric).
    pub fn validate(&self) -> std::result::Result<(), String> {
        match self {
            Self::FailedSchemaValidation { detail }
            | Self::FailedExecutableCheck { detail }
            | Self::UnresolvedEvidenceConflict { detail } => {
                if detail.trim().is_empty() {
                    return Err(format!(
                        "measurable signal `{}` requires a non-empty operational detail",
                        self.kind_name()
                    ));
                }
                Ok(())
            }
            Self::CalibratedUncertainty {
                metric_name,
                value,
                threshold,
            } => {
                if metric_name.trim().is_empty() {
                    return Err(
                        "CalibratedUncertainty requires a non-empty calibrated metric_name"
                            .to_string(),
                    );
                }
                if is_verbal_self_confidence_metric(metric_name) {
                    return Err(format!(
                        "rejected verbal self-confidence signal `{metric_name}`: adaptive recurrence requires a separately calibrated operational metric"
                    ));
                }
                if !value.is_finite() || !threshold.is_finite() {
                    return Err(format!(
                        "CalibratedUncertainty `{metric_name}` has non-finite value/threshold ({value}, {threshold})"
                    ));
                }
                Ok(())
            }
        }
    }

    /// Returns `true` if this signal currently meets its operational trigger condition.
    pub fn is_triggered(&self) -> bool {
        if self.validate().is_err() {
            return false;
        }
        match self {
            Self::FailedSchemaValidation { .. }
            | Self::FailedExecutableCheck { .. }
            | Self::UnresolvedEvidenceConflict { .. } => true,
            Self::CalibratedUncertainty {
                value, threshold, ..
            } => value >= threshold,
        }
    }
}

/// Hard compute and latency ceiling governing selective adaptive recurrence beyond `L = 1`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EscalationBudget {
    /// Maximum extra decoder layer-tokens (`extra_passes * span_layers * tokens`) permitted.
    pub max_extra_layer_tokens: u64,
    /// Maximum extra wall-clock latency in milliseconds permitted.
    pub max_extra_latency_ms: f64,
}

impl Default for EscalationBudget {
    fn default() -> Self {
        Self {
            max_extra_layer_tokens: 262_144,
            max_extra_latency_ms: 250.0,
        }
    }
}

impl EscalationBudget {
    /// Validate that budget limits are finite and non-negative.
    pub fn validate(&self) -> std::result::Result<(), String> {
        if !self.max_extra_latency_ms.is_finite() || self.max_extra_latency_ms < 0.0 {
            return Err(format!(
                "invalid max_extra_latency_ms: {}",
                self.max_extra_latency_ms
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn within_layer_token_budget(&self, extra_layer_tokens: u64) -> bool {
        extra_layer_tokens <= self.max_extra_layer_tokens
    }

    #[inline]
    pub fn within_latency_budget(&self, extra_wall_ms: f64) -> bool {
        extra_wall_ms.is_finite()
            && extra_wall_ms >= 0.0
            && extra_wall_ms <= self.max_extra_latency_ms
    }

    #[inline]
    pub fn within_budget(&self, extra_layer_tokens: u64, extra_wall_ms: f64) -> bool {
        self.within_layer_token_budget(extra_layer_tokens)
            && self.within_latency_budget(extra_wall_ms)
    }
}

/// Conservative selective adaptive recurrence policy for Zen 7.
///
/// Defaults:
/// - `L = 1` for all normal inference (independent of prompt length).
/// - `allow_l2_escalation = false` (opt-in gated escalation on measurable triggers only).
/// - `allow_l3_experimental = false` (experimental only; always capped at `<= trained_passes`).
/// - `fallback_to_l1_if_no_improvement = true` (cleanly restores the `L = 1` answer whenever
///   an escalated pass fails to improve the measurable check or exceeds [`EscalationBudget`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AdaptiveRecurrencePolicy {
    pub budget: EscalationBudget,
    /// Gate enabling `L = 2` selective escalation on measurable operational signals.
    pub allow_l2_escalation: bool,
    /// Experimental opt-in gate enabling `L = 3` escalation (capped at `<= trained_passes`).
    pub allow_l3_experimental: bool,
    /// Fall back cleanly to the `L = 1` baseline answer when an escalated pass fails to
    /// improve the measurable check or blows the budget.
    pub fallback_to_l1_if_no_improvement: bool,
}

impl Default for AdaptiveRecurrencePolicy {
    fn default() -> Self {
        Self {
            budget: EscalationBudget::default(),
            allow_l2_escalation: false,
            allow_l3_experimental: false,
            fallback_to_l1_if_no_improvement: true,
        }
    }
}

/// Pre-flight escalation planning decision returned by [`AdaptiveRecurrencePolicy::plan_escalation`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EscalationDecision {
    /// Escalation approved within gates, `trained_passes`, and [`EscalationBudget`].
    Escalate {
        from_passes: usize,
        to_passes: usize,
        reason: String,
    },
    /// Escalation blocked; remain at `passes` (`L = 1` baseline).
    StayAtBaseline { passes: usize, reason: String },
}

/// Telemetry record emitted for every selective adaptive recurrence escalation attempt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EscalationTelemetryRecord {
    pub request_id: String,
    pub trigger: MeasurableEscalationSignal,
    pub from_passes: usize,
    pub to_passes: usize,
    pub extra_layer_tokens_used: u64,
    pub extra_wall_ms: f64,
    pub answer_changed: bool,
    pub improved_scored_check: Option<bool>,
    pub fell_back_to_baseline: bool,
    pub decision_reason: String,
}

/// Output returned by the caller-provided escalated pass execution closure.
#[derive(Clone, Debug, PartialEq)]
pub struct EscalationRunResult<T> {
    pub candidate_answer: T,
    pub extra_layer_tokens_used: u64,
    pub extra_wall_ms: f64,
    pub improved_scored_check: Option<bool>,
}

/// Final resolved answer and telemetry produced by [`AdaptiveRecurrencePolicy`].
#[derive(Clone, Debug, PartialEq)]
pub struct EscalationOutcome<T> {
    pub selected_answer: T,
    pub selected_passes: usize,
    pub telemetry: EscalationTelemetryRecord,
}

impl AdaptiveRecurrencePolicy {
    /// Build a policy from process environment opt-in flags (`ENGINE_ZEN7_ADAPTIVE_L2`,
    /// `ENGINE_ZEN7_ADAPTIVE_L3_EXPERIMENTAL`), keeping all conservative defaults when unset.
    pub fn from_env() -> Self {
        Self {
            budget: EscalationBudget::default(),
            allow_l2_escalation: env_flag_enabled(ENV_ZEN7_ADAPTIVE_L2),
            allow_l3_experimental: env_flag_enabled(ENV_ZEN7_ADAPTIVE_L3_EXPERIMENTAL),
            fallback_to_l1_if_no_improvement: true,
        }
    }

    /// Initial pass selection for normal inference.
    ///
    /// Always returns `L = 1` regardless of `prompt_tokens` — prompt length alone NEVER
    /// triggers extra recurrent passes.
    #[inline]
    pub fn select_initial_passes(&self, _prompt_tokens: usize) -> usize {
        DEFAULT_ADAPTIVE_PASSES
    }

    /// Initial [`crate::recurrence::Passes`] parameter for selective adaptive recurrence.
    ///
    /// Strictly returns `Passes::Count(1)` — NEVER `Passes::Auto` — keeping selective
    /// `L=1 -> L=2` escalation completely separate from convergence-based early stopping.
    #[inline]
    pub fn select_initial_request_passes(&self, prompt_tokens: usize) -> crate::recurrence::Passes {
        crate::recurrence::Passes::Count(self.select_initial_passes(prompt_tokens))
    }

    /// Decide whether a measurable operational signal may escalate from `from_passes` to
    /// `requested_to_passes` given `trained_passes` and pre-flight cost estimates.
    pub fn plan_escalation(
        &self,
        from_passes: usize,
        requested_to_passes: usize,
        signal: &MeasurableEscalationSignal,
        trained_passes: usize,
        estimated_extra_layer_tokens: u64,
        estimated_extra_latency_ms: Option<f64>,
    ) -> EscalationDecision {
        let stay = |reason: String| EscalationDecision::StayAtBaseline {
            passes: from_passes,
            reason,
        };

        if let Err(err) = self.budget.validate() {
            return stay(format!("invalid escalation budget: {err}"));
        }
        if let Err(err) = signal.validate() {
            return stay(err);
        }
        if !signal.is_triggered() {
            return stay(format!(
                "signal `{}` did not exceed operational threshold",
                signal.kind_name()
            ));
        }
        if requested_to_passes <= from_passes {
            return stay(format!(
                "requested target passes ({requested_to_passes}) is not greater than baseline ({from_passes})"
            ));
        }
        if requested_to_passes > MAX_ADAPTIVE_EXPERIMENTAL_PASSES {
            return stay(format!(
                "adaptive escalation target L={requested_to_passes} exceeds experimental ceiling L={MAX_ADAPTIVE_EXPERIMENTAL_PASSES}"
            ));
        }
        if requested_to_passes > trained_passes {
            return stay(format!(
                "requested L={requested_to_passes} exceeds checkpoint trained_passes={trained_passes}"
            ));
        }
        if requested_to_passes == 2 && !self.allow_l2_escalation {
            return stay(
                "L=2 escalation disabled by default policy (set allow_l2_escalation=true to opt in)"
                    .to_string(),
            );
        }
        if requested_to_passes == 3 && !self.allow_l3_experimental {
            return stay(
                "L=3 escalation is experimental only (requires allow_l3_experimental=true and <= trained_passes)"
                    .to_string(),
            );
        }
        if !self
            .budget
            .within_layer_token_budget(estimated_extra_layer_tokens)
        {
            return stay(format!(
                "estimated extra_layer_tokens ({estimated_extra_layer_tokens}) exceeds max_extra_layer_tokens ({})",
                self.budget.max_extra_layer_tokens
            ));
        }
        if let Some(est_ms) = estimated_extra_latency_ms {
            if !self.budget.within_latency_budget(est_ms) {
                return stay(format!(
                    "estimated extra latency ({est_ms:.2} ms) exceeds max_extra_latency_ms ({:.2} ms)",
                    self.budget.max_extra_latency_ms
                ));
            }
        }

        EscalationDecision::Escalate {
            from_passes,
            to_passes: requested_to_passes,
            reason: format!(
                "approved selective escalation L={from_passes}->L={requested_to_passes} on `{}` within budget (est_layer_tokens={estimated_extra_layer_tokens}, trained_passes={trained_passes})",
                signal.kind_name()
            ),
        }
    }

    /// Evaluate an executed escalation pass against the `L = 1` baseline, applying automatic
    /// fallback if the measurable check did not improve or the budget was exceeded, and
    /// emitting a complete [`EscalationTelemetryRecord`].
    pub fn finalize_escalation<T: PartialEq>(
        &self,
        request_id: impl Into<String>,
        trigger: MeasurableEscalationSignal,
        from_passes: usize,
        to_passes: usize,
        baseline_answer: T,
        run: EscalationRunResult<T>,
    ) -> EscalationOutcome<T> {
        let request_id = request_id.into();
        let answer_changed = run.candidate_answer != baseline_answer;

        let token_overrun = !self
            .budget
            .within_layer_token_budget(run.extra_layer_tokens_used);
        let latency_overrun = !self.budget.within_latency_budget(run.extra_wall_ms);

        if token_overrun || latency_overrun {
            let reason = format!(
                "budget exceeded (extra_layer_tokens={}/{}, extra_wall_ms={:.2}/{:.2}); fell back cleanly to L={from_passes} baseline",
                run.extra_layer_tokens_used,
                self.budget.max_extra_layer_tokens,
                run.extra_wall_ms,
                self.budget.max_extra_latency_ms
            );
            return EscalationOutcome {
                selected_answer: baseline_answer,
                selected_passes: from_passes,
                telemetry: EscalationTelemetryRecord {
                    request_id,
                    trigger,
                    from_passes,
                    to_passes,
                    extra_layer_tokens_used: run.extra_layer_tokens_used,
                    extra_wall_ms: run.extra_wall_ms,
                    answer_changed,
                    improved_scored_check: run.improved_scored_check,
                    fell_back_to_baseline: true,
                    decision_reason: reason,
                },
            };
        }

        let improved = run.improved_scored_check == Some(true);
        if !improved && self.fallback_to_l1_if_no_improvement {
            let reason = format!(
                "L={to_passes} did not improve measurable check ({:?}); fell back cleanly to L={from_passes} baseline",
                run.improved_scored_check
            );
            return EscalationOutcome {
                selected_answer: baseline_answer,
                selected_passes: from_passes,
                telemetry: EscalationTelemetryRecord {
                    request_id,
                    trigger,
                    from_passes,
                    to_passes,
                    extra_layer_tokens_used: run.extra_layer_tokens_used,
                    extra_wall_ms: run.extra_wall_ms,
                    answer_changed,
                    improved_scored_check: run.improved_scored_check,
                    fell_back_to_baseline: true,
                    decision_reason: reason,
                },
            };
        }

        let reason = if improved {
            format!(
                "accepted L={to_passes} escalation on `{}`: measurable check improved within budget",
                trigger.kind_name()
            )
        } else {
            format!(
                "kept L={to_passes} escalation on `{}` (fallback_to_l1_if_no_improvement=false)",
                trigger.kind_name()
            )
        };
        EscalationOutcome {
            selected_answer: run.candidate_answer,
            selected_passes: to_passes,
            telemetry: EscalationTelemetryRecord {
                request_id,
                trigger,
                from_passes,
                to_passes,
                extra_layer_tokens_used: run.extra_layer_tokens_used,
                extra_wall_ms: run.extra_wall_ms,
                answer_changed,
                improved_scored_check: run.improved_scored_check,
                fell_back_to_baseline: false,
                decision_reason: reason,
            },
        }
    }

    /// End-to-end helper: plans escalation, executes `run_escalated` ONLY if approved, and
    /// applies fallback + telemetry recording.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_escalation<T: PartialEq, F>(
        &self,
        request_id: impl Into<String>,
        trigger: MeasurableEscalationSignal,
        from_passes: usize,
        requested_to_passes: usize,
        trained_passes: usize,
        estimated_extra_layer_tokens: u64,
        estimated_extra_latency_ms: Option<f64>,
        baseline_answer: T,
        run_escalated: F,
    ) -> EscalationOutcome<T>
    where
        F: FnOnce(usize) -> EscalationRunResult<T>,
    {
        let request_id = request_id.into();
        match self.plan_escalation(
            from_passes,
            requested_to_passes,
            &trigger,
            trained_passes,
            estimated_extra_layer_tokens,
            estimated_extra_latency_ms,
        ) {
            EscalationDecision::StayAtBaseline { passes, reason } => EscalationOutcome {
                selected_answer: baseline_answer,
                selected_passes: passes,
                telemetry: EscalationTelemetryRecord {
                    request_id,
                    trigger,
                    from_passes,
                    to_passes: passes,
                    extra_layer_tokens_used: 0,
                    extra_wall_ms: 0.0,
                    answer_changed: false,
                    improved_scored_check: None,
                    fell_back_to_baseline: false,
                    decision_reason: reason,
                },
            },
            EscalationDecision::Escalate {
                from_passes,
                to_passes,
                ..
            } => {
                let run = run_escalated(to_passes);
                self.finalize_escalation(
                    request_id,
                    trigger,
                    from_passes,
                    to_passes,
                    baseline_answer,
                    run,
                )
            }
        }
    }
}

/// `x / rms(x) * w` per stream, `w` = `1 + weight` `[n, h]`, in f32.
fn norm(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    let inv = (x.sqr()?.mean_keepdim(D::Minus1)? + RMS_EPS)?
        .sqrt()?
        .recip()?;
    x.broadcast_mul(&inv)?.broadcast_mul(w)
}

/// `bf16(x) A B` over `[b, s, n, h]` or any `[.., width]`, back in f32 at `like`'s shape.
fn project(x: &Tensor, a: &Tensor, b: &Tensor, like: &[usize]) -> Result<Tensor> {
    let width = *x.dims().last().expect("width");
    let flat = x.reshape(((), width))?.to_dtype(a.dtype())?.contiguous()?;
    let y = flat.matmul(a)?.matmul(b)?;
    y.to_dtype(DType::F32)?.reshape(like)
}

impl Mixer for Zen7Loop {
    fn passes(&self) -> usize {
        self.max_passes
    }

    fn enter(&self, anchor: &Tensor, prev: &Tensor, pass: usize) -> Result<Tensor> {
        let e = &self.entry;
        let idx = (pass - 1).min(e.gs.len() - 1);
        let (b, s, n, h) = anchor.dims4()?;
        let af = anchor.to_dtype(DType::F32)?;
        let sf = prev.to_dtype(DType::F32)?;
        let na = norm(&af, &e.norm_a)?;
        let ns = norm(&sf, &e.norm_s)?;
        let s_hat = if self.cfg.s_hat_mode == "rms_match" {
            rms_match(&ns, &af)?
        } else {
            let rms = (af.sqr()?.mean_keepdim(D::Minus1)? + RMS_EPS)?.sqrt()?;
            ns.broadcast_mul(&rms)?
        };
        let cat = Tensor::cat(
            &[&ns.reshape((b, s, n * h))?, &na.reshape((b, s, n * h))?],
            D::Minus1,
        )?;
        let mut delta = project(&cat, &e.a, &e.b, &[b, s, n, h])?;
        if self.cfg.delta_rms_match {
            delta = rms_match(&delta, &af)?;
        }
        let gate = (s_hat - &af)?.broadcast_mul(&e.gs[idx])?;
        let out = ((&af + gate)? + delta.broadcast_mul(&e.gm[idx])?)?;
        out.to_dtype(anchor.dtype())
    }

    fn carry(
        &self,
        layer: usize,
        h: &Tensor,
        prev: &Tensor,
        pass: usize,
    ) -> Result<Option<Tensor>> {
        let Some(m) = self.mixers.iter().find(|m| m.layer == layer) else {
            return Ok(None);
        };
        let idx = (pass - 1).min(m.kappa.len() - 1);
        let (b, s, n, d) = h.dims4()?;
        let u = norm(&prev.to_dtype(DType::F32)?, &m.norm)?.reshape((b, s, n * d))?;
        let xf = h.to_dtype(DType::F32)?;
        let mut delta = project(&u, &m.a, &m.b, &[b, s, n, d])?;
        if self.cfg.delta_rms_match {
            delta = rms_match(&delta, &xf)?;
        }
        let out = (xf.broadcast_mul(&m.kappa[idx])? + delta.broadcast_mul(&m.gamma[idx])?)?;
        Ok(Some(out.to_dtype(h.dtype())?))
    }

    fn router_bias(&self, layer: usize, pass: usize) -> Option<&Tensor> {
        let idx = (pass - 1).min(self.bias.len().saturating_sub(1));
        self.bias
            .get(idx)?
            .get(layer.checked_sub(self.cfg.core_start)?)
    }

    fn probe_should_escalate(&self, exit_state: &Tensor) -> Result<Option<bool>> {
        let Some(ref probe) = self.confidence_probe else {
            return Ok(None);
        };
        let (b, s, _n, h) = exit_state.dims4()?;
        if b != 1 || s == 0 || h != self.shape.hidden {
            return Ok(None);
        }
        // Pool across streams at the final prompt token (`[1, 1, n, h]` -> `[h]`, ~8 KiB DtoH).
        let h_last = exit_state
            .narrow(1, s - 1, 1)?
            .to_dtype(DType::F32)?
            .mean(2)?
            .squeeze(0)?
            .squeeze(0)?
            .to_device(&Device::Cpu)?
            .to_vec1::<f32>()?;
        Ok(Some(probe.should_escalate_l2(&h_last)?))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use half::bf16;

    pub(crate) const N: usize = 2;
    pub(crate) const H: usize = 4;
    pub(crate) const R: usize = 3;
    pub(crate) const EXPERTS: usize = 4;

    pub(crate) fn cfg(passes: usize, layers: (usize, usize), mixers: &[usize]) -> LoopConfig {
        LoopConfig {
            weights_file: "zen7_loop_weights.safetensors".into(),
            num_passes: passes,
            core_start: layers.0,
            core_end: layers.1,
            mixer_layers: mixers.to_vec(),
            s_hat_mode: "rms_match".into(),
            delta_rms_match: true,
            pass_bias_shape: vec![passes - 1, layers.1 - layers.0, EXPERTS],
            sha256: None,
            loop_cd_omega: 0.0,
        }
    }

    /// Deterministic values, bf16-exact so the f64 golden and the engine round alike.
    pub(crate) fn fill(seed: u64, len: usize, scale: f64) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                bf16::from_f64(((x % 2001) as f64 / 1000.0 - 1.0) * scale).to_f32()
            })
            .collect()
    }

    /// The loop file for `cfg` as bytes: every tensor the manifest names, from `fill`.
    pub(crate) fn file(cfg: &LoopConfig, shape: &Shape, zero: bool) -> Vec<u8> {
        let want = manifest(cfg, shape, R, R);
        let mut tensors: Vec<(String, safetensors::tensor::TensorView<'static>)> = Vec::new();
        let mut seed = 1u64;
        for (name, (dtype, dims)) in want {
            let len: usize = dims.iter().product();
            seed += 1;
            let leaked: &'static [u8] = if dtype == safetensors::Dtype::BF16 {
                let v: Vec<u8> = fill(seed, len, if zero { 0.0 } else { 0.5 })
                    .into_iter()
                    .flat_map(|f| bf16::from_f32(f).to_le_bytes())
                    .collect();
                Box::leak(v.into_boxed_slice())
            } else {
                let base = if name.contains("one_plus_dkappa") {
                    1.0
                } else {
                    0.0
                };
                let v: Vec<u8> = fill(seed, len, if zero { 0.0 } else { 0.3 })
                    .into_iter()
                    .flat_map(|f| (f + if zero { base } else { base * 0.5 }).to_le_bytes())
                    .collect();
                Box::leak(v.into_boxed_slice())
            };
            tensors.push((
                name,
                safetensors::tensor::TensorView::new(dtype, dims, leaked).unwrap(),
            ));
        }
        safetensors::serialize(tensors, None).unwrap()
    }

    pub(crate) fn small() -> Shape {
        Shape {
            streams: N,
            hidden: H,
            layers: 32,
            experts: EXPERTS,
        }
    }

    fn load(cfg: &LoopConfig, bytes: &[u8]) -> Result<Zen7Loop> {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("w.safetensors");
        std::fs::write(&p, bytes).unwrap();
        let shape = Shape {
            streams: N,
            hidden: H,
            layers: 32,
            experts: EXPERTS,
        };
        Zen7Loop::load(&p, cfg, shape, &Device::Cpu)
    }

    fn v(t: &Tensor) -> Vec<f64> {
        t.flatten_all()
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect()
    }

    fn f(t: &Tensor) -> Vec<f64> {
        v(t)
    }

    fn rms64(x: &[f64]) -> f64 {
        (x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64 + RMS_EPS).sqrt()
    }

    fn match64(src: &[f64], reference: &[f64]) -> Vec<f64> {
        let k = rms64(reference) / rms64(src);
        src.iter().map(|a| a * k).collect()
    }

    /// `bf16(x) A B` for one token, A `[len, R]`, B `[R, len]`, the bf16 rounding between
    /// the GEMMs the engine's two matmuls make.
    fn project64(x: &[f64], a: &[f64], b: &[f64], out: usize) -> Vec<f64> {
        let r = bf16::from_f64;
        let xr: Vec<f64> = x.iter().map(|&a| f64::from(r(a).to_f32())).collect();
        let mid: Vec<f64> = (0..R)
            .map(|j| f64::from(r((0..x.len()).map(|i| xr[i] * a[i * R + j]).sum::<f64>()).to_f32()))
            .collect();
        (0..out)
            .map(|o| f64::from(r((0..R).map(|j| mid[j] * b[j * out + o]).sum::<f64>()).to_f32()))
            .collect()
    }

    #[test]
    fn loads_and_validates_the_whole_manifest() {
        let c = cfg(3, (4, 10), &[5, 7]);
        let z = load(&c, &file(&c, &small(), false)).unwrap();
        assert_eq!(z.passes(), 3);
        assert_eq!(z.sha256().len(), 64);
        assert!(z.router_bias(4, 1).is_some());
        assert!(z.router_bias(9, 2).is_some());
        assert!(z.router_bias(3, 1).is_none());
        assert!(z.router_bias(10, 1).is_none());
    }

    #[test]
    fn refuses_a_file_that_is_not_the_manifest() {
        let c = cfg(3, (4, 10), &[5, 7]);
        let bytes = file(&c, &small(), false);
        // a manifest for other mixer layers: every mixer tensor is missing or unexpected
        let other = cfg(3, (4, 10), &[5, 8]);
        let err = load(&other, &bytes).err().unwrap().to_string();
        assert!(
            err.contains("missing") && err.contains("unexpected"),
            "{err}"
        );
        // a wrong recorded hash
        let mut hashed = c.clone();
        hashed.sha256 = Some("00".repeat(32));
        let err = load(&hashed, &bytes).err().unwrap().to_string();
        assert!(err.contains("differs from the recorded"), "{err}");
        // the right one
        hashed.sha256 = Some(hex(&Sha256::digest(&bytes)));
        assert!(load(&hashed, &bytes).is_ok());
        // contrastive decoding is refused
        let mut cd = c.clone();
        cd.loop_cd_omega = 0.15;
        assert!(load(&cd, &bytes)
            .err()
            .unwrap()
            .to_string()
            .contains("loop_cd_omega"));
        // a wrong dtype
        let mut bad = c.clone();
        bad.pass_bias_shape = vec![2, 5, EXPERTS];
        assert!(load(&bad, &bytes)
            .err()
            .unwrap()
            .to_string()
            .contains("pass_bias_shape"));
    }

    #[test]
    fn enter_and_carry_match_the_reference_math() {
        let c = cfg(2, (4, 10), &[5]);
        let bytes = file(&c, &small(), false);
        let z = load(&c, &bytes).unwrap();
        let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let get = |k: &str| -> Vec<f64> {
            let t = st.tensor(&format!("{OPEN_CHANNEL}{k}")).unwrap();
            match t.dtype() {
                safetensors::Dtype::BF16 => t
                    .data()
                    .chunks(2)
                    .map(|b| f64::from(bf16::from_le_bytes([b[0], b[1]]).to_f32()))
                    .collect(),
                _ => t
                    .data()
                    .chunks(4)
                    .map(|b| f64::from(f32::from_le_bytes([b[0], b[1], b[2], b[3]])))
                    .collect(),
            }
        };
        let (nh, tokens) = (N * H, 3);
        let a = fill(11, tokens * nh, 1.0);
        let s = fill(12, tokens * nh, 1.0);
        let anchor = Tensor::from_vec(a.clone(), (1, tokens, N, H), &Device::Cpu).unwrap();
        let prev = Tensor::from_vec(s.clone(), (1, tokens, N, H), &Device::Cpu).unwrap();
        let got = f(&z.enter(&anchor, &prev, 1).unwrap());

        let (na_w, ns_w) = (
            get("workspace_entry.norm_a.weight"),
            get("workspace_entry.norm_s.weight"),
        );
        let (ea, eb) = (
            get("workspace_entry.entry_a_t"),
            get("workspace_entry.entry_b_t"),
        );
        let (gs, gm) = (
            get("pass.1.workspace_entry.gs_tanh"),
            get("pass.1.workspace_entry.gm_tanh"),
        );
        let norm64 = |x: &[f64], w: &[f64]| -> Vec<f64> {
            let mut out = vec![0.0; x.len()];
            for st in 0..N {
                let xs = &x[st * H..(st + 1) * H];
                let inv = 1.0 / rms64(xs);
                for i in 0..H {
                    out[st * H + i] = xs[i] * inv * (1.0 + w[st * H + i]);
                }
            }
            out
        };
        // rms over the last axis is per stream
        let per_stream = |src: &[f64], r: &[f64]| -> Vec<f64> {
            (0..N)
                .flat_map(|st| match64(&src[st * H..(st + 1) * H], &r[st * H..(st + 1) * H]))
                .collect()
        };
        let mut want = Vec::new();
        for t in 0..tokens {
            let af: Vec<f64> = a[t * nh..(t + 1) * nh]
                .iter()
                .map(|&x| f64::from(x))
                .collect();
            let sf: Vec<f64> = s[t * nh..(t + 1) * nh]
                .iter()
                .map(|&x| f64::from(x))
                .collect();
            let na = norm64(&af, &na_w);
            let ns = norm64(&sf, &ns_w);
            let s_hat = per_stream(&ns, &af);
            let cat: Vec<f64> = ns.iter().chain(na.iter()).copied().collect();
            let d = per_stream(&project64(&cat, &ea, &eb, nh), &af);
            for i in 0..nh {
                want.push(af[i] + gs[i] * (s_hat[i] - af[i]) + gm[i] * d[i]);
            }
        }
        let err = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0, f64::max);
        assert!(err < 3e-2, "enter max err {err}");

        let xin = fill(13, tokens * nh, 1.0);
        let x = Tensor::from_vec(xin.clone(), (1, tokens, N, H), &Device::Cpu).unwrap();
        let got = f(&z.carry(5, &x, &prev, 1).unwrap().unwrap());
        assert!(z.carry(6, &x, &prev, 1).unwrap().is_none());
        let (mn, ma, mb) = (
            get("mixer.5.norm.weight"),
            get("mixer.5.mix_a_t"),
            get("mixer.5.mix_b_t"),
        );
        let (gamma, kappa) = (
            get("pass.1.mixer.5.gamma_tanh"),
            get("pass.1.mixer.5.one_plus_dkappa_tanh"),
        );
        let mut want = Vec::new();
        for t in 0..tokens {
            let xf: Vec<f64> = xin[t * nh..(t + 1) * nh]
                .iter()
                .map(|&x| f64::from(x))
                .collect();
            let sf: Vec<f64> = s[t * nh..(t + 1) * nh]
                .iter()
                .map(|&x| f64::from(x))
                .collect();
            let u = norm64(&sf, &mn);
            let d = per_stream(&project64(&u, &ma, &mb, nh), &xf);
            for i in 0..nh {
                want.push(kappa[i] * xf[i] + gamma[i] * d[i]);
            }
        }
        let err = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0.0, f64::max);
        assert!(err < 3e-2, "carry max err {err}");
    }

    #[test]
    fn zero_weights_enter_as_the_anchor_and_carry_as_the_state() {
        let c = cfg(3, (4, 10), &[5]);
        let z = load(&c, &file(&c, &small(), true)).unwrap();
        let a = Tensor::from_vec(fill(1, 2 * N * H, 1.0), (1, 2, N, H), &Device::Cpu).unwrap();
        let s = Tensor::from_vec(fill(2, 2 * N * H, 1.0), (1, 2, N, H), &Device::Cpu).unwrap();
        for p in 1..3 {
            assert_eq!(f(&z.enter(&a, &s, p).unwrap()), f(&a));
            let x = Tensor::from_vec(fill(3, 2 * N * H, 1.0), (1, 2, N, H), &Device::Cpu).unwrap();
            assert_eq!(f(&z.carry(5, &x, &s, p).unwrap().unwrap()), f(&x));
        }
    }

    #[test]
    fn rejects_non_finite_f32_and_bf16_tensors() {
        let c = cfg(3, (4, 10), &[5]);
        let shape = small();
        let clean = file(&c, &shape, false);
        assert!(load(&c, &clean).is_ok());

        // Helper rebuilding the safetensors buffer with one tensor's element replaced by `bad`.
        let corrupt = |target: &str, bad: f32| -> Vec<u8> {
            let st = safetensors::SafeTensors::deserialize(&clean).unwrap();
            let mut owned: Vec<(String, safetensors::Dtype, Vec<usize>, Vec<u8>)> = Vec::new();
            for (name, view) in st.tensors() {
                let mut bytes = view.data().to_vec();
                if name == target {
                    match view.dtype() {
                        safetensors::Dtype::F32 => {
                            bytes[0..4].copy_from_slice(&bad.to_le_bytes());
                        }
                        safetensors::Dtype::BF16 => {
                            let enc = bf16::from_f32(bad).to_le_bytes();
                            bytes[0..2].copy_from_slice(&enc);
                        }
                        _ => unreachable!(),
                    }
                }
                owned.push((name, view.dtype(), view.shape().to_vec(), bytes));
            }
            let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = owned
                .iter()
                .map(|(n, dt, sh, b)| {
                    (
                        n.clone(),
                        safetensors::tensor::TensorView::new(*dt, sh.clone(), b).unwrap(),
                    )
                })
                .collect();
            safetensors::tensor::serialize(views, None).unwrap()
        };

        for (tensor, bad) in [
            ("zen7_loop.pass_bias", f32::NAN),
            (
                "zen7_loop.open_channel.pass.1.workspace_entry.gs_tanh",
                f32::INFINITY,
            ),
            (
                "zen7_loop.open_channel.pass.2.mixer.5.gamma_tanh",
                f32::NEG_INFINITY,
            ),
            ("zen7_loop.open_channel.workspace_entry.entry_a_t", f32::NAN),
            ("zen7_loop.open_channel.mixer.5.mix_a_t", f32::INFINITY),
            ("zen7_loop.open_channel.mixer.5.mix_b_t", f32::NEG_INFINITY),
        ] {
            let bytes = corrupt(tensor, bad);
            let err = load(&c, &bytes)
                .err()
                .unwrap_or_else(|| panic!("expected error for {tensor} = {bad}"))
                .to_string();
            assert!(
                err.contains("non-finite") && err.contains(tensor),
                "unexpected error for {tensor}={bad}: {err}"
            );
        }
    }

    #[test]
    fn discover_for_weights_file_handles_custom_path_and_default_schema() {
        let dir = tempfile::tempdir().unwrap();
        let shape_small = small();
        let c = cfg(3, (4, 10), &[5]);
        let bytes = file(&c, &shape_small, false);
        let custom_file = dir.path().join("custom_loop_weights.safetensors");
        std::fs::write(&custom_file, &bytes).unwrap();
        // Sibling config.json with recorded hash for zen7_loop_weights.safetensors.
        let mut with_hash = c.clone();
        with_hash.sha256 = Some("00".repeat(32));
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::json!({ "zen7_loop": with_hash }).to_string(),
        )
        .unwrap();

        // Explicit alternate file inherits schema and clears stale hash for another filename.
        let found = discover_for_weights_file(&custom_file, &shape_small)
            .unwrap()
            .expect("custom file config");
        assert_eq!(found.weights_file, "custom_loop_weights.safetensors");
        assert!(found.sha256.is_none());

        // Without config.json, a 40-layer 256-expert Zen 7 35B model falls back to default schema.
        let bare_dir = tempfile::tempdir().unwrap();
        let bare_file = bare_dir.path().join("override.safetensors");
        std::fs::write(&bare_file, b"placeholder").unwrap();
        let shape_35b = Shape {
            streams: 4,
            hidden: 2048,
            layers: 40,
            experts: 256,
        };
        let def = discover_for_weights_file(&bare_file, &shape_35b)
            .unwrap()
            .expect("default 35B schema");
        assert_eq!(def.weights_file, "override.safetensors");
        assert_eq!(def.num_passes, 3);
        assert_eq!((def.core_start, def.core_end), (12, 28));
        assert_eq!(def.mixer_layers, vec![15, 19, 23, 27]);
    }

    #[test]
    fn extrapolated_9x_loop_reuses_deepest_trained_weights() {
        let c = cfg(3, (4, 10), &[5]);
        let bytes = file(&c, &small(), false);
        let loop_9x = load(&c, &bytes).unwrap().with_max_passes(9);
        assert_eq!(loop_9x.passes(), 9);

        let anchor = Tensor::randn(0f32, 1.0, (1, 2, N, H), &Device::Cpu).unwrap();
        let prev = Tensor::randn(0f32, 1.0, (1, 2, N, H), &Device::Cpu).unwrap();
        // Pass 2 (deepest trained) and pass 8 (9th lap) must share identical gate/mixer/bias weights.
        let e2 = loop_9x.enter(&anchor, &prev, 2).unwrap();
        let e8 = loop_9x.enter(&anchor, &prev, 8).unwrap();
        let diff_e = (&e8 - &e2)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(diff_e, 0.0);

        let c2 = loop_9x.carry(5, &anchor, &prev, 2).unwrap().unwrap();
        let c8 = loop_9x.carry(5, &anchor, &prev, 8).unwrap().unwrap();
        let diff_c = (&c8 - &c2)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(diff_c, 0.0);

        let b2 = loop_9x.router_bias(5, 2).unwrap().to_vec1::<f32>().unwrap();
        let b8 = loop_9x.router_bias(5, 8).unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(b2, b8);
        assert_eq!(loop_9x.trained_passes(), 3);

        // 10 passes is outside 2..=9 and must be rejected by LoopConfig::check.
        let bad10 = cfg(10, (4, 10), &[5]);
        assert!(bad10.check(&small()).is_err());
    }

    #[test]
    fn adaptive_default_policy_selects_l1_even_with_high_prompt_length() {
        let policy = AdaptiveRecurrencePolicy::default();
        assert!(!policy.allow_l2_escalation);
        assert!(!policy.allow_l3_experimental);
        assert!(policy.fallback_to_l1_if_no_improvement);

        // High prompt length alone must never escalate beyond L=1, and selective
        // escalation strictly starts at Passes::Count(1) (never Passes::Auto).
        for prompt_tokens in [1, 1024, 32_768, 131_072, 1_000_000] {
            assert_eq!(policy.select_initial_passes(prompt_tokens), 1);
            assert_eq!(
                policy.select_initial_request_passes(prompt_tokens),
                crate::recurrence::Passes::Count(1)
            );
        }

        // Even with a valid measurable signal, default policy blocks L=2 until explicitly gated on.
        let sig = MeasurableEscalationSignal::FailedSchemaValidation {
            detail: "missing required tool_call field `path`".to_string(),
        };
        let decision = policy.plan_escalation(1, 2, &sig, 3, 16_384, Some(40.0));
        assert!(
            matches!(
                decision,
                EscalationDecision::StayAtBaseline { passes: 1, .. }
            ),
            "default policy must block L=2 escalation: {decision:?}"
        );
    }

    #[test]
    fn adaptive_measurable_signals_gate_l2_and_l3_respecting_budget_and_trained_passes() {
        let signals = [
            MeasurableEscalationSignal::FailedSchemaValidation {
                detail: "invalid JSON object at column 14".to_string(),
            },
            MeasurableEscalationSignal::FailedExecutableCheck {
                detail: "cargo test failed: expected 42, got 41".to_string(),
            },
            MeasurableEscalationSignal::UnresolvedEvidenceConflict {
                detail: "source A says 2024-01-01 while source B says 2025-06-15".to_string(),
            },
            MeasurableEscalationSignal::CalibratedUncertainty {
                metric_name: "calibrated_logit_entropy".to_string(),
                value: 0.82,
                threshold: 0.70,
            },
        ];

        // 1. Gated L=2 enabled, within budget -> all four measurable signals escalate to L=2.
        let policy_l2 = AdaptiveRecurrencePolicy {
            budget: EscalationBudget {
                max_extra_layer_tokens: 65_536,
                max_extra_latency_ms: 120.0,
            },
            allow_l2_escalation: true,
            allow_l3_experimental: false,
            fallback_to_l1_if_no_improvement: true,
        };
        for sig in &signals {
            let dec = policy_l2.plan_escalation(1, 2, sig, 3, 32_768, Some(80.0));
            assert!(
                matches!(
                    dec,
                    EscalationDecision::Escalate {
                        from_passes: 1,
                        to_passes: 2,
                        ..
                    }
                ),
                "expected L=2 escalation for {sig:?}, got {dec:?}"
            );
        }

        // 2. Verbal self-confidence strings MUST be rejected even when L=2 is enabled.
        for bad_metric in [
            "verbal_self_confidence",
            "self-confidence",
            "model_self_report",
            "stated_confidence_score",
        ] {
            let verbal = MeasurableEscalationSignal::CalibratedUncertainty {
                metric_name: bad_metric.to_string(),
                value: 0.99,
                threshold: 0.10,
            };
            let dec = policy_l2.plan_escalation(1, 2, &verbal, 3, 4096, Some(10.0));
            assert!(
                matches!(dec, EscalationDecision::StayAtBaseline { passes: 1, ref reason } if reason.contains("verbal self-confidence")),
                "verbal confidence `{bad_metric}` must be rejected: {dec:?}"
            );
        }

        // 3. CalibratedUncertainty below threshold does NOT trigger escalation.
        let low_unc = MeasurableEscalationSignal::CalibratedUncertainty {
            metric_name: "calibrated_logit_margin_uncertainty".to_string(),
            value: 0.25,
            threshold: 0.65,
        };
        assert!(matches!(
            policy_l2.plan_escalation(1, 2, &low_unc, 3, 4096, Some(10.0)),
            EscalationDecision::StayAtBaseline { passes: 1, .. }
        ));

        // 4. Budget ceilings block L=2 escalation pre-flight.
        assert!(matches!(
            policy_l2.plan_escalation(1, 2, &signals[0], 3, 100_000, Some(50.0)),
            EscalationDecision::StayAtBaseline { passes: 1, .. }
        ));
        assert!(matches!(
            policy_l2.plan_escalation(1, 2, &signals[0], 3, 16_384, Some(200.0)),
            EscalationDecision::StayAtBaseline { passes: 1, .. }
        ));

        // 5. L=3 is blocked without allow_l3_experimental.
        assert!(matches!(
            policy_l2.plan_escalation(1, 3, &signals[1], 3, 32_768, Some(80.0)),
            EscalationDecision::StayAtBaseline { passes: 1, .. }
        ));

        // 6. With allow_l3_experimental = true, L=3 is STILL blocked if trained_passes < 3,
        //    and allowed when trained_passes >= 3 (including through Zen7Loop checkpoint helper).
        let policy_l3 = AdaptiveRecurrencePolicy {
            allow_l3_experimental: true,
            ..policy_l2.clone()
        };
        let c2 = cfg(2, (4, 10), &[5]);
        let loop_2p = load(&c2, &file(&c2, &small(), false)).unwrap();
        assert_eq!(loop_2p.trained_passes(), 2);
        let dec_2p =
            loop_2p.plan_adaptive_escalation(&policy_l3, 1, 3, &signals[1], 512, Some(60.0));
        assert!(
            matches!(dec_2p, EscalationDecision::StayAtBaseline { passes: 1, ref reason } if reason.contains("trained_passes=2")),
            "L=3 must be blocked on a 2-pass checkpoint: {dec_2p:?}"
        );

        let c3 = cfg(3, (4, 10), &[5]);
        let loop_3p = load(&c3, &file(&c3, &small(), false))
            .unwrap()
            .with_max_passes(9);
        assert_eq!(loop_3p.trained_passes(), 3);
        let dec_3p =
            loop_3p.plan_adaptive_escalation(&policy_l3, 1, 3, &signals[1], 512, Some(60.0));
        assert!(
            matches!(
                dec_3p,
                EscalationDecision::Escalate {
                    from_passes: 1,
                    to_passes: 3,
                    ..
                }
            ),
            "L=3 should be approved on a 3-pass trained checkpoint within budget: {dec_3p:?}"
        );
        // L=4 is never allowed by adaptive recurrence even on a 9x extrapolated server.
        assert!(matches!(
            loop_3p.plan_adaptive_escalation(&policy_l3, 1, 4, &signals[1], 64, Some(10.0)),
            EscalationDecision::StayAtBaseline { passes: 1, .. }
        ));
    }

    #[test]
    fn adaptive_fallback_restores_l1_when_l2_fails_to_improve_and_records_exact_telemetry() {
        let policy = AdaptiveRecurrencePolicy {
            budget: EscalationBudget {
                max_extra_layer_tokens: 65_536,
                max_extra_latency_ms: 150.0,
            },
            allow_l2_escalation: true,
            allow_l3_experimental: false,
            fallback_to_l1_if_no_improvement: true,
        };
        let trigger = MeasurableEscalationSignal::FailedExecutableCheck {
            detail: "arithmetic verifier: expected 1729".to_string(),
        };

        // Case A: L=2 produces a different answer, but the measurable check did NOT improve ->
        // must cleanly restore L=1 baseline and emit exact EscalationTelemetryRecord.
        let outcome_fallback = policy.execute_escalation(
            "req-fallback-01",
            trigger.clone(),
            1,
            2,
            3,
            16_384,
            Some(45.0),
            "baseline_l1_answer".to_string(),
            |passes| {
                assert_eq!(passes, 2);
                EscalationRunResult {
                    candidate_answer: "unimproved_l2_answer".to_string(),
                    extra_layer_tokens_used: 16_384,
                    extra_wall_ms: 42.5,
                    improved_scored_check: Some(false),
                }
            },
        );
        assert_eq!(outcome_fallback.selected_answer, "baseline_l1_answer");
        assert_eq!(outcome_fallback.selected_passes, 1);
        let t = &outcome_fallback.telemetry;
        assert_eq!(t.request_id, "req-fallback-01");
        assert_eq!(t.trigger, trigger);
        assert_eq!(t.from_passes, 1);
        assert_eq!(t.to_passes, 2);
        assert_eq!(t.extra_layer_tokens_used, 16_384);
        assert_eq!(t.extra_wall_ms, 42.5);
        assert!(t.answer_changed);
        assert_eq!(t.improved_scored_check, Some(false));
        assert!(t.fell_back_to_baseline);
        assert!(t.decision_reason.contains("fell back cleanly to L=1"));

        // Case B: L=2 blows post-flight latency budget even though check improved ->
        // must still fall back cleanly to L=1 baseline!
        let outcome_overrun = policy.execute_escalation(
            "req-budget-overrun-02",
            trigger.clone(),
            1,
            2,
            3,
            16_384,
            Some(45.0),
            "baseline_l1_answer".to_string(),
            |_| EscalationRunResult {
                candidate_answer: "slow_l2_answer".to_string(),
                extra_layer_tokens_used: 16_384,
                extra_wall_ms: 210.0, // exceeds 150.0 ms ceiling
                improved_scored_check: Some(true),
            },
        );
        assert_eq!(outcome_overrun.selected_answer, "baseline_l1_answer");
        assert_eq!(outcome_overrun.selected_passes, 1);
        assert!(outcome_overrun.telemetry.fell_back_to_baseline);
        assert!(outcome_overrun
            .telemetry
            .decision_reason
            .contains("budget exceeded"));

        // Case C: L=2 improves the measurable check within budget -> accepted!
        let outcome_accept = policy.execute_escalation(
            "req-improved-03",
            trigger.clone(),
            1,
            2,
            3,
            16_384,
            Some(45.0),
            "baseline_l1_answer".to_string(),
            |_| EscalationRunResult {
                candidate_answer: "verified_l2_answer".to_string(),
                extra_layer_tokens_used: 16_384,
                extra_wall_ms: 38.0,
                improved_scored_check: Some(true),
            },
        );
        assert_eq!(outcome_accept.selected_answer, "verified_l2_answer");
        assert_eq!(outcome_accept.selected_passes, 2);
        assert!(!outcome_accept.telemetry.fell_back_to_baseline);
        assert!(outcome_accept.telemetry.answer_changed);
        assert_eq!(outcome_accept.telemetry.improved_scored_check, Some(true));
    }

    #[test]
    fn hidden_state_confidence_probe_gates_pass0_l1_vs_l2_and_validates_json() -> Result<()> {
        let probe = HiddenStateConfidenceProbe {
            schema_version: default_probe_schema(),
            layer_idx: 27,
            hidden_size: H,
            weights: vec![2.0, -1.0, 0.5, 0.0],
            intercept: -0.5,
            platt_temp: 1.0,
            platt_bias: 0.0,
            tau: 0.55,
            auroc: Some(0.86),
            ece: Some(0.03),
        };
        probe.validate(H)?;

        // Round-trip through JSON file
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("zen7_confidence_probe.json");
        std::fs::write(&path, serde_json::to_string_pretty(&probe).unwrap()).unwrap();
        let loaded = HiddenStateConfidenceProbe::from_json_file(&path, H)?;

        // Confident state -> low error probability -> stay at L=1 (do not escalate)
        let h_easy = vec![-1.0f32, 1.5, 0.0, 0.0];
        assert!(loaded.predict_error_prob(&h_easy)? < loaded.tau);
        assert!(!loaded.should_escalate_l2(&h_easy)?);

        // Uncertain/hard state -> high error probability -> escalate to L=2
        let h_hard = vec![1.5f32, -0.5, 1.0, 0.0];
        assert!(loaded.predict_error_prob(&h_hard)? >= loaded.tau);
        assert!(loaded.should_escalate_l2(&h_hard)?);

        // Wire into Zen7Loop and verify pass-0 prefill halting (`L=1` vs `L=2`) in `run_observed`
        let c = cfg(3, (1, 3), &[2]);
        let s = Shape {
            streams: N,
            hidden: H,
            layers: 4,
            experts: EXPERTS,
        };
        let wpath = tmp.path().join("zen7_loop_weights.safetensors");
        let wbytes = file(&c, &s, false);
        std::fs::write(&wpath, &wbytes).unwrap();
        let lp = Zen7Loop::load(&wpath, &c, s, &Device::Cpu)?;
        assert!(lp.confidence_probe.is_some());

        let unroll = crate::recurrence::Unroll::new(4, 1, 3, 3)?;
        let easy_anchor = Tensor::from_vec(
            h_easy.repeat(N),
            (1, 1, N, H),
            &Device::Cpu,
        )?;
        let (states_easy, trace_easy) = crate::recurrence::run_observed(
            Some(&lp),
            &unroll,
            3,
            easy_anchor,
            Some(0.08),
            true,
            |_, x| Ok(x),
        )?;
        assert_eq!(states_easy.len(), 1, "easy state must halt at L=1");
        assert!(trace_easy.halted_early);

        let hard_anchor = Tensor::from_vec(
            h_hard.repeat(N),
            (1, 1, N, H),
            &Device::Cpu,
        )?;
        let (states_hard, _) = crate::recurrence::run_observed(
            Some(&lp),
            &unroll,
            3,
            hard_anchor,
            Some(0.08),
            true,
            |_, x| Ok((x * 1.15)?),
        )?;
        assert!(
            states_hard.len() >= 2,
            "uncertain state must escalate to at least L=2, got {}",
            states_hard.len()
        );
        Ok(())
    }
}
