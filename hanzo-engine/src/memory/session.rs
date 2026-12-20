//! Request-local neural memory on the causal model's final hidden states.
//! The only writable interval is a byte-pinned history, before the question.
//! Session state cannot be looked up by name, serialized or carried to another request.

use super::{
    sha256_hex, solver::Mat, FastWeightsConfig, GateAction, GateConfig, GateFeatures,
    LearnedHmemGate, MemoryBank, MoDEGate, NullSpaceFastWeights, RowQuant,
};
use hanzo_ml::{bail, DType, Error, Result, Tensor};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    ops::Range,
    sync::{Arc, Mutex},
};

const WIDTH: usize = 32;
const PAIRS: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass(eq))]
pub enum Mode {
    Off,
    Fast,
    Hmem,
    /// Development only. Read HMEM and record the pre-generation decision inputs.
    Probe,
    Gate,
    Combined,
}

impl Mode {
    fn fast(self) -> bool {
        matches!(self, Self::Fast | Self::Combined)
    }
    fn bank(self) -> bool {
        matches!(self, Self::Hmem | Self::Probe | Self::Gate | Self::Combined)
    }
    fn gated(self) -> bool {
        matches!(self, Self::Gate | Self::Combined)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass(get_all))]
pub struct SessionRequest {
    pub mode: Mode,
    pub history_bytes: usize,
    pub history_sha256: String,
    pub controller_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Calibration {
    weights: [f32; 4],
    bias: f32,
    threshold: f32,
    fit_sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Controller {
    version: u8,
    identity_sha256: String,
    gain: f32,
    learning_rate: f64,
    #[serde(default)]
    development: bool,
    gate: Option<Calibration>,
}

fn digest(s: &str) -> bool {
    super::is_valid_sha256_hex(s) && s.as_bytes().iter().any(|b| *b != s.as_bytes()[0])
}

/// The fit digest identifies the upstream development artifact. Its provenance
/// and exclusion of evaluation items must be verified independently by Eval.
impl Controller {
    fn load(bytes: &[u8], request: &SessionRequest, identity: &str) -> Result<Self> {
        if !digest(identity) || sha256_hex(bytes) != request.controller_sha256 {
            bail!("memory controller digest or model identity missing or mismatched");
        }
        let c: Self =
            serde_json::from_slice(bytes).map_err(|_| Error::msg("invalid memory controller"))?;
        if c.version != 1
            || c.identity_sha256 != identity
            || !(0.0 < c.gain && c.gain <= 0.1)
            || !(0.0 < c.learning_rate && c.learning_rate <= 1.0)
        {
            bail!("memory controller incompatible with serving identity or update limits");
        }
        if c.development {
            if c.gate.is_some() || !matches!(request.mode, Mode::Off | Mode::Probe) {
                bail!("development profiles allow only off and probe");
            }
        } else if request.mode == Mode::Probe {
            bail!("the operator must select a development profile to collect a probe");
        }
        if request.mode.gated() && c.gate.is_none() {
            bail!("missing calibrated memory gate");
        }
        if let Some(g) = &c.gate {
            if !digest(&g.fit_sha256)
                || g.weights[..3].iter().all(|w| *w == 0.0)
                || !(0.0 < g.threshold && g.threshold < 1.0)
            {
                bail!("invalid calibrated memory gate");
            }
        }
        Ok(c)
    }
}

/// A checked history prefix, retained only until the chat template is tokenized.
#[derive(Clone)]
pub struct History {
    request: SessionRequest,
    prefix: String,
}

impl std::fmt::Debug for History {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.request.fmt(f)
    }
}

impl SessionRequest {
    pub fn history(self, user: &str) -> Result<History> {
        let n = self.history_bytes;
        let Some(prefix) = user.get(..n) else {
            bail!("invalid history byte boundary")
        };
        if !(1..=4_194_304).contains(&n)
            || prefix.trim().is_empty()
            || !user[n..].starts_with("\n\n")
            || user[n..].trim().is_empty()
            || sha256_hex(prefix.as_bytes()) != self.history_sha256
            || !digest(&self.controller_sha256)
        {
            bail!("expected a pinned history followed by a separate question");
        }
        Ok(History {
            request: self,
            prefix: prefix.to_owned(),
        })
    }
}

impl History {
    pub(crate) fn open(
        &self,
        tokenizer: &tokenizers::Tokenizer,
        text: &str,
        ids: &[u32],
        identity: &str,
    ) -> Result<Session> {
        let mut found = text.match_indices(&self.prefix);
        let Some((start, _)) = found.next() else {
            bail!("chat template changed history")
        };
        if found.next().is_some() {
            bail!("history is ambiguous in the rendered prompt");
        }
        let end = start + self.prefix.len();
        let encoding = [false, true]
            .into_iter()
            .filter_map(|special| tokenizer.encode(text, special).ok())
            .find(|enc| enc.get_ids() == ids)
            .ok_or_else(|| Error::msg("history requires the exact rendered prompt tokenization"))?;
        let offsets = encoding.get_offsets();
        let inside = |(a, b): &(usize, usize)| *a >= start && *b <= end && a < b;
        let Some(lo) = offsets.iter().position(inside) else {
            bail!("history has no complete tokens")
        };
        let hi = offsets.iter().rposition(inside).unwrap_or(lo) + 1;
        if hi >= ids.len()
            || hi - lo < 4
            || !offsets[lo..hi].iter().all(inside)
            || !offsets[hi..].iter().any(|&(a, b)| a >= end && b > a)
        {
            bail!("history is not a contiguous token interval before the query");
        }
        // Only a server operator can select a local profile. No request path,
        // inline learned weights, global session id or default controller.
        let path = std::env::var_os("HANZO_MEMORY_CONTROLLER")
            .ok_or_else(|| Error::msg("session memory disabled"))?;
        use std::io::Read;
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .and_then(|f| f.take(16385).read_to_end(&mut bytes))
            .map_err(|_| Error::msg("memory controller unavailable"))?;
        if bytes.len() > 16384 {
            bail!("memory controller exceeds size limit");
        }
        let profile = Controller::load(&bytes, &self.request, identity)?;
        Session::new(self.request.clone(), profile, lo..hi, ids)
    }
}

/// Counts and digests from the forward pass. A skip is a real controller
/// decision. It must never be relabeled as an applied update.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass(get_all))]
pub struct Evidence {
    #[serde(flatten)]
    pub request: SessionRequest,
    pub first_token: usize,
    pub past_last_token: usize,
    pub history_ids_sha256: String,
    pub updates: usize,
    pub bank_rows: usize,
    pub steps: usize,
    pub reads: usize,
    pub skips: usize,
    pub changed: usize,
    pub trace_sha256: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_sha256: Option<String>,
    /// Entropy, salience and interference before the first answer token, in millionths.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub probe_ppm: Option<[u32; 3]>,
}

#[derive(Clone)]
pub struct Session(Arc<Mutex<State>>);

impl std::fmt::Debug for Session {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Session")
    }
}

impl PartialEq for Session {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for Session {}

struct State {
    report: Evidence,
    trace: Sha256,
    prompt_len: usize,
    cursor: usize,
    gain: f32,
    learning_rate: f64,
    gate: Option<LearnedHmemGate>,
    bank: Option<MemoryBank>,
    fast: Option<NullSpaceFastWeights>,
    // Ordered (key, successor) positions, chosen before any model output.
    positions: Vec<usize>,
    seen: usize,
    pending: Option<Vec<f32>>,
    keys: Vec<Vec<f32>>,
}

impl Drop for State {
    fn drop(&mut self) {
        if let Some(m) = self.fast.as_mut() {
            m.zeroize();
        }
        for key in &mut self.keys {
            key.fill(0.0);
        }
        if let Some(k) = &mut self.pending {
            k.fill(0.0);
        }
        if let Some(b) = &mut self.bank {
            for v in b.rows.values_mut() {
                v.payload.fill(0);
            }
        }
    }
}

fn norm(x: &[f32]) -> f32 {
    x.iter().map(|v| v * v).sum::<f32>().sqrt()
}

// Orthonormal signed folding into a fixed subspace. Each column has disjoint
// support. Re-expansion uses the transpose, with no full-width covariance.
fn project(hidden: &[f32]) -> Result<Vec<f32>> {
    if hidden.len() < WIDTH || hidden.len() % WIDTH != 0 {
        bail!("unsupported memory hidden dimension");
    }
    let mut key = vec![0.0; WIDTH];
    for (i, v) in hidden.iter().enumerate() {
        key[i % WIDTH] += if (i / WIDTH).count_ones() % 2 == 0 {
            *v
        } else {
            -*v
        };
    }
    let z = norm(&key);
    if !z.is_finite() || z <= 1e-8 {
        bail!("invalid memory activation");
    }
    for v in &mut key {
        *v /= z;
    }
    Ok(key)
}

fn f64s(x: &[f32]) -> Vec<f64> {
    x.iter().copied().map(f64::from).collect()
}

impl Session {
    fn new(
        request: SessionRequest,
        c: Controller,
        history: Range<usize>,
        ids: &[u32],
    ) -> Result<Self> {
        if history.len() < 4 || history.end >= ids.len() {
            bail!("insufficient history or question tokens");
        }
        let n = (history.len() / 2).min(PAIRS);
        let mode = request.mode;
        let gate = if mode.gated() {
            let spec = c
                .gate
                .as_ref()
                .ok_or_else(|| Error::msg("controller weights required"))?;
            Some(LearnedHmemGate::with_weights(
                spec.weights,
                spec.bias,
                GateConfig {
                    read_threshold: spec.threshold,
                    ..Default::default()
                },
            )?)
        } else {
            None
        };
        let mut positions = Vec::new();
        if mode != Mode::Off {
            for i in 0..n {
                let at = history.start + i * (history.len() - 2) / (n - 1);
                positions.extend([at, at + 1]);
            }
        }
        let mut h = Sha256::new();
        for id in &ids[history.clone()] {
            h.update(id.to_le_bytes());
        }
        let report = Evidence {
            request,
            first_token: history.start,
            past_last_token: history.end,
            history_ids_sha256: hex::encode(h.finalize()),
            updates: 0,
            bank_rows: 0,
            steps: 0,
            reads: 0,
            skips: 0,
            changed: 0,
            trace_sha256: String::new(),
            weights_sha256: None,
            probe_ppm: None,
            fit_sha256: if mode.gated() {
                c.gate.map(|g| g.fit_sha256)
            } else {
                None
            },
        };
        let state = State {
            report,
            trace: Sha256::new(),
            prompt_len: ids.len(),
            cursor: 0,
            gain: c.gain,
            learning_rate: c.learning_rate,
            gate,
            fast: None,
            bank: mode.bank().then(|| {
                MemoryBank::new(
                    "history",
                    "session",
                    WIDTH,
                    RowQuant::Int8,
                    MoDEGate::Constant { gain: 1.0 },
                )
            }),
            positions,
            seen: 0,
            pending: None,
            keys: Vec::new(),
        };
        Ok(Self(Arc::new(Mutex::new(state))))
    }

    pub(crate) fn evidence(&self) -> Option<Evidence> {
        let s = self.0.lock().ok()?;
        if s.report.steps == 0 || s.seen != s.positions.len() {
            return None;
        }
        let mut e = s.report.clone();
        e.trace_sha256 = hex::encode(s.trace.clone().finalize());
        Some(e)
    }

    /// Observe only complete history pairs. Prefill may cross multiple chunks.
    /// Reject cache hits, speculative rewinds and mixed rows instead of
    /// silently dropping updates or sharing the state between sequences.
    pub(crate) fn advance(
        &self,
        hidden: &Tensor,
        offset: usize,
        lens: &[(usize, usize)],
    ) -> Result<()> {
        let (batch, len, width) = hidden.dims3()?;
        let mut s = self
            .0
            .lock()
            .map_err(|_| Error::msg("memory state poisoned"))?;
        if batch != 1 || offset != s.cursor || len == 0 || width < WIDTH || width % WIDTH != 0 {
            bail!("session memory needs one contiguous causal sequence");
        }
        let end = offset
            .checked_add(len)
            .ok_or_else(|| Error::msg("memory cursor overflow"))?;
        if end >= s.prompt_len
            && (lens != [(len - 1, 1)]
                || (offset >= s.prompt_len && len != 1)
                || (offset < s.prompt_len && end > s.prompt_len))
        {
            bail!("session memory requires a single next-token read");
        }
        let mut indices = Vec::new();
        for &pos in &s.positions[s.seen..] {
            if pos >= end {
                break;
            }
            if pos < offset {
                bail!("missing causal observation");
            }
            indices.push(
                u32::try_from(pos - offset).map_err(|_| Error::msg("history position overflow"))?,
            );
        }
        if !indices.is_empty() {
            let count = indices.len();
            let ids = Tensor::from_vec(indices, count, hidden.device())?;
            let rows = hidden
                .squeeze(0)?
                .contiguous()?
                .index_select(&ids, 0)?
                .to_dtype(DType::F32)?
                .to_vec2::<f32>()?;
            for row in rows {
                s.observe(project(&row)?)?;
                s.seen += 1;
            }
        }
        s.cursor = end;
        if end >= s.prompt_len && (s.seen != s.positions.len() || s.pending.is_some()) {
            bail!("incomplete causal history");
        }
        Ok(())
    }

    pub(crate) fn read(&self, hidden: Tensor) -> Result<Tensor> {
        let mut s = self
            .0
            .lock()
            .map_err(|_| Error::msg("memory state poisoned"))?;
        if s.cursor < s.prompt_len {
            return Ok(hidden);
        }
        if s.report.steps != s.cursor - s.prompt_len {
            bail!("duplicate or missing session memory read");
        }
        let before = hidden
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        let delta = s.predict(&before)?;
        let output = if let Some(v) = delta {
            let d = Tensor::from_vec(v, hidden.shape().clone(), hidden.device())?;
            (&hidden + &d.to_dtype(hidden.dtype())?)?
        } else {
            hidden
        };
        let after = output
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_vec1::<f32>()?;
        if before.iter().chain(&after).any(|f| !f.is_finite()) {
            bail!("nonfinite session output");
        }
        for x in before.iter().chain(&after) {
            s.trace.update(x.to_le_bytes());
        }
        s.report.steps += 1;
        s.report.changed += usize::from(before != after);
        Ok(output)
    }
}

impl State {
    fn observe(&mut self, v: Vec<f32>) -> Result<()> {
        let Some(k) = self.pending.take() else {
            self.pending = Some(v);
            return Ok(());
        };
        let target: Vec<f32> = v.iter().zip(&k).map(|(v, k)| v - k).collect();
        if self.report.request.mode.fast() {
            if let Some(fast) = &mut self.fast {
                let update = fast.update_delta(&f64s(&k), &f64s(&target), self.learning_rate)?;
                if !update.frobenius_norm.is_finite() {
                    bail!("nonfinite fast weights");
                }
                self.report.updates += 1;
            } else {
                // The first observed context key defines the protected direction.
                let anchor = Mat::from_vec(WIDTH, 1, f64s(&k))?;
                let mut cfg = FastWeightsConfig::new(WIDTH, WIDTH, WIDTH);
                cfg.max_history = 1;
                self.fast = Some(NullSpaceFastWeights::new(cfg, Some(&anchor))?);
            }
        }
        if let Some(bank) = &mut self.bank {
            let ordinal = self.keys.len() as u32;
            if bank.insert_row(ordinal, &target)? {
                bail!("repeated session memory row");
            }
            self.report.bank_rows += 1;
            self.keys.push(k);
        }
        Ok(())
    }

    fn predict(&mut self, h: &[f32]) -> Result<Option<Vec<f32>>> {
        if self.report.request.mode == Mode::Off {
            return Ok(None);
        }
        let query = project(h)?;
        let mut residual = vec![0.0; WIDTH];
        if let Some(fast) = &self.fast {
            if fast.is_zero() || self.report.updates == 0 {
                bail!("no effective fast update");
            }
            if self.report.weights_sha256.is_none() {
                let mut hash = Sha256::new();
                for w in &fast.weights().data {
                    hash.update(w.to_le_bytes());
                }
                self.report.weights_sha256 = Some(hex::encode(hash.finalize()));
            }
            fast.apply_add(&query, &mut residual);
        }
        if let Some(bank) = &self.bank {
            let mut best = (0, -2.0_f32);
            let mut second = -2.0_f32;
            for (i, key) in self.keys.iter().enumerate() {
                let cos: f32 = key.iter().zip(&query).map(|(a, b)| a * b).sum();
                if cos > best.1 {
                    second = best.1;
                    best = (i, cos);
                } else {
                    second = second.max(cos);
                }
            }
            let probe = self.report.request.mode == Mode::Probe && self.report.steps == 0;
            if probe || self.gate.is_some() {
                // Shannon entropy of the projected activation's squared mass.
                let entropy = query
                    .iter()
                    .map(|v| v * v)
                    .filter(|p| *p > 0.0)
                    .map(|p| -p * p.ln())
                    .sum::<f32>()
                    / (WIDTH as f32).ln();
                let features = GateFeatures {
                    query_entropy: entropy.clamp(0.0, 1.0),
                    semantic_salience: best.1.clamp(0.0, 1.0),
                    interference_risk: (1.0 - (best.1 - second)).clamp(0.0, 1.0),
                    bank_utility_ema: 0.0,
                };
                if probe {
                    let ppm = [
                        features.query_entropy,
                        features.semantic_salience,
                        features.interference_risk,
                    ]
                    .map(|v| (v * 1_000_000.0).round() as u32);
                    for value in ppm {
                        self.trace.update(value.to_le_bytes());
                    }
                    self.report.probe_ppm = Some(ppm);
                }
                if self
                    .gate
                    .as_ref()
                    .is_some_and(|g| g.decide(features) == GateAction::Skip)
                {
                    self.report.skips += 1;
                    self.trace.update([0u8]);
                    return Ok(None);
                }
            }
            let row = bank
                .rows
                .get(&(best.0 as u32))
                .ok_or_else(|| Error::msg("missing session bank row"))?;
            row.accumulate_into(&mut residual, best.1.max(0.0));
        }
        self.report.reads += 1;
        self.trace.update([1u8]);
        let scale =
            self.gain * norm(h) / norm(&residual).max(1.0) / ((h.len() / WIDTH) as f32).sqrt();
        let delta = (0..h.len())
            .map(|i| {
                let v = scale * residual[i % WIDTH];
                if (i / WIDTH).count_ones() % 2 == 0 {
                    v
                } else {
                    -v
                }
            })
            .collect();
        Ok(Some(delta))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::RequestMemoryScope;
    use hanzo_ml::Device;

    fn fixture(mode: Mode, read: bool) -> (SessionRequest, Vec<u8>, String) {
        let identity = sha256_hex(b"test model");
        let config = serde_json::json!({
            "version":1, "gain":0.05, "learning_rate":0.7,
            "identity_sha256":identity,
            "gate":{"weights":[0.1,0.2,-0.1,0.0],"bias":if read { 3.0 } else { -3.0 },
                "threshold":0.5,"fit_sha256":sha256_hex(b"fixture")}
        })
        .to_string()
        .into_bytes();
        (
            SessionRequest {
                mode,
                history_bytes: 7,
                history_sha256: sha256_hex(b"history"),
                controller_sha256: sha256_hex(&config),
            },
            config,
            identity,
        )
    }

    fn session(mode: Mode, read: bool, prompt: &[u32]) -> Result<Session> {
        let (req, bytes, id) = fixture(mode, read);
        let profile = Controller::load(&bytes, &req, &id)?;
        Session::new(req, profile, 0..6, prompt)
    }

    #[test]
    fn boundary_and_controller_are_pinned() {
        let (mut req, profile, id) = fixture(Mode::Combined, true);
        assert!(req.clone().history("history\n\nnew question").is_ok());
        for invalid in [
            "history",
            "history\n\n",
            "History\n\nquery",
            "history question",
            "123456é\n\nQ",
        ] {
            assert!(req.clone().history(invalid).is_err());
        }
        assert!(Controller::load(&profile, &req, &sha256_hex(b"other")).is_err());
        assert!(Controller::load(&profile[1..], &req, &id).is_err());
        let mut cfg: serde_json::Value = serde_json::from_slice(&profile).unwrap();
        cfg.as_object_mut().unwrap().remove("gate");
        let raw = cfg.to_string();
        req.controller_sha256 = sha256_hex(raw.as_bytes());
        assert!(Controller::load(raw.as_bytes(), &req, &id).is_err());
        req.mode = Mode::Fast;
        assert!(Controller::load(raw.as_bytes(), &req, &id).is_ok());
    }

    fn activations(n: usize) -> Result<Tensor> {
        let data: Vec<f32> = (0..n * WIDTH)
            .map(|i| ((i * 13 + i / 7) % 39) as f32 - 19.0)
            .collect();
        Tensor::from_vec(data, (1, n, WIDTH), &Device::Cpu)
    }

    #[test]
    fn probe_requires_operator_consent_and_precedes_generated_tokens() -> Result<()> {
        let (mut req, fitted, identity) = fixture(Mode::Probe, true);
        assert!(Controller::load(&fitted, &req, &identity).is_err());
        let mut config: serde_json::Value = serde_json::from_slice(&fitted).unwrap();
        config["development"] = true.into();
        let mixed = config.to_string();
        req.controller_sha256 = sha256_hex(mixed.as_bytes());
        assert!(Controller::load(mixed.as_bytes(), &req, &identity).is_err());
        config.as_object_mut().unwrap().remove("gate");
        let dev = config.to_string();
        req.controller_sha256 = sha256_hex(dev.as_bytes());
        for mode in [Mode::Fast, Mode::Hmem, Mode::Gate, Mode::Combined] {
            req.mode = mode;
            assert!(Controller::load(dev.as_bytes(), &req, &identity).is_err());
        }
        let h = activations(8)?;
        for mode in [Mode::Off, Mode::Probe] {
            req.mode = mode;
            let profile = Controller::load(dev.as_bytes(), &req, &identity)?;
            let s = Session::new(req.clone(), profile, 0..6, &[1; 8])?;
            s.advance(&h, 0, &[(7, 1)])?;
            let _ = s.read(h.narrow(1, 7, 1)?)?;
            let first = s.evidence().unwrap();
            assert_eq!(first.probe_ppm.is_some(), mode == Mode::Probe);
            if let Some(p) = first.probe_ppm {
                assert!(p[0] > 0 && p.iter().all(|v| *v <= 1_000_000));
                assert_eq!(first.reads, 1);
                assert_eq!(first.bank_rows, 3);
            }
            let next = h.narrow(1, 0, 1)?;
            s.advance(&next, 8, &[(0, 1)])?;
            let _ = s.read(next)?;
            let second = s.evidence().unwrap();
            assert_eq!(second.steps, 2);
            assert_eq!(second.probe_ppm, first.probe_ppm);
        }
        Ok(())
    }

    #[test]
    fn no_rewind_mixed_batches_or_prefix_hits() -> Result<()> {
        let s = session(Mode::Fast, true, &[1; 8])?;
        let h = activations(8)?;
        assert!(s.evidence().is_none());
        assert!(s.advance(&h, 1, &[(7, 1)]).is_err());
        assert!(s.advance(&h.repeat((2, 1, 1))?, 0, &[(7, 1); 2]).is_err());
        assert!(s.advance(&h, 0, &[(0, 8)]).is_err());
        s.advance(&h, 0, &[(7, 1)])?;
        assert!(s.advance(&h, 0, &[(7, 1)]).is_err());
        assert!(s.evidence().is_none());
        let last = h.narrow(1, 7, 1)?;
        let _ = s.read(last.clone())?;
        assert!(s.read(last).is_err());
        assert_eq!(s.evidence().unwrap().steps, 1);
        Ok(())
    }

    #[test]
    fn split_prefill_and_query_changes_preserve_exact_updates() -> Result<()> {
        let h = activations(8)?;
        let a = session(Mode::Combined, true, &[1; 8])?;
        let b = session(Mode::Combined, true, &[1, 1, 1, 1, 1, 1, 4, 5])?;
        assert_ne!(a, b);
        a.advance(&h, 0, &[(7, 1)])?;
        b.advance(&h.narrow(1, 0, 3)?, 0, &[(2, 1)])?;
        assert!(b.evidence().is_none());
        let tail = Tensor::cat(&[h.narrow(1, 3, 3)?, h.narrow(1, 0, 2)?], 1)?;
        b.advance(&tail, 3, &[(4, 1)])?;
        let _ = a.read(h.narrow(1, 7, 1)?)?;
        let _ = b.read(tail.narrow(1, 4, 1)?)?;
        let a = a.evidence().unwrap();
        let b = b.evidence().unwrap();
        assert_eq!(a.updates, 2);
        assert_eq!(a.bank_rows, 3);
        assert_eq!(a.weights_sha256, b.weights_sha256);
        assert_ne!(a.trace_sha256, b.trace_sha256);
        assert_eq!(a.history_ids_sha256, b.history_ids_sha256);
        assert_eq!(
            a,
            serde_json::from_value(serde_json::to_value(&a).unwrap()).unwrap()
        );
        Ok(())
    }

    // A loader/forward regression only. No accuracy or model claim follows from this fixture.
    #[test]
    fn session_memory_reaches_the_lm_head_and_does_not_persist() -> Result<()> {
        use crate::models::quantized_zen6::tests::{gguf, model};
        let m = model(&gguf(53)?)?;
        let prompt = [2u32, 9, 4, 11, 3, 7, 1, 8];
        let run = |memory: Option<Session>| -> Result<Vec<f32>> {
            m.cache.hybrid().reset();
            let mut scope = RequestMemoryScope::none();
            scope.session = memory;
            let input = Tensor::new(&prompt[..], &Device::Cpu)?.unsqueeze(0)?;
            m.forward_with_batch_memory(
                &input,
                &[Vec::new()],
                &[0],
                vec![(7, 1)],
                None,
                &[scope],
                &[None],
                &[],
            )?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1()
        };
        let baseline = run(None)?;
        for mode in [
            Mode::Off,
            Mode::Fast,
            Mode::Hmem,
            Mode::Gate,
            Mode::Combined,
        ] {
            let s = session(mode, true, &prompt)?;
            let output = run(Some(s.clone()))?;
            let e = s.evidence().unwrap();
            assert_eq!(e.updates > 0, mode.fast());
            assert_eq!(e.weights_sha256.is_some(), mode.fast());
            assert_eq!(e.bank_rows > 0, mode.bank());
            assert_eq!(e.fit_sha256.is_some(), mode.gated());
            assert!(e.probe_ppm.is_none());
            assert_eq!(e.reads, usize::from(mode != Mode::Off));
            assert!(output.iter().all(|f| f.is_finite()));
            if mode == Mode::Off {
                assert_eq!(baseline, output);
            }
            if mode == Mode::Fast {
                assert_ne!(baseline, output);
                assert_eq!(e.changed, 1);
            }
        }
        let skipped = session(Mode::Combined, false, &prompt)?;
        assert_eq!(baseline, run(Some(skipped.clone()))?);
        let report = skipped.evidence().unwrap();
        assert_eq!((report.skips, report.reads, report.changed), (1, 0, 0));
        assert_eq!(baseline, run(None)?);
        Ok(())
    }
}
