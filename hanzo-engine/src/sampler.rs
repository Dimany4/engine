#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, LazyLock, Mutex},
};

use hanzo_ml::{Device, Error, Result, Tensor};
#[cfg(feature = "pyo3_macros")]
use pyo3::pyclass;

use rand::distr::{weighted::WeightedIndex, Distribution};
use rand_isaac::Isaac64Rng;
use rayon::iter::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

static DRY_SEQUENCE_BREAKERS: LazyLock<Vec<String>> =
    LazyLock::new(|| ["\n", ":", "\"", "*"].map(String::from).to_vec());

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
/// Optional generation defaults parsed from a model's `generation_config.json`.
///
/// These defaults are descriptive and opt-in: consumers may choose to apply them,
/// partially apply them, or ignore them entirely.
pub struct ModelGenerationDefaults {
    pub do_sample: Option<bool>,
    pub temperature: Option<f64>,
    pub top_k: Option<usize>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub repetition_penalty: Option<f32>,
    pub max_new_tokens: Option<usize>,
    pub max_length: Option<usize>,
}

impl ModelGenerationDefaults {
    pub fn is_empty(&self) -> bool {
        self.do_sample.is_none()
            && self.temperature.is_none()
            && self.top_k.is_none()
            && self.top_p.is_none()
            && self.min_p.is_none()
            && self.repetition_penalty.is_none()
            && self.max_new_tokens.is_none()
            && self.max_length.is_none()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
/// Stop sequences or ids.
pub enum StopTokens {
    Seqs(Vec<String>),
    Ids(Vec<u32>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
/// Sampling params are used to control sampling.
pub struct SamplingParams {
    pub temperature: Option<f64>,
    pub top_k: Option<usize>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    pub top_n_logprobs: usize,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub stop_toks: Option<StopTokens>,
    pub max_len: Option<usize>,
    pub logits_bias: Option<HashMap<u32, f32>>,
    pub n_choices: usize,
    pub dry_params: Option<DrySamplingParams>,
    /// Seeds this request's own RNG, so a sampled request can be replayed. `None` draws from the
    /// engine's shared RNG.
    #[serde(default)]
    pub seed: Option<u64>,
    /// Most tokens the model may spend inside its think block. When they run out the engine writes
    /// the close for it and the answer follows in the same stream.
    #[serde(default)]
    pub thinking_budget: Option<usize>,
    /// Decode one token per forward pass, without the server's speculative proposer. The output is
    /// the same; only the speed differs.
    #[serde(default)]
    pub serial: bool,
}

impl SamplingParams {
    /// This sets up the parameters so that there is:
    /// - No temperature, topk, topp, minp
    /// - No penalties, stop tokens, or logit bias
    /// - No maximum length
    ///
    /// Unlike [`Self::deterministic`], this does not force `top_k = 1`.
    pub fn neutral() -> Self {
        Self {
            temperature: None,
            top_k: None,
            top_p: None,
            min_p: None,
            top_n_logprobs: 0,
            frequency_penalty: None,
            presence_penalty: None,
            repetition_penalty: None,
            stop_toks: None,
            max_len: None,
            logits_bias: None,
            n_choices: 1,
            dry_params: None,
            seed: None,
            thinking_budget: None,
            serial: false,
        }
    }

    /// This sets up the parameters so that there is:
    /// - No temperature, topk, topp, minp
    /// - No penalties, stop tokens, or logit bias
    /// - No maximum length
    pub fn deterministic() -> Self {
        Self {
            temperature: None,
            top_k: Some(1),
            top_p: None,
            min_p: None,
            top_n_logprobs: 0,
            frequency_penalty: None,
            presence_penalty: None,
            repetition_penalty: None,
            stop_toks: None,
            max_len: None,
            logits_bias: None,
            n_choices: 1,
            dry_params: None,
            seed: None,
            thinking_budget: None,
            serial: false,
        }
    }

    /// Applies model-level generation defaults onto this request-local sampler config.
    ///
    /// This is opt-in and only updates fields that the model default explicitly provides.
    pub fn apply_model_defaults(&mut self, defaults: &ModelGenerationDefaults) {
        // `do_sample: false` selects greedy decoding, so the model's sampling knobs
        // describe a mode that was not selected and must not overwrite it.
        if defaults.do_sample == Some(false) {
            self.temperature = None;
            self.top_k = Some(1);
            self.top_p = None;
            self.min_p = None;
        } else {
            if let Some(temperature) = defaults.temperature {
                self.temperature = if temperature == 0.0 {
                    None
                } else {
                    Some(temperature)
                };
            }
            if let Some(top_k) = defaults.top_k {
                self.top_k = if top_k == 0 { None } else { Some(top_k) };
            }
            if let Some(top_p) = defaults.top_p {
                self.top_p = Some(top_p);
            }
            if let Some(min_p) = defaults.min_p {
                self.min_p = Some(min_p);
            }
        }
        if let Some(repetition_penalty) = defaults.repetition_penalty {
            self.repetition_penalty = Some(repetition_penalty);
        }
        if let Some(max_new_tokens) = defaults.max_new_tokens {
            self.max_len = Some(max_new_tokens);
        }
    }
}

/// Parameters for DRY (Don't Repeat Yourself) sampling to reduce repetition.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DrySamplingParams {
    pub sequence_breakers: Vec<String>,
    pub multiplier: f32,
    pub base: f32,
    pub allowed_length: usize,
}

impl DrySamplingParams {
    pub fn new_with_defaults(
        multiplier: f32,
        sequence_breakers: Option<Vec<String>>,
        base: Option<f32>,
        allowed_length: Option<usize>,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            base: base.unwrap_or(1.75),
            allowed_length: allowed_length.unwrap_or(2),
            sequence_breakers: sequence_breakers.unwrap_or(DRY_SEQUENCE_BREAKERS.clone()),
            multiplier,
        })
    }
}

impl Default for DrySamplingParams {
    fn default() -> Self {
        Self {
            multiplier: 0.0,
            base: 1.75,
            allowed_length: 2,
            sequence_breakers: DRY_SEQUENCE_BREAKERS.clone(),
        }
    }
}

#[derive(Clone, Debug)]
struct DrySamplingParamsInner {
    pub sequence_breakers: HashSet<u32>,
    pub multiplier: f32,
    pub base: f32,
    pub allowed_length: usize,
}

impl DrySamplingParamsInner {
    pub fn from(other: DrySamplingParams, tokenizer: &Tokenizer) -> anyhow::Result<Self> {
        Ok(Self {
            base: other.base,
            allowed_length: other.allowed_length,
            sequence_breakers: HashSet::from_iter(
                other
                    .sequence_breakers
                    .into_iter()
                    .map(|breaker| {
                        tokenizer
                            // Prefix with 'a' to get the correct encoding of the token at the end of a text.
                            //
                            // A breaker is matched in this one encoding only: one that spans
                            // several tokens or encodes ambiguously is not covered.
                            .encode_fast(["a", &breaker].concat(), true)
                            .map_err(anyhow::Error::msg)
                            .map(|enc| {
                                let ids = enc.get_ids();
                                if !ids.is_empty() {
                                    Some(ids[ids.len() - 1])
                                } else {
                                    None
                                }
                            })
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>(),
            ),
            multiplier: other.multiplier,
        })
    }
}

/// Customizable logits processor.
///
/// # Example
/// ```rust
/// use std::{sync::Arc, ops::Mul};
/// use hanzo_engine::CustomLogitsProcessor;
/// use hanzo_ml::{Result, Tensor};
///
/// struct ThresholdLogitsProcessor;
/// impl CustomLogitsProcessor for ThresholdLogitsProcessor {
///     fn apply(&self, logits: &Tensor, _context: &[u32]) -> Result<Tensor> {
///         // Mask is 1 for true, 0 for false.
///         let mask = logits.ge(0.5)?;
///         logits.broadcast_mul(&mask.to_dtype(logits.dtype())?)
///     }
/// }
/// let processor1: Arc<dyn CustomLogitsProcessor> = Arc::new(|logits: &Tensor, _context: &[u32]| logits * 1.23);
/// let processor2: Arc<dyn CustomLogitsProcessor> = Arc::new(ThresholdLogitsProcessor);
/// ```
pub trait CustomLogitsProcessor: Send + Sync {
    /// Logits and sequence context (prompt and generated tokens), returning modified tokens.
    fn apply(&self, logits: &Tensor, context: &[u32]) -> Result<Tensor>;

    /// Every value that shapes what `apply` does, as one stable string. A processor that gives
    /// none is opaque: its effect is in no digest of the run, and the run says so.
    fn describe(&self) -> Option<String> {
        None
    }
}

impl<T: Fn(&Tensor, &[u32]) -> Result<Tensor> + Send + Sync> CustomLogitsProcessor for T {
    fn apply(&self, logits: &Tensor, context: &[u32]) -> Result<Tensor> {
        self(logits, context)
    }
}

/// OpenAI `logit_bias`: a value added to each named token's logit before sampling, so -100 bans
/// the token and +100 all but forces it. Ids past the vocabulary are ignored.
pub struct LogitBias(pub HashMap<u32, f32>);

impl CustomLogitsProcessor for LogitBias {
    fn apply(&self, logits: &Tensor, _context: &[u32]) -> Result<Tensor> {
        let mut values = logits.to_dtype(hanzo_ml::DType::F32)?.to_vec1::<f32>()?;
        for (&token, &bias) in &self.0 {
            if let Some(logit) = values.get_mut(token as usize) {
                *logit += bias;
            }
        }
        Tensor::from_vec(values, logits.dims(), logits.device())?.to_dtype(logits.dtype())
    }

    fn describe(&self) -> Option<String> {
        let mut bias: Vec<(u32, f32)> = self.0.iter().map(|(&t, &b)| (t, b)).collect();
        bias.sort_by_key(|(t, _)| *t);
        Some(format!("logit_bias{bias:?}"))
    }
}

/// Sampler for sampling.
#[derive(Clone)]
pub struct Sampler {
    temperature: Option<f64>,
    top_n_logprobs: usize,
    tokenizer: Option<Arc<Tokenizer>>,
    frequency_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    dry_params: Option<DrySamplingParamsInner>,
    top_k: i64,
    top_p: f64,
    min_p: f64,
    logits_processors: Vec<Arc<dyn CustomLogitsProcessor>>,
    #[cfg(feature = "cuda")]
    top1_cache: Arc<Mutex<Option<crate::ops::CudaTop1LogitsWorkspace>>>,
}

#[cfg_attr(feature = "pyo3_macros", pyclass)]
#[cfg_attr(feature = "pyo3_macros", pyo3(get_all))]
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
/// Top-n logprobs element
pub struct TopLogprob {
    pub token: u32,
    pub logprob: f32,
    pub bytes: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Logprobs {
    pub token: u32,
    pub logprob: f32,
    pub bytes: Option<String>,
    pub top_logprobs: Option<Vec<TopLogprob>>,
}

/// Comparator for descending order by probability (second element of tuple).
#[inline]
fn cmp_desc_by_prob(a: &(u32, f32), b: &(u32, f32)) -> std::cmp::Ordering {
    b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal)
}

/// Returns the top-k (index, probability) pairs from `probs`, sorted in descending order.
/// Uses partial sort (O(n) + O(k log k)) instead of full sort (O(n log n)).
///
/// If `k >= probs.len()`, returns all elements sorted.
/// Also zeros out elements in `probs` beyond top-k if `zero_rest` is true.
fn partial_sort_top_k(probs: &mut [f32], k: usize, zero_rest: bool) -> Vec<(u32, f32)> {
    let n = probs.len();
    if n == 0 || k == 0 {
        return Vec::new();
    }

    // Build (index, probability) pairs
    let mut idx_probs: Vec<(u32, f32)> = (0..n as u32).map(|i| (i, probs[i as usize])).collect();

    let k = k.min(n);

    if k < n {
        // Partial sort: partition so top k elements are in first k positions
        // select_nth_unstable_by places the k-1th largest at position k-1,
        // with all larger elements before it (unsorted) and smaller after
        idx_probs.select_nth_unstable_by(k - 1, cmp_desc_by_prob);

        if zero_rest {
            // Zero out elements beyond top-k
            for (idx, _) in idx_probs[k..].iter() {
                probs[*idx as usize] = 0.0;
            }
        }

        // Truncate to top k
        idx_probs.truncate(k);
    }

    // Sort just the top k elements (descending by probability)
    idx_probs.sort_unstable_by(cmp_desc_by_prob);

    idx_probs
}

/// Find the index of the maximum element in a slice. O(n) scan.
///
/// Tie-break is the LOWEST index (smallest token id), via a strict `>` that only
/// advances on a strictly greater value. This is a determinism requirement for
/// Proof-of-AI: a re-executing verifier (or another node) must select the identical
/// token on equal logits, or re-execution false-rejects an honest run. Rust's
/// `Iterator::max_by` returns the LAST maximal element, i.e. the highest id — the
/// opposite of what reproducible consensus needs. NaNs are skipped (any `>` against
/// NaN is false), matching the old `partial_cmp(...).unwrap_or(Equal)` intent.
#[inline]
fn argmax_f32(values: &[f32]) -> u32 {
    let mut best_i: u32 = 0;
    let mut best_v: f32 = f32::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i as u32;
        }
    }
    best_i
}

impl Sampler {
    /// Every value that shapes which token this sampler picks, as one stable string.
    pub(crate) fn describe(&self) -> String {
        let dry = self.dry_params.as_ref().map(|d| {
            let mut breakers: Vec<u32> = d.sequence_breakers.iter().copied().collect();
            breakers.sort_unstable();
            format!(
                "{:?}/{:?}/{}/{breakers:?}",
                d.multiplier, d.base, d.allowed_length
            )
        });
        let processors: Vec<String> = self
            .logits_processors
            .iter()
            .map(|p| p.describe().unwrap_or_else(|| "opaque".to_string()))
            .collect();
        format!(
            "temperature={:?};top_k={};top_p={:?};min_p={:?};frequency_penalty={:?};presence_penalty={:?};repetition_penalty={:?};dry={dry:?};processors={processors:?}",
            self.temperature,
            self.top_k,
            self.top_p,
            self.min_p,
            self.frequency_penalty,
            self.presence_penalty,
            self.repetition_penalty,
        )
    }

    /// Whether a logits processor shapes the pick that no description states.
    pub(crate) fn has_opaque_processor(&self) -> bool {
        self.logits_processors
            .iter()
            .any(|p| p.describe().is_none())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        temperature: Option<f64>,
        top_n_logprobs: usize,
        tokenizer: Option<Arc<Tokenizer>>,
        frequency_penalty: Option<f32>,
        presence_penalty: Option<f32>,
        repetition_penalty: Option<f32>,
        dry_params: Option<DrySamplingParams>,
        top_k: i64,
        top_p: f64,
        min_p: f64,
        logits_processors: Vec<Arc<dyn CustomLogitsProcessor>>,
    ) -> anyhow::Result<Self> {
        let temperature = if temperature.is_none_or(|v| v < 1e-7) {
            None
        } else {
            temperature
        };
        let dry_params = if let Some(ref tokenizer) = tokenizer {
            dry_params.map(|params| DrySamplingParamsInner::from(params, tokenizer))
        } else {
            None
        };
        let dry_params = match dry_params {
            Some(fallible) => Some(fallible?),
            None => None,
        };
        Ok(Self {
            temperature,
            top_n_logprobs,
            tokenizer,
            frequency_penalty,
            presence_penalty,
            repetition_penalty,
            dry_params,
            top_k,
            top_p,
            min_p,
            logits_processors,
            #[cfg(feature = "cuda")]
            top1_cache: Arc::new(Mutex::new(None)),
        })
    }

    pub fn is_argmax(&self) -> bool {
        self.temperature.is_none() || self.top_k == 1
    }

    pub fn temperature(&self) -> Option<f64> {
        self.temperature
    }

    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn top_k(&self) -> i64 {
        self.top_k
    }

    fn has_no_penalties(&self) -> bool {
        self.frequency_penalty
            .is_none_or(|p| p.abs() <= f32::EPSILON)
            && self
                .presence_penalty
                .is_none_or(|p| p.abs() <= f32::EPSILON)
            && self
                .repetition_penalty
                .is_none_or(|p| (p - 1.0).abs() <= f32::EPSILON)
            && self
                .dry_params
                .as_ref()
                .is_none_or(|params| params.multiplier.abs() <= f32::EPSILON)
    }

    /// Whether this sequence can participate in batched CUDA greedy (argmax) sampling.
    pub fn can_batch_sample_greedy_on_device(&self, return_logprobs: bool) -> bool {
        !return_logprobs
            && self.is_argmax()
            && self.logits_processors.is_empty()
            && self.has_no_penalties()
    }

    /// Whether this sequence can participate in batched CUDA top-k sampling.
    pub fn can_batch_sample_topk_on_device(&self, return_logprobs: bool) -> bool {
        const MAX_DEVICE_TOP_K: i64 = 128;

        !return_logprobs
            && self.temperature.is_some()
            && self.top_k > 0
            && self.top_k <= MAX_DEVICE_TOP_K
            && self.logits_processors.is_empty()
            && self.has_no_penalties()
    }

    /// Whether this sequence can participate in batched CUDA sampling (greedy OR top-k).
    pub fn can_batch_sample_on_device(&self, return_logprobs: bool) -> bool {
        self.can_batch_sample_greedy_on_device(return_logprobs)
            || self.can_batch_sample_topk_on_device(return_logprobs)
    }

    /// Finish top-p / min-p filtering and multinomial draw on host from the `k <= 128`
    /// top-k `(logit, token_id)` pairs returned by a device top-k kernel.
    ///
    /// Survivors are sorted by ascending `token_id` before constructing `WeightedIndex`
    /// so the CDF order matches CPU `sample_top_kp_min_p` (which iterates `0..vocab`
    /// with non-survivors zeroed out) for exact bitwise parity under identical RNG seeds.
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    pub(crate) fn sample_from_topk_candidates(
        &self,
        top_values: &[f32],
        top_indices: &[u32],
        denom: f32,
        global_max: f32,
        temperature: f64,
        rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Result<Logprobs> {
        if denom <= 0.0 || !denom.is_finite() || !global_max.is_finite() {
            hanzo_ml::bail!("invalid device top-k softmax normalizer");
        }
        let inv_temperature = (1.0 / temperature) as f32;
        let mut probs: Vec<f32> = top_values
            .iter()
            .map(|value| ((*value * inv_temperature - global_max).exp()) / denom)
            .collect();

        if self.top_p > 0.0 && self.top_p < 1.0 {
            let max_p = probs.first().copied().unwrap_or(0.0);
            let mut cumsum = 0.0f32;
            for prob in &mut probs {
                if cumsum >= self.top_p as f32 {
                    *prob = 0.0;
                } else {
                    cumsum += *prob;
                }
            }

            if self.min_p > 0.0 && self.min_p < 1.0 {
                let min_p_threshold = max_p * self.min_p as f32;
                for prob in &mut probs {
                    if min_p_threshold >= *prob {
                        *prob = 0.0;
                    }
                }
            }
        }

        let mut survivors: Vec<(u32, f32)> = top_indices
            .iter()
            .copied()
            .zip(probs.iter().copied())
            .filter(|(_, p)| p.is_finite() && *p > 0.0)
            .collect();
        if survivors.is_empty() {
            return Err(Error::Msg(
                "All sampling probabilities are zero after CUDA top-k filtering.".to_string(),
            ));
        }
        // Sort survivors by ascending token_id so WeightedIndex CDF matches full-vocab CPU order.
        survivors.sort_unstable_by_key(|(id, _)| *id);
        let survivor_weights: Vec<f32> = survivors.iter().map(|(_, p)| *p).collect();

        let distr = WeightedIndex::new(&survivor_weights).map_err(|e| {
            Error::Msg(format!(
                "Failed to construct CUDA top-k multinomial sampler: {e}"
            ))
        })?;

        let mut mut_ref_rng = &mut *rng.lock().expect("could not lock rng mutex");
        let selected = distr.sample(&mut mut_ref_rng);
        let (next_token, prob) = survivors[selected];

        Ok(Logprobs {
            token: next_token,
            logprob: prob.ln(),
            top_logprobs: None,
            bytes: None,
        })
    }

    /// Batched GPU sampling across `B >= 1` eligible sequences on CUDA.
    ///
    /// `logits_2d` is a contiguous `[B, vocab]` CUDA tensor (`F32`, `BF16`, or `F16`).
    /// Returns `Ok(None)` if any sequence produced non-finite top logits/normalizer so
    /// the caller can fall back cleanly to the CPU path.
    #[cfg(feature = "cuda")]
    pub fn sample_batched_on_cuda(
        samplers: &[&Sampler],
        logits_2d: &Tensor,
        rngs: &[Arc<Mutex<Isaac64Rng>>],
    ) -> Result<Option<Vec<Logprobs>>> {
        let batch = samplers.len();
        if batch == 0 || rngs.len() != batch || !logits_2d.device().is_cuda() {
            return Ok(None);
        }
        let (nrows, vocab) = logits_2d.dims2()?;
        if nrows != batch || vocab == 0 {
            return Ok(None);
        }

        // Fast path: all sequences are greedy (`temperature == None || top_k == 1`).
        // One batched top-1 kernel + one `8 * B` byte D2H transfer.
        if samplers.iter().all(|s| s.is_argmax()) {
            let pairs = crate::ops::cuda_top1_batched_cached(logits_2d)?;
            if pairs.iter().any(|(_, v)| !v.is_finite()) {
                return Ok(None);
            }
            let out = pairs
                .into_iter()
                .map(|(token, _)| Logprobs {
                    token,
                    logprob: 0.0,
                    top_logprobs: None,
                    bytes: None,
                })
                .collect();
            return Ok(Some(out));
        }

        // Top-k (or mixed greedy + top-k) batch: one batched top-k kernel with `k_max`.
        let k_max = samplers
            .iter()
            .map(|s| if s.is_argmax() { 1 } else { s.top_k as usize })
            .max()
            .unwrap_or(1)
            .min(vocab);
        let nblocks = vocab.div_ceil(crate::ops::CUDA_BATCHED_TOPK_CHUNK_SIZE);
        if nblocks * k_max > crate::ops::CUDA_BATCHED_TOPK_MAX_STAGE2_CANDIDATES {
            return Ok(None);
        }
        let inv_temps: Vec<f32> = samplers
            .iter()
            .map(|s| {
                if s.is_argmax() {
                    1.0f32
                } else {
                    (1.0 / s.temperature.expect("topk requires temperature")) as f32
                }
            })
            .collect();
        let (packed, k) =
            crate::ops::cuda_topk_batched_packed_cached(logits_2d, k_max, &inv_temps)?;
        let stride = 2 * k + 2;
        if packed.len() != batch * stride {
            return Ok(None);
        }

        // Validate every row before drawing from RNGs so a fallback leaves RNG state untouched.
        for row in 0..batch {
            let base = row * stride;
            let top0 = f32::from_bits(packed[base]);
            if !top0.is_finite() {
                return Ok(None);
            }
            if !samplers[row].is_argmax() {
                let denom = f32::from_bits(packed[base + 2 * k]);
                let gmax = f32::from_bits(packed[base + 2 * k + 1]);
                if denom <= 0.0 || !denom.is_finite() || !gmax.is_finite() {
                    return Ok(None);
                }
            }
        }

        let mut results = Vec::with_capacity(batch);
        let mut row_vals = Vec::with_capacity(k);
        for row in 0..batch {
            let base = row * stride;
            if samplers[row].is_argmax() {
                results.push(Logprobs {
                    token: packed[base + k],
                    logprob: 0.0,
                    top_logprobs: None,
                    bytes: None,
                });
            } else {
                let k_seq = (samplers[row].top_k as usize).min(k);
                row_vals.clear();
                row_vals.extend(
                    packed[base..base + k_seq]
                        .iter()
                        .map(|&bits| f32::from_bits(bits)),
                );
                let row_idxs = &packed[base + k..base + k + k_seq];
                let denom = f32::from_bits(packed[base + 2 * k]);
                let gmax = f32::from_bits(packed[base + 2 * k + 1]);
                let temp = samplers[row]
                    .temperature
                    .expect("topk requires temperature");
                results.push(samplers[row].sample_from_topk_candidates(
                    &row_vals,
                    row_idxs,
                    denom,
                    gmax,
                    temp,
                    rngs[row].clone(),
                )?);
            }
        }
        Ok(Some(results))
    }

    fn get_top_logprobs(&self, probs: &[f32]) -> Result<Vec<TopLogprob>> {
        let k = self.top_n_logprobs.min(probs.len());
        if k == 0 {
            return Ok(Vec::new());
        }

        // Use partial sort helper (doesn't modify probs since we pass a copy)
        let mut probs_copy = probs.to_vec();
        let top_k = partial_sort_top_k(&mut probs_copy, k, false);

        // Build the result vector with natural-log probabilities and optional decoding
        let mut result = Vec::with_capacity(k);
        if let Some(tokenizer) = &self.tokenizer {
            for (token, prob) in top_k {
                let decoded = tokenizer
                    .decode(&[token], false)
                    .map_err(|e| Error::Msg(e.to_string()))?;
                result.push(TopLogprob {
                    token,
                    logprob: prob.ln(),
                    bytes: Some(decoded),
                });
            }
        } else {
            for (token, prob) in top_k {
                result.push(TopLogprob {
                    token,
                    logprob: prob.ln(),
                    bytes: None,
                });
            }
        }
        Ok(result)
    }

    fn sample_argmax(&self, logits: Tensor, return_logprobs: bool) -> Result<Logprobs> {
        let raw: Vec<f32> = logits.to_vec1()?;
        let next_token = argmax_f32(&raw);
        // The argmax itself needs no normalization, but the reported logprobs do:
        // `raw` here are LOGITS, and the log of a negative logit is NaN
        // (which silently voided top-k logprobs on the greedy path). Softmax first.
        let (logprob, top_logprobs) = if return_logprobs {
            let mx = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut probs: Vec<f32> = raw.iter().map(|&l| (l - mx).exp()).collect();
            let sum: f32 = probs.iter().sum();
            for p in probs.iter_mut() {
                *p /= sum;
            }
            let lp = probs[next_token as usize].ln();
            let top = Some(self.get_top_logprobs(&probs)?);
            (lp, top)
        } else {
            // Natural log, so every path reports `logprob` in one base. Note the value is a LOGIT:
            // this arm runs only when logprobs were not requested, so it is never normalized. It is
            // not a log-probability in any base -- the base is made consistent here, the missing
            // softmax is a separate bug.
            (raw[next_token as usize].ln(), None)
        };

        let bytes = if let Some(tokenizer) = &self.tokenizer {
            Some(
                tokenizer
                    .decode(&[next_token], false)
                    .map_err(|x| Error::Msg(x.to_string()))?,
            )
        } else {
            None
        };

        Ok(Logprobs {
            token: next_token,
            logprob,
            top_logprobs,
            bytes,
        })
    }

    fn sample_speculative_top_kp_min_p(
        &self,
        logits: Tensor,
        return_logprobs: bool,
        top_k: i64,
        top_p: f32,
        min_p: f32,
    ) -> Result<Logprobs> {
        let mut probs: Vec<f32> = logits.to_vec1()?;
        // Snapshot the pre-filter distribution for logprob reporting: top-k/top-p/
        // min-p zero out `probs` in place below, and ranking the filtered vector
        // yields the lone survivor + zero-ties (ln(0) = -inf -> null in JSON).
        let unfiltered = if return_logprobs {
            Some(probs.clone())
        } else {
            None
        };

        // Determine how many elements we need for partial sort
        let k = if top_k > 0 {
            top_k as usize
        } else {
            probs.len()
        };

        // Get sorted top-k indices with partial sort, zeroing out rest
        let idx_probs = partial_sort_top_k(&mut probs, k, true);

        // TOP P
        // top-p sampling (or "nucleus sampling") samples from the smallest set of
        // tokens that exceed probability top_p. This way we never sample tokens that
        // have very low probabilities and are less likely to go "off the rails".

        // Clamp smaller probabilities to zero.
        let mut cumsum = 0.;
        for (index, prob) in &idx_probs {
            if cumsum >= top_p {
                probs[*index as usize] = 0.0;
            } else {
                cumsum += prob;
            }
        }

        // Get max_p from first sorted element
        let max_p = idx_probs.first().map(|(_, p)| *p).unwrap_or(0.0);

        // MIN P
        // min-p sampling samples from the tokens whose prob are greater than
        // (max prob of token in dist) * min_p

        // Clamp smaller probabilities to zero.
        let min_p_threshold = max_p * min_p;
        for (index, prob) in &idx_probs {
            if min_p_threshold >= *prob {
                probs[*index as usize] = 0.0;
            }
        }

        // Find argmax directly on the Vec (O(n) scan, no Tensor creation)
        let next_token = argmax_f32(&probs);
        let logprob = probs[next_token as usize].ln();

        let top_logprobs = match &unfiltered {
            // Report top-k over the PRE-FILTER distribution — the filters shape
            // SAMPLING, not the reported distribution.
            Some(pre) => Some(self.get_top_logprobs(pre)?),
            None => None,
        };

        let bytes = if let Some(tokenizer) = &self.tokenizer {
            Some(
                tokenizer
                    .decode(&[next_token], false)
                    .map_err(|x| Error::Msg(x.to_string()))?,
            )
        } else {
            None
        };

        Ok(Logprobs {
            token: next_token,
            logprob,
            top_logprobs,
            bytes,
        })
    }

    fn sample_multinomial(
        &self,
        probs: &[f32],
        return_logprobs: bool,
        rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Result<Logprobs> {
        self.sample_multinomial_report(probs, None, return_logprobs, rng)
    }

    /// Like [`Self::sample_multinomial`], but reports top-k logprobs from
    /// `report_probs` (the PRE-filter distribution) when provided: `probs` has
    /// been zeroed by top-k/top-p/min-p, and ranking the filtered vector yields
    /// the survivors plus zero-ties (ln(0) = -inf -> null in JSON). The
    /// filters shape SAMPLING, not the reported distribution.
    fn sample_multinomial_report(
        &self,
        probs: &[f32],
        report_probs: Option<&[f32]>,
        return_logprobs: bool,
        rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Result<Logprobs> {
        let distr = match WeightedIndex::new(probs) {
            Ok(distr) => distr,
            Err(e) => {
                if let Some((idx, prob)) = probs
                    .iter()
                    .enumerate()
                    .find(|(_, prob)| !prob.is_finite() || **prob < 0.0)
                {
                    return Err(Error::Msg(format!(
                        "Invalid sampling probability at index {idx}: {prob}. The model likely produced NaN/Inf logits."
                    )));
                }

                let positive_weight_sum: f64 = probs
                    .iter()
                    .copied()
                    .filter(|prob| prob.is_finite() && *prob > 0.0)
                    .map(f64::from)
                    .sum();

                if positive_weight_sum == 0.0 {
                    return Err(Error::Msg(
                        "All sampling probabilities are zero after filtering (top-k/top-p/min-p)."
                            .to_string(),
                    ));
                }

                return Err(Error::Msg(format!(
                    "Failed to construct multinomial sampler: {e}"
                )));
            }
        };

        let mut mut_ref_rng = &mut *rng.lock().expect("could not lock rng mutex");
        let next_token = distr.sample(&mut mut_ref_rng); // "Find the first item which has a weight *higher* than the chosen weight."
        let logprob = probs[next_token].ln();

        let top_logprobs = if return_logprobs {
            Some(self.get_top_logprobs(report_probs.unwrap_or(probs))?)
        } else {
            None
        };

        let bytes = if let Some(tokenizer) = &self.tokenizer {
            Some(
                tokenizer
                    .decode(&[next_token.try_into().unwrap()], false)
                    .map_err(|x| Error::Msg(x.to_string()))?,
            )
        } else {
            None
        };

        Ok(Logprobs {
            token: next_token as u32,
            logprob,
            top_logprobs,
            bytes,
        })
    }

    #[cfg(any(feature = "cuda", feature = "metal"))]
    #[cfg(feature = "cuda")]
    fn can_sample_greedy_on_device(
        &self,
        return_logprobs: bool,
        sample_speculative: bool,
        multiple_sequences: bool,
    ) -> bool {
        !return_logprobs
            && !sample_speculative
            && !multiple_sequences
            && self.temperature.is_none()
            && self.logits_processors.is_empty()
            && self
                .dry_params
                .as_ref()
                .is_none_or(|params| params.multiplier.abs() <= f32::EPSILON)
    }

    fn can_sample_topk_on_device(
        &self,
        return_logprobs: bool,
        sample_speculative: bool,
        multiple_sequences: bool,
    ) -> bool {
        const MAX_DEVICE_TOP_K: i64 = 128;

        !return_logprobs
            && !sample_speculative
            && !multiple_sequences
            && self.temperature.is_some()
            && self.top_k > 0
            && self.top_k <= MAX_DEVICE_TOP_K
            && self.logits_processors.is_empty()
            && self
                .dry_params
                .as_ref()
                .is_none_or(|params| params.multiplier.abs() <= f32::EPSILON)
    }

    #[cfg(feature = "cuda")]
    fn apply_device_sparse_penalties_if_needed(
        &self,
        logits: Tensor,
        context: &[u32],
    ) -> Result<Tensor> {
        let frequency_penalty = self.frequency_penalty.unwrap_or(0.0);
        let presence_penalty = self.presence_penalty.unwrap_or(0.0);
        let repetition_penalty = self.repetition_penalty.unwrap_or(1.0);
        let needs_penalty = frequency_penalty.abs() > f32::EPSILON
            || presence_penalty.abs() > f32::EPSILON
            || (repetition_penalty - 1.0).abs() > f32::EPSILON;

        if !needs_penalty {
            return Ok(logits);
        }
        if context.is_empty() {
            hanzo_ml::bail!("Penalty context is empty, this should not happen.");
        }

        let vocab_size = logits.elem_count();
        let mut counts = HashMap::<u32, f32>::with_capacity(context.len().min(vocab_size));
        for &token_id in context {
            if token_id as usize >= vocab_size {
                continue;
            }
            *counts.entry(token_id).or_insert(0.0) += 1.0;
        }

        if counts.is_empty() {
            return Ok(logits);
        }

        let n_tokens = counts.len();
        let mut token_ids = Vec::with_capacity(n_tokens);
        let mut token_counts = Vec::with_capacity(n_tokens);
        for (token_id, count) in counts {
            token_ids.push(token_id);
            token_counts.push(count);
        }

        let device = logits.device();
        let token_ids = Tensor::from_vec(token_ids, n_tokens, device)?;
        let token_counts = Tensor::from_vec(token_counts, n_tokens, device)?;
        crate::ops::cuda_apply_sparse_penalties_f32(
            &logits,
            &token_ids,
            &token_counts,
            frequency_penalty,
            presence_penalty,
            repetition_penalty,
        )
    }

    #[cfg(feature = "cuda")]
    fn sample_topk_on_device(
        &self,
        logits: Tensor,
        temperature: f64,
        rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Result<Logprobs> {
        if self.top_k == 1 {
            let packed = {
                let mut cache = self.top1_cache.lock().unwrap();
                crate::ops::cuda_top1_logits_f32_cached(&logits, &mut cache)?
            };
            return Ok(Logprobs {
                token: packed[1] as u32,
                logprob: 0.0,
                top_logprobs: None,
                bytes: None,
            });
        }

        let topk =
            crate::ops::cuda_topk_logits_f32_packed(&logits, self.top_k as usize, temperature)?;
        let packed = topk.packed.to_vec1::<f32>()?;
        let k = topk.k;
        if packed.len() != 2 * k + 2 {
            hanzo_ml::bail!(
                "invalid CUDA top-k packed output length {}, expected {}",
                packed.len(),
                2 * k + 2
            );
        }
        let top_values = &packed[..k];
        let top_indices = packed[k..2 * k]
            .iter()
            .map(|idx| *idx as u32)
            .collect::<Vec<_>>();
        let softmax_info = &packed[2 * k..2 * k + 2];

        let denom = softmax_info[0];
        let global_max = softmax_info[1];
        if denom <= 0.0 || !denom.is_finite() || !global_max.is_finite() {
            hanzo_ml::bail!("invalid CUDA top-k softmax normalizer");
        }

        let inv_temperature = (1.0 / temperature) as f32;
        let mut probs = top_values
            .iter()
            .map(|value| ((*value * inv_temperature - global_max).exp()) / denom)
            .collect::<Vec<_>>();

        if self.top_p > 0.0 && self.top_p < 1.0 {
            let mut cumsum = 0.0f32;
            for prob in &mut probs {
                if cumsum >= self.top_p as f32 {
                    *prob = 0.0;
                } else {
                    cumsum += *prob;
                }
            }

            if self.min_p > 0.0 && self.min_p < 1.0 {
                let max_p = probs.first().copied().unwrap_or(0.0);
                let min_p_threshold = max_p * self.min_p as f32;
                for prob in &mut probs {
                    if min_p_threshold >= *prob {
                        *prob = 0.0;
                    }
                }
            }
        }

        let distr = match WeightedIndex::new(&probs) {
            Ok(distr) => distr,
            Err(e) => {
                let positive_weight_sum: f64 = probs
                    .iter()
                    .copied()
                    .filter(|prob| prob.is_finite() && *prob > 0.0)
                    .map(f64::from)
                    .sum();
                if positive_weight_sum == 0.0 {
                    return Err(Error::Msg(
                        "All sampling probabilities are zero after CUDA top-k filtering."
                            .to_string(),
                    ));
                }

                return Err(Error::Msg(format!(
                    "Failed to construct CUDA top-k multinomial sampler: {e}"
                )));
            }
        };

        let mut mut_ref_rng = &mut *rng.lock().expect("could not lock rng mutex");
        let selected = distr.sample(&mut mut_ref_rng);
        let next_token = top_indices[selected];
        let logprob = probs[selected].ln();

        Ok(Logprobs {
            token: next_token,
            logprob,
            top_logprobs: None,
            bytes: None,
        })
    }

    #[cfg(feature = "metal")]
    fn apply_device_sparse_penalties_if_needed_metal(
        &self,
        logits: Tensor,
        context: &[u32],
    ) -> Result<Tensor> {
        let frequency_penalty = self.frequency_penalty.unwrap_or(0.0);
        let presence_penalty = self.presence_penalty.unwrap_or(0.0);
        let repetition_penalty = self.repetition_penalty.unwrap_or(1.0);
        let needs_penalty = frequency_penalty.abs() > f32::EPSILON
            || presence_penalty.abs() > f32::EPSILON
            || (repetition_penalty - 1.0).abs() > f32::EPSILON;
        if !needs_penalty || context.is_empty() {
            return Ok(logits);
        }
        let vocab_size = logits.elem_count();
        let mut counts = HashMap::<u32, f32>::with_capacity(context.len().min(vocab_size));
        for &tid in context {
            if (tid as usize) >= vocab_size {
                continue;
            }
            *counts.entry(tid).or_insert(0.0) += 1.0;
        }
        if counts.is_empty() {
            return Ok(logits);
        }
        let n_tokens = counts.len();
        let mut token_ids = Vec::with_capacity(n_tokens);
        let mut token_counts = Vec::with_capacity(n_tokens);
        for (tid, c) in counts {
            token_ids.push(tid);
            token_counts.push(c);
        }
        let device = logits.device();
        let token_ids = Tensor::from_vec(token_ids, n_tokens, device)?;
        let token_counts = Tensor::from_vec(token_counts, n_tokens, device)?;
        crate::ops::metal_apply_sparse_penalties(
            &logits,
            &token_ids,
            &token_counts,
            frequency_penalty,
            presence_penalty,
            repetition_penalty,
        )
    }

    /// Host fallback for the on-device Metal top-k when its softmax normalizer comes back
    /// invalid. Under a long prefill command stream the on-device top-k can read the logits
    /// buffer before the GPU caches are flushed: Metal buffers use HazardTrackingModeUntracked,
    /// so cross-encoder ordering is fence-based, and a fence wait orders execution but is NOT the
    /// cache flush that a host blit is -> stage-1 reads a stale-cached logit and the packed
    /// normalizer comes back as 0 / non-finite from otherwise-correct logits. The `to_vec1` read
    /// here is exactly that coherency-forcing host blit, so we recompute the sample on the host
    /// with the same top-k/top-p/min-p path used when device sampling is unavailable. Only fires
    /// on the rare prefill sample (decode's short pipeline is coherent), so decode and dense keep
    /// the fast on-device path.
    #[cfg(feature = "metal")]
    fn sample_topk_host_fallback(
        &self,
        logits: &Tensor,
        temperature: f64,
        rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Result<Logprobs> {
        let mut probs: Vec<f32> = logits.to_vec1::<f32>()?;
        let inv_temperature = (1.0 / temperature) as f32;
        let mut max_logit = f32::NEG_INFINITY;
        for p in probs.iter_mut() {
            *p *= inv_temperature;
            if *p > max_logit {
                max_logit = *p;
            }
        }
        let mut sum = 0.0f32;
        for p in probs.iter_mut() {
            let e = (*p - max_logit).exp();
            *p = e;
            sum += e;
        }
        if sum > 0.0 {
            for p in probs.iter_mut() {
                *p /= sum;
            }
        }
        self.sample_top_kp_min_p(
            &mut probs,
            self.top_k as i64,
            self.top_p as f32,
            self.min_p as f32,
            false,
            rng,
        )
    }

    #[cfg(feature = "metal")]
    fn sample_topk_on_device_metal(
        &self,
        logits: Tensor,
        temperature: f64,
        rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Result<Logprobs> {
        let topk = crate::ops::metal_topk_logits_packed(&logits, self.top_k as usize, temperature)?;
        let packed = topk.packed.to_vec1::<f32>()?;
        let k = topk.k;
        if packed.len() != 2 * k + 2 {
            hanzo_ml::bail!(
                "invalid Metal top-k packed output length {}, expected {}",
                packed.len(),
                2 * k + 2
            );
        }
        let top_values = &packed[..k];
        let top_indices = packed[k..2 * k]
            .iter()
            .map(|idx| *idx as u32)
            .collect::<Vec<_>>();
        let softmax_info = &packed[2 * k..2 * k + 2];
        let denom = softmax_info[0];
        let global_max = softmax_info[1];
        if denom <= 0.0 || !denom.is_finite() || !global_max.is_finite() {
            return self.sample_topk_host_fallback(&logits, temperature, rng);
        }

        let inv_temperature = (1.0 / temperature) as f32;
        let mut probs = top_values
            .iter()
            .map(|value| ((*value * inv_temperature - global_max).exp()) / denom)
            .collect::<Vec<_>>();

        if self.top_p > 0.0 && self.top_p < 1.0 {
            let mut cumsum = 0.0f32;
            for prob in &mut probs {
                if cumsum >= self.top_p as f32 {
                    *prob = 0.0;
                } else {
                    cumsum += *prob;
                }
            }
            if self.min_p > 0.0 && self.min_p < 1.0 {
                let max_p = probs.first().copied().unwrap_or(0.0);
                let min_p_threshold = max_p * self.min_p as f32;
                for prob in &mut probs {
                    if min_p_threshold >= *prob {
                        *prob = 0.0;
                    }
                }
            }
        }

        let distr = match WeightedIndex::new(&probs) {
            Ok(distr) => distr,
            Err(e) => {
                let positive_weight_sum: f64 = probs
                    .iter()
                    .copied()
                    .filter(|prob| prob.is_finite() && *prob > 0.0)
                    .map(f64::from)
                    .sum();
                if positive_weight_sum == 0.0 {
                    return Err(Error::Msg(
                        "All sampling probabilities are zero after Metal top-k filtering."
                            .to_string(),
                    ));
                }
                return Err(Error::Msg(format!(
                    "Failed to construct Metal top-k multinomial sampler: {e}"
                )));
            }
        };

        let mut mut_ref_rng = &mut *rng.lock().expect("could not lock rng mutex");
        let selected = distr.sample(&mut mut_ref_rng);
        let next_token = top_indices[selected];
        let logprob = probs[selected].ln();
        let bytes = if let Some(tokenizer) = &self.tokenizer {
            Some(
                tokenizer
                    .decode(&[next_token], false)
                    .map_err(|x| Error::Msg(x.to_string()))?,
            )
        } else {
            None
        };
        Ok(Logprobs {
            token: next_token,
            logprob,
            top_logprobs: None,
            bytes,
        })
    }

    fn filter_top_kp_min_p(&self, probs: &mut [f32]) {
        let k = if self.top_k > 0 {
            self.top_k as usize
        } else {
            probs.len()
        };

        let idx_probs = partial_sort_top_k(probs, k, true);

        if self.top_p <= 0.0 || self.top_p >= 1.0 {
            return;
        }

        let mut cumsum = 0.0f32;
        for (index, prob) in &idx_probs {
            if cumsum >= self.top_p as f32 {
                probs[*index as usize] = 0.0;
            } else {
                cumsum += prob;
            }
        }

        if self.min_p <= 0.0 || self.min_p >= 1.0 {
            return;
        }

        let max_p = idx_probs.first().map(|(_, p)| *p).unwrap_or(0.0);
        let min_p_threshold = max_p * self.min_p as f32;
        for (index, prob) in &idx_probs {
            if min_p_threshold >= *prob {
                probs[*index as usize] = 0.0;
            }
        }
    }

    fn normalize_probs(probs: &mut [f32]) -> Result<()> {
        let sum: f32 = probs
            .iter()
            .copied()
            .filter(|prob| prob.is_finite() && *prob > 0.0)
            .sum();
        if sum <= 0.0 {
            hanzo_ml::bail!("all probabilities are zero in speculative sampling");
        }
        for prob in probs.iter_mut() {
            if prob.is_finite() && *prob > 0.0 {
                *prob /= sum;
            } else {
                *prob = 0.0;
            }
        }
        Ok(())
    }

    pub(crate) fn speculative_target_probs(
        &self,
        logits: Tensor,
        context: &[u32],
    ) -> Result<Vec<f32>> {
        self.speculative_probs(logits, context)
    }

    pub(crate) fn speculative_candidate_probs(
        &self,
        logits: Tensor,
        context: &[u32],
    ) -> Result<Vec<f32>> {
        self.speculative_probs(logits, context)
    }

    fn speculative_probs(&self, logits: Tensor, context: &[u32]) -> Result<Vec<f32>> {
        let logits = logits.to_vec1()?;
        let mut logits = self.apply_penalties(logits, context)?;
        for processor in &self.logits_processors {
            logits = processor.apply(&logits, context)?;
        }

        let mut probs = match self.temperature {
            None => {
                let logits = logits.to_vec1::<f32>()?;
                let mut probs = vec![0.0; logits.len()];
                probs[argmax_f32(&logits) as usize] = 1.0;
                probs
            }
            Some(temperature) => {
                let logits = (&logits / temperature)?;
                hanzo_nn::ops::softmax_last_dim(&logits)?.to_vec1::<f32>()?
            }
        };
        self.filter_top_kp_min_p(&mut probs);
        Self::normalize_probs(&mut probs)?;
        Ok(probs)
    }

    pub(crate) fn logprobs_from_probs(
        &self,
        token: u32,
        probs: &[f32],
        return_logprobs: bool,
    ) -> Result<Logprobs> {
        let prob = probs.get(token as usize).copied().unwrap_or(0.0);
        let logprob = if prob > 0.0 {
            prob.ln()
        } else {
            f32::NEG_INFINITY
        };
        let top_logprobs = if return_logprobs {
            Some(self.get_top_logprobs(probs)?)
        } else {
            None
        };
        let bytes = if let Some(tokenizer) = &self.tokenizer {
            Some(
                tokenizer
                    .decode(&[token], false)
                    .map_err(|x| Error::Msg(x.to_string()))?,
            )
        } else {
            None
        };
        Ok(Logprobs {
            token,
            logprob,
            top_logprobs,
            bytes,
        })
    }

    /// Logprobs for a token the engine writes itself, such as a think close when the thinking
    /// budget runs out: no draw, and the token's log-probability under the model's softmax.
    pub(crate) fn forced(
        &self,
        logits: &Tensor,
        token: u32,
        return_logprobs: bool,
    ) -> Result<Logprobs> {
        let raw: Vec<f32> = logits.to_dtype(hanzo_ml::DType::F32)?.to_vec1()?;
        let max = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = raw.iter().map(|&logit| (logit - max).exp()).sum();
        let logprob = raw
            .get(token as usize)
            .map_or(f32::NEG_INFINITY, |&logit| logit - max - sum.ln());
        let top_logprobs = if return_logprobs {
            let probs: Vec<f32> = raw.iter().map(|&logit| (logit - max).exp() / sum).collect();
            Some(self.get_top_logprobs(&probs)?)
        } else {
            None
        };
        let bytes = match &self.tokenizer {
            Some(tokenizer) => Some(
                tokenizer
                    .decode(&[token], false)
                    .map_err(|x| Error::Msg(x.to_string()))?,
            ),
            None => None,
        };
        Ok(Logprobs {
            token,
            logprob,
            top_logprobs,
            bytes,
        })
    }

    pub(crate) fn sample_from_probs(
        &self,
        probs: &[f32],
        return_logprobs: bool,
        rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Result<Logprobs> {
        self.sample_multinomial(probs, return_logprobs, rng)
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_top_kp_min_p(
        &self,
        probs: &mut [f32],
        top_k: i64,
        top_p: f32,
        min_p: f32,
        return_logprobs: bool,
        rng: Arc<Mutex<Isaac64Rng>>,
    ) -> Result<Logprobs> {
        // Snapshot the pre-filter distribution for logprob reporting (the
        // filters below zero `probs` in place; see sample_multinomial_report).
        let unfiltered = if return_logprobs {
            Some(probs.to_vec())
        } else {
            None
        };
        // Pure-temperature sampling (no top-k, top-p off): the full-vocab partial_sort_top_k below is
        // dead work. With top_k <= 0 it takes the k == n branch, which neither zeroes nor reorders
        // `probs` -- it only sorts a discarded index copy -- and top_p off returns before any min_p
        // step. Sample straight from the softmax. Byte-identical to the sorted path (same `probs`,
        // same RNG draw), dropping an O(V log V) sort from every unfiltered decode step.
        if top_k <= 0 && (top_p <= 0.0 || top_p >= 1.0) {
            return self.sample_multinomial_report(
                probs,
                unfiltered.as_deref(),
                return_logprobs,
                rng,
            );
        }

        // Determine how many elements we need for partial sort
        let k = if top_k > 0 {
            top_k as usize
        } else {
            probs.len()
        };

        // Get sorted top-k indices with partial sort, zeroing out rest
        let idx_probs = partial_sort_top_k(probs, k, true);

        if top_p <= 0.0 || top_p >= 1.0 {
            return self.sample_multinomial_report(
                probs,
                unfiltered.as_deref(),
                return_logprobs,
                rng,
            );
        }

        // TOP P

        // top-p sampling (or "nucleus sampling") samples from the smallest set of
        // tokens that exceed probability top_p. This way we never sample tokens that
        // have very low probabilities and are less likely to go "off the rails".

        // Clamp smaller probabilities to zero.
        let mut cumsum = 0.;
        for (index, prob) in &idx_probs {
            if cumsum >= top_p {
                probs[*index as usize] = 0.0;
            } else {
                cumsum += prob;
            }
        }

        if min_p <= 0.0 || min_p >= 1.0 {
            return self.sample_multinomial_report(
                probs,
                unfiltered.as_deref(),
                return_logprobs,
                rng,
            );
        }

        // Get max_p from first sorted element
        let max_p = idx_probs.first().map(|(_, p)| *p).unwrap_or(0.0);

        // MIN P

        // min-p sampling samples from the tokens whose prob are greater than
        // (max prob of token in dist) * min_p

        // Clamp smaller probabilities to zero.
        let min_p_threshold = max_p * min_p;
        for (index, prob) in &idx_probs {
            if min_p_threshold >= *prob {
                probs[*index as usize] = 0.0;
            }
        }

        // Sample with clamped probabilities.
        self.sample_multinomial_report(probs, unfiltered.as_deref(), return_logprobs, rng)
    }

    fn apply_penalties(&self, mut logits: Vec<f32>, context: &[u32]) -> Result<Tensor> {
        if context.is_empty() {
            hanzo_ml::bail!("Penalty context is empty, this should not happen.");
        }

        // Dry penalty
        self.apply_dry_penalty(&mut logits, context)?;

        // Frequency, presence, repetition penalty
        self.apply_freq_pres_rep_penalty(&mut logits, context)?;

        let vocab_size = logits.len();
        Tensor::from_vec(logits, vocab_size, &Device::Cpu)
    }

    fn apply_freq_pres_rep_penalty(&self, logits: &mut [f32], context: &[u32]) -> Result<()> {
        if self.frequency_penalty.is_some()
            || self.presence_penalty.is_some()
            || self.repetition_penalty.is_some()
        {
            let frequency_penalty = self.frequency_penalty.unwrap_or(0.);
            let presence_penalty = self.presence_penalty.unwrap_or(0.);
            let repetition_penalty = self.repetition_penalty.unwrap_or(1.);

            //mu[j] -> mu[j] - c[j] * alpha_frequency - float(c[j] > 0) * alpha_presence

            let mut counts = vec![0.0f32; logits.len()];
            for ctx in context.iter() {
                // Llama 3.2 uses a hack triggering this error... we wouldn't want a weight on it anyway
                if *ctx as usize >= logits.len() {
                    continue;
                }
                counts[*ctx as usize] += 1.0;
            }

            for (token_id, logit) in logits.iter_mut().enumerate() {
                let count = counts[token_id];
                *logit = *logit
                    - count * frequency_penalty
                    - if count > 0.0 { 1. } else { 0. } * presence_penalty;

                if repetition_penalty != 1.0 && count > 0.0 {
                    if *logit > 0.0 {
                        *logit /= repetition_penalty;
                    } else {
                        *logit *= repetition_penalty;
                    }
                }
            }
        }
        Ok(())
    }

    /// Threshold for using parallel iteration in dry penalty.
    /// Below this, sequential is faster due to parallel overhead.
    const DRY_PENALTY_PAR_THRESHOLD: usize = 1024;

    fn apply_dry_penalty(&self, logits: &mut [f32], context: &[u32]) -> Result<()> {
        if let Some(ref params) = self.dry_params {
            if params.multiplier == 0. {
                return Ok(());
            }

            let last_token = *context.last().unwrap();

            // Use parallel iteration only for large contexts
            let match_indices: Vec<usize> = if context.len() > Self::DRY_PENALTY_PAR_THRESHOLD {
                context
                    .par_iter()
                    .enumerate()
                    .take(context.len() - 1)
                    .filter(|(_i, x)| last_token == **x)
                    .map(|(i, _)| i)
                    .collect()
            } else {
                context
                    .iter()
                    .enumerate()
                    .take(context.len() - 1)
                    .filter(|(_i, x)| last_token == **x)
                    .map(|(i, _)| i)
                    .collect()
            };

            let mut match_lengths = HashMap::new();

            for i in match_indices {
                let next_token = context[i + 1];

                if params.sequence_breakers.contains(&next_token) {
                    continue;
                }

                let mut match_length = 1;

                // Limit match length to avoid quadratic runtime and potential DoS with adversarial inputs.
                while match_length < 50 {
                    if match_length > i {
                        // Start of input
                        break;
                    }

                    let j = i - match_length;

                    let prev_tok = context[context.len() - (match_length + 1)];
                    if context[j] != prev_tok {
                        // Start of match reached
                        break;
                    }

                    if params.sequence_breakers.contains(&prev_tok) {
                        // Seq breaking tok reached
                        break;
                    }

                    match_length += 1;
                }

                #[allow(clippy::map_entry)]
                if match_lengths.contains_key(&next_token) {
                    match_lengths.insert(next_token, match_length.max(match_lengths[&next_token]));
                } else {
                    match_lengths.insert(next_token, match_length);
                }
            }

            // Actually apply penalties
            for (tok, match_len) in match_lengths {
                if match_len >= params.allowed_length {
                    // Llama 3.2 uses a hack triggering this error... we wouldn't want a weight on it anyway
                    if tok as usize >= logits.len() {
                        continue;
                    }
                    let penalty = params.multiplier
                        * params.base.powf((match_len - params.allowed_length) as f32);
                    logits[tok as usize] -= penalty;
                }
            }
        }
        Ok(())
    }

    #[allow(unused)]
    /// Sample the provided tokens.
    ///
    /// If the temperature is `None`, argmax sampling is used. Otherwise, the selected sampling is used.
    /// With `top-p` sampling, if the `top-p` value is `<= 0.0` or `>= 1.0`, multinomial sampling is used.
    pub fn sample(
        &self,
        logits: Tensor,
        context: &[u32],
        return_logprobs: bool,
        rng: Arc<Mutex<Isaac64Rng>>,
        sample_speculative: bool,
        multiple_sequences: bool,
    ) -> Result<Logprobs> {
        #[cfg(feature = "cuda")]
        if logits.device().is_cuda()
            && self.can_sample_greedy_on_device(
                return_logprobs,
                sample_speculative,
                multiple_sequences,
            )
        {
            let penalized =
                self.apply_device_sparse_penalties_if_needed(logits.clone(), context)?;
            let packed = {
                let mut cache = self.top1_cache.lock().unwrap();
                crate::ops::cuda_top1_logits_f32_cached(&penalized, &mut cache)?
            };
            if packed[0].is_finite() {
                return Ok(Logprobs {
                    token: packed[1] as u32,
                    logprob: 0.0,
                    top_logprobs: None,
                    bytes: None,
                });
            }
        }

        #[cfg(feature = "cuda")]
        if logits.device().is_cuda()
            && self.can_sample_topk_on_device(
                return_logprobs,
                sample_speculative,
                multiple_sequences,
            )
        {
            if let Some(temperature) = self.temperature {
                let logits = self.apply_device_sparse_penalties_if_needed(logits, context)?;
                return self.sample_topk_on_device(logits, temperature, rng);
            }
        }

        #[cfg(feature = "metal")]
        if logits.device().is_metal()
            && self.can_sample_topk_on_device(
                return_logprobs,
                sample_speculative,
                multiple_sequences,
            )
        {
            if let Some(temperature) = self.temperature {
                let logits = self.apply_device_sparse_penalties_if_needed_metal(logits, context)?;
                return self.sample_topk_on_device_metal(logits, temperature, rng);
            }
        }

        let logits = logits.to_vec1()?;
        let mut logits = self.apply_penalties(logits, context)?;
        for processor in &self.logits_processors {
            logits = processor.apply(&logits, context)?;
        }
        let next_token = if sample_speculative {
            match self.temperature {
                None => self.sample_speculative_top_kp_min_p(
                    logits,
                    return_logprobs,
                    self.top_k,
                    self.top_p as f32,
                    self.min_p as f32,
                )?,
                Some(temperature) => {
                    let logits = (&logits / temperature)?;
                    let probs = hanzo_nn::ops::softmax_last_dim(&logits)?;

                    self.sample_speculative_top_kp_min_p(
                        probs,
                        return_logprobs,
                        self.top_k,
                        self.top_p as f32,
                        self.min_p as f32,
                    )?
                }
            }
        } else {
            match self.temperature {
                None => self.sample_argmax(logits, return_logprobs)?,
                Some(temperature) => {
                    let logits = (&logits / temperature)?;
                    let probs = hanzo_nn::ops::softmax_last_dim(&logits)?;
                    let mut probs: Vec<f32> = probs.to_vec1()?;

                    self.sample_top_kp_min_p(
                        &mut probs,
                        self.top_k,
                        self.top_p as f32,
                        self.min_p as f32,
                        return_logprobs,
                        rng,
                    )?
                }
            }
        };
        Ok(next_token)
    }
}

#[cfg(test)]
mod tests {
    use super::{ModelGenerationDefaults, SamplingParams};

    #[test]
    fn logit_bias_moves_the_greedy_choice() {
        use super::{LogitBias, Sampler};
        use hanzo_ml::{Device, Tensor};
        use rand::SeedableRng;
        use rand_isaac::Isaac64Rng;
        use std::collections::HashMap;
        use std::sync::{Arc, Mutex};

        let greedy = |bias: HashMap<u32, f32>| {
            let sampler = Sampler::new(
                None,
                0,
                None,
                None,
                None,
                None,
                None,
                -1,
                1.0,
                0.0,
                vec![Arc::new(LogitBias(bias))],
            )
            .unwrap();
            let logits = Tensor::arange(0f32, 16f32, &Device::Cpu).unwrap();
            let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(0)));
            sampler
                .sample(logits, &[0], false, rng, false, false)
                .unwrap()
                .token
        };
        assert_eq!(greedy(HashMap::new()), 15);
        assert_eq!(greedy(HashMap::from([(15, -100.0)])), 14);
        assert_eq!(greedy(HashMap::from([(3, 100.0), (99, 100.0)])), 3);
    }

    #[test]
    fn the_description_states_the_logit_bias_and_flags_a_processor_it_cannot_describe() {
        use super::{CustomLogitsProcessor, LogitBias, Sampler};
        use std::collections::HashMap;
        use std::sync::Arc;

        let with = |processors: Vec<Arc<dyn CustomLogitsProcessor>>| {
            Sampler::new(
                None, 0, None, None, None, None, None, -1, 1.0, 0.0, processors,
            )
            .unwrap()
        };
        let bias = |m: HashMap<u32, f32>| with(vec![Arc::new(LogitBias(m))]);
        let ban = bias(HashMap::from([(15, -100.0)]));
        assert_ne!(ban.describe(), with(vec![]).describe());
        assert_ne!(
            ban.describe(),
            bias(HashMap::from([(15, -99.0)])).describe()
        );
        assert_ne!(
            ban.describe(),
            bias(HashMap::from([(16, -100.0)])).describe()
        );
        let two = |a, b| bias(HashMap::from([(1, a), (2, b)])).describe();
        assert_eq!(two(1.0, 2.0), two(1.0, 2.0), "map order does not matter");
        assert!(!ban.has_opaque_processor());

        let closure: Arc<dyn CustomLogitsProcessor> =
            Arc::new(|l: &hanzo_ml::Tensor, _: &[u32]| Ok(l.clone()));
        let opaque = with(vec![closure]);
        assert!(opaque.has_opaque_processor());
        assert!(opaque.describe().contains("opaque"));
    }

    #[test]
    fn test_argmax() {
        use super::Sampler;
        use hanzo_ml::{Device, Tensor};
        use rand::SeedableRng;
        use rand_isaac::Isaac64Rng;
        use std::sync::Arc;
        use std::sync::Mutex;

        let sampler = Sampler::new(
            None,
            10,
            None,
            None,
            None,
            None,
            None,
            32,
            0.1,
            0.05,
            vec![],
        )
        .unwrap();
        let logits = Tensor::arange(0f32, 1024f32, &Device::Cpu).unwrap();
        let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(42)));
        let res = sampler
            .sample(
                logits,
                &(0..1024).collect::<Vec<_>>(),
                false,
                rng,
                false,
                false,
            )
            .unwrap();
        assert_eq!(res.token, 1023);
        assert_eq!(res.top_logprobs, None);
        // Natural log, per the OpenAI `logprobs` contract this field serves.
        //
        // The value under the log is a LOGIT -- the fixture feeds 0..1024 straight in and this path
        // reports it without a softmax -- so it is not a log-probability in any base. Pinning it keeps
        // the base honest; the missing normalization is the same latent bug as the greedy path's
        // `raw[..]` arm (return_logprobs == false), and is not addressed here.
        assert_eq!(res.logprob, 1023f64.ln() as f32)
    }

    #[test]
    fn pure_temperature_fast_path_matches_sorted_path() {
        // The pure-temperature (no top-k, top-p off) fast-path skips partial_sort_top_k. Prove that
        // skip is byte-identical: run the OLD behavior (the now-discarded full-vocab sort) then draw,
        // and the NEW fast-path draw, from the same distribution under the same seeded RNG.
        use super::{partial_sort_top_k, Sampler};
        use rand::SeedableRng;
        use rand_isaac::Isaac64Rng;
        use std::sync::{Arc, Mutex};

        let sampler = Sampler::new(
            Some(1.0),
            0,
            None,
            None,
            None,
            None,
            None,
            0,
            0.0,
            0.0,
            vec![],
        )
        .unwrap();
        let probs = vec![0.05f32, 0.30, 0.10, 0.25, 0.02, 0.18, 0.10];

        // NEW: the guard delegates straight to the multinomial draw, no sort.
        let mut p_fast = probs.clone();
        let fast = sampler
            .sample_top_kp_min_p(
                &mut p_fast,
                0,
                0.0,
                0.0,
                false,
                Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(7))),
            )
            .unwrap();

        // OLD: run the (now-skipped) full-vocab sort, then draw from the same distribution.
        let mut p_ref = probs.clone();
        let n = p_ref.len();
        let _discarded = partial_sort_top_k(&mut p_ref, n, true);
        let reference = sampler
            .sample_multinomial(
                &p_ref,
                false,
                Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(7))),
            )
            .unwrap();

        assert_eq!(
            p_fast, p_ref,
            "the discarded sort must not have mutated the distribution"
        );
        assert_eq!(
            fast.token, reference.token,
            "sort-skip must draw the identical token as the sorted path"
        );
    }

    #[test]
    fn test_argmax_tie_breaks_to_lowest_id() {
        // Determinism contract (Proof-of-AI): on equal logits, select the SMALLEST token
        // id, so a re-executing verifier picks the identical token. Rust's max_by would
        // return the highest (last) — this guards against that regression.
        use super::argmax_f32;
        assert_eq!(
            argmax_f32(&[1.0, 5.0, 2.0, 5.0, 3.0]),
            1,
            "tie at 5.0 -> lowest index 1"
        );
        assert_eq!(argmax_f32(&[7.0, 7.0, 7.0]), 0, "all equal -> index 0");
        assert_eq!(
            argmax_f32(&[0.0, 1.0, 2.0, 3.0]),
            3,
            "strict max unaffected"
        );
        assert_eq!(
            argmax_f32(&[f32::NAN, 2.0, f32::NAN, 2.0]),
            1,
            "NaNs skipped, tie -> lowest finite"
        );
    }

    #[test]
    fn test_gumbel_speculative() {
        use super::Sampler;
        use hanzo_ml::{Device, Tensor};
        use rand::SeedableRng;
        use rand_isaac::Isaac64Rng;
        use std::sync::Arc;
        use std::sync::Mutex;

        let sampler = Sampler::new(
            None,
            10,
            None,
            None,
            None,
            None,
            None,
            32,
            0.1,
            0.05,
            vec![],
        )
        .unwrap();
        let logits = Tensor::arange(0f32, 1024f32, &Device::Cpu).unwrap();
        let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(42)));
        let res = sampler
            .sample(
                logits,
                &(0..1024).collect::<Vec<_>>(),
                false,
                rng,
                true,
                false,
            )
            .unwrap();
        assert_eq!(res.token, 1023);
        assert_eq!(res.top_logprobs, None);
        // Natural log, per the OpenAI `logprobs` contract this field serves.
        //
        // The value under the log is a LOGIT -- the fixture feeds 0..1024 straight in and this path
        // reports it without a softmax -- so it is not a log-probability in any base. Pinning it keeps
        // the base honest; the missing normalization is the same latent bug as the greedy path's
        // `raw[..]` arm (return_logprobs == false), and is not addressed here.
        assert_eq!(res.logprob, 1023f64.ln() as f32)
    }

    #[test]
    fn test_speculative_candidate_probs_use_sampling_filters() {
        use super::Sampler;
        use hanzo_ml::{Device, Tensor};

        let sampler = Sampler::new(
            Some(1.0),
            10,
            None,
            None,
            None,
            None,
            None,
            1,
            1.0,
            0.0,
            vec![],
        )
        .unwrap();
        let logits = Tensor::from_vec(vec![0.0f32, 1.0, 2.0], 3, &Device::Cpu).unwrap();
        let context = [0u32];
        let target_probs = sampler
            .speculative_target_probs(logits.clone(), &context)
            .unwrap();
        let candidate_probs = sampler
            .speculative_candidate_probs(logits, &context)
            .unwrap();

        assert_eq!(candidate_probs, target_probs);
        assert_eq!(candidate_probs, vec![0.0, 0.0, 1.0]);
    }

    #[test]
    fn test_apply_model_defaults() {
        let mut params = SamplingParams::neutral();
        params.apply_model_defaults(&ModelGenerationDefaults {
            do_sample: Some(true),
            temperature: Some(1.0),
            top_k: Some(32),
            top_p: Some(0.9),
            min_p: Some(0.05),
            repetition_penalty: Some(1.1),
            max_new_tokens: Some(256),
            max_length: None,
        });

        assert_eq!(params.temperature, Some(1.0));
        assert_eq!(params.top_k, Some(32));
        assert_eq!(params.top_p, Some(0.9));
        assert_eq!(params.min_p, Some(0.05));
        assert_eq!(params.repetition_penalty, Some(1.1));
        assert_eq!(params.max_len, Some(256));
    }

    #[test]
    fn test_apply_model_defaults_disables_sampling_when_requested() {
        let mut params = SamplingParams {
            temperature: Some(0.7),
            top_k: Some(40),
            top_p: Some(0.9),
            min_p: Some(0.1),
            ..SamplingParams::neutral()
        };
        params.apply_model_defaults(&ModelGenerationDefaults {
            do_sample: Some(false),
            ..Default::default()
        });

        assert_eq!(params.temperature, None);
        assert_eq!(params.top_k, Some(1));
        assert_eq!(params.top_p, None);
        assert_eq!(params.min_p, None);
    }

    #[test]
    fn test_apply_model_defaults_greedy_ignores_sampling_knobs() {
        let mut params = SamplingParams::neutral();
        params.apply_model_defaults(&ModelGenerationDefaults {
            do_sample: Some(false),
            temperature: Some(0.7),
            top_k: Some(50),
            top_p: Some(0.9),
            min_p: Some(0.05),
            repetition_penalty: Some(1.1),
            max_new_tokens: Some(256),
            max_length: None,
        });

        assert_eq!(params.temperature, None);
        assert_eq!(params.top_k, Some(1));
        assert_eq!(params.top_p, None);
        assert_eq!(params.min_p, None);
        // Knobs orthogonal to the sampling/greedy choice still apply.
        assert_eq!(params.repetition_penalty, Some(1.1));
        assert_eq!(params.max_len, Some(256));
    }

    #[test]
    fn a_forced_token_reports_its_logprob_under_the_softmax() {
        use super::Sampler;
        use hanzo_ml::{Device, Tensor};

        let sampler = Sampler::new(
            Some(0.7),
            2,
            None,
            None,
            None,
            None,
            None,
            -1,
            1.0,
            0.0,
            vec![],
        )
        .unwrap();
        let logits = Tensor::new(&[0f32, 1.0, 3.0], &Device::Cpu).unwrap();
        let forced = sampler.forced(&logits, 1, true).unwrap();
        let sum = 1f32 + 1f32.exp() + 3f32.exp();
        assert_eq!(forced.token, 1);
        assert!((forced.logprob - (1.0 - sum.ln())).abs() < 1e-5);
        let top = forced.top_logprobs.unwrap();
        assert_eq!(top.len(), 2);
        assert_eq!(top[0].token, 2);
        assert_eq!(top[1].token, 1);
        assert!(sampler
            .forced(&logits, 0, false)
            .unwrap()
            .top_logprobs
            .is_none());
    }

    #[test]
    fn top_k_one_with_temperature_is_argmax() {
        use super::Sampler;

        let top_k_one = Sampler::new(
            Some(1.0),
            0,
            None,
            None,
            None,
            None,
            None,
            1,
            1.0,
            0.0,
            vec![],
        )
        .unwrap();
        assert!(top_k_one.is_argmax());

        let top_k_two = Sampler::new(
            Some(1.0),
            0,
            None,
            None,
            None,
            None,
            None,
            2,
            1.0,
            0.0,
            vec![],
        )
        .unwrap();
        assert!(!top_k_two.is_argmax());

        let no_temp =
            Sampler::new(None, 0, None, None, None, None, None, -1, 1.0, 0.0, vec![]).unwrap();
        assert!(no_temp.is_argmax());
    }

    #[test]
    fn batch_sampling_eligibility_predicates() {
        use super::{LogitBias, Sampler};
        use std::collections::HashMap;
        use std::sync::Arc;

        let greedy =
            Sampler::new(None, 0, None, None, None, None, None, -1, 1.0, 0.0, vec![]).unwrap();
        assert!(greedy.can_batch_sample_greedy_on_device(false));
        assert!(greedy.can_batch_sample_on_device(false));
        assert!(!greedy.can_batch_sample_on_device(true));

        let topk = Sampler::new(
            Some(0.8),
            0,
            None,
            None,
            None,
            None,
            None,
            40,
            0.9,
            0.05,
            vec![],
        )
        .unwrap();
        assert!(!topk.can_batch_sample_greedy_on_device(false));
        assert!(topk.can_batch_sample_topk_on_device(false));
        assert!(topk.can_batch_sample_on_device(false));
        assert!(!topk.can_batch_sample_on_device(true));

        // Penalties, custom logits processors, pure top-p (top_k <= 0), and top_k > 128 fall back to CPU.
        let with_rep = Sampler::new(
            None,
            0,
            None,
            None,
            None,
            Some(1.1),
            None,
            -1,
            1.0,
            0.0,
            vec![],
        )
        .unwrap();
        assert!(!with_rep.can_batch_sample_on_device(false));

        let with_bias = Sampler::new(
            None,
            0,
            None,
            None,
            None,
            None,
            None,
            -1,
            1.0,
            0.0,
            vec![Arc::new(LogitBias(HashMap::from([(0, 1.0)])))],
        )
        .unwrap();
        assert!(!with_bias.can_batch_sample_on_device(false));

        let pure_temp = Sampler::new(
            Some(0.8),
            0,
            None,
            None,
            None,
            None,
            None,
            0,
            0.9,
            0.0,
            vec![],
        )
        .unwrap();
        assert!(!pure_temp.can_batch_sample_on_device(false));

        let huge_topk = Sampler::new(
            Some(0.8),
            0,
            None,
            None,
            None,
            None,
            None,
            256,
            1.0,
            0.0,
            vec![],
        )
        .unwrap();
        assert!(!huge_topk.can_batch_sample_on_device(false));
    }

    #[test]
    fn sample_from_topk_candidates_matches_cpu_reference_across_batches() {
        use super::{partial_sort_top_k, Sampler};
        use hanzo_ml::{Device, Tensor};
        use rand::SeedableRng;
        use rand_isaac::Isaac64Rng;
        use std::sync::{Arc, Mutex};

        let vocab = 4096usize;
        for batch in [1usize, 4, 8, 24] {
            for row in 0..batch {
                let k = [8i64, 20, 40, 64][row % 4];
                let temp = [0.6f64, 0.8, 1.0, 1.2][row % 4];
                let top_p = [1.0f64, 0.9, 0.95, 0.85][row % 4];
                let min_p = [0.0f64, 0.05, 0.0, 0.02][row % 4];
                let sampler = Sampler::new(
                    Some(temp),
                    0,
                    None,
                    None,
                    None,
                    None,
                    None,
                    k,
                    top_p,
                    min_p,
                    vec![],
                )
                .unwrap();

                // Deterministic synthetic logits with well-separated top-k values.
                let mut logits_vec: Vec<f32> = (0..vocab)
                    .map(|j| {
                        let h = ((row * 131_542_391 + j * 2_654_435_761) & 0xFFFF) as f32;
                        (h / 65535.0) * 10.0 - 5.0
                    })
                    .collect();
                for t in 0..8usize {
                    let idx = (row * 197 + t * 413) % vocab;
                    logits_vec[idx] = 8.0 - (t as f32) * 0.35;
                }

                // Exact CPU reference.
                let logits_cpu = Tensor::from_vec(logits_vec.clone(), vocab, &Device::Cpu).unwrap();
                let seed = 10_000 + (batch as u64) * 100 + row as u64;
                let cpu_rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(seed)));
                let cpu_res = sampler
                    .sample(logits_cpu, &[0], false, cpu_rng, false, true)
                    .unwrap();

                // Build exact top-k + softmax normalizer as produced by the device kernel.
                let inv_temp = (1.0 / temp) as f32;
                let global_max = logits_vec
                    .iter()
                    .map(|&v| v * inv_temp)
                    .fold(f32::NEG_INFINITY, f32::max);
                let denom: f32 = logits_vec
                    .iter()
                    .map(|&v| (v * inv_temp - global_max).exp())
                    .sum();
                let mut raw_copy = logits_vec.clone();
                let top_pairs = partial_sort_top_k(&mut raw_copy, k as usize, false);
                let top_vals: Vec<f32> = top_pairs.iter().map(|(_, v)| *v).collect();
                let top_idxs: Vec<u32> = top_pairs.iter().map(|(i, _)| *i).collect();

                let dev_rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(seed)));
                let dev_res = sampler
                    .sample_from_topk_candidates(
                        &top_vals, &top_idxs, denom, global_max, temp, dev_rng,
                    )
                    .unwrap();

                assert_eq!(
                    dev_res.token, cpu_res.token,
                    "batch={batch} row={row}: top-k candidate draw diverged from CPU reference"
                );
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_batched_greedy_matches_cpu_exact_across_batch_sizes_and_vocab_248320() {
        use super::Sampler;
        use hanzo_ml::{DType, Device, Tensor};
        use rand::SeedableRng;
        use rand_isaac::Isaac64Rng;
        use std::sync::{Arc, Mutex};

        let Ok(dev) = Device::new_cuda(0) else {
            return;
        };
        let vocab = 248_320usize;
        let greedy =
            Sampler::new(None, 0, None, None, None, None, None, -1, 1.0, 0.0, vec![]).unwrap();

        for dtype in [DType::F32, DType::BF16, DType::F16] {
            for batch in [1usize, 4, 8, 24] {
                let mut host_rows = Vec::with_capacity(batch * vocab);
                let mut expected_tokens = Vec::with_capacity(batch);
                for row in 0..batch {
                    let mut v: Vec<f32> = (0..vocab)
                        .map(|j| {
                            let bits =
                                ((row * 97_531 + j * 1_664_525 + 1_013_904_223) & 0x3FF) as f32;
                            bits * 0.01 - 8.0
                        })
                        .collect();
                    // Inject exact max ties at multiple chunks to prove lowest-ID tie-breaking.
                    let peak_lo = (row * 9_973 + 17) % (vocab / 2);
                    let peak_hi = peak_lo + 4096 + (row % 3) * 2048;
                    if row % 3 == 0 {
                        // Negative-only logits with tie
                        for x in v.iter_mut() {
                            *x -= 20.0;
                        }
                        v[peak_lo] = -1.5;
                        v[peak_hi] = -1.5;
                    } else if row % 3 == 1 {
                        // NaNs mixed with finite tie
                        v[0] = f32::NAN;
                        v[peak_lo.saturating_sub(1)] = f32::NAN;
                        v[peak_lo] = 12.5;
                        v[peak_hi] = 12.5;
                    } else {
                        v[peak_lo] = 15.0;
                    }
                    let row_t = Tensor::from_vec(v, vocab, &Device::Cpu)
                        .unwrap()
                        .to_dtype(dtype)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap();
                    let rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(0)));
                    let cpu_tok = greedy
                        .sample(row_t.clone(), &[0], false, rng, false, true)
                        .unwrap()
                        .token;
                    expected_tokens.push(cpu_tok);
                    host_rows.extend(row_t.to_vec1::<f32>().unwrap());
                }

                let gpu_logits = Tensor::from_vec(host_rows, (batch, vocab), &dev)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap();
                let samplers: Vec<&Sampler> = vec![&greedy; batch];
                let rngs: Vec<Arc<Mutex<Isaac64Rng>>> = (0..batch)
                    .map(|i| Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(i as u64))))
                    .collect();
                let gpu_out = Sampler::sample_batched_on_cuda(&samplers, &gpu_logits, &rngs)
                    .unwrap()
                    .expect("finite batched CUDA greedy must succeed");
                let got_tokens: Vec<u32> = gpu_out.into_iter().map(|lp| lp.token).collect();
                assert_eq!(
                    got_tokens, expected_tokens,
                    "CUDA batched greedy mismatch for dtype={dtype:?} batch={batch} vocab={vocab}"
                );
            }
        }

        // All-NaN row must return Ok(None) for safe CPU fallback.
        let nan_logits = Tensor::from_vec(vec![f32::NAN; 2 * 1024], (2, 1024), &dev).unwrap();
        let samplers = [&greedy, &greedy];
        let rngs = vec![
            Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(0))),
            Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(1))),
        ];
        assert!(
            Sampler::sample_batched_on_cuda(&samplers, &nan_logits, &rngs)
                .unwrap()
                .is_none()
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_batched_topk_matches_cpu_exact_across_batch_sizes_and_vocab_248320() {
        use super::Sampler;
        use hanzo_ml::{Device, Tensor};
        use rand::SeedableRng;
        use rand_isaac::Isaac64Rng;
        use std::sync::{Arc, Mutex};

        let Ok(dev) = Device::new_cuda(0) else {
            return;
        };
        let vocab = 248_320usize;

        for batch in [1usize, 4, 8, 24] {
            let mut samplers_owned = Vec::with_capacity(batch);
            let mut host_rows = Vec::with_capacity(batch * vocab);
            let mut expected_tokens = Vec::with_capacity(batch);

            for row in 0..batch {
                // Mix greedy, top_k=1, and varied (temp, top_k, top_p, min_p) across the batch.
                let sampler = match row % 4 {
                    0 => Sampler::new(
                        Some(0.8),
                        0,
                        None,
                        None,
                        None,
                        None,
                        None,
                        40,
                        0.9,
                        0.05,
                        vec![],
                    )
                    .unwrap(),
                    1 => Sampler::new(
                        Some(1.0),
                        0,
                        None,
                        None,
                        None,
                        None,
                        None,
                        20,
                        0.95,
                        0.0,
                        vec![],
                    )
                    .unwrap(),
                    2 => Sampler::new(None, 0, None, None, None, None, None, -1, 1.0, 0.0, vec![])
                        .unwrap(),
                    _ => Sampler::new(
                        Some(0.7),
                        0,
                        None,
                        None,
                        None,
                        None,
                        None,
                        64,
                        1.0,
                        0.0,
                        vec![],
                    )
                    .unwrap(),
                };

                let mut v: Vec<f32> = (0..vocab)
                    .map(|j| {
                        let bits = ((row * 31_337 + j * 1_103_515_245 + 12_345) & 0x7FF) as f32;
                        bits * 0.002 - 6.0
                    })
                    .collect();
                // Place clear top-k peaks so softmax/CDF is well-conditioned across CPU & GPU.
                for t in 0..16usize {
                    let idx = (row * 17_389 + t * 11_113 + 53) % vocab;
                    v[idx] = 10.0 - (t as f32) * 0.4;
                }

                let seed = 42_000 + (batch as u64) * 100 + row as u64;
                let cpu_rng = Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(seed)));
                let cpu_row = Tensor::from_vec(v.clone(), vocab, &Device::Cpu).unwrap();
                let cpu_tok = sampler
                    .sample(cpu_row, &[0], false, cpu_rng, false, true)
                    .unwrap()
                    .token;
                expected_tokens.push(cpu_tok);
                host_rows.extend(v);
                samplers_owned.push(sampler);
            }

            let gpu_logits = Tensor::from_vec(host_rows, (batch, vocab), &dev).unwrap();
            let sampler_refs: Vec<&Sampler> = samplers_owned.iter().collect();
            let gpu_rngs: Vec<Arc<Mutex<Isaac64Rng>>> = (0..batch)
                .map(|row| {
                    let seed = 42_000 + (batch as u64) * 100 + row as u64;
                    Arc::new(Mutex::new(Isaac64Rng::seed_from_u64(seed)))
                })
                .collect();
            let gpu_out = Sampler::sample_batched_on_cuda(&sampler_refs, &gpu_logits, &gpu_rngs)
                .unwrap()
                .expect("finite batched CUDA top-k must succeed");
            let got_tokens: Vec<u32> = gpu_out.into_iter().map(|lp| lp.token).collect();
            assert_eq!(
                got_tokens, expected_tokens,
                "CUDA batched top-k mismatch for batch={batch} vocab={vocab}"
            );
        }
    }
}
