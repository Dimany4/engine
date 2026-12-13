//! Recurrent multi-pass execution of a contiguous layer span ("loop in the middle").
//!
//! A decoder runs `prelude | span | coda`. With `T` passes the span runs `T` times over the same
//! tokens: pass 0 is the stock network; pass `p >= 1` re-enters the span from the prelude's output
//! (the *anchor*) and the previous pass's exit state, through a [`Mixer`].
//!
//! The model owns norms, attention, residuals and recurrent state. This module owns what is the
//! same for every model:
//!
//! - [`Passes`]: the request parameter (`1`, `2`, `3`, `auto`) and its resolution.
//! - [`Unroll`]: the cache layout. Pass 0 uses the stock layer indices; pass `p >= 1` gets its own
//!   bank of cache layers appended after them, so each pass keeps independent KV and recurrent
//!   state and no token is ever inserted twice into one cache.
//! - [`Mixer`]: how a pass enters the span, what it carries into individual layers, and any
//!   router bias. [`LowRank`] is the generic single-stream mixer.
//! - [`run`]: the pass loop. With one pass it calls the layers and nothing else: the mixer, its
//!   norms included, is bypassed, so `T = 1` is bit-exact with a model that has no recurrence.

use hanzo_ml::{DType, Device, Result, Tensor, D};
use serde::{Deserialize, Serialize};

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

static SERVED: AtomicUsize = AtomicUsize::new(0);

/// The pass count a server serves by default and at most (`--num-loops`); 0 leaves it to the
/// environment.
pub fn serve_passes(n: usize) {
    SERVED.store(n, Ordering::Relaxed);
}

pub(crate) fn served_passes() -> Option<usize> {
    Some(SERVED.load(Ordering::Relaxed)).filter(|n| *n > 0)
}

/// Decoder-layer executions, in layer-tokens (one layer over one token), by where they ran and what
/// the layer is. Counted where the layers run, so a pass a batch's other row asked for is counted.
pub struct Work {
    counts: [AtomicU64; 4],
}

/// Where a layer ran: the stock network, or a pass of a looped span beyond the first.
#[derive(Clone, Copy)]
pub enum Where {
    Stock = 0,
    Extra = 2,
}

/// What a layer is, for its cost: linear-attention and attention layers differ.
#[derive(Clone, Copy)]
pub enum Kind {
    Recurrent = 0,
    Attention = 1,
}

pub static WORK: Work = Work {
    counts: [
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
        AtomicU64::new(0),
    ],
};

impl Work {
    pub fn add(&self, at: Where, kind: Kind, layer_tokens: u64) {
        self.counts[at as usize + kind as usize].fetch_add(layer_tokens, Ordering::Relaxed);
    }

    /// `[stock recurrent, stock attention, extra-pass recurrent, extra-pass attention]`.
    pub fn snapshot(&self) -> [u64; 4] {
        std::array::from_fn(|i| self.counts[i].load(Ordering::Relaxed))
    }
}

/// RMS epsilon of [`rms_match`].
pub const RMS_EPS: f64 = 1e-6;

/// The `passes` request parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "PassesRepr", into = "PassesRepr")]
pub enum Passes {
    Count(usize),
    /// A confidence probe picks the count per request. Not available yet.
    Auto,
}

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum PassesRepr {
    Count(usize),
    Word(String),
}

impl TryFrom<PassesRepr> for Passes {
    type Error = String;
    fn try_from(r: PassesRepr) -> std::result::Result<Self, String> {
        match r {
            PassesRepr::Count(n) => Ok(Self::Count(n)),
            PassesRepr::Word(w) => w.parse(),
        }
    }
}

impl From<Passes> for PassesRepr {
    fn from(p: Passes) -> Self {
        match p {
            Passes::Count(n) => Self::Count(n),
            Passes::Auto => Self::Word("auto".into()),
        }
    }
}

impl std::str::FromStr for Passes {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s.trim() {
            "auto" => Ok(Self::Auto),
            n => n
                .parse::<usize>()
                .map(Self::Count)
                .map_err(|_| format!("`passes` must be 1, 2, 3 or `auto`, got `{s}`")),
        }
    }
}

/// What a loaded model allows: the pass count it uses when a request names none, and the most it
/// holds cache for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub default: usize,
    pub max: usize,
}

impl Limits {
    /// The pass count of a request: `request` or the default, within `1..=max`.
    pub fn resolve(&self, request: Option<Passes>) -> std::result::Result<usize, String> {
        match request {
            None => Ok(self.default),
            Some(Passes::Auto) => Err(
                "passes=auto is not available: adaptive pass count has no confidence probe yet; \
                 use 1, 2 or 3"
                    .into(),
            ),
            Some(Passes::Count(n)) if (1..=self.max).contains(&n) => Ok(n),
            Some(Passes::Count(n)) => Err(format!(
                "passes={n} is outside 1..={}: this server holds cache for {} pass(es)",
                self.max, self.max
            )),
        }
    }
}

/// The cache layout of a looped span: `layers` decoder layers, the span `start..end`, and `passes`
/// passes. Pass 0 keeps the stock indices; pass `p` caches its span layers at
/// `layers + (p - 1) * (end - start) + (l - start)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unroll {
    pub layers: usize,
    pub start: usize,
    pub end: usize,
    pub passes: usize,
}

impl Unroll {
    pub fn new(layers: usize, start: usize, end: usize, passes: usize) -> Result<Self> {
        if start >= end || end > layers {
            hanzo_ml::bail!("looped span {start}..{end} does not fit {layers} layers");
        }
        if passes == 0 {
            hanzo_ml::bail!("a looped model holds at least one pass");
        }
        Ok(Self {
            layers,
            start,
            end,
            passes,
        })
    }

    pub fn width(&self) -> usize {
        self.end - self.start
    }

    /// Cache layers in all: the stock layers and one bank per extra pass.
    pub fn total(&self) -> usize {
        self.layers + (self.passes - 1) * self.width()
    }

    /// The cache layer of decoder layer `l` on pass `p`.
    pub fn cache(&self, l: usize, p: usize) -> usize {
        if p == 0 || !(self.start..self.end).contains(&l) {
            l
        } else {
            self.layers + (p - 1) * self.width() + (l - self.start)
        }
    }

    /// The cache layers of the decoder layers `keep` selects, in cache order: the stock layers,
    /// then each extra pass's span layers.
    pub fn expand(&self, keep: &dyn Fn(usize) -> bool) -> Vec<usize> {
        let mut out: Vec<usize> = (0..self.layers).filter(|&l| keep(l)).collect();
        for p in 1..self.passes {
            out.extend(
                (self.start..self.end)
                    .filter(|&l| keep(l))
                    .map(|l| self.cache(l, p)),
            );
        }
        out
    }
}

/// How passes `p >= 1` differ from the stock pass.
pub trait Mixer: Send + Sync {
    /// Passes the mixer has weights for.
    fn passes(&self) -> usize;

    /// The span's input on pass `p >= 1`, from the anchor (pass 0's span input) and `prev`, the
    /// exit state of pass `p - 1`.
    fn enter(&self, anchor: &Tensor, prev: &Tensor, pass: usize) -> Result<Tensor>;

    /// What pass `p >= 1` mixes into the state `h` before `layer`, from `prev`; `None` when
    /// `layer` takes nothing.
    fn carry(
        &self,
        _layer: usize,
        _h: &Tensor,
        _prev: &Tensor,
        _pass: usize,
    ) -> Result<Option<Tensor>> {
        Ok(None)
    }

    /// Bias `[experts]` added to `layer`'s router logits on pass `p >= 1`.
    fn router_bias(&self, _layer: usize, _pass: usize) -> Option<&Tensor> {
        None
    }
}

/// One layer call of [`run`].
pub struct Call<'a> {
    /// Decoder layer, whose weights run.
    pub layer: usize,
    pub pass: usize,
    /// Cache layer the call reads and writes ([`Unroll::cache`]).
    pub cache: usize,
    pub bias: Option<&'a Tensor>,
    /// The first layer of the pass.
    pub first: bool,
}

/// Runs the span for `passes` passes from `anchor` and returns every pass's exit state.
///
/// `layer` runs one decoder layer. With `passes == 1` only `layer` is called, and the mixer is not
/// touched.
pub fn run(
    mixer: Option<&dyn Mixer>,
    unroll: &Unroll,
    passes: usize,
    anchor: Tensor,
    mut layer: impl FnMut(Call<'_>, Tensor) -> Result<Tensor>,
) -> Result<Vec<Tensor>> {
    if passes == 0 || passes > unroll.passes {
        hanzo_ml::bail!("{passes} pass(es) requested; {} are cached", unroll.passes);
    }
    let mut states: Vec<Tensor> = Vec::with_capacity(passes);
    for pass in 0..passes {
        let mut h = if pass == 0 {
            anchor.clone()
        } else {
            let Some(m) = mixer else {
                hanzo_ml::bail!("{passes} passes requested but the model has no mixer");
            };
            if pass >= m.passes() {
                hanzo_ml::bail!("the mixer holds {} pass(es), not {passes}", m.passes());
            }
            m.enter(&anchor, &states[pass - 1], pass)?
        };
        for l in unroll.start..unroll.end {
            let mut bias = None;
            if pass > 0 {
                let m = mixer.expect("mixer checked above");
                if let Some(mixed) = m.carry(l, &h, &states[pass - 1], pass)? {
                    h = mixed;
                }
                bias = m.router_bias(l, pass);
            }
            h = layer(
                Call {
                    layer: l,
                    pass,
                    cache: unroll.cache(l, pass),
                    bias,
                    first: l == unroll.start,
                },
                h,
            )?;
        }
        states.push(h);
    }
    Ok(states)
}

/// Per row `b` of `[b, ...]`, the state of pass `passes[b] - 1`. `states[p]` is pass `p`'s exit
/// state; every row's count is within `1..=states.len()`.
pub fn select(states: &[Tensor], passes: &[usize]) -> Result<Tensor> {
    let last = states.len();
    if passes.iter().any(|&p| p == 0 || p > last) {
        hanzo_ml::bail!("row pass counts {passes:?} outside 1..={last}");
    }
    if passes.iter().all(|&p| p == last) {
        return Ok(states[last - 1].clone());
    }
    let dev = states[0].device();
    let dims = states[0].dims().len();
    let mut out = states[0].clone();
    for (p, state) in states.iter().enumerate().skip(1) {
        let take: Vec<u8> = passes.iter().map(|&n| u8::from(n == p + 1)).collect();
        let mut shape = vec![1usize; dims];
        shape[0] = take.len();
        let mask = Tensor::from_vec(take, shape, dev)?.broadcast_as(state.shape())?;
        out = mask.where_cond(state, &out)?;
    }
    Ok(out)
}

/// `src` scaled so its RMS over the last axis equals `reference`'s, in f32.
pub fn rms_match(src: &Tensor, reference: &Tensor) -> Result<Tensor> {
    let rms =
        |t: &Tensor| -> Result<Tensor> { (t.sqr()?.mean_keepdim(D::Minus1)? + RMS_EPS)?.sqrt() };
    let src = src.to_dtype(DType::F32)?;
    let reference = reference.to_dtype(DType::F32)?;
    let scale = rms(&reference)?.broadcast_div(&rms(&src)?)?;
    src.broadcast_mul(&scale)
}

/// The generic mixer for single-stream models: with `h_p` the previous pass's exit state,
///
/// ```text
/// h_{p+1} = RMSMatch(h_p + g_p ⊙ B_p A_p h_p, h_p)
/// ```
///
/// `A_p` is `[rank, hidden]`, `B_p` is `[hidden, rank]` and `g_p` is `[hidden]`, one set per pass
/// `p >= 1`. The mixer carries nothing into individual layers.
pub struct LowRank {
    a: Vec<Tensor>,
    b: Vec<Tensor>,
    g: Vec<Tensor>,
}

impl LowRank {
    /// A mixer from per-pass factors and gates (`a[p - 1]`, `b[p - 1]`, `g[p - 1]` for pass `p`).
    pub fn new(a: Vec<Tensor>, b: Vec<Tensor>, g: Vec<Tensor>) -> Result<Self> {
        if a.len() != b.len() || a.len() != g.len() {
            hanzo_ml::bail!("low-rank mixer: factor and gate counts differ");
        }
        for ((a, b), g) in a.iter().zip(&b).zip(&g) {
            let (rank, hidden) = a.dims2()?;
            if b.dims2()? != (hidden, rank) || g.dims1()? != hidden {
                hanzo_ml::bail!(
                    "low-rank mixer: A {:?}, B {:?}, g {:?} do not agree",
                    a.dims(),
                    b.dims(),
                    g.dims()
                );
            }
        }
        Ok(Self { a, b, g })
    }

    /// Factors for training: `A` random, `B` and `g` zero. One factor is zero so the mixer starts
    /// as the identity; the other is not, so `B` has a gradient.
    pub fn init(
        hidden: usize,
        rank: usize,
        passes: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let std = 1.0 / (hidden as f64).sqrt();
        let extra = passes.saturating_sub(1);
        let a = (0..extra)
            .map(|_| Tensor::randn(0f32, std as f32, (rank, hidden), device)?.to_dtype(dtype))
            .collect::<Result<Vec<_>>>()?;
        let b = (0..extra)
            .map(|_| Tensor::zeros((hidden, rank), dtype, device))
            .collect::<Result<Vec<_>>>()?;
        let g = (0..extra)
            .map(|_| Tensor::zeros(hidden, dtype, device))
            .collect::<Result<Vec<_>>>()?;
        Self::new(a, b, g)
    }
}

impl Mixer for LowRank {
    fn passes(&self) -> usize {
        self.a.len() + 1
    }

    fn enter(&self, _anchor: &Tensor, prev: &Tensor, pass: usize) -> Result<Tensor> {
        let (a, b, g) = (&self.a[pass - 1], &self.b[pass - 1], &self.g[pass - 1]);
        let h = prev.to_dtype(DType::F32)?;
        let dims = h.dims().to_vec();
        let hidden = *dims.last().expect("hidden axis");
        let flat = h.reshape(((), hidden))?;
        let down = flat.matmul(&a.to_dtype(DType::F32)?.t()?)?;
        let up = down.matmul(&b.to_dtype(DType::F32)?.t()?)?;
        let delta = up
            .reshape(dims.as_slice())?
            .broadcast_mul(&g.to_dtype(DType::F32)?)?;
        rms_match(&(&h + delta)?, &h)?.to_dtype(prev.dtype())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(v: &[f32], shape: &[usize]) -> Tensor {
        Tensor::from_vec(v.to_vec(), shape, &Device::Cpu).unwrap()
    }

    #[test]
    fn passes_parse_and_resolve() {
        assert_eq!("2".parse(), Ok(Passes::Count(2)));
        assert_eq!("auto".parse(), Ok(Passes::Auto));
        assert!("two".parse::<Passes>().is_err());
        assert_eq!(
            serde_json::from_str::<Passes>("3").unwrap(),
            Passes::Count(3)
        );
        assert_eq!(
            serde_json::from_str::<Passes>("\"auto\"").unwrap(),
            Passes::Auto
        );
        let lim = Limits { default: 1, max: 3 };
        assert_eq!(lim.resolve(None), Ok(1));
        assert_eq!(lim.resolve(Some(Passes::Count(3))), Ok(3));
        assert!(lim.resolve(Some(Passes::Count(4))).is_err());
        assert!(lim.resolve(Some(Passes::Count(0))).is_err());
        let err = lim.resolve(Some(Passes::Auto)).unwrap_err();
        assert!(err.contains("not available"), "{err}");
    }

    #[test]
    fn unroll_appends_one_bank_per_extra_pass() {
        let u = Unroll::new(8, 2, 6, 3).unwrap();
        assert_eq!(u.total(), 16);
        assert_eq!(u.cache(1, 2), 1);
        assert_eq!(u.cache(3, 0), 3);
        assert_eq!(u.cache(2, 1), 8);
        assert_eq!(u.cache(5, 1), 11);
        assert_eq!(u.cache(2, 2), 12);
        // attention at 1, 3, 7: stock layers first, then each pass's copy of layer 3
        assert_eq!(
            u.expand(&|l| l == 1 || l == 3 || l == 7),
            vec![1, 3, 7, 9, 13]
        );
        assert!(Unroll::new(8, 6, 6, 1).is_err());
    }

    struct Add;
    impl Mixer for Add {
        fn passes(&self) -> usize {
            3
        }
        fn enter(&self, anchor: &Tensor, prev: &Tensor, _p: usize) -> Result<Tensor> {
            anchor + prev
        }
    }

    #[test]
    fn one_pass_never_touches_the_mixer() {
        struct Boom;
        impl Mixer for Boom {
            fn passes(&self) -> usize {
                3
            }
            fn enter(&self, _: &Tensor, _: &Tensor, _: usize) -> Result<Tensor> {
                hanzo_ml::bail!("mixer ran")
            }
            fn carry(&self, _: usize, _: &Tensor, _: &Tensor, _: usize) -> Result<Option<Tensor>> {
                hanzo_ml::bail!("carry ran")
            }
        }
        let u = Unroll::new(4, 1, 3, 3).unwrap();
        let mut seen = vec![];
        let out = run(Some(&Boom), &u, 1, t(&[1.0], &[1]), |c, h| {
            seen.push((c.layer, c.pass, c.cache));
            h + 1.0
        })
        .unwrap();
        assert_eq!(seen, vec![(1, 0, 1), (2, 0, 2)]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].to_vec1::<f32>().unwrap(), vec![3.0]);
    }

    #[test]
    fn passes_chain_through_the_mixer_and_banks() {
        let u = Unroll::new(4, 1, 3, 3).unwrap();
        let mut seen = vec![];
        let states = run(Some(&Add), &u, 3, t(&[1.0], &[1]), |c, h| {
            seen.push((c.layer, c.pass, c.cache));
            h * 2.0
        })
        .unwrap();
        // pass 0: 1 -> 4; pass 1: (1 + 4) -> 20; pass 2: (1 + 20) -> 84
        let v: Vec<f32> = states
            .iter()
            .map(|s| s.to_vec1::<f32>().unwrap()[0])
            .collect();
        assert_eq!(v, vec![4.0, 20.0, 84.0]);
        assert_eq!(
            seen,
            vec![
                (1, 0, 1),
                (2, 0, 2),
                (1, 1, 4),
                (2, 1, 5),
                (1, 2, 6),
                (2, 2, 7)
            ]
        );
        assert!(run(Some(&Add), &u, 4, t(&[1.0], &[1]), |_, h| Ok(h)).is_err());
    }

    #[test]
    fn select_takes_each_rows_own_pass() {
        let s = vec![
            t(&[1.0, 2.0, 3.0], &[3, 1]),
            t(&[10.0, 20.0, 30.0], &[3, 1]),
            t(&[100.0, 200.0, 300.0], &[3, 1]),
        ];
        let out = select(&s, &[1, 3, 2]).unwrap();
        assert_eq!(
            out.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            vec![1.0, 200.0, 30.0]
        );
        assert!(select(&s, &[0, 1, 1]).is_err());
        assert!(select(&s, &[1, 4, 1]).is_err());
    }

    #[test]
    fn low_rank_matches_the_formula() {
        // hidden 2, rank 1: A = [1, 1], B = [1, 0]^T, g = [0.5, 0.5]
        let a = t(&[1.0, 1.0], &[1, 2]);
        let b = t(&[1.0, 0.0], &[2, 1]);
        let g = t(&[0.5, 0.5], &[2]);
        let m = LowRank::new(vec![a], vec![b], vec![g]).unwrap();
        let prev = t(&[3.0, 4.0], &[1, 1, 2]);
        let out = m
            .enter(&prev, &prev, 1)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        // B A h = [7, 0]; h + g * that = [6.5, 4]; rescaled to h's rms
        let (x, y) = (6.5f64, 4.0f64);
        let want = ((25.0f64 / 2.0 + 1e-6) / ((x * x + y * y) / 2.0 + 1e-6)).sqrt();
        assert!((out[0] as f64 - x * want).abs() < 1e-5, "{out:?}");
        assert!((out[1] as f64 - y * want).abs() < 1e-5, "{out:?}");
    }

    #[test]
    fn low_rank_init_is_the_identity_with_a_live_gradient_path() {
        let m = LowRank::init(8, 2, 3, DType::F32, &Device::Cpu).unwrap();
        assert_eq!(m.passes(), 3);
        let prev = Tensor::randn(0f32, 1.0, (1, 4, 8), &Device::Cpu).unwrap();
        let out = m.enter(&prev, &prev, 1).unwrap();
        let diff = (out - &prev)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(diff < 1e-5, "{diff}");
        assert!(
            m.a[0]
                .abs()
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
                > 0.0
        );
        assert_eq!(
            m.b[0]
                .abs()
                .unwrap()
                .sum_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap(),
            0.0
        );
    }
}
