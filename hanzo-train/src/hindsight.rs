//! Experimental per-correction objective for a frozen model and a local adapter.
//! Only the frozen teacher receives the hindsight context. This module does not
//! load records, alter the backbone, or save models.

use anyhow::{ensure, Result};
use hanzo_ml::{DType, Tensor, D};
use hanzo_nn::ops::log_softmax;

/// A verified, authorized pair from one tokenizer. Include the assistant prefix
/// in each prompt and any desired stop token in both answers. The teacher prompt
/// includes human feedback and outcome. The student sees the original prompt.
pub struct CorrectionPair<'a> {
    pub prompt: &'a [u32],
    pub hindsight_prompt: &'a [u32],
    pub chosen: &'a [u32],
    pub rejected: &'a [u32],
    pub control_prompt: &'a [u32],
    pub vocab_size: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Term {
    ChosenNll,
    Pairwise,
    HindsightKl,
    RetentionKl,
    DeltaL2,
}

/// One full fit and five independent leave-one-out fits. Restart each with the
/// same base, optimizer state, seed and data order.
pub const ABLATIONS: [Option<Term>; 6] = [
    None,
    Some(Term::ChosenNll),
    Some(Term::Pairwise),
    Some(Term::HindsightKl),
    Some(Term::RetentionKl),
    Some(Term::DeltaL2),
];

/// No training recipe is enabled by default.
#[derive(Clone, Copy)]
pub struct Coefficients {
    pub chosen_nll: f64,
    pub pairwise: f64,
    pub hindsight_kl: f64,
    pub retention_kl: f64,
    pub delta_l2: f64,
}

pub struct Losses {
    pub chosen_nll: Tensor,
    pub pairwise: Tensor,
    pub hindsight_kl: Tensor,
    pub retention_kl: Tensor,
    pub delta_l2: Tensor,
}

impl Losses {
    /// Combine an explicit subset. Zero weights detach that branch entirely.
    pub fn objective(&self, weights: &Coefficients, omit: Option<Term>) -> Result<Tensor> {
        let terms = [
            (Term::ChosenNll, &self.chosen_nll, weights.chosen_nll),
            (Term::Pairwise, &self.pairwise, weights.pairwise),
            (Term::HindsightKl, &self.hindsight_kl, weights.hindsight_kl),
            (Term::RetentionKl, &self.retention_kl, weights.retention_kl),
            (Term::DeltaL2, &self.delta_l2, weights.delta_l2),
        ];
        let mut total: Option<Tensor> = None;
        for (term, loss, weight) in terms {
            ensure!(
                weight.is_finite() && weight >= 0.,
                "invalid {term:?} coefficient"
            );
            if Some(term) == omit || weight == 0. {
                continue;
            }
            let weighted = (loss * weight)?;
            total = Some(match total {
                Some(acc) => (acc + weighted)?,
                None => weighted,
            });
        }
        let total = total.ok_or_else(|| anyhow::anyhow!("empty objective"))?;
        ensure!(
            total.detach().to_scalar::<f32>()?.is_finite(),
            "non-finite objective"
        );
        Ok(total)
    }
}

/// Negative log sigmoid of the scaled chosen-minus-rejected log ratio.
/// Binary log-softmax avoids exponent overflow on large negative margins.
pub fn pairwise_loss(margin: &Tensor, beta: f64) -> Result<Tensor> {
    ensure!(beta.is_finite() && beta > 0., "invalid preference scale");
    ensure!(margin.dims().is_empty(), "expected a scalar margin");
    let scaled = (margin.to_dtype(DType::F32)? * beta)?;
    let zero = Tensor::new(0f32, scaled.device())?;
    let logits = Tensor::stack(&[scaled, zero], 0)?;
    Ok(log_softmax(&logits, 0)?.narrow(0, 0, 1)?.sum_all()?.neg()?)
}

/// In-memory linear preference head over frozen, task-conditioned feature
/// vectors. Create a separate head for each authorized principal/scope. Callers
/// supply one verified pair per update. Discard and replay active pairs on
/// withdrawal. No gradients flow into the encoder or previous updates.
pub struct DensePreferenceRanker {
    weights: Tensor,
}

impl DensePreferenceRanker {
    pub fn new(width: usize, device: &hanzo_ml::Device) -> Result<Self> {
        ensure!(width > 0, "empty feature vector");
        Ok(Self {
            weights: Tensor::zeros(width, DType::F32, device)?,
        })
    }

    fn normalize(&self, features: &Tensor) -> Result<Tensor> {
        ensure!(
            features.dims() == self.weights.dims(),
            "unexpected feature shape"
        );
        let frozen = features.detach().to_dtype(DType::F32)?;
        let norm = frozen.sqr()?.sum_all()?.to_scalar::<f32>()?.sqrt();
        ensure!(norm.is_finite() && norm > 0., "invalid feature norm");
        Ok((frozen / f64::from(norm))?)
    }

    pub fn score(&self, features: &Tensor) -> Result<f32> {
        let score = (&self.weights * self.normalize(features)?)?
            .sum_all()?
            .to_scalar::<f32>()?;
        ensure!(score.is_finite(), "non-finite ranker score");
        Ok(score)
    }

    /// One SGD step on the negative log likelihood of a verified preference.
    /// Returns the pre-update pairwise loss. Invalid steps leave weights intact.
    pub fn update(&mut self, chosen: &Tensor, rejected: &Tensor, step: f64) -> Result<f32> {
        ensure!(step.is_finite() && step > 0., "invalid ranker step");
        let difference = (self.normalize(chosen)? - self.normalize(rejected)?)?;
        ensure!(
            difference.sqr()?.sum_all()?.to_scalar::<f32>()? > 0.,
            "identical features"
        );
        let weights = hanzo_ml::Var::from_tensor(&self.weights)?;
        let margin = (weights.as_tensor() * difference)?.sum_all()?;
        let loss = pairwise_loss(&margin, 1.)?;
        let value = loss.to_scalar::<f32>()?;
        ensure!(value.is_finite(), "non-finite pairwise loss");
        let grads = loss.backward()?;
        let g = grads
            .get(weights.as_tensor())
            .ok_or_else(|| anyhow::anyhow!("missing ranker gradient"))?;
        let next = (&self.weights - (g * step)?)?.detach();
        ensure!(
            next.sqr()?.sum_all()?.to_scalar::<f32>()?.is_finite(),
            "invalid ranker weights"
        );
        self.weights = next;
        Ok(value)
    }
}

// Take exactly the next-token predictions that correspond to answer tokens.
// All earlier prompt positions are excluded. Empty answer selects a control.
fn log_probs(
    forward: &mut impl FnMut(&[u32]) -> hanzo_ml::Result<Tensor>,
    prompt: &[u32],
    answer: &[u32],
    vocab: usize,
    frozen: bool,
) -> Result<Tensor> {
    let mut ids = prompt.to_vec();
    ids.extend_from_slice(&answer[..answer.len().saturating_sub(1)]);
    let logits = forward(&ids)?;
    ensure!(
        logits.dims() == [1, ids.len(), vocab],
        "forward must return all next-token logits [1, sequence, vocab]"
    );
    let logits = if frozen { logits.detach() } else { logits };
    let rows = logits
        .squeeze(0)?
        .narrow(0, prompt.len() - 1, answer.len().max(1))?
        .to_dtype(DType::F32)?;
    Ok(log_softmax(&rows, D::Minus1)?)
}

fn answer_score(log_probs: &Tensor, ids: &[u32]) -> Result<Tensor> {
    let targets = Tensor::new(ids, log_probs.device())?.unsqueeze(1)?;
    Ok(log_probs.gather(&targets, 1)?.mean_all()?)
}

fn forward_kl(reference: &Tensor, current: &Tensor) -> Result<Tensor> {
    let pointwise = (reference.exp()? * (reference - current)?)?;
    Ok(pointwise.sum(D::Minus1)?.mean_all()?)
}

/// Compute all five losses with stateless training callbacks, e.g.
/// `|ids| model.forward_train(&Tensor::new(ids, device)?.unsqueeze(0)?)`
/// for an adapter-enabled student and its frozen pre-update counterpart.
/// Displacements are trainable adapter factors minus detached starting values,
/// on the logits device. Answer scores use length-normalized log likelihood.
pub fn losses(
    pair: &CorrectionPair<'_>,
    mut student: impl FnMut(&[u32]) -> hanzo_ml::Result<Tensor>,
    mut frozen: impl FnMut(&[u32]) -> hanzo_ml::Result<Tensor>,
    displacements: &[Tensor],
    beta: f64,
) -> Result<Losses> {
    let v = pair.vocab_size;
    ensure!(
        v > 1 && beta.is_finite() && beta > 0.,
        "invalid vocabulary or scale"
    );
    for ids in [
        pair.prompt,
        pair.hindsight_prompt,
        pair.chosen,
        pair.rejected,
        pair.control_prompt,
    ] {
        ensure!(
            !ids.is_empty() && ids.iter().all(|&id| (id as usize) < v),
            "invalid or empty token sequence"
        );
    }
    ensure!(pair.chosen != pair.rejected, "identical decisions");
    ensure!(
        pair.prompt != pair.hindsight_prompt,
        "missing hindsight context"
    );
    ensure!(
        pair.control_prompt != pair.prompt && pair.control_prompt != pair.hindsight_prompt,
        "control must be distinct"
    );
    ensure!(
        !displacements.is_empty() && displacements.iter().all(|d| d.elem_count() > 0),
        "missing adapter displacement"
    );

    let chosen = log_probs(&mut student, pair.prompt, pair.chosen, v, false)?;
    let chosen_score = answer_score(&chosen, pair.chosen)?;
    let teacher = log_probs(&mut frozen, pair.hindsight_prompt, pair.chosen, v, true)?;
    let hindsight_kl = forward_kl(&teacher, &chosen)?;
    let mut reference_score = |answer: &[u32]| -> Result<Tensor> {
        answer_score(
            &log_probs(&mut frozen, pair.prompt, answer, v, true)?,
            answer,
        )
    };
    let rejected = log_probs(&mut student, pair.prompt, pair.rejected, v, false)?;
    let better = (&chosen_score - reference_score(pair.chosen)?)?;
    let worse = (answer_score(&rejected, pair.rejected)? - reference_score(pair.rejected)?)?;
    let pairwise = pairwise_loss(&(better - worse)?, beta)?;

    let control = log_probs(&mut student, pair.control_prompt, &[], v, false)?;
    let baseline = log_probs(&mut frozen, pair.control_prompt, &[], v, true)?;
    let retention_kl = forward_kl(&baseline, &control)?;

    let mut norm = Tensor::new(0f32, chosen.device())?;
    let mut elements = 0;
    for d in displacements {
        norm = (norm + d.to_dtype(DType::F32)?.sqr()?.sum_all()?)?;
        elements += d.elem_count();
    }
    Ok(Losses {
        chosen_nll: chosen_score.neg()?,
        pairwise,
        hindsight_kl,
        retention_kl,
        delta_l2: (norm / elements as f64)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::{Device, Var};

    fn pair() -> CorrectionPair<'static> {
        CorrectionPair {
            prompt: &[0, 1],
            hindsight_prompt: &[0, 3, 1],
            chosen: &[1, 1],
            rejected: &[2],
            control_prompt: &[2],
            vocab_size: 4,
        }
    }

    const WEIGHTS: Coefficients = Coefficients {
        chosen_nll: 1.,
        pairwise: 1.,
        hindsight_kl: 1.,
        retention_kl: 1.,
        delta_l2: 1.,
    };

    #[test]
    fn feedback_is_teacher_only_and_all_ablation_losses_match() -> Result<()> {
        let student = Var::zeros((1, 1, 4), DType::F32, &Device::Cpu)?;
        let teacher = Var::new(&[[[0f32, 3., 0., 0.]]], &Device::Cpu)?;
        let delta = Var::new(&[0f32, 2.], &Device::Cpu)?;
        let mut prompts = Vec::new();
        let mut references = Vec::new();
        let out = losses(
            &pair(),
            |ids| {
                prompts.push(ids.to_vec());
                student
                    .as_tensor()
                    .broadcast_as((1, ids.len(), 4))?
                    .contiguous()
            },
            |ids| {
                references.push(ids.to_vec());
                teacher
                    .as_tensor()
                    .broadcast_as((1, ids.len(), 4))?
                    .contiguous()
            },
            &[delta.as_tensor().clone()],
            1.,
        )?;
        assert_eq!(prompts, [vec![0, 1, 1], vec![0, 1], vec![2]]);
        assert_eq!(
            references,
            [vec![0, 3, 1, 1], vec![0, 1, 1], vec![0, 1], vec![2]]
        );
        let full = out.objective(&WEIGHTS, None)?;
        let z = 3f32.exp() + 3.;
        let kl = (4.0 / z).ln() + 3.0 * 3f32.exp() / z;
        let expected = [4f32.ln(), (1f32 + 3f32.exp()).ln(), kl, kl, 2.];
        let total = expected.iter().sum::<f32>();
        assert!((full.to_scalar::<f32>()? - total).abs() < 1e-5);
        for (omit, removed) in ABLATIONS.into_iter().skip(1).zip(expected) {
            let value = out.objective(&WEIGHTS, omit)?.to_scalar::<f32>()?;
            assert!((total - removed - value).abs() < 1e-5, "{omit:?}");
        }
        let grads = full.backward()?;
        assert!(grads.get(teacher.as_tensor()).is_none());
        let g = grads
            .get(student.as_tensor())
            .unwrap()
            .flatten_all()?
            .to_vec1::<f32>()?;
        assert!(g[1] < 0. && g[2] > 0.);
        assert_eq!(
            grads.get(delta.as_tensor()).unwrap().to_vec1::<f32>()?,
            vec![0., 2.]
        );
        assert!(out
            .objective(
                &Coefficients {
                    pairwise: f64::NAN,
                    ..WEIGHTS
                },
                None
            )
            .is_err());
        Ok(())
    }

    #[test]
    fn invalid_pairs_fail_before_forward() -> Result<()> {
        let dummy =
            |_: &[u32]| -> hanzo_ml::Result<Tensor> { panic!("invalid input reached model") };
        let d = [Tensor::new(0f32, &Device::Cpu)?];
        for invalid in [
            CorrectionPair {
                chosen: &[],
                ..pair()
            },
            CorrectionPair {
                rejected: pair().chosen,
                ..pair()
            },
            CorrectionPair {
                control_prompt: pair().prompt,
                ..pair()
            },
            CorrectionPair {
                hindsight_prompt: &[4],
                ..pair()
            },
        ] {
            assert!(losses(&invalid, dummy, dummy, &d, 1.).is_err());
        }
        assert!(losses(&pair(), dummy, dummy, &[], 1.).is_err());
        assert!(losses(&pair(), dummy, dummy, &d, 0.).is_err());
        Ok(())
    }

    #[test]
    fn dense_ranker_improves_only_the_selected_head() -> Result<()> {
        let mut head = DensePreferenceRanker::new(3, &Device::Cpu)?;
        let control = DensePreferenceRanker::new(3, &Device::Cpu)?;
        let chosen = Tensor::new(&[2f32, 0., 0.], &Device::Cpu)?;
        let rejected = Tensor::new(&[0f32, 1., 0.], &Device::Cpu)?;
        let unrelated = Tensor::new(&[0f32, 0., 1.], &Device::Cpu)?;
        let before = head.update(&chosen, &rejected, 0.5)?;
        assert!((before - 2f32.ln()).abs() < 1e-6);
        assert!((head.score(&chosen)? - 0.25).abs() < 1e-6);
        assert!((head.score(&rejected)? + 0.25).abs() < 1e-6);
        assert!(head.update(&chosen, &rejected, 0.5)? < before);
        assert_eq!(head.score(&unrelated)?, 0.);
        assert_eq!(control.score(&chosen)?, 0.);
        let saved = head.score(&chosen)?;
        let bad = Tensor::new(&[1f32, f32::NAN, 0.], &Device::Cpu)?;
        assert!(head.update(&bad, &rejected, 0.5).is_err());
        assert!(head.update(&chosen, &chosen, 0.5).is_err());
        assert!(head.update(&chosen, &rejected, f64::MAX).is_err());
        assert_eq!(head.score(&chosen)?, saved);
        Ok(())
    }

    #[test]
    fn online_pairwise_update_improves_margin_without_overflow() -> Result<()> {
        let margin = Var::new(-1000f32, &Device::Cpu)?;
        let loss = pairwise_loss(margin.as_tensor(), 1.)?;
        assert_eq!(loss.to_scalar::<f32>()?, 1000.);
        let grad = loss.backward()?;
        let step = (grad.get(margin.as_tensor()).unwrap() * 0.25)?;
        margin.set(&(margin.as_tensor() - step)?)?;
        let updated = pairwise_loss(margin.as_tensor(), 1.)?.to_scalar::<f32>()?;
        assert_eq!(updated, 999.75);
        Ok(())
    }
}
