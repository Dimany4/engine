//! What one finished generation states about itself: the token ids the engine prefilled and the
//! token ids it produced, as digests.
//!
//! The input digest covers the ids after chat templating, after any server-side context the
//! engine added, and after the prefix the cache served, so it names what the model read and not
//! what the client sent. The output digest covers the ids the engine committed, the think block
//! and any forced close included. The record carries no text and no key. These are measurements,
//! not the chain's hashes: the A-Chain `PromptHash` is derived from the request's plan by the
//! node that owns the identity (gen `spec/fixtures/preimage.json`), and the engine only measures.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const INPUT: &[u8] = b"hanzo/run/input-ids/v1";
const OUTPUT: &[u8] = b"hanzo/run/output-ids/v1";
const SAMPLING: &[u8] = b"hanzo/run/sampling/v1";
const FOLD: &[u8] = b"hanzo/run/fold/v1";

/// One choice of one engine pass.
#[derive(Debug, Clone, PartialEq)]
pub struct ChoiceRun {
    index: usize,
    prompt: [u8; 32],
    output: [u8; 32],
    prompt_tokens: usize,
    output_tokens: usize,
    unhashed_input: bool,
    sampling: [u8; 32],
    temperature: Option<f64>,
}

fn ids(domain: &[u8], tokens: &[u32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(domain);
    h.update((tokens.len() as u64).to_le_bytes());
    for t in tokens {
        h.update(t.to_le_bytes());
    }
    h.finalize().into()
}

fn fold(parts: &[[u8; 32]]) -> [u8; 32] {
    match parts {
        [one] => *one,
        many => {
            let mut h = Sha256::new();
            h.update(FOLD);
            h.update((many.len() as u64).to_le_bytes());
            for p in many {
                h.update(p);
            }
            h.finalize().into()
        }
    }
}

impl ChoiceRun {
    pub(crate) fn index(&self) -> usize {
        self.index
    }

    /// `tokens` is the whole sequence, prompt first; the first `prompt_len` ids are the prompt.
    pub fn of(index: usize, tokens: &[u32], prompt_len: usize) -> Self {
        let cut = prompt_len.min(tokens.len());
        Self {
            index,
            prompt: ids(INPUT, &tokens[..cut]),
            output: ids(OUTPUT, &tokens[cut..]),
            prompt_tokens: cut,
            output_tokens: tokens.len() - cut,
            unhashed_input: false,
            sampling: sampling_digest(""),
            temperature: None,
        }
    }

    /// The request carried image, audio or video bytes, which no token id stands for.
    pub fn with_unhashed_input(mut self, unhashed: bool) -> Self {
        self.unhashed_input = unhashed;
        self
    }

    /// The sampler that picked the output: every value that shapes the pick, as one stable
    /// string, and the temperature on its own so a reader can see greedy decoding.
    pub fn sampled(mut self, description: &str, temperature: Option<f64>) -> Self {
        self.sampling = sampling_digest(description);
        self.temperature = temperature;
        self
    }
}

fn sampling_digest(description: &str) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(SAMPLING);
    h.update(description.as_bytes());
    h.finalize().into()
}

/// The record a response carries in `usage.run` and `timings.run`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunRecord {
    /// SHA-256 over the input ids; several choices or rounds fold into one value.
    pub input_ids_sha256: String,
    /// SHA-256 over the generated ids; several choices or rounds fold into one value.
    pub output_ids_sha256: String,
    pub prompt_tokens: usize,
    pub output_tokens: usize,
    /// Engine passes the record covers: tool rounds of one agentic request. A record over more
    /// than one round names a transcript only its holder can replay.
    pub rounds: usize,
    /// True when image, audio or video bytes were input: the digests do not cover them.
    pub unhashed_input: bool,
    /// SHA-256 over the sampler's settings; several choices or rounds fold into one value.
    pub sampling_sha256: String,
    /// The sampler's temperature when every choice and round used the same one.
    pub temperature: Option<f64>,
}

impl RunRecord {
    /// The record of one pass over its choices, ordered by choice index. `None` for no choices.
    pub fn of_choices(choices: &[ChoiceRun]) -> Option<Self> {
        if choices.is_empty() {
            return None;
        }
        let mut sorted: Vec<&ChoiceRun> = choices.iter().collect();
        sorted.sort_by_key(|c| c.index);
        let prompts: Vec<[u8; 32]> = sorted.iter().map(|c| c.prompt).collect();
        let outputs: Vec<[u8; 32]> = sorted.iter().map(|c| c.output).collect();
        let samplings: Vec<[u8; 32]> = sorted.iter().map(|c| c.sampling).collect();
        let temperature = sorted[0].temperature;
        Some(Self {
            input_ids_sha256: hex::encode(fold(&prompts)),
            output_ids_sha256: hex::encode(fold(&outputs)),
            prompt_tokens: sorted.iter().map(|c| c.prompt_tokens).sum(),
            output_tokens: sorted.iter().map(|c| c.output_tokens).sum(),
            rounds: 1,
            unhashed_input: sorted.iter().any(|c| c.unhashed_input),
            sampling_sha256: hex::encode(fold(&samplings)),
            temperature: temperature.filter(|t| sorted.iter().all(|c| c.temperature == Some(*t))),
        })
    }

    /// This record after `next`, the following round of the same request.
    pub fn then(&self, next: &RunRecord) -> RunRecord {
        let join = |a: &str, b: &str| -> String {
            let mut parts = [[0u8; 32]; 2];
            for (slot, hexed) in parts.iter_mut().zip([a, b]) {
                if let Ok(raw) = hex::decode(hexed) {
                    if raw.len() == 32 {
                        slot.copy_from_slice(&raw);
                    }
                }
            }
            hex::encode(fold(&parts))
        };
        RunRecord {
            input_ids_sha256: join(&self.input_ids_sha256, &next.input_ids_sha256),
            output_ids_sha256: join(&self.output_ids_sha256, &next.output_ids_sha256),
            prompt_tokens: self.prompt_tokens + next.prompt_tokens,
            output_tokens: self.output_tokens + next.output_tokens,
            rounds: self.rounds + next.rounds,
            unhashed_input: self.unhashed_input || next.unhashed_input,
            sampling_sha256: if self.sampling_sha256 == next.sampling_sha256 {
                self.sampling_sha256.clone()
            } else {
                join(&self.sampling_sha256, &next.sampling_sha256)
            },
            temperature: self.temperature.filter(|t| next.temperature == Some(*t)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(tokens: &[u32], prompt_len: usize) -> RunRecord {
        RunRecord::of_choices(&[ChoiceRun::of(0, tokens, prompt_len)]).unwrap()
    }

    #[test]
    fn prompt_and_output_are_digests_of_their_own_ids() {
        let r = one(&[1, 2, 3, 4, 5], 3);
        assert_eq!(r.prompt_tokens, 3);
        assert_eq!(r.output_tokens, 2);
        assert_eq!(r.input_ids_sha256, hex::encode(ids(INPUT, &[1, 2, 3])));
        assert_eq!(r.output_ids_sha256, hex::encode(ids(OUTPUT, &[4, 5])));
        assert_ne!(r.input_ids_sha256, r.output_ids_sha256);
    }

    #[test]
    fn one_changed_prompt_id_changes_the_prompt_digest_only() {
        let a = one(&[1, 2, 3, 4, 5], 3);
        let b = one(&[1, 9, 3, 4, 5], 3);
        assert_ne!(a.input_ids_sha256, b.input_ids_sha256);
        assert_eq!(a.output_ids_sha256, b.output_ids_sha256);
    }

    #[test]
    fn the_same_ids_on_the_other_side_of_the_cut_differ() {
        let a = one(&[1, 2, 3, 4], 2);
        let b = one(&[1, 2, 3, 4], 3);
        assert_ne!(a.input_ids_sha256, b.input_ids_sha256);
        assert_ne!(a.output_ids_sha256, b.output_ids_sha256);
    }

    #[test]
    fn a_prompt_longer_than_the_sequence_has_no_output() {
        let r = one(&[7, 8], 9);
        assert_eq!((r.prompt_tokens, r.output_tokens), (2, 0));
    }

    #[test]
    fn choices_fold_in_index_order_whatever_order_they_finish() {
        let c0 = ChoiceRun::of(0, &[1, 2, 10], 2);
        let c1 = ChoiceRun::of(1, &[1, 2, 11], 2);
        let forward = RunRecord::of_choices(&[c0.clone(), c1.clone()]).unwrap();
        let reverse = RunRecord::of_choices(&[c1, c0]).unwrap();
        assert_eq!(forward, reverse);
        assert_eq!(forward.output_tokens, 2);
        assert_ne!(forward.output_ids_sha256, one(&[1, 2, 10], 2).output_ids_sha256);
    }

    #[test]
    fn a_later_round_changes_the_record_and_counts_the_round() {
        let first = one(&[1, 2, 3], 2);
        let second = one(&[1, 2, 3, 4, 5], 4);
        let both = first.then(&second);
        assert_eq!(both.rounds, 2);
        assert_eq!(both.prompt_tokens, 2 + 4);
        assert_ne!(both.input_ids_sha256, first.input_ids_sha256);
        assert_ne!(both.output_ids_sha256, second.output_ids_sha256);
        assert_ne!(first.then(&second), second.then(&first));
    }

    #[test]
    fn media_input_is_flagged_not_hashed() {
        let r = RunRecord::of_choices(&[ChoiceRun::of(0, &[1, 2, 3], 2).with_unhashed_input(true)])
            .unwrap();
        assert!(r.unhashed_input);
        assert!(!one(&[1, 2, 3], 2).unhashed_input);
    }

    fn sampled(temperature: Option<f64>, description: &str) -> RunRecord {
        RunRecord::of_choices(&[ChoiceRun::of(0, &[1, 2, 3], 2).sampled(description, temperature)])
            .unwrap()
    }

    #[test]
    fn the_sampler_is_part_of_the_record() {
        let greedy = sampled(Some(0.0), "temperature=0");
        assert_eq!(greedy.temperature, Some(0.0));
        let warm = sampled(Some(0.7), "temperature=0.7");
        assert_ne!(greedy.sampling_sha256, warm.sampling_sha256);
        assert_ne!(greedy.sampling_sha256, one(&[1, 2, 3], 2).sampling_sha256);
        assert_eq!(greedy, sampled(Some(0.0), "temperature=0"));
    }

    #[test]
    fn a_temperature_survives_a_round_only_when_both_rounds_agree() {
        let a = sampled(Some(0.0), "t0");
        assert_eq!(a.then(&a).temperature, Some(0.0));
        assert_eq!(a.then(&a).sampling_sha256, a.sampling_sha256);
        let b = sampled(Some(0.7), "t7");
        assert_eq!(a.then(&b).temperature, None);
        assert_ne!(a.then(&b).sampling_sha256, a.sampling_sha256);
    }

    #[test]
    fn no_choices_no_record() {
        assert!(RunRecord::of_choices(&[]).is_none());
    }
}
