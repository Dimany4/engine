//! What one finished generation states about itself: the token ids the engine prefilled and the
//! token ids it produced, as digests.
//!
//! The input digest covers the ids after chat templating, after any server-side context the
//! engine added, and after the prefix the cache served, so it names what the model read and not
//! what the client sent. The output digest covers the ids the engine committed, the think block
//! and any forced close included. The record carries no text and no key. These are measurements,
//! not the chain's hashes: the A-Chain `PromptHash` is derived from the request's plan by the
//! node that owns the identity (gen `spec/fixtures/preimage.json`), and the engine only measures.
//!
//! The ids are hashed as they arrive, so a streamed generation costs one pass over its tokens,
//! not one per chunk. A digest is `SHA-256(domain || ids as u32 le || count as u64 le)`.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const INPUT: &[u8] = b"hanzo/run/input-ids/v1";
const OUTPUT: &[u8] = b"hanzo/run/output-ids/v1";
const SAMPLING: &[u8] = b"hanzo/run/sampling/v1";
const FOLD: &[u8] = b"hanzo/run/fold/v1";

/// A hash that takes ids as they come and can be read at any length.
#[derive(Debug, Clone)]
struct Running {
    sha: Sha256,
    count: u64,
}

impl Running {
    fn new(domain: &[u8]) -> Self {
        let mut sha = Sha256::new();
        sha.update(domain);
        Self { sha, count: 0 }
    }

    fn push(&mut self, tokens: &[u32]) {
        for t in tokens {
            self.sha.update(t.to_le_bytes());
        }
        self.count += tokens.len() as u64;
    }

    fn digest(&self) -> [u8; 32] {
        let mut h = self.sha.clone();
        h.update(self.count.to_le_bytes());
        h.finalize().into()
    }
}

/// One choice of one engine pass.
#[derive(Debug, Clone)]
pub struct ChoiceRun {
    index: usize,
    input: Running,
    output: Running,
    /// Ids of the prompt: the first `cut` ids hashed so far went to `input`.
    cut: usize,
    /// Ids hashed so far, and the last of them.
    seen: usize,
    last: Option<u32>,
    unhashed_input: bool,
    sampling: [u8; 32],
    temperature: Option<f64>,
    opaque_processors: bool,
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

    pub(crate) fn new(index: usize) -> Self {
        Self {
            index,
            input: Running::new(INPUT),
            output: Running::new(OUTPUT),
            cut: 0,
            seen: 0,
            last: None,
            unhashed_input: false,
            sampling: sampling_digest(""),
            temperature: None,
            opaque_processors: false,
        }
    }

    /// `tokens` is the whole sequence, prompt first; the first `prompt_len` ids are the prompt.
    pub fn of(index: usize, tokens: &[u32], prompt_len: usize) -> Self {
        let mut run = Self::new(index);
        run.absorb(tokens, prompt_len);
        run
    }

    /// Brings the run up to `tokens`, hashing only the ids added since the last call. A sequence
    /// that is not an extension of what was hashed (shorter, another cut, another last id) is
    /// hashed again from the start.
    pub(crate) fn absorb(&mut self, tokens: &[u32], prompt_len: usize) {
        let cut = prompt_len.min(tokens.len());
        let extends = self.seen > 0
            && tokens.len() >= self.seen
            && cut == self.cut
            && self.last == tokens.get(self.seen - 1).copied();
        if !extends {
            self.input = Running::new(INPUT);
            self.output = Running::new(OUTPUT);
            self.seen = 0;
            self.cut = cut;
        }
        if self.seen < cut {
            self.input.push(&tokens[self.seen..cut]);
            self.seen = cut;
        }
        self.output.push(&tokens[self.seen..]);
        self.seen = tokens.len();
        self.last = tokens.last().copied();
    }

    /// The request carried image, audio or video bytes, which no token id stands for.
    pub fn with_unhashed_input(mut self, unhashed: bool) -> Self {
        self.unhashed_input = unhashed;
        self
    }

    /// Image, audio or video bytes were input at some point of this run: the flag only rises.
    pub(crate) fn note_unhashed_input(&mut self, unhashed: bool) {
        self.unhashed_input |= unhashed;
    }

    /// The sampler that picked the output: every value that shapes the pick, as one stable
    /// string, and the temperature on its own so a reader can see greedy decoding.
    pub fn sampled(mut self, description: &str, temperature: Option<f64>) -> Self {
        self.sampling = sampling_digest(description);
        self.temperature = temperature;
        self
    }

    /// A logits processor the sampler cannot describe took part: its effect is in no digest.
    pub fn with_opaque_processors(mut self, opaque: bool) -> Self {
        self.opaque_processors = opaque;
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
    /// State that shaped this run and no digest above states: a latent edit, extra recurrence
    /// passes, sparse attention, a logits processor with no description. A run that names any
    /// cannot be reproduced from the model identity and the ids alone.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub runtime_state: Vec<String>,
}

impl RunRecord {
    /// The record of one pass over its choices, ordered by choice index. `None` for no choices.
    pub fn of_choices(choices: &[ChoiceRun]) -> Option<Self> {
        if choices.is_empty() {
            return None;
        }
        let mut sorted: Vec<&ChoiceRun> = choices.iter().collect();
        sorted.sort_by_key(|c| c.index);
        let prompts: Vec<[u8; 32]> = sorted.iter().map(|c| c.input.digest()).collect();
        let outputs: Vec<[u8; 32]> = sorted.iter().map(|c| c.output.digest()).collect();
        let samplings: Vec<[u8; 32]> = sorted.iter().map(|c| c.sampling).collect();
        let temperature = sorted[0].temperature;
        Some(Self {
            input_ids_sha256: hex::encode(fold(&prompts)),
            output_ids_sha256: hex::encode(fold(&outputs)),
            prompt_tokens: sorted.iter().map(|c| c.cut).sum(),
            output_tokens: sorted.iter().map(|c| c.seen - c.cut).sum(),
            rounds: 1,
            unhashed_input: sorted.iter().any(|c| c.unhashed_input),
            sampling_sha256: hex::encode(fold(&samplings)),
            temperature: temperature.filter(|t| sorted.iter().all(|c| c.temperature == Some(*t))),
            runtime_state: if sorted.iter().any(|c| c.opaque_processors) {
                vec!["logits_processor".to_string()]
            } else {
                Vec::new()
            },
        })
    }

    /// This record with `states` named as having shaped the run.
    pub fn flagged<'a>(mut self, states: impl IntoIterator<Item = &'a str>) -> Self {
        for state in states {
            if !self.runtime_state.iter().any(|s| s == state) {
                self.runtime_state.push(state.to_string());
            }
        }
        self.runtime_state.sort();
        self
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
            runtime_state: Vec::new(),
        }
        .flagged(self.runtime_state.iter().chain(&next.runtime_state).map(String::as_str))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(domain: &[u8], tokens: &[u32]) -> [u8; 32] {
        let mut r = Running::new(domain);
        r.push(tokens);
        r.digest()
    }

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

    #[test]
    fn ids_hashed_as_they_arrive_equal_ids_hashed_at_once() {
        let all: Vec<u32> = (0..40).map(|i| i * 7 + 1).collect();
        let whole = RunRecord::of_choices(&[ChoiceRun::of(0, &all, 12)]).unwrap();
        // The sequence grows one id at a time, as a stream does; every length is read on the way.
        let mut run = ChoiceRun::new(0);
        for end in 1..=all.len() {
            run.absorb(&all[..end], 12);
            let at_once = ChoiceRun::of(0, &all[..end], 12);
            assert_eq!(
                RunRecord::of_choices(&[run.clone()]),
                RunRecord::of_choices(&[at_once]),
                "length {end}"
            );
        }
        assert_eq!(RunRecord::of_choices(&[run]).unwrap(), whole);
    }

    #[test]
    fn a_prompt_that_grows_into_its_length_is_hashed_again() {
        let mut run = ChoiceRun::new(0);
        run.absorb(&[1, 2, 3], 9);
        run.absorb(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 9);
        assert_eq!(
            RunRecord::of_choices(&[run]),
            RunRecord::of_choices(&[ChoiceRun::of(0, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 9)])
        );
    }

    #[test]
    fn ids_that_were_replaced_are_hashed_again_not_extended() {
        let mut run = ChoiceRun::new(0);
        run.absorb(&[1, 2, 3, 4, 5], 2);
        run.absorb(&[1, 2, 3, 4], 2);
        assert_eq!(
            RunRecord::of_choices(&[run.clone()]),
            RunRecord::of_choices(&[ChoiceRun::of(0, &[1, 2, 3, 4], 2)]),
            "shorter"
        );
        run.absorb(&[1, 2, 3, 9, 8], 2);
        assert_eq!(
            RunRecord::of_choices(&[run]),
            RunRecord::of_choices(&[ChoiceRun::of(0, &[1, 2, 3, 9, 8], 2)]),
            "another id under the old length"
        );
    }

    #[test]
    fn a_run_is_clean_until_something_outside_the_digests_shaped_it() {
        assert!(one(&[1, 2, 3], 2).runtime_state.is_empty());
        let opaque =
            RunRecord::of_choices(&[ChoiceRun::of(0, &[1, 2, 3], 2).with_opaque_processors(true)])
                .unwrap();
        assert_eq!(opaque.runtime_state, ["logits_processor"]);
        let flagged = one(&[1, 2, 3], 2).flagged(["passes", "lsa", "passes"]);
        assert_eq!(flagged.runtime_state, ["lsa", "passes"]);
    }

    #[test]
    fn a_later_round_keeps_every_state_either_round_named() {
        let a = one(&[1, 2, 3], 2).flagged(["lsa"]);
        let b = one(&[1, 2, 3, 4], 3).flagged(["latent_edit"]);
        assert_eq!(a.then(&b).runtime_state, ["latent_edit", "lsa"]);
        assert!(one(&[1], 1).then(&one(&[2], 1)).runtime_state.is_empty());
    }

    #[test]
    fn a_record_with_no_state_serializes_without_the_field() {
        let clean = serde_json::to_value(one(&[1, 2, 3], 2)).unwrap();
        assert!(clean.get("runtime_state").is_none());
        let flagged = serde_json::to_value(one(&[1, 2, 3], 2).flagged(["lsa"])).unwrap();
        assert_eq!(flagged["runtime_state"], serde_json::json!(["lsa"]));
    }
}
