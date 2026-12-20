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
//! not one per chunk. A digest is `SHA-256(domain || ids as u32 le || count as u64 le)`. The
//! choices of one pass fold as `SHA-256("hanzo/run/fold/v1" || u64le(n) || parts)`; the rounds of
//! one request chain left to right as `SHA-256("hanzo/run/rounds/v1" || earlier || later)`, so a
//! request of two rounds never reads as one pass of two choices.
//!
//! The record is bound to what ran: the digest of the model's measured identity, the adapters
//! mounted, the adapter, delta bundle, memory snapshot and drafter the request used.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const INPUT: &[u8] = b"hanzo/run/input-ids/v1";
const OUTPUT: &[u8] = b"hanzo/run/output-ids/v1";
const SAMPLING: &[u8] = b"hanzo/run/sampling/v1";
const FOLD: &[u8] = b"hanzo/run/fold/v1";
const ROUNDS: &[u8] = b"hanzo/run/rounds/v1";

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
    /// The ids hashed so far, kept to tell an extension of them from a rewrite.
    ids: Vec<u32>,
    unhashed_input: bool,
    sampling: [u8; 32],
    temperature: Option<f64>,
    seeded: bool,
    opaque_processors: bool,
    binding: RunBinding,
}

/// How a run record and an identity name what serves beside the model and was not measured.
pub(crate) fn unmeasured_state(label: &str) -> String {
    format!("unmeasured:{label}")
}

/// What a run was admitted under, none of it in the ids: the measured identity of the model, the
/// adapters mounted on it, and the adapter, delta bundle, memory snapshot and drafter the request
/// used. A field is absent when the run used none.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass(get_all))]
pub struct RunBinding {
    /// `identity_sha256` of the model's identity (`/v1/learning/identity`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub identity_sha256: Option<String>,
    /// Every adapter mounted on the model, by SKU and file, when any was.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mounted_sha256: Option<String>,
    /// The adapter SKU the request used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<String>,
    /// The delta bundle cache tag the request ran under.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub delta: Option<String>,
    /// The memory snapshot and the scope it was read under.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory: Option<String>,
    /// Present only after a request-local memory forward pass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_memory: Option<crate::memory::session::Evidence>,
    /// The speculative drafter attached.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drafter: Option<String>,
    /// What serves beside the model and was not measured (named in `runtime_state`).
    #[serde(skip)]
    pub unmeasured: Vec<String>,
}

/// `a` when both agree, else `a` and `b` joined in order with `+`.
fn join(a: &Option<String>, b: &Option<String>) -> Option<String> {
    if a == b {
        a.clone()
    } else {
        Some(format!(
            "{}+{}",
            a.as_deref().unwrap_or("none"),
            b.as_deref().unwrap_or("none")
        ))
    }
}

impl RunBinding {
    /// This binding as the model is when the run is recorded: the identity and the mounted
    /// adapters taken again, joined to the ones the run was admitted under when a requantization
    /// or a mount changed them mid-run, and what is unmeasured now added to what was.
    pub fn retaken(
        mut self,
        identity: String,
        mounted: Option<String>,
        unmeasured: Vec<String>,
    ) -> Self {
        self.identity_sha256 = join(&self.identity_sha256, &Some(identity));
        self.mounted_sha256 = join(&self.mounted_sha256, &mounted);
        for label in unmeasured {
            if !self.unmeasured.contains(&label) {
                self.unmeasured.push(label);
            }
        }
        self
    }

    /// This binding after `next`, the following round: a value both rounds share stands, else the
    /// two join in round order with `+`.
    fn then(&self, next: &RunBinding) -> RunBinding {
        RunBinding {
            identity_sha256: join(&self.identity_sha256, &next.identity_sha256),
            mounted_sha256: join(&self.mounted_sha256, &next.mounted_sha256),
            adapter: join(&self.adapter, &next.adapter),
            delta: join(&self.delta, &next.delta),
            memory: join(&self.memory, &next.memory),
            // A multi-round transcript cannot attest to a single isolated session.
            session_memory: None,
            drafter: join(&self.drafter, &next.drafter),
            unmeasured: Vec::new(),
        }
    }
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

/// The record of a request's later round chained after its earlier ones.
fn chain(earlier: &[u8; 32], later: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(ROUNDS);
    h.update(earlier);
    h.update(later);
    h.finalize().into()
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
            ids: Vec::new(),
            unhashed_input: false,
            sampling: sampling_digest(""),
            temperature: None,
            seeded: false,
            opaque_processors: false,
            binding: RunBinding::default(),
        }
    }

    /// `tokens` is the whole sequence, prompt first; the first `prompt_len` ids are the prompt.
    pub fn of(index: usize, tokens: &[u32], prompt_len: usize) -> Self {
        let mut run = Self::new(index);
        run.absorb(tokens, prompt_len);
        run
    }

    /// Brings the run up to `tokens`, hashing only the ids added since the last call. A sequence
    /// that is not an extension of every id hashed (shorter, another cut, any earlier id
    /// replaced) is hashed again from the start.
    pub(crate) fn absorb(&mut self, tokens: &[u32], prompt_len: usize) {
        let cut = prompt_len.min(tokens.len());
        let seen = self.ids.len();
        let extends =
            seen > 0 && cut == self.cut && tokens.len() >= seen && tokens[..seen] == self.ids[..];
        if !extends {
            self.input = Running::new(INPUT);
            self.output = Running::new(OUTPUT);
            self.ids.clear();
            self.cut = cut;
        }
        let seen = self.ids.len();
        if seen < cut {
            self.input.push(&tokens[seen..cut]);
        }
        self.output.push(&tokens[seen.max(cut)..]);
        self.ids.extend_from_slice(&tokens[seen..]);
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

    /// The seed the sampler's RNG started from, when the request had one. A sampled pick with no
    /// seed draws from the engine's shared RNG and cannot be replayed.
    pub fn with_seed(mut self, seed: Option<u64>) -> Self {
        self.seeded = seed.is_some();
        self
    }

    /// What the run was admitted under.
    pub fn bound(mut self, binding: RunBinding) -> Self {
        self.binding = binding;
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
#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass(get_all))]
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
    /// passes, sparse attention, a logits processor with no description, a sampled pick with no
    /// seed, a drafter or expert set that was not measured. A run that names any cannot be
    /// reproduced from the model identity and the ids alone.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub runtime_state: Vec<String>,
    /// What the run was admitted under.
    #[serde(flatten)]
    pub binding: RunBinding,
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
        let mut runtime_state: Vec<String> = Vec::new();
        if sorted.iter().any(|c| c.opaque_processors) {
            runtime_state.push("logits_processor".to_string());
        }
        if sorted
            .iter()
            .any(|c| c.temperature.is_some_and(|t| t > 0.0) && !c.seeded)
        {
            runtime_state.push("unseeded_sampling".to_string());
        }
        let mut binding = sorted[0].binding.clone();
        runtime_state.extend(
            binding
                .unmeasured
                .drain(..)
                .map(|label| unmeasured_state(&label)),
        );
        runtime_state.sort();
        Some(Self {
            input_ids_sha256: hex::encode(fold(&prompts)),
            output_ids_sha256: hex::encode(fold(&outputs)),
            prompt_tokens: sorted.iter().map(|c| c.cut).sum(),
            output_tokens: sorted.iter().map(|c| c.ids.len() - c.cut).sum(),
            rounds: 1,
            unhashed_input: sorted.iter().any(|c| c.unhashed_input),
            sampling_sha256: hex::encode(fold(&samplings)),
            temperature: temperature.filter(|t| sorted.iter().all(|c| c.temperature == Some(*t))),
            runtime_state,
            binding,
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
            hex::encode(chain(&parts[0], &parts[1]))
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
            binding: self.binding.then(&next.binding),
        }
        .flagged(
            self.runtime_state
                .iter()
                .chain(&next.runtime_state)
                .map(String::as_str),
        )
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
        assert_ne!(
            forward.output_ids_sha256,
            one(&[1, 2, 10], 2).output_ids_sha256
        );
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

    /// The vectors of gen `spec/fixtures/preimage.json`, the one definition the verifier derives
    /// the chain's hashes from.
    #[test]
    fn the_digests_are_the_published_vectors() {
        let hexed = |d: [u8; 32]| hex::encode(d);
        assert_eq!(
            hexed(ids(INPUT, &[1, 2, 3])),
            "aa1faabc22f19ca121f34a3c029147c46f292a679893805f253c9b0939375889"
        );
        assert_eq!(
            hexed(ids(OUTPUT, &[1, 2, 3])),
            "aaefa1806bc24b6f42d52e111063b7fd83222307702d3318b6d878580925f714"
        );
        assert_eq!(
            hexed(ids(INPUT, &[])),
            "a1caf371700c6551ab2cae6d1c7f9021cc12cfafa9dd25535606fb24725d92f0"
        );
        assert_eq!(
            hexed(ids(OUTPUT, &[u32::MAX])),
            "e3354c0452d7bb820db4566af44166f50f05c64d8dcac34427cc8c92b3b6e797"
        );
        assert_eq!(
            hexed(ids(INPUT, &[151644, 872, 198, 9707])),
            "91a088ce7dbc0fc6fe3f07f5dc60c47643112222958c5d449567c6424b450200"
        );
        let part = |h: &str| -> [u8; 32] { hex::decode(h).unwrap().try_into().unwrap() };
        let a = part("aa1faabc22f19ca121f34a3c029147c46f292a679893805f253c9b0939375889");
        let b = part("63ed0c84eaadee2a3faa52fc52f3a6a1132a162908e761b2e6de59e7c33a9ec3");
        assert_eq!(fold(&[a]), a);
        assert_eq!(
            hexed(fold(&[a, b])),
            "2187c184e418f067926f0b0dc2b5f331514a110bd20ebf7e5dedbd604879e40a"
        );
        assert_eq!(
            hexed(fold(&[b, a])),
            "448b9dd72933d6bb630530cbae53ff2c3cb1c91987af271749a7cb5f48cb082b"
        );
    }

    #[test]
    fn rounds_chain_earlier_then_later() {
        let part = |h: &str| -> [u8; 32] { hex::decode(h).unwrap().try_into().unwrap() };
        let a = part("aa1faabc22f19ca121f34a3c029147c46f292a679893805f253c9b0939375889");
        let b = part("63ed0c84eaadee2a3faa52fc52f3a6a1132a162908e761b2e6de59e7c33a9ec3");
        assert_eq!(
            hex::encode(chain(&a, &b)),
            "98a12e1505a21bf895dfbf5d94ee42d773d4714afc8e930094aa326851863839"
        );
        assert_eq!(
            hex::encode(chain(&b, &a)),
            "b426d67ad5ecbeb14d805eefaad8f1700ef4e8a9d471840347bb0b563c9c1358"
        );
    }

    #[test]
    fn two_choices_and_two_rounds_of_the_same_digests_differ() {
        let a = ChoiceRun::of(0, &[1, 2, 3], 2);
        let b = ChoiceRun::of(1, &[1, 2, 3], 2);
        let choices = RunRecord::of_choices(&[a, b]).unwrap();
        let rounds = one(&[1, 2, 3], 2).then(&one(&[1, 2, 3], 2));
        assert_eq!(choices.rounds, 1);
        assert_eq!(rounds.rounds, 2);
        assert_ne!(choices.input_ids_sha256, rounds.input_ids_sha256);
        assert_ne!(choices.output_ids_sha256, rounds.output_ids_sha256);
    }

    #[test]
    fn an_earlier_id_replaced_under_the_same_length_and_last_id_is_hashed_again() {
        let mut run = ChoiceRun::new(0);
        run.absorb(&[1, 2, 3, 4, 5], 2);
        run.absorb(&[1, 2, 9, 4, 5], 2);
        assert_eq!(
            RunRecord::of_choices(&[run]),
            RunRecord::of_choices(&[ChoiceRun::of(0, &[1, 2, 9, 4, 5], 2)])
        );
        let mut run = ChoiceRun::new(0);
        run.absorb(&[1, 2, 3, 4], 2);
        run.absorb(&[7, 2, 3, 4, 5, 6], 2);
        assert_eq!(
            RunRecord::of_choices(&[run]),
            RunRecord::of_choices(&[ChoiceRun::of(0, &[7, 2, 3, 4, 5, 6], 2)]),
            "the first id, under a longer sequence"
        );
    }

    #[test]
    fn a_sampled_pick_with_no_seed_says_it_cannot_be_replayed() {
        let run = |temperature, seed| {
            RunRecord::of_choices(&[ChoiceRun::of(0, &[1, 2, 3], 2)
                .sampled("t", temperature)
                .with_seed(seed)])
            .unwrap()
        };
        assert_eq!(run(Some(0.7), None).runtime_state, ["unseeded_sampling"]);
        assert!(run(Some(0.7), Some(7)).runtime_state.is_empty());
        assert!(
            run(Some(0.0), None).runtime_state.is_empty(),
            "greedy needs no seed"
        );
        assert!(run(None, None).runtime_state.is_empty());
        assert_eq!(
            run(Some(0.7), None)
                .then(&run(Some(0.7), Some(1)))
                .runtime_state,
            ["unseeded_sampling"]
        );
    }

    fn bound(binding: RunBinding) -> RunRecord {
        RunRecord::of_choices(&[ChoiceRun::of(0, &[1, 2, 3], 2).bound(binding)]).unwrap()
    }

    #[test]
    fn a_run_names_the_model_and_the_state_it_was_admitted_under() {
        let full = RunBinding {
            identity_sha256: Some("i".repeat(64)),
            mounted_sha256: Some("m".repeat(64)),
            adapter: Some("zen7-coder".into()),
            delta: Some("delta_bundle:x".into()),
            memory: Some("memory:y".into()),
            session_memory: None,
            drafter: Some("mtp".into()),
            unmeasured: vec!["anymoe".into()],
        };
        let record = bound(full);
        assert_eq!(record.binding.identity_sha256, Some("i".repeat(64)));
        assert_eq!(record.runtime_state, ["unmeasured:anymoe"]);
        let json = serde_json::to_value(&record).unwrap();
        for key in [
            "identity_sha256",
            "mounted_sha256",
            "adapter",
            "delta",
            "memory",
            "drafter",
        ] {
            assert!(json.get(key).is_some(), "{key}");
        }
        assert!(json.get("unmeasured").is_none());
        let back: RunRecord = serde_json::from_value(json).unwrap();
        assert_eq!(back, record);

        let bare = serde_json::to_value(one(&[1, 2, 3], 2)).unwrap();
        for key in [
            "identity_sha256",
            "mounted_sha256",
            "adapter",
            "delta",
            "memory",
            "drafter",
        ] {
            assert!(bare.get(key).is_none(), "{key}");
        }
    }

    #[test]
    fn rounds_that_ran_under_different_state_name_both() {
        let with = |adapter: Option<&str>| {
            bound(RunBinding {
                adapter: adapter.map(str::to_string),
                ..Default::default()
            })
        };
        let same = with(Some("a")).then(&with(Some("a")));
        assert_eq!(same.binding.adapter.as_deref(), Some("a"));
        let mixed = with(Some("a")).then(&with(None));
        assert_eq!(mixed.binding.adapter.as_deref(), Some("a+none"));
    }

    #[test]
    fn a_model_that_changed_since_admission_is_named_beside_the_one_the_run_was_admitted_under() {
        let admitted = RunBinding {
            identity_sha256: Some("old".into()),
            mounted_sha256: None,
            unmeasured: vec!["draft".into()],
            ..Default::default()
        };
        let same = admitted
            .clone()
            .retaken("old".into(), None, vec!["draft".into()]);
        assert_eq!(
            same, admitted,
            "a model that did not change leaves the binding as it was"
        );
        let changed =
            admitted
                .clone()
                .retaken("new".into(), Some("mount".into()), vec!["anymoe".into()]);
        assert_eq!(changed.identity_sha256.as_deref(), Some("old+new"));
        assert_eq!(changed.mounted_sha256.as_deref(), Some("none+mount"));
        assert_eq!(changed.unmeasured, ["draft", "anymoe"]);
    }
}
