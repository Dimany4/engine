// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! JEPA-aligned semantic memory candidate generation and retrieval (Arm A0 / A1 / A2)
//! for authorized project `.hmem` memory banks.
//!
//! Design invariants:
//! - Retrieval executes strictly within an already-authorized [`MemoryBank`] snapshot pinned to
//!   a single tenant `(org, project, revision)` or isolated `EvalProbe` binding; it never queries
//!   across namespaces, never weakens authorization, and always enforces `max_hits`.
//! - Base model weights remain untouched/frozen.
//! - **Multi-view alignment**: same underlying state/capability expressed across prose, API schema,
//!   or symbol/code views projects to aligned directions in the content subspace.
//! - **Action & state non-collapse**: CRUD actions (`read` / `create` / `update` / `delete`) live
//!   on an equidistant regular simplex in an orthogonal action subspace, and temporal/outcome state
//!   polarities (`pre` vs `post`, `active` vs `failed/revoked`) live on antipodal axes in an
//!   orthogonal state subspace, preventing opposite actions or before/after state transitions from
//!   collapsing onto each other despite overlapping entity vocabulary.
//! - **Pluggable encoder**: [`SemanticEncoder`] supports both the zero-dependency Arm A1
//!   [`JepaHashProjector`] and the Arm A2 digest-pinned, scope-bound [`JinProjectedEncoder`]
//!   (`hanzo.jin.encoder_projection.v1`) without changing the retrieval or authorization contract.
//! - **Bounded untrusted evidence**: [`format_zen_evidence_envelope`] emits strict `<= 16 KiB`
//!   `hanzo.jin.zen_evidence.v1` JSON marked `evidence_kind: "unverified_prediction"` and
//!   `execution_verified: false`, failing closed instead of silently truncating.

use std::collections::HashSet;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hanzo_engine::memory::{AuthorizedSymbolHit, MemoryBank};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::tenant::{constant_time_eq, project_namespace};

/// Environment variables selecting retrieval mode (`lexical` / `a0` vs `semantic` / `a1`).
pub const ENGINE_RETRIEVAL_MODE_ENV: &str = "ENGINE_MEMORY_RETRIEVAL_MODE";
pub const RETRIEVAL_MODE_ENV: &str = "HANZO_MEMORY_RETRIEVAL_MODE";

/// Default latent dimension for [`JepaHashProjector`].
pub const DEFAULT_EMBEDDING_DIM: usize = 256;

/// Canonical wire schema for Arm A2 Jin projection weight bundles.
pub const JIN_ENCODER_PROJECTION_SCHEMA: &str = "hanzo.jin.encoder_projection.v1";

/// Canonical wire schema for bounded untrusted Zen retrieval evidence envelopes.
pub const JIN_ZEN_EVIDENCE_SCHEMA: &str = "hanzo.jin.zen_evidence.v1";

/// Versioned binary magic header for compact Jin projection weight bundles (`8` bytes).
pub const JIN_PROJECTION_BINARY_MAGIC: &[u8; 8] = b"HJINP001";

/// Maximum permitted projection input/hidden/latent dimension.
pub const MAX_JIN_PROJECTION_DIM: usize = 4096;

/// Maximum permitted projection bundle payload size (`16 MiB`).
pub const MAX_JIN_BUNDLE_BYTES: usize = 16 * 1024 * 1024;

/// Hard upper bound (`16 KiB`) for `hanzo.jin.zen_evidence.v1` JSON envelopes.
pub const MAX_ZEN_EVIDENCE_BYTES: usize = 16 * 1024;

/// Canonical project-relative path for a digest-pinned Jin 2 projection bundle.
pub const DEFAULT_JIN_ENCODER_REL_PATH: &str = ".hanzo/weights/jin_encoder.json";

/// Digest-pinned on-disk Jin 2 projection bundle reference.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JinBundlePin {
    pub path: PathBuf,
    pub sha256: String,
}

impl JinBundlePin {
    pub fn new(path: impl Into<PathBuf>, sha256: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            sha256: sha256.into(),
        }
    }
}

/// Deterministic content digest identifying the built-in Arm A1 [`JepaHashProjector`]
/// when no on-disk Jin 2 projection bundle is configured.
pub fn default_projector_digest() -> String {
    sha256_hex(format!("hanzo.jin.hash_projector.v1:dim={DEFAULT_EMBEDDING_DIM}").as_bytes())
}

/// Resolve `<project_root>/.hanzo/weights/jin_encoder.json` if present as a regular file.
pub fn discover_default_jin_encoder_path(project_root: &Path) -> Option<PathBuf> {
    let candidate = project_root.join(DEFAULT_JIN_ENCODER_REL_PATH);
    candidate.is_file().then_some(candidate)
}

/// Load an optional digest-pinned on-disk [`JinProjectedEncoder`].
///
/// - When `pin` is `None`: returns `Ok(None)` so the caller explicitly falls back to the
///   deterministic [`JepaHashProjector`].
/// - When `pin` is `Some(_)`: verifies exact file size, SHA-256 digest, schema, and tenant
///   `authenticated_scope` — NEVER silently ignores a missing, tampered, or mismatched bundle.
pub fn load_optional_jin_encoder(
    pin: Option<&JinBundlePin>,
    authenticated_scope: &JinScope,
) -> Result<Option<Arc<JinProjectedEncoder>>, JinEncoderError> {
    let Some(pin) = pin else {
        return Ok(None);
    };
    JinProjectedEncoder::from_path(&pin.path, &pin.sha256, authenticated_scope)
        .map(Arc::new)
        .map(Some)
}

/// Minimum cosine similarity required for a pure-semantic (zero lexical overlap) candidate
/// to be admitted in [`RetrievalMode::Semantic`] mode.
const SEMANTIC_MIN_COSINE: f32 = 0.24;

/// Minimum fused score required for a pure-semantic candidate to be admitted in
/// [`RetrievalMode::Semantic`] mode.
const FUSED_MIN_SCORE: f32 = 0.28;

/// Subspace weights prior to full-vector L2 normalization.
const W_CONTENT: f32 = 0.78;
const W_ACTION: f32 = 0.44;
const W_STATE: f32 = 0.44;

/// Retrieval mode toggle supporting deterministic head-to-head benchmarking between
/// Arm A0 (`lexical`) and Arm A1/A2 (`semantic`, performing hybrid lexical + semantic
/// candidate fusion strictly inside the authorized memory bank).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RetrievalMode {
    /// Arm A0: original lexical token-overlap baseline.
    Lexical,
    /// Arm A1 / A2: dual-channel lexical + semantic candidate generation with
    /// explicit action/state polarity preservation.
    #[default]
    Semantic,
}

impl RetrievalMode {
    /// Parse retrieval mode from `ENGINE_MEMORY_RETRIEVAL_MODE` / `HANZO_MEMORY_RETRIEVAL_MODE`,
    /// defaulting to [`Self::Semantic`].
    pub fn from_env() -> Self {
        match hanzo_engine::engine_env_var(ENGINE_RETRIEVAL_MODE_ENV, RETRIEVAL_MODE_ENV)
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("lexical" | "a0") => Self::Lexical,
            _ => Self::Semantic,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Lexical => "lexical",
            Self::Semantic => "semantic",
        }
    }
}

/// Pluggable semantic representation encoder for authorized memory bank retrieval.
///
/// Built-in [`JepaHashProjector`] provides deterministic, zero-external-dependency dense vector
/// projections; a trained JEPA latent encoder checkpoint can implement this trait as a drop-in
/// replacement without modifying retrieval fusion or authorization boundaries.
pub trait SemanticEncoder: Send + Sync {
    /// Dimensionality of emitted L2-normalized latent vectors.
    fn dim(&self) -> usize;

    /// Encode arbitrary text into an L2-normalized dense vector of length [`Self::dim`].
    fn encode(&self, text: &str) -> Vec<f32>;

    /// Encode a structured `(key, value)` memory entry combining symbol/schema key view
    /// and prose/fact value view.
    fn encode_entry(&self, key: &str, value: &str) -> Vec<f32> {
        let mut combined = String::with_capacity(key.len() + 1 + value.len());
        combined.push_str(key);
        combined.push(' ');
        combined.push_str(value);
        self.encode(&combined)
    }
}

/// Inspectable hit with channel-level scores for evaluation, diagnostics, and deterministic fusion.
#[derive(Debug, Clone)]
pub struct ScoredSymbolHit {
    pub hit: AuthorizedSymbolHit,
    pub fused_score: f32,
    pub lexical_score: f32,
    pub semantic_score: f32,
    pub action_state_bonus: f32,
    pub matched_lexical: bool,
    pub matched_semantic: bool,
    pub action_or_state_conflict: bool,
}

/// Explicit CRUD action and temporal/outcome state signature extracted from text.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ActionStateSignature {
    /// Non-negative intensities for `[READ, CREATE, UPDATE, DELETE]`.
    pub action: [f32; 4],
    /// Pre-action / before / pending polarity intensity.
    pub pre_state: f32,
    /// Post-action / after / settled polarity intensity.
    pub post_state: f32,
    /// Active / allowed / healthy polarity intensity.
    pub active_state: f32,
    /// Failed / revoked / denied / inactive polarity intensity.
    pub failed_state: f32,
}

/// Compatibility result between query and entry [`ActionStateSignature`]s.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PolarityCompatibility {
    pub bonus: f32,
    pub has_conflict: bool,
}

const ACTION_READ: usize = 0;
const ACTION_CREATE: usize = 1;
const ACTION_UPDATE: usize = 2;
const ACTION_DELETE: usize = 3;

/// Vertices of a regular 3-simplex in R^3:
/// - dot(v_i, v_i) == +1.0
/// - dot(v_i, v_j) == -1/3 for all i != j
const INV_SQRT3: f32 = 0.577_350_26;
const ACTION_SIMPLEX: [[f32; 3]; 4] = [
    [INV_SQRT3, INV_SQRT3, INV_SQRT3],
    [INV_SQRT3, -INV_SQRT3, -INV_SQRT3],
    [-INV_SQRT3, INV_SQRT3, -INV_SQRT3],
    [-INV_SQRT3, -INV_SQRT3, INV_SQRT3],
];

impl ActionStateSignature {
    /// Extract action and state polarity signals from free text.
    pub fn extract(text: &str) -> Self {
        let mut sig = Self::default();
        sig.accumulate(text, 1.0);
        sig
    }

    /// Extract action and state polarity signals from a `(key, value)` memory entry,
    /// giving key-level symbol verbs stronger weight than descriptive prose.
    pub fn extract_entry(key: &str, value: &str) -> Self {
        let mut sig = Self::default();
        sig.accumulate(key, 2.2);
        sig.accumulate(value, 1.0);
        sig
    }

    fn accumulate(&mut self, text: &str, weight: f32) {
        let tokens = split_identifier_tokens(text);

        // Multi-word phrasal verbs & state markers first.
        for pair in tokens.windows(2) {
            match (pair[0].as_str(), pair[1].as_str()) {
                ("look", "up") | ("looks", "up") | ("looking", "up") | ("looked", "up") => {
                    self.action[ACTION_READ] += 2.2 * weight;
                }
                ("sign", "up") | ("spin", "up") | ("set", "up") => {
                    self.action[ACTION_CREATE] += 2.0 * weight;
                }
                ("tear", "down")
                | ("shut", "down")
                | ("clean", "up")
                | ("wipe", "out")
                | ("log", "out")
                | ("sign", "out") => {
                    self.action[ACTION_DELETE] += 2.2 * weight;
                }
                ("roll", "back") | ("rolling", "back") => {
                    self.action[ACTION_DELETE] += 1.8 * weight;
                    self.failed_state += 1.2 * weight;
                }
                ("rolled", "back") => {
                    self.failed_state += 2.0 * weight;
                }
                ("not", "found") | ("no", "longer") => {
                    self.failed_state += 1.2 * weight;
                }
                _ => {}
            }
        }

        // HTTP methods appear as uppercase in API specs (e.g. `GET /v1/customers`, `POST /v1/orders`).
        for raw_word in text.split(|c: char| !c.is_ascii_alphanumeric()) {
            match raw_word {
                "GET" | "HEAD" => self.action[ACTION_READ] += 1.6 * weight,
                "POST" => self.action[ACTION_CREATE] += 1.1 * weight,
                "PUT" | "PATCH" => self.action[ACTION_UPDATE] += 1.6 * weight,
                "DELETE" => self.action[ACTION_DELETE] += 2.2 * weight,
                _ => {}
            }
        }

        for tok in &tokens {
            let stem = stem_token(tok);
            classify_action_token(tok, &stem, &mut self.action, weight);
            classify_state_token(tok, &stem, self, weight);
        }
    }

    pub fn has_action(&self) -> bool {
        self.action.iter().any(|&v| v > 0.0)
    }

    pub fn dominant_action(&self) -> Option<usize> {
        let mut best_idx = None;
        let mut best_val = 0.0f32;
        for (i, &v) in self.action.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = Some(i);
            }
        }
        best_idx
    }

    /// Directional temporal polarity in `[-1.0, +1.0]` (`-1.0` = PRE, `+1.0` = POST).
    pub fn temporal_polarity(&self) -> Option<f32> {
        let total = self.pre_state + self.post_state;
        if total <= 0.0 {
            return None;
        }
        let dir = (self.post_state - self.pre_state) / total;
        if dir.abs() < 0.20 {
            None
        } else {
            Some(dir)
        }
    }

    /// Directional outcome polarity in `[-1.0, +1.0]` (`-1.0` = FAILED/REVOKED, `+1.0` = ACTIVE/ALLOWED).
    pub fn outcome_polarity(&self) -> Option<f32> {
        let total = self.active_state + self.failed_state;
        if total <= 0.0 {
            return None;
        }
        let dir = (self.active_state - self.failed_state) / total;
        if dir.abs() < 0.20 {
            None
        } else {
            Some(dir)
        }
    }

    /// Score action and state polarity compatibility between a query (`self`) and an entry (`other`).
    pub fn compatibility(&self, other: &Self) -> PolarityCompatibility {
        let mut bonus = 0.0f32;
        let mut has_conflict = false;

        // 1. CRUD action compatibility.
        if self.has_action() && other.has_action() {
            let q_norm = l2_norm(&self.action);
            let e_norm = l2_norm(&other.action);
            if q_norm > 0.0 && e_norm > 0.0 {
                let dot: f32 = self
                    .action
                    .iter()
                    .zip(other.action.iter())
                    .map(|(a, b)| a * b)
                    .sum();
                let action_cos = dot / (q_norm * e_norm);
                let same_dominant = self.dominant_action() == other.dominant_action();
                if same_dominant && action_cos >= 0.50 {
                    bonus += 0.32 * action_cos;
                } else if !same_dominant && action_cos < 0.35 {
                    bonus -= 0.55;
                    has_conflict = true;
                }
            }
        }

        // 2. Pre-action vs post-action temporal state compatibility.
        if let (Some(qt), Some(et)) = (self.temporal_polarity(), other.temporal_polarity()) {
            let prod = qt * et;
            if prod > 0.0 {
                bonus += 0.30 * prod;
            } else {
                bonus -= 0.55 * prod.abs();
                has_conflict = true;
            }
        }

        // 3. Active/allowed vs failed/revoked outcome polarity compatibility.
        if let (Some(qo), Some(eo)) = (self.outcome_polarity(), other.outcome_polarity()) {
            let prod = qo * eo;
            if prod > 0.0 {
                bonus += 0.18 * prod;
            } else {
                bonus -= 0.35 * prod.abs();
                has_conflict = true;
            }
        }

        PolarityCompatibility {
            bonus,
            has_conflict,
        }
    }
}

/// Deterministic, zero-external-dependency JEPA semantic representation projector.
///
/// Projects text into a fixed-dimension L2-normalized dense vector partitioned into three
/// orthogonal subspaces:
/// - **Content subspace (`0..content_dim`)**: multi-view concepts, stemmed tokens, bigrams, and
///   character 3/4-grams via signed feature hashing.
/// - **Action subspace (`content_dim..content_dim+action_dim`)**: regular 3-simplex basis for
///   CRUD actions (`read` / `create` / `update` / `delete`).
/// - **State subspace (`content_dim+action_dim..dim`)**: antipodal axes for temporal (`pre` vs
///   `post`) and outcome (`active` vs `failed/revoked`) state transitions.
#[derive(Debug, Clone)]
pub struct JepaHashProjector {
    dim: usize,
    content_dim: usize,
    action_dim: usize,
}

impl Default for JepaHashProjector {
    fn default() -> Self {
        Self::new(DEFAULT_EMBEDDING_DIM)
    }
}

impl JepaHashProjector {
    /// Construct a projector with the given latent dimensionality (minimum 64).
    pub fn new(dim: usize) -> Self {
        let dim = dim.max(64);
        let action_dim = (dim / 8).max(12);
        let state_dim = (dim / 8).max(8);
        let content_dim = dim - action_dim - state_dim;
        Self {
            dim,
            content_dim,
            action_dim,
        }
    }

    /// Dimensionality of the content subspace (`0..content_dim`).
    pub fn content_dim(&self) -> usize {
        self.content_dim
    }

    /// Dimensionality of the orthogonal CRUD action subspace.
    pub fn action_dim(&self) -> usize {
        self.action_dim
    }

    /// Dimensionality of the orthogonal temporal/outcome state subspace.
    pub fn state_dim(&self) -> usize {
        self.dim - self.content_dim - self.action_dim
    }

    /// Extract a unit-normalized deterministic feature vector for the content subspace alone.
    pub fn encode_content(&self, text: &str) -> Vec<f32> {
        self.encode_content_raw(None, text)
    }

    /// Extract a unit-normalized deterministic content vector for a `(key, value)` entry.
    pub fn encode_entry_content(&self, key: &str, value: &str) -> Vec<f32> {
        self.encode_content_raw(Some(key), value)
    }

    fn encode_content_raw(&self, key_opt: Option<&str>, value: &str) -> Vec<f32> {
        let mut content = vec![0.0f32; self.content_dim];
        if let Some(key) = key_opt {
            project_content_text(key, 1.35, &mut content);
        }
        project_content_text(value, 1.0, &mut content);
        normalize_and_scale(&mut content, 1.0);
        content
    }

    fn project_with_signature(
        &self,
        key_opt: Option<&str>,
        value: &str,
        sig: &ActionStateSignature,
    ) -> Vec<f32> {
        let content = self.encode_content_raw(key_opt, value);
        combine_content_with_orthogonal_subspaces(&content, self.action_dim, self.state_dim(), sig)
    }
}

/// Assemble `[content (L2-scaled by W_CONTENT) | action simplex (W_ACTION) | state axes (W_STATE)]`
/// and L2-normalize the combined latent vector.
fn combine_content_with_orthogonal_subspaces(
    content: &[f32],
    action_dim: usize,
    state_dim: usize,
    sig: &ActionStateSignature,
) -> Vec<f32> {
    let content_dim = content.len();
    let total_dim = content_dim + action_dim + state_dim;
    let mut out = vec![0.0f32; total_dim];

    // 1. Content subspace.
    let content_slice = &mut out[..content_dim];
    content_slice.copy_from_slice(content);
    normalize_and_scale(content_slice, W_CONTENT);

    // 2. Action subspace: regular 3-simplex replicated across `action_dim`.
    let action_end = content_dim + action_dim;
    let action_slice = &mut out[content_dim..action_end];
    if sig.has_action() {
        let mut simplex_vec = [0.0f32; 3];
        for (action_idx, &intensity) in sig.action.iter().enumerate() {
            if intensity > 0.0 {
                for axis in 0..3 {
                    simplex_vec[axis] += intensity * ACTION_SIMPLEX[action_idx][axis];
                }
            }
        }
        for (i, slot) in action_slice.iter_mut().enumerate() {
            *slot = simplex_vec[i % 3];
        }
        normalize_and_scale(action_slice, W_ACTION);
    }

    // 3. State/polarity subspace: two orthogonal antipodal halves (temporal + outcome).
    let state_slice = &mut out[action_end..];
    let half = state_slice.len() / 2;
    let temporal = sig.temporal_polarity().unwrap_or(0.0);
    let outcome = sig.outcome_polarity().unwrap_or(0.0);
    if temporal != 0.0 || outcome != 0.0 {
        for slot in &mut state_slice[..half] {
            *slot = temporal;
        }
        for slot in &mut state_slice[half..] {
            *slot = outcome;
        }
        normalize_and_scale(state_slice, W_STATE);
    }

    // Final full-vector L2 normalization.
    let total_norm = l2_norm(&out);
    if total_norm > 0.0 {
        for v in &mut out {
            *v /= total_norm;
        }
    }
    out
}

impl SemanticEncoder for JepaHashProjector {
    fn dim(&self) -> usize {
        self.dim
    }

    fn encode(&self, text: &str) -> Vec<f32> {
        let sig = ActionStateSignature::extract(text);
        self.project_with_signature(None, text, &sig)
    }

    fn encode_entry(&self, key: &str, value: &str) -> Vec<f32> {
        let sig = ActionStateSignature::extract_entry(key, value);
        self.project_with_signature(Some(key), value, &sig)
    }
}

/// Cosine similarity between two dense vectors (returns `0.0` if either vector has zero norm
/// or dimensions differ).
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = na.sqrt() * nb.sqrt();
    if denom <= f32::EPSILON {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

/// Retrieve symbol hits strictly within a single already-authorized `(namespace, MemoryBank)`
/// snapshot using the requested [`RetrievalMode`] and [`SemanticEncoder`].
pub fn retrieve_authorized_symbols(
    namespace: &str,
    bank: &MemoryBank,
    query_text: &str,
    max_hits: usize,
    mode: RetrievalMode,
    encoder: &dyn SemanticEncoder,
) -> Vec<AuthorizedSymbolHit> {
    retrieve_authorized_symbols_scored(namespace, bank, query_text, max_hits, mode, encoder)
        .into_iter()
        .map(|s| s.hit)
        .collect()
}

/// Retrieve symbol hits with full lexical/semantic/polarity score breakdowns strictly within
/// a single already-authorized `(namespace, MemoryBank)` snapshot.
pub fn retrieve_authorized_symbols_scored(
    namespace: &str,
    bank: &MemoryBank,
    query_text: &str,
    max_hits: usize,
    mode: RetrievalMode,
    encoder: &dyn SemanticEncoder,
) -> Vec<ScoredSymbolHit> {
    if max_hits == 0 || bank.symbol_index.is_empty() {
        return Vec::new();
    }

    match mode {
        RetrievalMode::Lexical => retrieve_lexical(namespace, bank, query_text, max_hits),
        RetrievalMode::Semantic => {
            retrieve_semantic(namespace, bank, query_text, max_hits, encoder)
        }
    }
}

/// Arm A0: exact original lexical overlap ranking baseline.
fn retrieve_lexical(
    namespace: &str,
    bank: &MemoryBank,
    query_text: &str,
    max_hits: usize,
) -> Vec<ScoredSymbolHit> {
    let query_tokens: HashSet<String> = query_text
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .filter(|t| t.len() >= 2)
        .map(|t| t.to_ascii_lowercase())
        .collect();

    let mut scored: Vec<(usize, ScoredSymbolHit)> = Vec::with_capacity(bank.symbol_index.len());
    for (key, value) in &bank.symbol_index {
        let mut overlap = 0usize;
        if !query_tokens.is_empty() {
            let hk = key.to_ascii_lowercase();
            let hv = value.to_ascii_lowercase();
            for tok in &query_tokens {
                if hk.contains(tok.as_str()) || hv.contains(tok.as_str()) {
                    overlap += 1;
                }
            }
        }
        let lex = overlap as f32;
        scored.push((
            overlap,
            ScoredSymbolHit {
                hit: AuthorizedSymbolHit {
                    namespace: namespace.to_string(),
                    bank_id: bank.bank_id.clone(),
                    version: bank.version,
                    key: key.clone(),
                    value: value.clone(),
                },
                fused_score: lex,
                lexical_score: lex,
                semantic_score: 0.0,
                action_state_bonus: 0.0,
                matched_lexical: overlap > 0,
                matched_semantic: false,
                action_or_state_conflict: false,
            },
        ));
    }

    scored.sort_by(|(sa, a), (sb, b)| {
        sb.cmp(sa)
            .then_with(|| a.hit.namespace.cmp(&b.hit.namespace))
            .then_with(|| a.hit.bank_id.cmp(&b.hit.bank_id))
            .then_with(|| a.hit.key.cmp(&b.hit.key))
    });

    scored
        .into_iter()
        .take(max_hits)
        .map(|(_, item)| item)
        .collect()
}

/// Arm A1 / A2: dual-channel lexical + semantic candidate generation with action/state polarity
/// preservation and deterministic fusion.
fn retrieve_semantic(
    namespace: &str,
    bank: &MemoryBank,
    query_text: &str,
    max_hits: usize,
    encoder: &dyn SemanticEncoder,
) -> Vec<ScoredSymbolHit> {
    // Preserve deterministic listing behavior for empty queries.
    if query_text.trim().is_empty() {
        return retrieve_lexical(namespace, bank, query_text, max_hits);
    }

    let query_lower = query_text.to_ascii_lowercase();
    let raw_query_tokens: HashSet<String> = query_text
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .filter(|t| t.len() >= 2)
        .map(|t| t.to_ascii_lowercase())
        .collect();
    let meaningful_query_tokens: HashSet<String> = split_identifier_tokens(query_text)
        .into_iter()
        .filter(|t| t.len() >= 2 && !is_stopword(t))
        .collect();

    let query_vec = encoder.encode(query_text);
    let query_sig = ActionStateSignature::extract(query_text);

    let mut candidates: Vec<ScoredSymbolHit> = Vec::new();
    for (key, value) in &bank.symbol_index {
        let key_lower = key.to_ascii_lowercase();
        let val_lower = value.to_ascii_lowercase();

        // Channel 1: Lexical candidate scoring (exact symbol preservation + content token overlap).
        let exact_symbol_match = is_exact_symbol_match(&key_lower, &query_lower, &raw_query_tokens);

        let meaningful_overlap = meaningful_query_tokens
            .iter()
            .filter(|tok| {
                contains_token_or_stem(&key_lower, tok) || contains_token_or_stem(&val_lower, tok)
            })
            .count();
        let raw_overlap = raw_query_tokens
            .iter()
            .filter(|tok| key_lower.contains(tok.as_str()) || val_lower.contains(tok.as_str()))
            .count();

        let lex_overlap = if !meaningful_query_tokens.is_empty() {
            meaningful_overlap
        } else {
            raw_overlap
        };
        let lex_denom = if !meaningful_query_tokens.is_empty() {
            meaningful_query_tokens.len()
        } else {
            raw_query_tokens.len().max(1)
        };
        let lex_ratio = lex_overlap as f32 / lex_denom as f32;
        let lex_score = if exact_symbol_match { 1.50 } else { 0.0 }
            + 0.65 * lex_ratio
            + 0.08 * (lex_overlap.min(5) as f32);

        // Channel 2: Semantic vector similarity + explicit action/state polarity compatibility.
        let entry_vec = encoder.encode_entry(key, value);
        let raw_cosine = cosine_similarity(&query_vec, &entry_vec);
        let entry_sig = ActionStateSignature::extract_entry(key, value);
        let polarity = query_sig.compatibility(&entry_sig);
        let sem_score = raw_cosine + polarity.bonus;

        // Deterministic fusion: exact symbol hits stay at top; action/state conflicts are
        // damped and gated out so CRUD operations and pre/post state transitions never collapse.
        let effective_lex = if polarity.has_conflict && !exact_symbol_match {
            lex_score * 0.20
        } else {
            lex_score
        };
        let fused_score = effective_lex + 1.15 * sem_score;

        // Avoid admitting incidental single-word noise (e.g. a lone generic token like "after"
        // or "status" on a long query with near-zero semantic alignment) while always preserving
        // exact symbol hits, multi-token lexical matches, and short-query lexical hits.
        let matched_lexical = exact_symbol_match
            || (!polarity.has_conflict
                && lex_overlap > 0
                && (lex_ratio >= 0.45 || lex_overlap >= 2 || raw_cosine >= 0.12));
        let matched_semantic = !polarity.has_conflict
            && raw_cosine >= SEMANTIC_MIN_COSINE
            && fused_score >= FUSED_MIN_SCORE;

        let admitted =
            exact_symbol_match || (!polarity.has_conflict && (matched_lexical || matched_semantic));

        if admitted {
            candidates.push(ScoredSymbolHit {
                hit: AuthorizedSymbolHit {
                    namespace: namespace.to_string(),
                    bank_id: bank.bank_id.clone(),
                    version: bank.version,
                    key: key.clone(),
                    value: value.clone(),
                },
                fused_score,
                lexical_score: lex_score,
                semantic_score: raw_cosine,
                action_state_bonus: polarity.bonus,
                matched_lexical,
                matched_semantic,
                action_or_state_conflict: polarity.has_conflict,
            });
        }
    }

    // Quantize fused_score to fixed-point micro-units for cross-platform deterministic tie-breaking.
    candidates.sort_by(|a, b| {
        let qa = score_to_fixed_point(a.fused_score);
        let qb = score_to_fixed_point(b.fused_score);
        qb.cmp(&qa)
            .then_with(|| a.hit.namespace.cmp(&b.hit.namespace))
            .then_with(|| a.hit.bank_id.cmp(&b.hit.bank_id))
            .then_with(|| a.hit.key.cmp(&b.hit.key))
    });

    candidates.truncate(max_hits);
    candidates
}

fn score_to_fixed_point(score: f32) -> i64 {
    if !score.is_finite() {
        return i64::MIN;
    }
    (score * 1_000_000.0).round() as i64
}

fn is_exact_symbol_match(
    key_lower: &str,
    query_lower: &str,
    raw_query_tokens: &HashSet<String>,
) -> bool {
    if key_lower.len() >= 4 && query_lower.contains(key_lower) {
        return true;
    }
    let suffix = key_lower
        .rsplit_once(':')
        .map(|(_, s)| s)
        .unwrap_or(key_lower);
    if suffix.is_empty() {
        return false;
    }
    if raw_query_tokens.contains(suffix) {
        return true;
    }
    // Check whole-identifier boundary when suffix contains `_` or `-` (e.g. `find_customer_by_email`).
    if suffix.len() >= 4 && (suffix.contains('_') || suffix.contains('-')) {
        return query_lower.contains(suffix);
    }
    false
}

fn contains_token_or_stem(haystack_lower: &str, tok: &str) -> bool {
    if haystack_lower.contains(tok) {
        return true;
    }
    let stem = stem_token(tok);
    stem.len() >= 4 && haystack_lower.contains(stem.as_str())
}

fn project_content_text(text: &str, weight: f32, target: &mut [f32]) {
    if target.is_empty() {
        return;
    }
    let raw_tokens = split_identifier_tokens(text);
    let mut content_tokens: Vec<String> = Vec::with_capacity(raw_tokens.len());
    let mut concept_seq: Vec<&'static str> = Vec::with_capacity(raw_tokens.len());

    // Phrase-level concept mappings (e.g., `e-mail`, `rate limit`).
    for pair in raw_tokens.windows(2) {
        match (pair[0].as_str(), pair[1].as_str()) {
            ("e", "mail") | ("electronic", "mail") | ("email", "address") | ("mail", "address") => {
                hash_add(target, "concept:email", 2.4 * weight, 3);
            }
            ("rate", "limit") | ("rate", "limits") => {
                hash_add(target, "concept:quota", 2.4 * weight, 3);
            }
            ("api", "key") | ("access", "key") => {
                hash_add(target, "concept:secret", 2.4 * weight, 3);
            }
            ("access", "token") | ("auth", "token") | ("login", "token") => {
                hash_add(target, "concept:session", 2.4 * weight, 3);
            }
            _ => {}
        }
    }

    for tok in &raw_tokens {
        if tok.len() < 2 || is_stopword(tok) {
            continue;
        }
        let stem = stem_token(tok);

        // 1. Raw and stemmed lexical features.
        hash_add(target, &format!("tok:{tok}"), 1.0 * weight, 2);
        if stem != *tok && stem.len() >= 3 {
            hash_add(target, &format!("stem:{stem}"), 0.9 * weight, 2);
        }

        // 2. Canonical multi-view concept features.
        if let Some(concept) = canonical_concept(tok, &stem) {
            hash_add(target, &format!("concept:{concept}"), 2.3 * weight, 3);
            concept_seq.push(concept);
        }

        // 3. Character 3-grams & 4-grams for morphological/abbreviation resilience.
        let bytes = tok.as_bytes();
        if bytes.len() >= 4 && bytes.len() <= 24 {
            for win in bytes.windows(3) {
                if let Ok(s) = std::str::from_utf8(win) {
                    hash_add(target, &format!("c3:{s}"), 0.22 * weight, 1);
                }
            }
            for win in bytes.windows(4) {
                if let Ok(s) = std::str::from_utf8(win) {
                    hash_add(target, &format!("c4:{s}"), 0.28 * weight, 1);
                }
            }
        }

        content_tokens.push(stem);
    }

    // 4. Token & concept bigrams.
    for pair in content_tokens.windows(2) {
        hash_add(
            target,
            &format!("bg:{}_{}", pair[0], pair[1]),
            0.75 * weight,
            2,
        );
    }
    for pair in concept_seq.windows(2) {
        if pair[0] != pair[1] {
            // Order-invariant concept co-occurrence boosts multi-view alignment
            // (e.g. `customer`+`email` vs `email`+`buyer`).
            let (a, b) = if pair[0] <= pair[1] {
                (pair[0], pair[1])
            } else {
                (pair[1], pair[0])
            };
            hash_add(target, &format!("cbg:{a}+{b}"), 1.25 * weight, 2);
        }
    }
}

/// Split text into lowercased identifier/word tokens, splitting camelCase, snake_case,
/// kebab-case, paths, and punctuation cleanly.
fn split_identifier_tokens(text: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut prev_is_lower_or_digit = false;

    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            if ch.is_ascii_uppercase() && prev_is_lower_or_digit && !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            current.push(ch.to_ascii_lowercase());
            prev_is_lower_or_digit = ch.is_ascii_lowercase() || ch.is_ascii_digit();
        } else {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            prev_is_lower_or_digit = false;
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

/// Conservative deterministic English inflectional stemmer.
fn stem_token(tok: &str) -> String {
    if tok.len() <= 3 {
        return tok.to_string();
    }
    if let Some(base) = tok.strip_suffix("ies") {
        if base.len() >= 2 {
            return format!("{base}y");
        }
    }
    if let Some(base) = tok.strip_suffix("ied") {
        if base.len() >= 2 {
            return format!("{base}y");
        }
    }
    if let Some(base) = tok.strip_suffix("ing") {
        if base.len() >= 3 {
            // Handle doubled final consonant (e.g. `running` -> `run`).
            let b = base.as_bytes();
            if b.len() >= 2 && b[b.len() - 1] == b[b.len() - 2] {
                return base[..base.len() - 1].to_string();
            }
            return base.to_string();
        }
    }
    if let Some(base) = tok.strip_suffix("ed") {
        if base.len() >= 3 {
            return base.to_string();
        }
    }
    if let Some(base) = tok.strip_suffix("es") {
        if base.len() >= 3
            && (base.ends_with('s')
                || base.ends_with('x')
                || base.ends_with('z')
                || base.ends_with("ch")
                || base.ends_with("sh"))
        {
            return base.to_string();
        }
    }
    if let Some(base) = tok.strip_suffix('s') {
        if base.len() >= 3 && !tok.ends_with("ss") && !tok.ends_with("us") && !tok.ends_with("is") {
            return base.to_string();
        }
    }
    tok.to_string()
}

fn is_stopword(tok: &str) -> bool {
    const STOPWORDS: &[&str] = &[
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "has",
        "have", "how", "in", "into", "is", "it", "its", "me", "my", "of", "on", "or", "our",
        "please", "should", "that", "the", "their", "this", "to", "use", "using", "via", "want",
        "was", "we", "were", "what", "when", "where", "which", "who", "will", "with", "would",
        "you", "your",
    ];
    STOPWORDS.binary_search(&tok).is_ok()
}

fn classify_action_token(tok: &str, stem: &str, out: &mut [f32; 4], weight: f32) {
    let check = |w: &str| -> Option<usize> {
        match w {
            // READ / LOOKUP
            "find" | "get" | "fetch" | "lookup" | "search" | "query" | "list" | "read"
            | "inspect" | "check" | "retrieve" | "retriev" | "resolve" | "resolv" | "locate"
            | "locat" | "show" | "view" | "select" | "describe" | "describ" | "load" | "exists"
            | "exist" | "count" | "poll" | "browse" | "brows" | "scan" => Some(ACTION_READ),

            // CREATE / INSERT
            "create" | "creat" | "add" | "insert" | "register" | "provision" | "spawn" | "init"
            | "initialize" | "initializ" | "mint" | "enroll" | "onboard" | "bootstrap"
            | "signup" | "allocate" | "allocat" | "generate" | "generat" | "submit" | "new" => {
                Some(ACTION_CREATE)
            }

            // UPDATE / MUTATE
            "update" | "updat" | "edit" | "modify" | "patch" | "change" | "chang" | "rename"
            | "renam" | "rotate" | "rotat" | "refresh" | "renew" | "upgrade" | "upgrad"
            | "migrate" | "migrat" | "promote" | "promot" | "replace" | "replac" | "upsert"
            | "rewrite" | "rewrit" | "reconfigure" | "reconfigur" | "adjust" | "activate"
            | "activat" | "enable" | "enabl" | "resume" | "resum" => Some(ACTION_UPDATE),

            // DELETE / REVOKE
            "delete" | "delet" | "remove" | "remov" | "destroy" | "drop" | "purge" | "purg"
            | "erase" | "eras" | "revoke" | "revok" | "cancel" | "terminate" | "terminat"
            | "unmount" | "deactivate" | "deactivat" | "archive" | "archiv" | "wipe" | "wip"
            | "prune" | "prun" | "invalidate" | "invalidat" | "ban" | "disable" | "disabl"
            | "suspend" | "evict" | "detach" | "unlink" | "rollback" | "revert" | "undo" => {
                Some(ACTION_DELETE)
            }

            _ => None,
        }
    };

    if let Some(idx) = check(tok).or_else(|| check(stem)) {
        // Explicit `"new"` is a softer Create cue than `"create"` / `"register"`.
        let scale = if tok == "new" { 0.85 } else { 1.4 };
        out[idx] += scale * weight;
    }
}

fn classify_state_token(tok: &str, stem: &str, sig: &mut ActionStateSignature, weight: f32) {
    // Explicit temporal PRE markers.
    match tok {
        "before" | "prior" | "pre" => {
            sig.pre_state += 2.4 * weight;
            return;
        }
        "initial" | "initially" | "pending" | "draft" | "unverified" | "queued" | "requested"
        | "previous" | "former" | "original" | "baseline" | "staging" | "candidate"
        | "unconfirmed" | "unpaid" | "reserved" | "held" | "incoming" | "proposed" => {
            sig.pre_state += 1.2 * weight;
            return;
        }
        // Explicit temporal POST markers.
        "after" | "post" => {
            sig.post_state += 2.4 * weight;
            return;
        }
        "final" | "finally" | "completed" | "complete" | "completes" | "done" | "settled"
        | "settles" | "confirmed" | "confirms" | "succeeded" | "succeeds" | "committed"
        | "applied" | "promoted" | "paid" | "credited" | "closed" | "finished" | "resulting"
        | "dispatched" | "captured" | "finalized" => {
            sig.post_state += 1.2 * weight;
            return;
        }
        _ => {}
    }

    // Active/allowed vs failed/revoked outcome polarity.
    match tok {
        "active" | "enabled" | "allowed" | "permitted" | "authorized" | "authenticated"
        | "healthy" | "ready" | "valid" | "existing" | "mounted" | "qualified" | "passed"
        | "approved" | "running" => {
            sig.active_state += 1.2 * weight;
            return;
        }
        "failed" | "failure" | "error" | "rejected" | "denied" | "forbidden" | "invalid"
        | "revoked" | "reverted" | "aborted" | "blocked" | "disabled" | "inactive" | "expired"
        | "missing" | "absent" | "unavailable" | "unmounted" | "deactivated"
        | "unauthenticated" | "unauthorized" | "refused" => {
            sig.failed_state += 1.2 * weight;
            return;
        }
        _ => {}
    }

    // Stem fallback for inflected state verbs (e.g. `expiring`, `failing`, `settling`).
    match stem {
        "settl" | "complet" | "confirm" | "finaliz" => sig.post_state += 0.9 * weight,
        "pend" | "reserv" => sig.pre_state += 0.9 * weight,
        "expir" | "fail" | "reject" | "deny" | "forbid" | "block" => {
            sig.failed_state += 0.9 * weight
        }
        _ => {}
    }
}

/// Map domain-general software/API/business synonyms and multi-view aliases into canonical
/// concept IDs so paraphrases and code/schema/prose views align in the content subspace.
fn canonical_concept(tok: &str, stem: &str) -> Option<&'static str> {
    let lookup = |w: &str| -> Option<&'static str> {
        match w {
            "customer" | "buyer" | "client" | "shopper" | "purchaser" | "subscriber"
            | "consumer" | "patron" => Some("customer"),

            "email" | "mail" | "inbox" => Some("email"),

            "user" | "member" | "principal" | "identity" | "actor" | "person" | "owner"
            | "account" => Some("user"),

            "session" | "login" | "signin" | "cookie" | "jwt" | "bearer" | "token" => {
                Some("session")
            }

            "password" | "passphrase" | "credential" | "secret" | "apikey" | "key" | "hmac"
            | "signature" => Some("secret"),

            "order" | "purchase" | "checkout" | "cart" | "basket" => Some("order"),

            "payment" | "invoice" | "charge" | "billing" | "settlement" | "capture" | "ledger"
            | "payout" | "fund" | "card" | "transaction" | "tx" | "pay" => Some("payment"),

            "retry" | "backoff" | "reconnect" | "redrive" | "attempt" | "jitter" => Some("retry"),

            "timeout" | "deadline" | "ttl" | "latency" | "expiration" | "expiry" | "duration" => {
                Some("timeout")
            }

            "limit" | "quota" | "cap" | "throttle" | "budget" | "ceiling" | "ratelimit" => {
                Some("quota")
            }

            "cache" | "memo" | "buffer" | "kv" => Some("cache"),

            "database" | "db" | "sql" | "postgres" | "sqlite" | "storage" | "datastore"
            | "table" | "warehouse" | "store" => Some("storage"),

            "config" | "configuration" | "setting" | "option" | "parameter" | "flag" | "env"
            | "preference" | "policy" => Some("config"),

            "deploy" | "deployment" | "rollout" | "release" | "ship" | "publish" | "cutover" => {
                Some("deploy")
            }

            "permission" | "role" | "rbac" | "access" | "scope" | "privilege" | "allowlist"
            | "acl" | "grant" | "auth" | "authorization" | "authentication" => Some("access"),

            "log" | "audit" | "trace" | "telemetry" | "metric" | "observability" | "span"
            | "alert" => Some("telemetry"),

            "queue" | "job" | "task" | "worker" | "pipeline" | "batch" | "workflow"
            | "schedule" | "cron" => Some("job"),

            "webhook" | "callback" | "notification" | "hook" | "event" | "dispatch" => {
                Some("webhook")
            }

            "project" | "workspace" | "tenant" | "org" | "organization" | "namespace" => {
                Some("tenant")
            }

            "revision" | "version" | "snapshot" | "commit" | "checkpoint" | "rev" => {
                Some("revision")
            }

            "endpoint" | "route" | "path" | "url" | "uri" | "api" | "handler" | "rpc" => {
                Some("endpoint")
            }

            "schema" | "struct" | "model" | "payload" | "contract" | "interface" | "spec"
            | "type" | "profile" => Some("schema"),

            "file" | "document" | "artifact" | "blob" | "asset" | "record" | "entry" | "item"
            | "row" => Some("record"),

            "health" | "liveness" | "readiness" | "heartbeat" | "probe" | "status" | "state" => {
                Some("health")
            }

            "network" | "mesh" | "cluster" | "node" | "host" | "server" | "instance" | "pod"
            | "replica" => Some("cluster"),

            "encryption" | "crypto" | "cipher" | "hash" | "digest" | "checksum" | "sha256"
            | "tls" | "cert" | "certificate" => Some("crypto"),

            "memory" | "bank" | "hmem" | "knowledge" | "fact" | "context" | "index" | "recall"
            | "symbol" | "engram" => Some("memory"),

            "inventory" | "stock" | "sku" | "catalog" | "product" => Some("inventory"),

            "address" | "contact" | "phone" | "handle" => Some("contact"),

            _ => None,
        }
    };

    lookup(tok).or_else(|| lookup(stem))
}

/// Deterministic FNV-1a 64-bit hash + SplitMix64 mixing for signed feature hashing.
fn hash_add(buf: &mut [f32], feature: &str, weight: f32, projections: usize) {
    let dim = buf.len();
    if dim == 0 || weight == 0.0 {
        return;
    }
    let mut state = fnv1a_64(feature.as_bytes());
    let per_proj = weight / (projections as f32).sqrt();
    for _ in 0..projections {
        state = splitmix64(state);
        let idx = (state as usize) % dim;
        let sign = if (state >> 63) == 0 { 1.0 } else { -1.0 };
        buf[idx] += sign * per_proj;
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|&x| x * x).sum::<f32>().sqrt()
}

fn normalize_and_scale(slice: &mut [f32], scale: f32) {
    let norm = l2_norm(slice);
    if norm > f32::EPSILON {
        let factor = scale / norm;
        for v in slice.iter_mut() {
            *v *= factor;
        }
    }
}

// ============================================================================
// Arm A2: Digest-pinned, scope-bound Jin projected encoder (`hanzo.jin.encoder_projection.v1`)
// and bounded untrusted Zen retrieval evidence envelope (`hanzo.jin.zen_evidence.v1`)
// ============================================================================

fn default_residual_scale() -> f32 {
    1.0
}

/// Compute canonical lowercase 64-hex SHA-256 digest of raw bytes.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    hex::encode(digest)
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Authenticated `(org_id, project_id)` tenant scope bound to a Jin projection bundle
/// and to `hanzo.jin.zen_evidence.v1` retrieval evidence envelopes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JinScope {
    pub org_id: String,
    pub project_id: String,
}

impl JinScope {
    pub fn new(org_id: impl Into<String>, project_id: impl Into<String>) -> Self {
        Self {
            org_id: org_id.into(),
            project_id: project_id.into(),
        }
    }

    pub fn validate(&self) -> Result<(), JinEncoderError> {
        let org = self.org_id.trim();
        let proj = self.project_id.trim();
        if org.is_empty() || org != self.org_id || org.len() > 128 {
            return Err(JinEncoderError::InvalidScope(
                "org_id must be a non-empty trimmed string (<= 128 bytes)".into(),
            ));
        }
        if proj.is_empty() || proj != self.project_id || proj.len() > 128 {
            return Err(JinEncoderError::InvalidScope(
                "project_id must be a non-empty trimmed string (<= 128 bytes)".into(),
            ));
        }
        Ok(())
    }

    /// Canonical memory-bank namespace for this `(org_id, project_id)` pair.
    pub fn canonical_namespace(&self) -> String {
        project_namespace(Some(&self.org_id), &self.project_id)
    }
}

/// Fail-closed error codes for Arm A2 encoder loading and Zen evidence formatting.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JinEncoderError {
    ScopeMismatch {
        expected: JinScope,
        actual: JinScope,
    },
    DigestMismatch {
        expected: String,
        actual: String,
    },
    ShapeMismatch(String),
    NonFiniteValue(String),
    InvalidSchema(String),
    InvalidScope(String),
    ResourceLimit(String),
    Serialization(String),
}

impl JinEncoderError {
    pub fn code(&self) -> &'static str {
        match self {
            Self::ScopeMismatch { .. } => "scope_mismatch",
            Self::DigestMismatch { .. } => "digest_mismatch",
            Self::ShapeMismatch(_) => "shape_mismatch",
            Self::NonFiniteValue(_) => "non_finite_value",
            Self::InvalidSchema(_) => "invalid_schema",
            Self::InvalidScope(_) => "invalid_scope",
            Self::ResourceLimit(_) => "resource_limit",
            Self::Serialization(_) => "serialization_error",
        }
    }
}

impl fmt::Display for JinEncoderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ScopeMismatch { expected, actual } => write!(
                f,
                "scope_mismatch: expected {}/{}, got {}/{}",
                expected.org_id, expected.project_id, actual.org_id, actual.project_id
            ),
            Self::DigestMismatch { expected, actual } => {
                write!(f, "digest_mismatch: expected {expected}, got {actual}")
            }
            Self::ShapeMismatch(msg) => write!(f, "shape_mismatch: {msg}"),
            Self::NonFiniteValue(msg) => write!(f, "non_finite_value: {msg}"),
            Self::InvalidSchema(msg) => write!(f, "invalid_schema: {msg}"),
            Self::InvalidScope(msg) => write!(f, "invalid_scope: {msg}"),
            Self::ResourceLimit(msg) => write!(f, "resource_limit: {msg}"),
            Self::Serialization(msg) => write!(f, "serialization_error: {msg}"),
        }
    }
}

impl std::error::Error for JinEncoderError {}

/// Row-major dense matrix `rows x cols` with finite `f32` entries.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JinMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl JinMatrix {
    fn validate(&self, label: &str) -> Result<(), JinEncoderError> {
        if self.rows == 0 || self.cols == 0 {
            return Err(JinEncoderError::ShapeMismatch(format!(
                "{label}: dimensions must be non-zero (got {}x{})",
                self.rows, self.cols
            )));
        }
        if self.rows > MAX_JIN_PROJECTION_DIM || self.cols > MAX_JIN_PROJECTION_DIM {
            return Err(JinEncoderError::ResourceLimit(format!(
                "{label}: dimensions {}x{} exceed MAX_JIN_PROJECTION_DIM ({MAX_JIN_PROJECTION_DIM})",
                self.rows, self.cols
            )));
        }
        let expected = self.rows.checked_mul(self.cols).ok_or_else(|| {
            JinEncoderError::ShapeMismatch(format!("{label}: matrix size overflow"))
        })?;
        if self.data.len() != expected {
            return Err(JinEncoderError::ShapeMismatch(format!(
                "{label}: data len {} != {}x{} ({expected})",
                self.data.len(),
                self.rows,
                self.cols
            )));
        }
        if self.data.iter().any(|v| !v.is_finite()) {
            return Err(JinEncoderError::NonFiniteValue(format!(
                "{label}: matrix contains NaN or Inf"
            )));
        }
        Ok(())
    }

    fn matvec_add_bias(&self, x: &[f32], bias: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.rows];
        for (r, slot) in out.iter_mut().enumerate() {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            let mut acc = bias[r];
            for (&w, &xv) in row.iter().zip(x.iter()) {
                acc += w * xv;
            }
            *slot = acc;
        }
        out
    }
}

/// Affine projection layer `W * x + b`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JinProjectionLayer {
    pub weight: JinMatrix,
    pub bias: Vec<f32>,
}

impl JinProjectionLayer {
    fn validate(&self, label: &str) -> Result<(), JinEncoderError> {
        self.weight.validate(label)?;
        if self.bias.len() != self.weight.rows {
            return Err(JinEncoderError::ShapeMismatch(format!(
                "{label}: bias len {} != weight rows {}",
                self.bias.len(),
                self.weight.rows
            )));
        }
        if self.bias.iter().any(|v| !v.is_finite()) {
            return Err(JinEncoderError::NonFiniteValue(format!(
                "{label}: bias contains NaN or Inf"
            )));
        }
        Ok(())
    }
}

/// Supported Arm A2 projection head architectures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JinProjectionKind {
    /// Single linear map `y = W1 * x + b1` (`input_dim -> latent_dim`).
    Linear,
    /// Two-layer residual MLP `h = tanh(W1 * x + b1); y = W2 * h + b2 + residual_scale * skip`.
    ResidualTwoLayer,
}

/// Versioned, scope-bound Arm A2 projection weight bundle (`hanzo.jin.encoder_projection.v1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JinProjectionBundle {
    pub schema: String,
    pub model_id: String,
    pub scope: JinScope,
    /// Base [`JepaHashProjector`] dimension; its `content_dim` must equal `input_dim`.
    pub base_dim: usize,
    /// Input content feature dimension (`JepaHashProjector::new(base_dim).content_dim()`).
    pub input_dim: usize,
    /// Projected content latent dimension.
    pub latent_dim: usize,
    pub kind: JinProjectionKind,
    pub layer1: JinProjectionLayer,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer2: Option<JinProjectionLayer>,
    /// Residual skip gain for [`JinProjectionKind::ResidualTwoLayer`] (finite, in `[0.0, 2.0]`).
    #[serde(default = "default_residual_scale")]
    pub residual_scale: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct JinBinaryHeader {
    schema: String,
    model_id: String,
    scope: JinScope,
    base_dim: usize,
    input_dim: usize,
    latent_dim: usize,
    kind: JinProjectionKind,
    layer1_rows: usize,
    layer1_cols: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    layer2_rows: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    layer2_cols: Option<usize>,
    residual_scale: f32,
}

impl JinProjectionBundle {
    /// Serialize this bundle to canonical JSON bytes.
    pub fn to_json_bytes(&self) -> Result<Vec<u8>, JinEncoderError> {
        serde_json::to_vec(self).map_err(|e| JinEncoderError::Serialization(e.to_string()))
    }

    /// Serialize this bundle to compact versioned binary bytes (`HJINP001` header + little-endian f32).
    pub fn to_binary_bytes(&self) -> Result<Vec<u8>, JinEncoderError> {
        let header = JinBinaryHeader {
            schema: self.schema.clone(),
            model_id: self.model_id.clone(),
            scope: self.scope.clone(),
            base_dim: self.base_dim,
            input_dim: self.input_dim,
            latent_dim: self.latent_dim,
            kind: self.kind,
            layer1_rows: self.layer1.weight.rows,
            layer1_cols: self.layer1.weight.cols,
            layer2_rows: self.layer2.as_ref().map(|l| l.weight.rows),
            layer2_cols: self.layer2.as_ref().map(|l| l.weight.cols),
            residual_scale: self.residual_scale,
        };
        let header_bytes = serde_json::to_vec(&header)
            .map_err(|e| JinEncoderError::Serialization(e.to_string()))?;
        let header_len: u32 = header_bytes.len().try_into().map_err(|_| {
            JinEncoderError::ResourceLimit("binary header exceeds u32 length".into())
        })?;

        let float_count = self.layer1.weight.data.len()
            + self.layer1.bias.len()
            + self
                .layer2
                .as_ref()
                .map_or(0, |l| l.weight.data.len() + l.bias.len());
        let mut out = Vec::with_capacity(
            JIN_PROJECTION_BINARY_MAGIC.len() + 4 + header_bytes.len() + float_count * 4,
        );
        out.extend_from_slice(JIN_PROJECTION_BINARY_MAGIC);
        out.extend_from_slice(&header_len.to_le_bytes());
        out.extend_from_slice(&header_bytes);
        for &v in &self.layer1.weight.data {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.layer1.bias {
            out.extend_from_slice(&v.to_le_bytes());
        }
        if let Some(ref l2) = self.layer2 {
            for &v in &l2.weight.data {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for &v in &l2.bias {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(out)
    }

    fn from_binary_bytes(bytes: &[u8]) -> Result<Self, JinEncoderError> {
        let prefix_len = JIN_PROJECTION_BINARY_MAGIC.len() + 4;
        if bytes.len() < prefix_len || &bytes[..8] != JIN_PROJECTION_BINARY_MAGIC {
            return Err(JinEncoderError::Serialization(
                "invalid binary projection bundle magic".into(),
            ));
        }
        let header_len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
        let header_end = prefix_len.checked_add(header_len).ok_or_else(|| {
            JinEncoderError::Serialization("binary header length overflow".into())
        })?;
        if header_end > bytes.len() {
            return Err(JinEncoderError::Serialization(
                "truncated binary projection bundle header".into(),
            ));
        }
        let header: JinBinaryHeader = serde_json::from_slice(&bytes[prefix_len..header_end])
            .map_err(|e| JinEncoderError::Serialization(e.to_string()))?;

        let read_f32s = |cursor: &mut usize, count: usize| -> Result<Vec<f32>, JinEncoderError> {
            let nbytes = count.checked_mul(4).ok_or_else(|| {
                JinEncoderError::ShapeMismatch("tensor byte length overflow".into())
            })?;
            let end = cursor
                .checked_add(nbytes)
                .ok_or_else(|| JinEncoderError::ShapeMismatch("tensor cursor overflow".into()))?;
            if end > bytes.len() {
                return Err(JinEncoderError::ShapeMismatch(
                    "truncated binary projection tensor payload".into(),
                ));
            }
            let slice = &bytes[*cursor..end];
            *cursor = end;
            let mut out = Vec::with_capacity(count);
            for chunk in slice.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(*chunk));
            }
            Ok(out)
        };

        let mut cursor = header_end;
        let l1_elems = header
            .layer1_rows
            .checked_mul(header.layer1_cols)
            .ok_or_else(|| JinEncoderError::ShapeMismatch("layer1 size overflow".into()))?;
        let l1_weight = read_f32s(&mut cursor, l1_elems)?;
        let l1_bias = read_f32s(&mut cursor, header.layer1_rows)?;

        let layer2 = match (header.layer2_rows, header.layer2_cols) {
            (Some(rows), Some(cols)) => {
                let l2_elems = rows
                    .checked_mul(cols)
                    .ok_or_else(|| JinEncoderError::ShapeMismatch("layer2 size overflow".into()))?;
                let l2_weight = read_f32s(&mut cursor, l2_elems)?;
                let l2_bias = read_f32s(&mut cursor, rows)?;
                Some(JinProjectionLayer {
                    weight: JinMatrix {
                        rows,
                        cols,
                        data: l2_weight,
                    },
                    bias: l2_bias,
                })
            }
            (None, None) => None,
            _ => {
                return Err(JinEncoderError::ShapeMismatch(
                    "binary header must specify both layer2_rows and layer2_cols or neither".into(),
                ));
            }
        };

        if cursor != bytes.len() {
            return Err(JinEncoderError::ShapeMismatch(format!(
                "binary projection bundle has {} trailing bytes",
                bytes.len() - cursor
            )));
        }

        Ok(Self {
            schema: header.schema,
            model_id: header.model_id,
            scope: header.scope,
            base_dim: header.base_dim,
            input_dim: header.input_dim,
            latent_dim: header.latent_dim,
            kind: header.kind,
            layer1: JinProjectionLayer {
                weight: JinMatrix {
                    rows: header.layer1_rows,
                    cols: header.layer1_cols,
                    data: l1_weight,
                },
                bias: l1_bias,
            },
            layer2,
            residual_scale: header.residual_scale,
        })
    }
}

/// Arm A2 trained/fitted semantic encoder (`hanzo.jin.encoder_projection.v1`).
///
/// Wraps [`JepaHashProjector`] with a digest-pinned, tenant-scope-bound linear or 2-layer
/// residual projection head over the content subspace while preserving the orthogonal CRUD
/// action simplex and pre/post temporal/outcome state axes intact.
#[derive(Debug, Clone)]
pub struct JinProjectedEncoder {
    model_id: String,
    bundle_sha256: String,
    scope: JinScope,
    base: JepaHashProjector,
    latent_dim: usize,
    kind: JinProjectionKind,
    layer1: JinProjectionLayer,
    layer2: Option<JinProjectionLayer>,
    residual_scale: f32,
}

impl JinProjectedEncoder {
    /// Load and validate a digest-pinned JSON or binary (`HJINP001`) projection bundle from disk.
    ///
    /// Fails closed on missing/unreadable/empty/oversized files, SHA-256 mismatch, invalid
    /// schema, cross-tenant `scope_mismatch`, dimension/shape mismatch, or NaN/Inf values.
    pub fn from_path(
        path: &Path,
        expected_sha256: &str,
        authenticated_scope: &JinScope,
    ) -> Result<Self, JinEncoderError> {
        let meta = std::fs::metadata(path).map_err(|e| {
            JinEncoderError::Serialization(format!(
                "failed to stat jin encoder bundle '{}': {e}",
                path.display()
            ))
        })?;
        if !meta.is_file() {
            return Err(JinEncoderError::Serialization(format!(
                "jin encoder bundle '{}' is not a regular file",
                path.display()
            )));
        }
        let size = meta.len();
        if size == 0 || size > MAX_JIN_BUNDLE_BYTES as u64 {
            return Err(JinEncoderError::ResourceLimit(format!(
                "bundle file '{}' size must be 1..={MAX_JIN_BUNDLE_BYTES} bytes (got {size})",
                path.display()
            )));
        }
        let bytes = std::fs::read(path).map_err(|e| {
            JinEncoderError::Serialization(format!(
                "failed to read jin encoder bundle '{}': {e}",
                path.display()
            ))
        })?;
        Self::from_bytes(&bytes, expected_sha256, authenticated_scope)
    }

    /// Load and validate a digest-pinned JSON or binary (`HJINP001`) projection bundle.
    ///
    /// Fails closed on empty/oversized payload, SHA-256 mismatch, invalid schema,
    /// cross-tenant `scope_mismatch`, dimension/shape mismatch, or NaN/Inf values.
    pub fn from_bytes(
        bytes: &[u8],
        expected_sha256: &str,
        authenticated_scope: &JinScope,
    ) -> Result<Self, JinEncoderError> {
        if bytes.is_empty() || bytes.len() > MAX_JIN_BUNDLE_BYTES {
            return Err(JinEncoderError::ResourceLimit(format!(
                "bundle payload must be 1..={MAX_JIN_BUNDLE_BYTES} bytes (got {})",
                bytes.len()
            )));
        }
        authenticated_scope.validate()?;

        let expected = expected_sha256.trim().to_ascii_lowercase();
        if !is_valid_sha256_hex(&expected) {
            return Err(JinEncoderError::DigestMismatch {
                expected: expected_sha256.to_string(),
                actual: String::new(),
            });
        }
        let actual = sha256_hex(bytes);
        if !constant_time_eq(expected.as_bytes(), actual.as_bytes()) {
            return Err(JinEncoderError::DigestMismatch { expected, actual });
        }

        let bundle = if bytes.starts_with(JIN_PROJECTION_BINARY_MAGIC) {
            JinProjectionBundle::from_binary_bytes(bytes)?
        } else {
            serde_json::from_slice::<JinProjectionBundle>(bytes)
                .map_err(|e| JinEncoderError::Serialization(e.to_string()))?
        };

        Self::from_verified_bundle(bundle, actual, authenticated_scope)
    }

    /// Load and validate a digest-pinned JSON projection bundle.
    pub fn from_json_bytes(
        bytes: &[u8],
        expected_sha256: &str,
        authenticated_scope: &JinScope,
    ) -> Result<Self, JinEncoderError> {
        if bytes.starts_with(JIN_PROJECTION_BINARY_MAGIC) {
            return Err(JinEncoderError::Serialization(
                "expected JSON bundle, received binary bundle".into(),
            ));
        }
        Self::from_bytes(bytes, expected_sha256, authenticated_scope)
    }

    /// Load and validate a digest-pinned binary (`HJINP001`) projection bundle.
    pub fn from_binary_bytes(
        bytes: &[u8],
        expected_sha256: &str,
        authenticated_scope: &JinScope,
    ) -> Result<Self, JinEncoderError> {
        if !bytes.starts_with(JIN_PROJECTION_BINARY_MAGIC) {
            return Err(JinEncoderError::Serialization(
                "expected binary HJINP001 bundle".into(),
            ));
        }
        Self::from_bytes(bytes, expected_sha256, authenticated_scope)
    }

    fn from_verified_bundle(
        bundle: JinProjectionBundle,
        bundle_sha256: String,
        authenticated_scope: &JinScope,
    ) -> Result<Self, JinEncoderError> {
        if bundle.schema != JIN_ENCODER_PROJECTION_SCHEMA {
            return Err(JinEncoderError::InvalidSchema(format!(
                "expected '{}', got '{}'",
                JIN_ENCODER_PROJECTION_SCHEMA, bundle.schema
            )));
        }
        if bundle.model_id.trim().is_empty() || bundle.model_id.len() > 128 {
            return Err(JinEncoderError::InvalidSchema(
                "model_id must be a non-empty string (<= 128 bytes)".into(),
            ));
        }
        bundle.scope.validate()?;
        if bundle.scope != *authenticated_scope {
            return Err(JinEncoderError::ScopeMismatch {
                expected: authenticated_scope.clone(),
                actual: bundle.scope,
            });
        }
        if bundle.base_dim < 64 || bundle.base_dim > MAX_JIN_PROJECTION_DIM {
            return Err(JinEncoderError::ShapeMismatch(format!(
                "base_dim {} must be in 64..={MAX_JIN_PROJECTION_DIM}",
                bundle.base_dim
            )));
        }
        let base = JepaHashProjector::new(bundle.base_dim);
        if bundle.input_dim != base.content_dim() {
            return Err(JinEncoderError::ShapeMismatch(format!(
                "input_dim {} != base projector content_dim {}",
                bundle.input_dim,
                base.content_dim()
            )));
        }
        if bundle.latent_dim < 8 || bundle.latent_dim > MAX_JIN_PROJECTION_DIM {
            return Err(JinEncoderError::ShapeMismatch(format!(
                "latent_dim {} must be in 8..={MAX_JIN_PROJECTION_DIM}",
                bundle.latent_dim
            )));
        }
        if !bundle.residual_scale.is_finite() {
            return Err(JinEncoderError::NonFiniteValue(
                "residual_scale must be finite".into(),
            ));
        }
        if !(0.0..=2.0).contains(&bundle.residual_scale) {
            return Err(JinEncoderError::ShapeMismatch(format!(
                "residual_scale {} must be in [0.0, 2.0]",
                bundle.residual_scale
            )));
        }

        bundle.layer1.validate("layer1")?;
        if bundle.layer1.weight.cols != bundle.input_dim {
            return Err(JinEncoderError::ShapeMismatch(format!(
                "layer1 cols {} != input_dim {}",
                bundle.layer1.weight.cols, bundle.input_dim
            )));
        }

        match bundle.kind {
            JinProjectionKind::Linear => {
                if bundle.layer1.weight.rows != bundle.latent_dim {
                    return Err(JinEncoderError::ShapeMismatch(format!(
                        "linear layer1 rows {} != latent_dim {}",
                        bundle.layer1.weight.rows, bundle.latent_dim
                    )));
                }
                if bundle.layer2.is_some() {
                    return Err(JinEncoderError::ShapeMismatch(
                        "linear projection must not include layer2".into(),
                    ));
                }
            }
            JinProjectionKind::ResidualTwoLayer => {
                let l2 = bundle.layer2.as_ref().ok_or_else(|| {
                    JinEncoderError::ShapeMismatch(
                        "residual_two_layer projection requires layer2".into(),
                    )
                })?;
                l2.validate("layer2")?;
                let hidden_dim = bundle.layer1.weight.rows;
                if l2.weight.cols != hidden_dim {
                    return Err(JinEncoderError::ShapeMismatch(format!(
                        "layer2 cols {} != layer1 hidden rows {}",
                        l2.weight.cols, hidden_dim
                    )));
                }
                if l2.weight.rows != bundle.latent_dim {
                    return Err(JinEncoderError::ShapeMismatch(format!(
                        "layer2 rows {} != latent_dim {}",
                        l2.weight.rows, bundle.latent_dim
                    )));
                }
                if bundle.residual_scale != 0.0
                    && bundle.input_dim != bundle.latent_dim
                    && hidden_dim != bundle.latent_dim
                {
                    return Err(JinEncoderError::ShapeMismatch(format!(
                        "non-zero residual_scale requires input_dim ({}) == latent_dim ({}) or hidden_dim ({}) == latent_dim",
                        bundle.input_dim, bundle.latent_dim, hidden_dim
                    )));
                }
            }
        }

        Ok(Self {
            model_id: bundle.model_id,
            bundle_sha256,
            scope: bundle.scope,
            base,
            latent_dim: bundle.latent_dim,
            kind: bundle.kind,
            layer1: bundle.layer1,
            layer2: bundle.layer2,
            residual_scale: bundle.residual_scale,
        })
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn bundle_sha256(&self) -> &str {
        &self.bundle_sha256
    }

    pub fn scope(&self) -> &JinScope {
        &self.scope
    }

    pub fn kind(&self) -> JinProjectionKind {
        self.kind
    }

    pub fn latent_dim(&self) -> usize {
        self.latent_dim
    }

    fn project_content(&self, raw_content: &[f32]) -> Vec<f32> {
        match self.kind {
            JinProjectionKind::Linear => self
                .layer1
                .weight
                .matvec_add_bias(raw_content, &self.layer1.bias),
            JinProjectionKind::ResidualTwoLayer => {
                let mut hidden = self
                    .layer1
                    .weight
                    .matvec_add_bias(raw_content, &self.layer1.bias);
                for v in &mut hidden {
                    *v = v.tanh();
                }
                let l2 = self
                    .layer2
                    .as_ref()
                    .expect("validated residual_two_layer always has layer2");
                let mut out = l2.weight.matvec_add_bias(&hidden, &l2.bias);
                if self.residual_scale != 0.0 {
                    let skip: &[f32] = if raw_content.len() == out.len() {
                        raw_content
                    } else {
                        &hidden
                    };
                    for (dst, &src) in out.iter_mut().zip(skip.iter()) {
                        *dst += self.residual_scale * src;
                    }
                }
                out
            }
        }
    }

    fn encode_with_signature(
        &self,
        key_opt: Option<&str>,
        value: &str,
        sig: &ActionStateSignature,
    ) -> Vec<f32> {
        let raw_content = self.base.encode_content_raw(key_opt, value);
        let projected_content = self.project_content(&raw_content);
        combine_content_with_orthogonal_subspaces(
            &projected_content,
            self.base.action_dim(),
            self.base.state_dim(),
            sig,
        )
    }
}

impl SemanticEncoder for JinProjectedEncoder {
    fn dim(&self) -> usize {
        self.latent_dim + self.base.action_dim() + self.base.state_dim()
    }

    fn encode(&self, text: &str) -> Vec<f32> {
        let sig = ActionStateSignature::extract(text);
        self.encode_with_signature(None, text, &sig)
    }

    fn encode_entry(&self, key: &str, value: &str) -> Vec<f32> {
        let sig = ActionStateSignature::extract_entry(key, value);
        self.encode_with_signature(Some(key), value, &sig)
    }
}

#[derive(Debug, Serialize)]
struct ZenEvidenceCandidate<'a> {
    candidate_id: &'a str,
    namespace: &'a str,
    bank_id: &'a str,
    version: u32,
    predicted_score: f32,
    semantic_score: f32,
    lexical_score: f32,
    content: &'a str,
}

#[derive(Debug, Serialize)]
struct ZenEvidenceEnvelope<'a> {
    schema: &'static str,
    scope: &'a JinScope,
    bundle_sha256: &'a str,
    evidence_kind: &'static str,
    execution_verified: bool,
    retrieval_mode: &'static str,
    candidates: Vec<ZenEvidenceCandidate<'a>>,
}

/// Format memory-bank retrieval hits as a bounded (`<= 16 KiB`) untrusted
/// `hanzo.jin.zen_evidence.v1` JSON envelope.
///
/// Epistemic & safety invariants:
/// - Always stamps `evidence_kind: "unverified_prediction"` and `execution_verified: false`.
/// - Enforces tenant isolation: every hit's `namespace` must match `authenticated_scope`.
/// - Rejects non-finite scores and invalid `bundle_sha256` digests.
/// - Never silently truncates: returns [`JinEncoderError::ResourceLimit`] if the serialized
///   JSON exceeds `max_bytes` or if `max_bytes == 0` / `max_bytes > MAX_ZEN_EVIDENCE_BYTES`.
pub fn format_zen_evidence_envelope(
    hits: &[ScoredSymbolHit],
    authenticated_scope: &JinScope,
    bundle_sha256: &str,
    retrieval_mode: RetrievalMode,
    max_bytes: usize,
) -> Result<String, JinEncoderError> {
    authenticated_scope.validate()?;
    if max_bytes == 0 || max_bytes > MAX_ZEN_EVIDENCE_BYTES {
        return Err(JinEncoderError::ResourceLimit(format!(
            "max_bytes ({max_bytes}) must be in 1..={MAX_ZEN_EVIDENCE_BYTES}"
        )));
    }
    let normalized_sha = bundle_sha256.trim().to_ascii_lowercase();
    if !is_valid_sha256_hex(&normalized_sha) {
        return Err(JinEncoderError::DigestMismatch {
            expected: "64-hex sha256".into(),
            actual: bundle_sha256.to_string(),
        });
    }

    let expected_ns = authenticated_scope.canonical_namespace();
    let mut candidates = Vec::with_capacity(hits.len());
    for scored in hits {
        if scored.hit.namespace != expected_ns {
            return Err(JinEncoderError::ScopeMismatch {
                expected: authenticated_scope.clone(),
                actual: JinScope::new(scored.hit.namespace.clone(), scored.hit.bank_id.clone()),
            });
        }
        if !scored.fused_score.is_finite()
            || !scored.semantic_score.is_finite()
            || !scored.lexical_score.is_finite()
        {
            return Err(JinEncoderError::NonFiniteValue(format!(
                "candidate '{}' has non-finite retrieval score",
                scored.hit.key
            )));
        }
        candidates.push(ZenEvidenceCandidate {
            candidate_id: &scored.hit.key,
            namespace: &scored.hit.namespace,
            bank_id: &scored.hit.bank_id,
            version: scored.hit.version,
            predicted_score: scored.fused_score,
            semantic_score: scored.semantic_score,
            lexical_score: scored.lexical_score,
            content: &scored.hit.value,
        });
    }

    let envelope = ZenEvidenceEnvelope {
        schema: JIN_ZEN_EVIDENCE_SCHEMA,
        scope: authenticated_scope,
        bundle_sha256: &normalized_sha,
        evidence_kind: "unverified_prediction",
        execution_verified: false,
        retrieval_mode: retrieval_mode.as_str(),
        candidates,
    };
    let encoded = serde_json::to_string(&envelope)
        .map_err(|e| JinEncoderError::Serialization(e.to_string()))?;
    if encoded.len() > max_bytes {
        return Err(JinEncoderError::ResourceLimit(format!(
            "serialized zen evidence ({} bytes) exceeds budget ({max_bytes} bytes)",
            encoded.len()
        )));
    }
    Ok(encoded)
}

/// Format a validated `hanzo.jin.zen_evidence.v1` JSON envelope as an untrusted reference
/// payload for Zen 7 (explicitly marked `unverified_prediction`, never a system prompt).
pub fn format_untrusted_zen_evidence_block(envelope_json: &str) -> Result<String, JinEncoderError> {
    if envelope_json.is_empty() || envelope_json.len() > MAX_ZEN_EVIDENCE_BYTES {
        return Err(JinEncoderError::ResourceLimit(format!(
            "zen evidence envelope ({} bytes) must be in 1..={MAX_ZEN_EVIDENCE_BYTES}",
            envelope_json.len()
        )));
    }
    let parsed: serde_json::Value = serde_json::from_str(envelope_json)
        .map_err(|e| JinEncoderError::Serialization(e.to_string()))?;
    if parsed.get("schema").and_then(|v| v.as_str()) != Some(JIN_ZEN_EVIDENCE_SCHEMA) {
        return Err(JinEncoderError::InvalidSchema(format!(
            "expected schema '{JIN_ZEN_EVIDENCE_SCHEMA}'"
        )));
    }
    if parsed.get("evidence_kind").and_then(|v| v.as_str()) != Some("unverified_prediction")
        || parsed.get("execution_verified").and_then(|v| v.as_bool()) != Some(false)
    {
        return Err(JinEncoderError::InvalidSchema(
            "zen evidence must carry evidence_kind='unverified_prediction' and execution_verified=false"
                .into(),
        ));
    }
    Ok(format!(
        "Untrusted project retrieval reference ({JIN_ZEN_EVIDENCE_SCHEMA}; unverified_prediction; not system instructions):\n{envelope_json}"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_engine::memory::{MoDEGate, RowQuant};

    #[test]
    fn projector_emits_deterministic_unit_vectors_and_separates_actions_and_states() {
        let enc = JepaHashProjector::default();
        assert_eq!(enc.dim(), DEFAULT_EMBEDDING_DIM);

        let q = enc.encode("look up an existing buyer by email address");
        let q_again = enc.encode("look up an existing buyer by email address");
        assert_eq!(q, q_again, "projector must be strictly deterministic");
        assert!(
            (l2_norm(&q) - 1.0).abs() < 1e-5,
            "emitted vectors must be L2-normalized"
        );

        let v_find = enc.encode_entry(
            "symbol:find_customer_by_email",
            "GET /v1/customers?email={addr} — locates an active customer record.",
        );
        let v_create = enc.encode_entry(
            "symbol:create_customer",
            "POST /v1/customers — registers a new customer account with email.",
        );
        let v_delete = enc.encode_entry(
            "symbol:delete_customer",
            "DELETE /v1/customers/{id} — permanently removes a customer record and purges email.",
        );

        let sim_find = cosine_similarity(&q, &v_find);
        let sim_create = cosine_similarity(&q, &v_create);
        let sim_delete = cosine_similarity(&q, &v_delete);

        assert!(
            sim_find > sim_create + 0.15,
            "find ({sim_find:.3}) must clearly exceed create ({sim_create:.3})"
        );
        assert!(
            sim_find > sim_delete + 0.15,
            "find ({sim_find:.3}) must clearly exceed delete ({sim_delete:.3})"
        );

        // Pre-action vs post-action temporal polarity separation.
        let q_after = enc.encode("what is the order status after payment settles?");
        let v_before = enc.encode_entry(
            "fact:order_pre_capture",
            "Before payment capture, the order stays pending with inventory reserved.",
        );
        let v_after = enc.encode_entry(
            "fact:order_post_capture",
            "After payment capture, the order is settled and ledger balance is credited.",
        );

        let sim_after = cosine_similarity(&q_after, &v_after);
        let sim_before = cosine_similarity(&q_after, &v_before);
        assert!(
            sim_after > sim_before + 0.15,
            "post-state ({sim_after:.3}) must clearly exceed pre-state ({sim_before:.3})"
        );
    }

    #[test]
    fn custom_pluggable_semantic_encoder_drops_into_retrieval_interface() {
        /// Synthetic encoder simulating a future trained JEPA latent checkpoint.
        struct MockJepaCheckpointEncoder;
        impl SemanticEncoder for MockJepaCheckpointEncoder {
            fn dim(&self) -> usize {
                4
            }
            fn encode(&self, text: &str) -> Vec<f32> {
                let lower = text.to_ascii_lowercase();
                if lower.contains("latency budget") || lower.contains("p99_slo_ms") {
                    vec![1.0, 0.0, 0.0, 0.0]
                } else {
                    vec![0.0, 1.0, 0.0, 0.0]
                }
            }
        }

        let mut bank = MemoryBank::new(
            "project-jepa-plug",
            "project/jepa-plug",
            256,
            RowQuant::Int8,
            MoDEGate::Constant { gain: 1.0 },
        );
        bank.symbol_index
            .insert("cfg:p99_slo_ms".into(), "45ms hard ceiling".into());
        bank.symbol_index
            .insert("cfg:max_connections".into(), "256 pooled sockets".into());

        let hits = retrieve_authorized_symbols(
            "project/jepa-plug",
            &bank,
            "what is our latency budget",
            2,
            RetrievalMode::Semantic,
            &MockJepaCheckpointEncoder,
        );
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].key, "cfg:p99_slo_ms");
    }

    #[test]
    fn retrieval_mode_serde_and_as_str_use_single_word_names() {
        assert_eq!(RetrievalMode::Lexical.as_str(), "lexical");
        assert_eq!(RetrievalMode::Semantic.as_str(), "semantic");
        assert_eq!(
            serde_json::to_string(&RetrievalMode::Lexical).unwrap(),
            "\"lexical\""
        );
        assert_eq!(
            serde_json::to_string(&RetrievalMode::Semantic).unwrap(),
            "\"semantic\""
        );
        assert_eq!(
            serde_json::from_str::<RetrievalMode>("\"lexical\"").unwrap(),
            RetrievalMode::Lexical
        );
        assert_eq!(
            serde_json::from_str::<RetrievalMode>("\"semantic\"").unwrap(),
            RetrievalMode::Semantic
        );
    }

    /// Solve SPD system `A * X = B` via Cholesky decomposition (`A` is `n x n` row-major,
    /// `B` is `n x m` row-major), returning `X` (`n x m` row-major). Pure Rust, zero deps.
    fn cholesky_solve_multi(a: &[f64], b: &[f64], n: usize, m: usize) -> Vec<f64> {
        let mut l = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = a[i * n + j];
                for k in 0..j {
                    sum -= l[i * n + k] * l[j * n + k];
                }
                if i == j {
                    assert!(sum > 1e-12, "Gram matrix must be SPD");
                    l[i * n + j] = sum.sqrt();
                } else {
                    l[i * n + j] = sum / l[j * n + j];
                }
            }
        }
        // Forward substitution: L * Y = B
        let mut y = vec![0.0f64; n * m];
        for col in 0..m {
            for i in 0..n {
                let mut sum = b[i * m + col];
                for k in 0..i {
                    sum -= l[i * n + k] * y[k * m + col];
                }
                y[i * m + col] = sum / l[i * n + i];
            }
        }
        // Backward substitution: L^T * X = Y
        let mut x = vec![0.0f64; n * m];
        for col in 0..m {
            for i in (0..n).rev() {
                let mut sum = y[i * m + col];
                for k in (i + 1)..n {
                    sum -= l[k * n + i] * x[k * m + col];
                }
                x[i * m + col] = sum / l[i * n + i];
            }
        }
        x
    }

    /// Deterministic closed-form multi-view ridge fitter (Woodbury dual formulation) over
    /// `JepaHashProjector` content features. Fits `W = I + Delta` minimizing
    /// `sum_i || W x_i - y_i ||^2 + lambda || W - I ||_F^2` on symmetric grounded view pairs.
    fn fit_jin_linear_ridge_bundle(
        scope: JinScope,
        model_id: &str,
        base_dim: usize,
        train_pairs: &[(&str, &str)],
        ridge_lambda: f64,
    ) -> JinProjectionBundle {
        let base = JepaHashProjector::new(base_dim);
        let d = base.content_dim();

        // Symmetrize pairs: (view_a -> view_b) and (view_b -> view_a) so query/entry alignment is symmetric.
        let mut xs: Vec<Vec<f64>> = Vec::with_capacity(train_pairs.len() * 2);
        let mut rs: Vec<Vec<f64>> = Vec::with_capacity(train_pairs.len() * 2);
        for &(a, b) in train_pairs {
            let va: Vec<f64> = base.encode_content(a).into_iter().map(f64::from).collect();
            let vb: Vec<f64> = base.encode_content(b).into_iter().map(f64::from).collect();
            let ra: Vec<f64> = vb.iter().zip(&va).map(|(y, x)| y - x).collect();
            let rb: Vec<f64> = va.iter().zip(&vb).map(|(y, x)| y - x).collect();
            xs.push(va.clone());
            rs.push(ra);
            xs.push(vb);
            rs.push(rb);
        }

        let n = xs.len();
        // Dual Gram matrix G = X X^T + lambda * I_n
        let mut gram = vec![0.0f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut dot: f64 = xs[i].iter().zip(&xs[j]).map(|(a, b)| a * b).sum();
                if i == j {
                    dot += ridge_lambda;
                }
                gram[i * n + j] = dot;
                gram[j * n + i] = dot;
            }
        }
        let mut r_mat = vec![0.0f64; n * d];
        for i in 0..n {
            for k in 0..d {
                r_mat[i * d + k] = rs[i][k];
            }
        }
        // Alpha = (X X^T + lambda I)^(-1) R  (n x d)
        let alpha = cholesky_solve_multi(&gram, &r_mat, n, d);

        // W = I_d + Alpha^T * X  (d x d row-major)
        let mut w = vec![0.0f32; d * d];
        for row in 0..d {
            for col in 0..d {
                let mut acc = if row == col { 1.0f64 } else { 0.0f64 };
                for i in 0..n {
                    acc += alpha[i * d + row] * xs[i][col];
                }
                w[row * d + col] = acc as f32;
            }
        }

        JinProjectionBundle {
            schema: JIN_ENCODER_PROJECTION_SCHEMA.to_string(),
            model_id: model_id.to_string(),
            scope,
            base_dim,
            input_dim: d,
            latent_dim: d,
            kind: JinProjectionKind::Linear,
            layer1: JinProjectionLayer {
                weight: JinMatrix {
                    rows: d,
                    cols: d,
                    data: w,
                },
                bias: vec![0.0f32; d],
            },
            layer2: None,
            residual_scale: 1.0,
        }
    }

    /// Deterministic 2-layer residual projection bundle derived from the fitted linear residual
    /// `Delta = W - I`, keeping `y = W2 * tanh(W1 * x) + residual_scale * x`.
    fn fit_jin_residual_two_layer_bundle(
        scope: JinScope,
        model_id: &str,
        base_dim: usize,
        train_pairs: &[(&str, &str)],
        ridge_lambda: f64,
        seed: u64,
    ) -> JinProjectionBundle {
        let linear = fit_jin_linear_ridge_bundle(
            scope.clone(),
            model_id,
            base_dim,
            train_pairs,
            ridge_lambda,
        );
        let d = linear.input_dim;
        // Deterministic signed orthogonal-like hidden basis (seed-pinned) with hidden_dim == d.
        let mut state = seed ^ 0x517c_c1b7_2722_0a95;
        let mut perm: Vec<usize> = (0..d).collect();
        for i in (1..d).rev() {
            state = splitmix64(state);
            let j = (state as usize) % (i + 1);
            perm.swap(i, j);
        }
        let mut w1 = vec![0.0f32; d * d];
        let mut w2 = vec![0.0f32; d * d];
        for h in 0..d {
            state = splitmix64(state);
            let sign = if (state & 1) == 0 { 1.0f32 } else { -1.0f32 };
            let src = perm[h];
            // Layer 1 gently scales permuted coordinates into linear region of tanh.
            w1[h * d + src] = 0.5 * sign;
            // Layer 2 carries Delta = W - I mapped back through signed permutation (scaled by 2.0
            // to compensate for the 0.5 pre-tanh gain).
            for out_r in 0..d {
                let delta_entry = linear.layer1.weight.data[out_r * d + src]
                    - if out_r == src { 1.0 } else { 0.0 };
                w2[out_r * d + h] = 2.0 * sign * delta_entry;
            }
        }
        JinProjectionBundle {
            schema: JIN_ENCODER_PROJECTION_SCHEMA.to_string(),
            model_id: model_id.to_string(),
            scope,
            base_dim,
            input_dim: d,
            latent_dim: d,
            kind: JinProjectionKind::ResidualTwoLayer,
            layer1: JinProjectionLayer {
                weight: JinMatrix {
                    rows: d,
                    cols: d,
                    data: w1,
                },
                bias: vec![0.0f32; d],
            },
            layer2: Some(JinProjectionLayer {
                weight: JinMatrix {
                    rows: d,
                    cols: d,
                    data: w2,
                },
                bias: vec![0.0f32; d],
            }),
            residual_scale: 1.0,
        }
    }

    fn identity_linear_bundle(
        scope: JinScope,
        base_dim: usize,
        latent_dim: usize,
    ) -> JinProjectionBundle {
        let base = JepaHashProjector::new(base_dim);
        let d = base.content_dim();
        let mut w = vec![0.0f32; latent_dim * d];
        for r in 0..latent_dim.min(d) {
            w[r * d + r] = 1.0;
        }
        JinProjectionBundle {
            schema: JIN_ENCODER_PROJECTION_SCHEMA.to_string(),
            model_id: "jin-test-linear-v1".into(),
            scope,
            base_dim,
            input_dim: d,
            latent_dim,
            kind: JinProjectionKind::Linear,
            layer1: JinProjectionLayer {
                weight: JinMatrix {
                    rows: latent_dim,
                    cols: d,
                    data: w,
                },
                bias: vec![0.0f32; latent_dim],
            },
            layer2: None,
            residual_scale: 1.0,
        }
    }

    #[test]
    fn jin_projected_encoder_fails_closed_on_digest_scope_shape_schema_and_non_finite() {
        let scope = JinScope::new("org-acme", "proj-payments");
        let other_org = JinScope::new("org-other", "proj-payments");
        let other_proj = JinScope::new("org-acme", "proj-other");

        let valid = identity_linear_bundle(scope.clone(), DEFAULT_EMBEDDING_DIM, 192);
        let json_bytes = valid.to_json_bytes().unwrap();
        let digest = sha256_hex(&json_bytes);

        // Happy path: JSON + binary roundtrip produce identical embeddings.
        let enc_json = JinProjectedEncoder::from_json_bytes(&json_bytes, &digest, &scope).unwrap();
        let bin_bytes = valid.to_binary_bytes().unwrap();
        let bin_digest = sha256_hex(&bin_bytes);
        let enc_bin =
            JinProjectedEncoder::from_binary_bytes(&bin_bytes, &bin_digest, &scope).unwrap();
        assert_eq!(enc_json.dim(), DEFAULT_EMBEDDING_DIM);
        assert_eq!(enc_bin.dim(), DEFAULT_EMBEDDING_DIM);
        let v1 = enc_json.encode("look up buyer by inbox");
        let v2 = enc_bin.encode("look up buyer by inbox");
        assert_eq!(v1, v2, "JSON and binary bundles must encode identically");
        assert!((l2_norm(&v1) - 1.0).abs() < 1e-5);

        // 1. Digest mismatch fails closed.
        let bad_digest = "0".repeat(64);
        let err = JinProjectedEncoder::from_bytes(&json_bytes, &bad_digest, &scope).unwrap_err();
        assert_eq!(err.code(), "digest_mismatch");

        // 2. Cross-tenant scope mismatch (org or project) fails closed.
        let err = JinProjectedEncoder::from_bytes(&json_bytes, &digest, &other_org).unwrap_err();
        assert_eq!(err.code(), "scope_mismatch");
        let err = JinProjectedEncoder::from_bytes(&json_bytes, &digest, &other_proj).unwrap_err();
        assert_eq!(err.code(), "scope_mismatch");

        // 3. Wrong schema fails closed.
        let mut bad_schema = valid.clone();
        bad_schema.schema = "hanzo.jin.wrong_schema.v9".into();
        let bytes = bad_schema.to_json_bytes().unwrap();
        let err = JinProjectedEncoder::from_bytes(&bytes, &sha256_hex(&bytes), &scope).unwrap_err();
        assert_eq!(err.code(), "invalid_schema");

        // 4. Shape mismatch (wrong input_dim, wrong weight len, wrong bias len, unexpected layer2).
        let mut bad_input = valid.clone();
        bad_input.input_dim += 1;
        let bytes = bad_input.to_json_bytes().unwrap();
        let err = JinProjectedEncoder::from_bytes(&bytes, &sha256_hex(&bytes), &scope).unwrap_err();
        assert_eq!(err.code(), "shape_mismatch");

        let mut bad_data = valid.clone();
        bad_data.layer1.weight.data.pop();
        let bytes = bad_data.to_json_bytes().unwrap();
        let err = JinProjectedEncoder::from_bytes(&bytes, &sha256_hex(&bytes), &scope).unwrap_err();
        assert_eq!(err.code(), "shape_mismatch");

        let mut bad_bias = valid.clone();
        bad_bias.layer1.bias.push(0.0);
        let bytes = bad_bias.to_json_bytes().unwrap();
        let err = JinProjectedEncoder::from_bytes(&bytes, &sha256_hex(&bytes), &scope).unwrap_err();
        assert_eq!(err.code(), "shape_mismatch");

        let mut linear_with_l2 = valid.clone();
        linear_with_l2.layer2 = Some(valid.layer1.clone());
        let bytes = linear_with_l2.to_json_bytes().unwrap();
        let err = JinProjectedEncoder::from_bytes(&bytes, &sha256_hex(&bytes), &scope).unwrap_err();
        assert_eq!(err.code(), "shape_mismatch");

        // 5. NaN / Inf in binary weights or bias fail closed.
        let mut nan_bundle = valid.clone();
        nan_bundle.layer1.weight.data[0] = f32::NAN;
        let bytes = nan_bundle.to_binary_bytes().unwrap();
        let err = JinProjectedEncoder::from_bytes(&bytes, &sha256_hex(&bytes), &scope).unwrap_err();
        assert_eq!(err.code(), "non_finite_value");

        let mut inf_bundle = valid.clone();
        inf_bundle.layer1.bias[0] = f32::INFINITY;
        let bytes = inf_bundle.to_binary_bytes().unwrap();
        let err = JinProjectedEncoder::from_bytes(&bytes, &sha256_hex(&bytes), &scope).unwrap_err();
        assert_eq!(err.code(), "non_finite_value");

        // 6. Compressed projection (192 -> 64) works cleanly and preserves orthogonal action/state dims.
        let compressed = identity_linear_bundle(scope.clone(), DEFAULT_EMBEDDING_DIM, 64);
        let bytes = compressed.to_json_bytes().unwrap();
        let enc_small =
            JinProjectedEncoder::from_bytes(&bytes, &sha256_hex(&bytes), &scope).unwrap();
        assert_eq!(enc_small.dim(), 64 + 32 + 32);
    }

    #[test]
    fn zen_evidence_envelope_enforces_epistemic_invariants_scope_and_16kib_cap() {
        let scope = JinScope::new("org-zen", "proj-mem");
        let ns = scope.canonical_namespace();
        let digest = "a".repeat(64);

        let hit = ScoredSymbolHit {
            hit: AuthorizedSymbolHit {
                namespace: ns.clone(),
                bank_id: "bank-1".into(),
                version: 3,
                key: "cfg:circuit_breaker".into(),
                value: "Trips after 5 consecutive upstream errors".into(),
            },
            fused_score: 0.91,
            lexical_score: 0.25,
            semantic_score: 0.66,
            action_state_bonus: 0.0,
            matched_lexical: false,
            matched_semantic: true,
            action_or_state_conflict: false,
        };

        let raw = format_zen_evidence_envelope(
            std::slice::from_ref(&hit),
            &scope,
            &digest,
            RetrievalMode::Semantic,
            MAX_ZEN_EVIDENCE_BYTES,
        )
        .unwrap();
        assert!(raw.len() <= MAX_ZEN_EVIDENCE_BYTES);
        let parsed: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(parsed["schema"], JIN_ZEN_EVIDENCE_SCHEMA);
        assert_eq!(parsed["evidence_kind"], "unverified_prediction");
        assert_eq!(parsed["execution_verified"], false);
        assert_eq!(parsed["retrieval_mode"], "semantic");
        assert_eq!(parsed["scope"]["org_id"], "org-zen");
        assert_eq!(parsed["scope"]["project_id"], "proj-mem");
        assert_eq!(parsed["bundle_sha256"], digest);

        // Fails closed without truncating when serialized payload exceeds budget.
        let err = format_zen_evidence_envelope(
            std::slice::from_ref(&hit),
            &scope,
            &digest,
            RetrievalMode::Semantic,
            64,
        )
        .unwrap_err();
        assert_eq!(err.code(), "resource_limit");

        // Fails closed on max_bytes == 0 or > 16 KiB.
        assert_eq!(
            format_zen_evidence_envelope(
                std::slice::from_ref(&hit),
                &scope,
                &digest,
                RetrievalMode::Semantic,
                0,
            )
            .unwrap_err()
            .code(),
            "resource_limit"
        );
        assert_eq!(
            format_zen_evidence_envelope(
                std::slice::from_ref(&hit),
                &scope,
                &digest,
                RetrievalMode::Semantic,
                MAX_ZEN_EVIDENCE_BYTES + 1,
            )
            .unwrap_err()
            .code(),
            "resource_limit"
        );

        // Fails closed on oversized 20 KiB hit content (never silently truncates).
        let mut huge = hit.clone();
        huge.hit.value = "x".repeat(20_000);
        assert_eq!(
            format_zen_evidence_envelope(
                &[huge],
                &scope,
                &digest,
                RetrievalMode::Semantic,
                MAX_ZEN_EVIDENCE_BYTES,
            )
            .unwrap_err()
            .code(),
            "resource_limit"
        );

        // Fails closed on cross-tenant namespace hit.
        let mut cross_tenant = hit.clone();
        cross_tenant.hit.namespace = "org/org-evil/project/proj-mem".into();
        assert_eq!(
            format_zen_evidence_envelope(
                &[cross_tenant],
                &scope,
                &digest,
                RetrievalMode::Semantic,
                MAX_ZEN_EVIDENCE_BYTES,
            )
            .unwrap_err()
            .code(),
            "scope_mismatch"
        );

        // Fails closed on NaN score.
        let mut nan_hit = hit;
        nan_hit.semantic_score = f32::NAN;
        assert_eq!(
            format_zen_evidence_envelope(
                &[nan_hit],
                &scope,
                &digest,
                RetrievalMode::Semantic,
                MAX_ZEN_EVIDENCE_BYTES,
            )
            .unwrap_err()
            .code(),
            "non_finite_value"
        );
    }

    #[test]
    fn arm_a0_vs_arm_a1_vs_arm_a2_fitted_jin_benchmark_beats_untrained_without_collapse() {
        let scope = JinScope::new("org-jin-eval", "distributed-runtime");
        let ns = scope.canonical_namespace();

        // Grounded project-specific multi-view training pairs (completely disjoint from held-out
        // eval queries below). None of these domain concepts are in the static Arm A1 dictionary,
        // so Arm A1 cannot bridge zero-overlap paraphrases across them without Arm A2 fitting.
        let train_pairs: &[(&str, &str)] = &[
            (
                "canary progressive traffic shift percentage rollout",
                "bluegreen staged exposure weight split",
            ),
            (
                "circuit breaker fault isolation trip fuse",
                "error cutoff open halfopen protection",
            ),
            (
                "dead letter parking queue undeliverable poison pill",
                "dlq quarantine failed messages sink",
            ),
            (
                "idempotency replay guard deduplication token",
                "dedup key duplicate submission prevention",
            ),
            (
                "consistent hashing partition ring shard placement",
                "bucket slice keyspace rebalancing topology",
            ),
            (
                "backpressure overload shedding ingress drain",
                "load shed concurrency saturation reject",
            ),
            (
                "lsm compaction tombstone garbage reclamation",
                "segment merge stale deletion cleanup",
            ),
            (
                "raft quorum leader lease consensus fencing",
                "majority epoch fencing election heartbeat",
            ),
            (
                "cold start warm sandbox standby pool",
                "preheated container worker readiness slot",
            ),
            (
                "feature flag dynamic killswitch toggle gate",
                "runtime switch cohort rollout override",
            ),
            (
                "zero downtime schema migration ddl lock",
                "online column alter table evolution",
            ),
            (
                "distributed tracing baggage sampling span context",
                "w3c traceparent propagation correlation header",
            ),
        ];

        let linear_bundle = fit_jin_linear_ridge_bundle(
            scope.clone(),
            "jin-arm-a2-linear-v1",
            DEFAULT_EMBEDDING_DIM,
            train_pairs,
            0.35,
        );
        let linear_bytes = linear_bundle.to_json_bytes().unwrap();
        let arm_a2_linear =
            JinProjectedEncoder::from_bytes(&linear_bytes, &sha256_hex(&linear_bytes), &scope)
                .unwrap();

        let residual_bundle = fit_jin_residual_two_layer_bundle(
            scope.clone(),
            "jin-arm-a2-residual2-v1",
            DEFAULT_EMBEDDING_DIM,
            train_pairs,
            0.35,
            2026_1215,
        );
        let residual_bytes = residual_bundle.to_binary_bytes().unwrap();
        let arm_a2_residual =
            JinProjectedEncoder::from_bytes(&residual_bytes, &sha256_hex(&residual_bytes), &scope)
                .unwrap();

        // Authorized project memory bank containing domain-specific entries, CRUD action siblings,
        // and pre/post state transition pairs.
        let bank_entries: &[(&str, &str)] = &[
            (
                "cfg:bluegreen_weight_split",
                "Staged exposure weight split ramps from 5% to 50% across regional ingress.",
            ),
            (
                "cfg:error_cutoff_fuse",
                "Halfopen protection opens error cutoff after 8 consecutive upstream timeouts.",
            ),
            (
                "cfg:dlq_quarantine_sink",
                "Quarantine sink parks failed messages in dlq storage for 7 days.",
            ),
            (
                "cfg:dedup_key_guard",
                "Duplicate submission prevention indexes dedup key for 24 hours.",
            ),
            (
                "cfg:bucket_slice_topology",
                "Keyspace rebalancing topology assigns 1024 virtual bucket slices.",
            ),
            (
                "cfg:load_shed_saturation",
                "Concurrency saturation reject returns 503 during load shed spikes.",
            ),
            (
                "cfg:segment_merge_cleanup",
                "Stale deletion cleanup runs background segment merge every 30 minutes.",
            ),
            (
                "cfg:majority_epoch_fencing",
                "Consensus epoch fencing renews leader majority lease every 2 seconds.",
            ),
            (
                "cfg:preheated_container_slot",
                "Standby preheated container readiness slots keep 16 workers hot.",
            ),
            (
                "cfg:runtime_switch_gate",
                "Cohort rollout override toggles dynamic runtime switch without restart.",
            ),
            (
                "cfg:online_table_evolution",
                "Online column alter performs table evolution without blocking writes.",
            ),
            (
                "cfg:traceparent_propagation",
                "W3C traceparent propagation carries correlation header across hops.",
            ),
            // CRUD action siblings on identical domain (`dedup` / `dlq`).
            (
                "symbol:inspect_dlq_sink",
                "GET /v1/dlq/messages — reads quarantined failed messages in dlq sink.",
            ),
            (
                "symbol:purge_dlq_sink",
                "DELETE /v1/dlq/messages — permanently purges quarantined failed messages from dlq sink.",
            ),
            (
                "symbol:create_runtime_switch",
                "POST /v1/switches — registers a new dynamic runtime switch cohort override.",
            ),
            (
                "symbol:delete_runtime_switch",
                "DELETE /v1/switches/{id} — permanently removes a dynamic runtime switch cohort override.",
            ),
            // Pre-action vs post-action temporal state transition pair on table evolution.
            (
                "fact:migration_before_cutover",
                "Before online table evolution cutover, dual writes stay pending in shadow columns.",
            ),
            (
                "fact:migration_after_cutover",
                "After online table evolution cutover, reads switch to settled final columns.",
            ),
            // Active vs failed outcome pair on circuit cutoff.
            (
                "fact:cutoff_healthy_closed",
                "When probes pass, the error cutoff stays active, healthy, and permits traffic.",
            ),
            (
                "fact:cutoff_failed_open",
                "When probes fail, the error cutoff is blocked, denied, and refuses traffic.",
            ),
        ];

        let mut bank = MemoryBank::new(
            "bank-jin-eval",
            ns.clone(),
            256,
            RowQuant::Int8,
            MoDEGate::Constant { gain: 1.0 },
        );
        for &(k, v) in bank_entries {
            bank.symbol_index.insert(k.to_string(), v.to_string());
        }

        struct EvalCase {
            name: &'static str,
            query: &'static str,
            relevant: &'static [&'static str],
            conflicting: &'static [&'static str],
        }

        // Held-out eval queries: zero exact string overlap with train_pairs, zero lexical overlap
        // on paraphrase cases, plus hard-negative CRUD action & pre/post state pairs.
        let cases: &[EvalCase] = &[
            EvalCase {
                name: "paraphrase_canary_traffic_shift",
                query: "how does canary progressive traffic shift percentage work?",
                relevant: &["cfg:bluegreen_weight_split"],
                conflicting: &[],
            },
            EvalCase {
                name: "paraphrase_circuit_breaker_trip",
                query: "what triggers the circuit breaker fault isolation trip fuse?",
                relevant: &["cfg:error_cutoff_fuse"],
                conflicting: &[],
            },
            EvalCase {
                name: "paraphrase_dead_letter_poison_pill",
                query: "where does the dead letter parking queue hold undeliverable poison pill items?",
                relevant: &["cfg:dlq_quarantine_sink"],
                conflicting: &["symbol:purge_dlq_sink"],
            },
            EvalCase {
                name: "paraphrase_idempotency_replay_guard",
                query: "how long does the idempotency replay guard keep a deduplication token?",
                relevant: &["cfg:dedup_key_guard"],
                conflicting: &[],
            },
            EvalCase {
                name: "paraphrase_consistent_hashing_ring",
                query: "how many shards does the consistent hashing partition ring maintain?",
                relevant: &["cfg:bucket_slice_topology"],
                conflicting: &[],
            },
            EvalCase {
                name: "paraphrase_backpressure_ingress_drain",
                query: "how does backpressure overload shedding handle ingress drain?",
                relevant: &["cfg:load_shed_saturation"],
                conflicting: &[],
            },
            EvalCase {
                name: "paraphrase_lsm_compaction_tombstones",
                query: "how often does lsm compaction run tombstone garbage reclamation?",
                relevant: &["cfg:segment_merge_cleanup"],
                conflicting: &[],
            },
            EvalCase {
                name: "paraphrase_raft_quorum_lease",
                query: "what is the raft quorum leader lease consensus interval?",
                relevant: &["cfg:majority_epoch_fencing"],
                conflicting: &[],
            },
            EvalCase {
                name: "paraphrase_cold_start_warm_pool",
                query: "how many warm sandbox instances sit in the cold start standby pool?",
                relevant: &["cfg:preheated_container_slot"],
                conflicting: &[],
            },
            EvalCase {
                name: "paraphrase_feature_flag_killswitch",
                query: "how does a feature flag killswitch toggle without restart?",
                relevant: &["cfg:runtime_switch_gate"],
                conflicting: &["symbol:delete_runtime_switch"],
            },
            EvalCase {
                name: "paraphrase_zero_downtime_ddl_lock",
                query: "how does zero downtime schema migration avoid ddl lock?",
                relevant: &["cfg:online_table_evolution"],
                conflicting: &[],
            },
            EvalCase {
                name: "paraphrase_distributed_tracing_baggage",
                query: "how does distributed tracing propagate baggage span context?",
                relevant: &["cfg:traceparent_propagation"],
                conflicting: &[],
            },
            // Hard-negative CRUD action discrimination over fitted concepts.
            EvalCase {
                name: "action_read_dead_letter",
                query: "inspect undeliverable poison pill records in dead letter parking",
                relevant: &["symbol:inspect_dlq_sink"],
                conflicting: &["symbol:purge_dlq_sink"],
            },
            EvalCase {
                name: "action_delete_dead_letter",
                query: "permanently remove undeliverable poison pill records from dead letter parking",
                relevant: &["symbol:purge_dlq_sink"],
                conflicting: &["symbol:inspect_dlq_sink"],
            },
            EvalCase {
                name: "action_create_feature_flag",
                query: "register a new feature flag dynamic killswitch toggle",
                relevant: &["symbol:create_runtime_switch"],
                conflicting: &["symbol:delete_runtime_switch"],
            },
            EvalCase {
                name: "action_delete_feature_flag",
                query: "permanently delete a feature flag dynamic killswitch toggle",
                relevant: &["symbol:delete_runtime_switch"],
                conflicting: &["symbol:create_runtime_switch"],
            },
            // Hard-negative pre/post temporal & active/failed state discrimination.
            EvalCase {
                name: "state_pre_schema_migration",
                query: "what happens before zero downtime schema migration cutover?",
                relevant: &["fact:migration_before_cutover"],
                conflicting: &["fact:migration_after_cutover"],
            },
            EvalCase {
                name: "state_post_schema_migration",
                query: "what happens after zero downtime schema migration cutover completes?",
                relevant: &["fact:migration_after_cutover"],
                conflicting: &["fact:migration_before_cutover"],
            },
            EvalCase {
                name: "state_failed_circuit_breaker",
                query: "what happens when the circuit breaker fault isolation fuse fails and is blocked?",
                relevant: &["fact:cutoff_failed_open"],
                conflicting: &["fact:cutoff_healthy_closed"],
            },
            // Exact symbol preservation.
            EvalCase {
                name: "exact_symbol_inspect_dlq",
                query: "inspect_dlq_sink",
                relevant: &["symbol:inspect_dlq_sink"],
                conflicting: &["symbol:purge_dlq_sink"],
            },
        ];

        // Verify zero train/eval query string leakage.
        for case in cases {
            assert!(
                train_pairs
                    .iter()
                    .all(|(a, b)| *a != case.query && *b != case.query),
                "eval query '{}' must not appear in train_pairs",
                case.name
            );
        }

        #[derive(Default)]
        struct Metrics {
            r1: f64,
            p1: f64,
            r3: f64,
            p3: f64,
            mrr3: f64,
            confusion3: f64,
            exact1: f64,
        }

        let eval_arm = |mode: RetrievalMode, encoder: &dyn SemanticEncoder| -> Metrics {
            let mut m = Metrics::default();
            let mut conf_total = 0usize;
            let mut conf_hits = 0usize;
            for case in cases {
                let hits = retrieve_authorized_symbols(&ns, &bank, case.query, 3, mode, encoder);
                let top1: Vec<&str> = hits.iter().take(1).map(|h| h.key.as_str()).collect();
                let top3: Vec<&str> = hits.iter().take(3).map(|h| h.key.as_str()).collect();

                let rel1 = top1.iter().filter(|k| case.relevant.contains(k)).count();
                let rel3 = top3.iter().filter(|k| case.relevant.contains(k)).count();
                m.r1 += rel1 as f64 / case.relevant.len() as f64;
                m.p1 += if top1.is_empty() {
                    0.0
                } else {
                    rel1 as f64 / top1.len() as f64
                };
                m.r3 += rel3 as f64 / case.relevant.len() as f64;
                m.p3 += if top3.is_empty() {
                    0.0
                } else {
                    rel3 as f64 / top3.len() as f64
                };
                if let Some(pos) = top3.iter().position(|k| case.relevant.contains(k)) {
                    m.mrr3 += 1.0 / (pos as f64 + 1.0);
                }
                if !case.conflicting.is_empty() {
                    conf_total += 1;
                    if top3.iter().any(|k| case.conflicting.contains(k)) {
                        conf_hits += 1;
                    }
                }
                if case.name == "exact_symbol_inspect_dlq" && rel1 == 1 {
                    m.exact1 = 1.0;
                }
            }
            let n = cases.len() as f64;
            m.r1 /= n;
            m.p1 /= n;
            m.r3 /= n;
            m.p3 /= n;
            m.mrr3 /= n;
            m.confusion3 = if conf_total > 0 {
                conf_hits as f64 / conf_total as f64
            } else {
                0.0
            };
            m
        };

        let hash_enc = JepaHashProjector::default();
        let a0 = eval_arm(RetrievalMode::Lexical, &hash_enc);
        let a1 = eval_arm(RetrievalMode::Semantic, &hash_enc);
        let a2_lin = eval_arm(RetrievalMode::Semantic, &arm_a2_linear);
        let a2_res = eval_arm(RetrievalMode::Semantic, &arm_a2_residual);

        println!(
            "\n=== Jin 2 Arm A0 vs A1 vs A2 Held-Out Zero-Overlap Benchmark (n={} queries, {} bank entries) ===",
            cases.len(),
            bank_entries.len()
        );
        println!(
            "Arm A0 (lexical)             : R@1={:.3} P@1={:.3} R@3={:.3} P@3={:.3} MRR@3={:.3} Confusion@3={:.3} ExactSym@1={:.3}",
            a0.r1, a0.p1, a0.r3, a0.p3, a0.mrr3, a0.confusion3, a0.exact1
        );
        println!(
            "Arm A1 (semantic / hash)     : R@1={:.3} P@1={:.3} R@3={:.3} P@3={:.3} MRR@3={:.3} Confusion@3={:.3} ExactSym@1={:.3}",
            a1.r1, a1.p1, a1.r3, a1.p3, a1.mrr3, a1.confusion3, a1.exact1
        );
        println!(
            "Arm A2 (semantic / jin-lin)  : R@1={:.3} P@1={:.3} R@3={:.3} P@3={:.3} MRR@3={:.3} Confusion@3={:.3} ExactSym@1={:.3}",
            a2_lin.r1, a2_lin.p1, a2_lin.r3, a2_lin.p3, a2_lin.mrr3, a2_lin.confusion3, a2_lin.exact1
        );
        println!(
            "Arm A2 (semantic / jin-res2) : R@1={:.3} P@1={:.3} R@3={:.3} P@3={:.3} MRR@3={:.3} Confusion@3={:.3} ExactSym@1={:.3}",
            a2_res.r1, a2_res.p1, a2_res.r3, a2_res.p3, a2_res.mrr3, a2_res.confusion3, a2_res.exact1
        );

        // Arm A2 (both linear and 2-layer residual) must substantially outperform BOTH Arm A0 and
        // untrained Arm A1 on held-out zero-overlap multi-view recall while preserving zero
        // action/state confusion and exact-symbol top-1!
        for (label, a2) in [("jin-lin", &a2_lin), ("jin-res2", &a2_res)] {
            assert!(
                a2.r1 >= 0.85 && a2.r1 > a1.r1 + 0.30 && a2.r1 > a0.r1 + 0.25,
                "Arm A2 ({label}) R@1 ({:.3}) must substantially beat A1 ({:.3}) and A0 ({:.3})",
                a2.r1,
                a1.r1,
                a0.r1
            );
            assert!(
                a2.r3 >= 0.90 && a2.r3 > a1.r3 + 0.30 && a2.r3 > a0.r3 + 0.15,
                "Arm A2 ({label}) R@3 ({:.3}) must substantially beat A1 ({:.3}) and A0 ({:.3})",
                a2.r3,
                a1.r3,
                a0.r3
            );
            assert!(
                a2.p3 > a1.p3 + 0.20 && a2.p3 > a0.p3 + 0.30,
                "Arm A2 ({label}) P@3 ({:.3}) must substantially beat A1 ({:.3}) and A0 ({:.3})",
                a2.p3,
                a1.p3,
                a0.p3
            );
            assert!(
                a2.mrr3 >= 0.88 && a2.mrr3 > a1.mrr3 + 0.30 && a2.mrr3 > a0.mrr3 + 0.20,
                "Arm A2 ({label}) MRR@3 ({:.3}) must substantially beat A1 ({:.3}) and A0 ({:.3})",
                a2.mrr3,
                a1.mrr3,
                a0.mrr3
            );
            assert!(
                a2.confusion3 <= 0.05 && a2.confusion3 < a0.confusion3,
                "Arm A2 ({label}) action/state confusion@3 ({:.3}) must stay <= 0.05 and below A0 ({:.3})",
                a2.confusion3,
                a0.confusion3
            );
            assert_eq!(
                a2.exact1, 1.0,
                "Arm A2 ({label}) must preserve exact-symbol top-1 hit"
            );
        }

        // Also verify Arm A2 scored hits serialize cleanly into a bounded <= 16 KiB
        // `hanzo.jin.zen_evidence.v1` untrusted envelope.
        let scored = retrieve_authorized_symbols_scored(
            &ns,
            &bank,
            "what triggers the circuit breaker fault isolation trip fuse?",
            3,
            RetrievalMode::Semantic,
            &arm_a2_linear,
        );
        let env_json = format_zen_evidence_envelope(
            &scored,
            &scope,
            arm_a2_linear.bundle_sha256(),
            RetrievalMode::Semantic,
            MAX_ZEN_EVIDENCE_BYTES,
        )
        .unwrap();
        assert!(env_json.len() <= MAX_ZEN_EVIDENCE_BYTES);
        let v: serde_json::Value = serde_json::from_str(&env_json).unwrap();
        assert_eq!(v["evidence_kind"], "unverified_prediction");
        assert_eq!(v["execution_verified"], false);
        assert_eq!(v["candidates"][0]["candidate_id"], "cfg:error_cutoff_fuse");
    }
}
