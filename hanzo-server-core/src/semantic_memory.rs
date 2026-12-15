// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! JEPA-aligned semantic memory candidate generation and hybrid retrieval (Arm A0 / Arm A1)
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
//! - **Pluggable encoder**: [`SemanticEncoder`] allows a trained JEPA latent encoder checkpoint to
//!   drop in later without changing the retrieval or authorization contract.

use std::collections::HashSet;

use hanzo_engine::memory::{AuthorizedSymbolHit, MemoryBank};
use serde::{Deserialize, Serialize};

/// Environment variables selecting retrieval arm (`lexical` / `a0` vs `hybrid` / `a1`).
pub const ENGINE_RETRIEVAL_MODE_ENV: &str = "ENGINE_MEMORY_RETRIEVAL_MODE";
pub const RETRIEVAL_MODE_ENV: &str = "HANZO_MEMORY_RETRIEVAL_MODE";

/// Default latent dimension for [`JepaHashProjector`].
pub const DEFAULT_EMBEDDING_DIM: usize = 256;

/// Minimum cosine similarity required for a pure-semantic (zero lexical overlap) candidate
/// to be admitted in Arm A1 (`HybridSemantic`) mode.
const SEMANTIC_MIN_COSINE: f32 = 0.24;

/// Minimum fused score required for a pure-semantic candidate to be admitted in Arm A1.
const FUSED_MIN_SCORE: f32 = 0.28;

/// Subspace weights prior to full-vector L2 normalization.
const W_CONTENT: f32 = 0.78;
const W_ACTION: f32 = 0.44;
const W_STATE: f32 = 0.44;

/// Retrieval mode toggle supporting deterministic head-to-head benchmarking between
/// Arm A0 (lexical-only baseline) and Arm A1 (hybrid lexical + semantic).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RetrievalMode {
    /// Arm A0: original lexical token-overlap baseline.
    LexicalOnly,
    /// Arm A1: dual-channel lexical + JEPA semantic candidate generation with
    /// explicit action/state polarity preservation.
    #[default]
    HybridSemantic,
}

impl RetrievalMode {
    /// Parse retrieval mode from `ENGINE_MEMORY_RETRIEVAL_MODE` / `HANZO_MEMORY_RETRIEVAL_MODE`,
    /// defaulting to [`Self::HybridSemantic`].
    pub fn from_env() -> Self {
        match hanzo_engine::engine_env_var(ENGINE_RETRIEVAL_MODE_ENV, RETRIEVAL_MODE_ENV)
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("lexical" | "lexical_only" | "a0") => Self::LexicalOnly,
            _ => Self::HybridSemantic,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::LexicalOnly => "lexical_only",
            Self::HybridSemantic => "hybrid_semantic",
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

    fn project_with_signature(
        &self,
        key_opt: Option<&str>,
        value: &str,
        sig: &ActionStateSignature,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; self.dim];

        // 1. Content subspace: raw/stemmed tokens + canonical concepts + bigrams + char n-grams.
        let content_slice = &mut out[..self.content_dim];
        if let Some(key) = key_opt {
            project_content_text(key, 1.35, content_slice);
        }
        project_content_text(value, 1.0, content_slice);
        normalize_and_scale(content_slice, W_CONTENT);

        // 2. Action subspace: regular 3-simplex replicated across `action_dim`.
        let action_end = self.content_dim + self.action_dim;
        let action_slice = &mut out[self.content_dim..action_end];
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
        RetrievalMode::LexicalOnly => retrieve_lexical_only(namespace, bank, query_text, max_hits),
        RetrievalMode::HybridSemantic => {
            retrieve_hybrid_semantic(namespace, bank, query_text, max_hits, encoder)
        }
    }
}

/// Arm A0: exact original lexical overlap ranking baseline.
fn retrieve_lexical_only(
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

/// Arm A1: dual-channel lexical + semantic candidate generation with action/state polarity
/// preservation and deterministic fusion.
fn retrieve_hybrid_semantic(
    namespace: &str,
    bank: &MemoryBank,
    query_text: &str,
    max_hits: usize,
    encoder: &dyn SemanticEncoder,
) -> Vec<ScoredSymbolHit> {
    // Preserve deterministic listing behavior for empty queries.
    if query_text.trim().is_empty() {
        return retrieve_lexical_only(namespace, bank, query_text, max_hits);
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
            RetrievalMode::HybridSemantic,
            &MockJepaCheckpointEncoder,
        );
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].key, "cfg:p99_slo_ms");
    }
}
