// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Proof of Useful AI Computation for Pillar III (Hanzo Network).
//!
//! Operates under an **adversarial, permissionless** threat model for coarse-grained Zen 7 jobs
//! (`Inference`, `TrainingStep`, `MemoryCompilation`, `BenchmarkQualification`).
//!
//! **Fundamental invariant:** A valid ML-DSA-65 signature over an [`ExecutionCommitment`] only
//! binds provider authorship and enables slashing — it NEVER proves numerical correctness.
//! Correctness is established by deterministic checkpoint quantization + Merkle commitment,
//! VRF/hash-derived randomized spot-check challenges, independent recomputation within explicit
//! cross-hardware numerical tolerances (`max_abs_diff <= eps_abs`, `cosine_sim >= min_cos`),
//! and self-verifying cryptographic [`FraudProof`]s.

use ml_dsa::{EncodedSignature, MlDsa65, Signature, SigningKey, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};

const COMMITMENT_SIGNING_DOMAIN: &[u8] = b"HANZO_PILLAR3_EXEC_COMMIT_V1";
const MERKLE_LEAF_DOMAIN: &[u8] = b"\x00HANZO_P3_CKPT_LEAF_V1";
const MERKLE_NODE_DOMAIN: &[u8] = b"\x01HANZO_P3_CKPT_NODE_V1";
const CHALLENGE_VRF_DOMAIN: &[u8] = b"HANZO_PILLAR3_CHALLENGE_V1";
const FRAUD_PROOF_DOMAIN: &[u8] = b"HANZO_PILLAR3_FRAUD_PROOF_V1";

/// Provider signing key: ML-DSA-65 (FIPS 204), derived from a 32-byte seed (the key at rest).
pub type ProviderSigningKey = SigningKey<MlDsa65>;
/// Provider verifying key: ML-DSA-65 (FIPS 204); its FIPS 204 encoding is 1952 bytes.
pub type ProviderVerifyingKey = VerifyingKey<MlDsa65>;

/// ML-DSA-65 signature length in bytes (FIPS 204).
pub const MLDSA65_SIGNATURE_LENGTH: usize = 3309;
/// ML-DSA-65 public key length in bytes (FIPS 204).
pub const MLDSA65_PUBLIC_KEY_LENGTH: usize = 1952;

/// FIPS 204 context string for commitment signatures: empty. `COMMITMENT_SIGNING_DOMAIN` already
/// separates the signed payload.
const COMMITMENT_SIGNING_CONTEXT: &[u8] = b"";

/// Exact integer precision limit in IEEE-754 `f64` (`2^53 = 9_007_199_254_740_992`).
const MAX_EXACT_F64_INT: f64 = 9_007_199_254_740_992.0;

/// Coarse-grained decentralized AI job categories supported by Pillar III.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum JobKind {
    /// Zen 7 text / multimodal inference job.
    Inference,
    /// Decentralized low-rank training step producing composable adapter deltas.
    TrainingStep,
    /// Offline programmable memory compilation job.
    MemoryCompilation,
    /// Deterministic benchmark qualification run.
    BenchmarkQualification,
}

impl JobKind {
    fn tag_byte(self) -> u8 {
        match self {
            Self::Inference => 1,
            Self::TrainingStep => 2,
            Self::MemoryCompilation => 3,
            Self::BenchmarkQualification => 4,
        }
    }
}

/// Explicit execution & quantization profile declaring how a provider produced its checkpoints.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DeterministicProfile {
    /// Human-readable profile identifier (e.g. `"zen7-bf16-deterministic-v1"`).
    pub profile_id: String,
    /// Compute precision identifier (e.g. `"bf16"`, `"fp16"`, `"f32"`, `"int8"`).
    pub dtype: String,
    /// Quantization bucket step used when hashing checkpoint hidden-state / logit vectors.
    pub bucket_step: f64,
    /// Deterministic PRNG seed for sampling / dropout.
    pub seed: u64,
    /// Whether deterministic reduction ordering was enabled during execution.
    pub fixed_reduction_order: bool,
}

impl DeterministicProfile {
    /// Standard Zen 7 BF16 cross-hardware verifiable profile.
    pub fn zen7_bf16_default(seed: u64) -> Self {
        Self {
            profile_id: "zen7-bf16-deterministic-v1".to_string(),
            dtype: "bf16".to_string(),
            bucket_step: 1e-4,
            seed,
            fixed_reduction_order: true,
        }
    }

    /// Standard Zen 7 FP16 cross-hardware verifiable profile.
    pub fn zen7_fp16_default(seed: u64) -> Self {
        Self {
            profile_id: "zen7-fp16-deterministic-v1".to_string(),
            dtype: "fp16".to_string(),
            bucket_step: 1e-4,
            seed,
            fixed_reduction_order: true,
        }
    }
}

/// Explicit numerical tolerance envelope for cross-hardware verification.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct NumericalTolerance {
    /// Maximum allowed elementwise absolute difference `max_i |claimed[i] - expected[i]|`.
    pub eps_abs: f64,
    /// Minimum allowed cosine similarity between claimed and recomputed checkpoint vectors.
    pub min_cos: f64,
}

impl NumericalTolerance {
    /// Explicit cross-hardware BF16 rounding envelope (`max_abs_diff <= 2e-3`, `cos >= 0.999`).
    pub const fn bf16_cross_hardware() -> Self {
        Self {
            eps_abs: 2e-3,
            min_cos: 0.999,
        }
    }

    /// Explicit cross-hardware FP16 rounding envelope (`max_abs_diff <= 1e-3`, `cos >= 0.9995`).
    pub const fn fp16_cross_hardware() -> Self {
        Self {
            eps_abs: 1e-3,
            min_cos: 0.9995,
        }
    }

    /// Strict F32 verification envelope (`max_abs_diff <= 1e-5`, `cos >= 0.99999`).
    pub const fn strict_f32() -> Self {
        Self {
            eps_abs: 1e-5,
            min_cos: 0.99999,
        }
    }
}

/// Errors arising during commitment construction, verification, or fraud proof validation.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum VerifiableComputeError {
    #[error("invalid quantization bucket step: must be finite and > 0")]
    InvalidBucketStep,
    #[error("non-finite floating-point value at index {index}")]
    NonFiniteValue { index: usize },
    #[error("quantized value at index {index} overflows exact f64 integer range")]
    QuantizationOverflow { index: usize },
    #[error("checkpoint tree requires at least one leaf")]
    EmptyCheckpointTree,
    #[error("invalid hex encoding for field `{field}`: {reason}")]
    InvalidHex { field: &'static str, reason: String },
    #[error("invalid ML-DSA-65 signature or public key: {0}")]
    InvalidSignature(String),
    #[error("provider public key mismatch between commitment and expected verifier key")]
    PublicKeyMismatch,
    #[error("invalid challenge parameters: {0}")]
    InvalidChallenge(String),
    #[error("fraud proof verification failed: {0}")]
    InvalidFraudProof(String),
}

/// Coordinate `(layer_idx, token_pos)` identifying a committed execution checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CheckpointCoord {
    pub layer_idx: u32,
    pub token_pos: u32,
}

/// A deterministic quantized checkpoint vector committed as a leaf in [`CheckpointMerkleTree`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheckpointLeaf {
    pub coord: CheckpointCoord,
    pub bucket_step: f64,
    pub quantized_buckets: Vec<i64>,
}

impl CheckpointLeaf {
    /// Quantizes a hidden-state or logit `f32` vector into deterministic integer buckets.
    pub fn from_values(
        coord: CheckpointCoord,
        values: &[f32],
        bucket_step: f64,
    ) -> Result<Self, VerifiableComputeError> {
        if !bucket_step.is_finite() || bucket_step <= 0.0 {
            return Err(VerifiableComputeError::InvalidBucketStep);
        }
        let mut quantized_buckets = Vec::with_capacity(values.len());
        for (index, &v) in values.iter().enumerate() {
            if !v.is_finite() {
                return Err(VerifiableComputeError::NonFiniteValue { index });
            }
            let scaled = (f64::from(v) / bucket_step).round();
            if !scaled.is_finite() || scaled.abs() > MAX_EXACT_F64_INT {
                return Err(VerifiableComputeError::QuantizationOverflow { index });
            }
            quantized_buckets.push(f64_exact_int_to_i64(scaled));
        }
        Ok(Self {
            coord,
            bucket_step,
            quantized_buckets,
        })
    }

    /// Reconstructs the committed `f64` vector from the deterministic quantized buckets.
    pub fn dequantize(&self) -> Vec<f64> {
        self.quantized_buckets
            .iter()
            .map(|&q| i64_bucket_to_f64(q) * self.bucket_step)
            .collect()
    }

    /// Computes the canonical domain-separated SHA-256 leaf digest.
    pub fn leaf_hash(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(MERKLE_LEAF_DOMAIN);
        hasher.update(self.coord.layer_idx.to_be_bytes());
        hasher.update(self.coord.token_pos.to_be_bytes());
        hasher.update(self.bucket_step.to_bits().to_be_bytes());
        let len_u64 = u64::try_from(self.quantized_buckets.len()).unwrap_or(u64::MAX);
        hasher.update(len_u64.to_be_bytes());
        for &q in &self.quantized_buckets {
            hasher.update(q.to_be_bytes());
        }
        hasher.finalize().into()
    }
}

#[inline]
#[allow(clippy::cast_possible_truncation)]
fn f64_exact_int_to_i64(v: f64) -> i64 {
    // Callers validate `v.is_finite() && v.abs() <= 2^53` before invoking.
    v as i64
}

#[inline]
#[allow(clippy::cast_precision_loss)]
fn i64_bucket_to_f64(q: i64) -> f64 {
    // Quantized buckets are bounded to `|q| <= 2^53`, which is lossless in IEEE-754 `f64`.
    q as f64
}

/// One sibling step in a binary SHA-256 Merkle inclusion proof.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleProofStep {
    pub sibling_hex: String,
    pub is_left_sibling: bool,
}

/// Merkle inclusion proof authenticating a [`CheckpointLeaf`] under `checkpoint_merkle_root`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleProof {
    pub leaf_index: usize,
    pub steps: Vec<MerkleProofStep>,
}

impl MerkleProof {
    /// Verifies that `leaf_hash` reconstructs `expected_root` along this proof path.
    pub fn verify(&self, leaf_hash: [u8; 32], expected_root: [u8; 32]) -> bool {
        let mut acc = leaf_hash;
        for step in &self.steps {
            let Ok(sibling_bytes) = hex::decode(&step.sibling_hex) else {
                return false;
            };
            let Ok(sibling): Result<[u8; 32], _> = sibling_bytes.try_into() else {
                return false;
            };
            acc = if step.is_left_sibling {
                hash_merkle_node(sibling, acc)
            } else {
                hash_merkle_node(acc, sibling)
            };
        }
        acc == expected_root
    }
}

/// A provider's revealed checkpoint leaf paired with its Merkle inclusion proof.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CheckpointOpening {
    pub leaf: CheckpointLeaf,
    pub merkle_proof: MerkleProof,
}

/// Binary SHA-256 Merkle tree committing to all execution checkpoints for a job.
#[derive(Clone, Debug)]
pub struct CheckpointMerkleTree {
    leaves: Vec<CheckpointLeaf>,
    levels: Vec<Vec<[u8; 32]>>,
    coord_index: HashMap<CheckpointCoord, usize>,
}

impl CheckpointMerkleTree {
    /// Builds a checkpoint Merkle tree from ordered checkpoint leaves.
    pub fn build(leaves: Vec<CheckpointLeaf>) -> Result<Self, VerifiableComputeError> {
        if leaves.is_empty() {
            return Err(VerifiableComputeError::EmptyCheckpointTree);
        }
        let mut coord_index = HashMap::with_capacity(leaves.len());
        let mut level0 = Vec::with_capacity(leaves.len());
        for (idx, leaf) in leaves.iter().enumerate() {
            coord_index.insert(leaf.coord, idx);
            level0.push(leaf.leaf_hash());
        }

        let mut levels = vec![level0];
        while levels.last().map_or(0, Vec::len) > 1 {
            let prev = levels.last().unwrap();
            let mut next = Vec::with_capacity(prev.len().div_ceil(2));
            let mut i = 0;
            while i < prev.len() {
                let left = prev[i];
                let right = if i + 1 < prev.len() {
                    prev[i + 1]
                } else {
                    prev[i]
                };
                next.push(hash_merkle_node(left, right));
                i += 2;
            }
            levels.push(next);
        }

        Ok(Self {
            leaves,
            levels,
            coord_index,
        })
    }

    /// Returns the 32-byte Merkle root.
    pub fn root(&self) -> [u8; 32] {
        self.levels
            .last()
            .and_then(|top| top.first())
            .copied()
            .unwrap_or([0u8; 32])
    }

    /// Returns the lowercase hex-encoded Merkle root.
    pub fn root_hex(&self) -> String {
        hex::encode(self.root())
    }

    /// Returns the number of committed checkpoint leaves.
    pub fn len(&self) -> usize {
        self.leaves.len()
    }

    /// Returns `true` if the tree contains no leaves.
    pub fn is_empty(&self) -> bool {
        self.leaves.is_empty()
    }

    /// Returns all committed checkpoint coordinates in leaf order.
    pub fn coords(&self) -> Vec<CheckpointCoord> {
        self.leaves.iter().map(|l| l.coord).collect()
    }

    /// Opens the leaf at `leaf_index` with its Merkle inclusion proof.
    pub fn open(&self, leaf_index: usize) -> Option<CheckpointOpening> {
        let leaf = self.leaves.get(leaf_index)?.clone();
        let mut steps = Vec::with_capacity(self.levels.len().saturating_sub(1));
        let mut idx = leaf_index;
        for level in &self.levels[..self.levels.len().saturating_sub(1)] {
            let (sibling, is_left_sibling) = if idx % 2 == 0 {
                let right_idx = if idx + 1 < level.len() { idx + 1 } else { idx };
                (level[right_idx], false)
            } else {
                (level[idx - 1], true)
            };
            steps.push(MerkleProofStep {
                sibling_hex: hex::encode(sibling),
                is_left_sibling,
            });
            idx /= 2;
        }
        Some(CheckpointOpening {
            leaf,
            merkle_proof: MerkleProof { leaf_index, steps },
        })
    }

    /// Opens the leaf matching `coord` with its Merkle inclusion proof.
    pub fn open_by_coord(&self, coord: CheckpointCoord) -> Option<CheckpointOpening> {
        let &idx = self.coord_index.get(&coord)?;
        self.open(idx)
    }
}

fn hash_merkle_node(left: [u8; 32], right: [u8; 32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(MERKLE_NODE_DOMAIN);
    hasher.update(left);
    hasher.update(right);
    hasher.finalize().into()
}

/// Cryptographic commitment published by a compute provider upon finishing a coarse-grained job.
///
/// **Security note:** A valid `provider_signature_hex` proves ONLY that `provider_peer_id`
/// authored and is slashable for this commitment — it NEVER proves numerical correctness.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExecutionCommitment {
    pub job_id: String,
    pub job_kind: JobKind,
    pub provider_peer_id: String,
    pub provider_pubkey_hex: String,
    pub model_sha256: String,
    pub tokenizer_sha256: String,
    pub input_digest_sha256: String,
    pub output_digest_sha256: String,
    pub checkpoint_merkle_root: String,
    pub checkpoint_count: u32,
    pub deterministic_profile: DeterministicProfile,
    pub flops_claimed: u64,
    pub timestamp_unix_secs: u64,
    pub provider_signature_hex: String,
}

impl ExecutionCommitment {
    /// Produces the deterministic domain-separated byte payload covered by `provider_signature_hex`.
    pub fn canonical_signing_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(512);
        out.extend_from_slice(COMMITMENT_SIGNING_DOMAIN);
        push_len_prefixed(&mut out, self.job_id.as_bytes());
        out.push(self.job_kind.tag_byte());
        push_len_prefixed(&mut out, self.provider_peer_id.as_bytes());
        push_len_prefixed(&mut out, self.provider_pubkey_hex.as_bytes());
        push_len_prefixed(&mut out, self.model_sha256.as_bytes());
        push_len_prefixed(&mut out, self.tokenizer_sha256.as_bytes());
        push_len_prefixed(&mut out, self.input_digest_sha256.as_bytes());
        push_len_prefixed(&mut out, self.output_digest_sha256.as_bytes());
        push_len_prefixed(&mut out, self.checkpoint_merkle_root.as_bytes());
        out.extend_from_slice(&self.checkpoint_count.to_be_bytes());
        push_len_prefixed(&mut out, self.deterministic_profile.profile_id.as_bytes());
        push_len_prefixed(&mut out, self.deterministic_profile.dtype.as_bytes());
        out.extend_from_slice(
            &self
                .deterministic_profile
                .bucket_step
                .to_bits()
                .to_be_bytes(),
        );
        out.extend_from_slice(&self.deterministic_profile.seed.to_be_bytes());
        out.push(u8::from(self.deterministic_profile.fixed_reduction_order));
        out.extend_from_slice(&self.flops_claimed.to_be_bytes());
        out.extend_from_slice(&self.timestamp_unix_secs.to_be_bytes());
        out
    }

    /// Signs the commitment in-place with the provider's ML-DSA-65 key (deterministic, pure
    /// FIPS 204, empty context) and records the 1952-byte public key in `provider_pubkey_hex`.
    pub fn sign(&mut self, signing_key: &ProviderSigningKey) -> Result<(), VerifiableComputeError> {
        let key = signing_key.expanded_key();
        self.provider_pubkey_hex = hex::encode(key.verifying_key().encode());
        let payload = self.canonical_signing_bytes();
        let sig = key
            .sign_deterministic(&payload, COMMITMENT_SIGNING_CONTEXT)
            .map_err(|_| {
                VerifiableComputeError::InvalidSignature("ML-DSA-65 signing failed".to_string())
            })?;
        self.provider_signature_hex = hex::encode(sig.encode());
        Ok(())
    }

    /// Verifies the ML-DSA-65 signature against `expected_pubkey`.
    ///
    /// Remember: passing this check establishes provider authorship/accountability ONLY,
    /// NOT that the AI computation was honest.
    pub fn verify_signature(
        &self,
        expected_pubkey: &ProviderVerifyingKey,
    ) -> Result<(), VerifiableComputeError> {
        let pk_bytes = hex::decode(&self.provider_pubkey_hex).map_err(|e| {
            VerifiableComputeError::InvalidHex {
                field: "provider_pubkey_hex",
                reason: e.to_string(),
            }
        })?;
        if pk_bytes.as_slice() != expected_pubkey.encode().as_slice() {
            return Err(VerifiableComputeError::PublicKeyMismatch);
        }

        let sig_bytes = hex::decode(&self.provider_signature_hex).map_err(|e| {
            VerifiableComputeError::InvalidHex {
                field: "provider_signature_hex",
                reason: e.to_string(),
            }
        })?;
        let sig_enc =
            EncodedSignature::<MlDsa65>::try_from(sig_bytes.as_slice()).map_err(|_| {
                VerifiableComputeError::InvalidSignature(format!(
                    "expected {MLDSA65_SIGNATURE_LENGTH} signature bytes, got {}",
                    sig_bytes.len()
                ))
            })?;
        let sig = Signature::<MlDsa65>::decode(&sig_enc).ok_or_else(|| {
            VerifiableComputeError::InvalidSignature("malformed signature encoding".to_string())
        })?;
        let payload = self.canonical_signing_bytes();
        if expected_pubkey.verify_with_context(&payload, COMMITMENT_SIGNING_CONTEXT, &sig) {
            Ok(())
        } else {
            Err(VerifiableComputeError::InvalidSignature(
                "signature does not verify".to_string(),
            ))
        }
    }

    /// Decodes the 32-byte `checkpoint_merkle_root`.
    pub fn merkle_root_bytes(&self) -> Result<[u8; 32], VerifiableComputeError> {
        let bytes = hex::decode(&self.checkpoint_merkle_root).map_err(|e| {
            VerifiableComputeError::InvalidHex {
                field: "checkpoint_merkle_root",
                reason: e.to_string(),
            }
        })?;
        bytes
            .try_into()
            .map_err(|_| VerifiableComputeError::InvalidHex {
                field: "checkpoint_merkle_root",
                reason: "expected 32-byte SHA-256 hex root".to_string(),
            })
    }

    /// Computes a canonical SHA-256 digest identifying this signed commitment.
    pub fn commitment_digest_sha256(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(self.canonical_signing_bytes());
        push_len_prefixed_hash(&mut hasher, self.provider_signature_hex.as_bytes());
        hasher.finalize().into()
    }

    /// Hex-encoded SHA-256 digest of this signed commitment.
    pub fn commitment_digest_hex(&self) -> String {
        hex::encode(self.commitment_digest_sha256())
    }
}

fn push_len_prefixed(buf: &mut Vec<u8>, bytes: &[u8]) {
    let len_u64 = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    buf.extend_from_slice(&len_u64.to_be_bytes());
    buf.extend_from_slice(bytes);
}

fn push_len_prefixed_hash(hasher: &mut Sha256, bytes: &[u8]) {
    let len_u64 = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    hasher.update(len_u64.to_be_bytes());
    hasher.update(bytes);
}

/// Deterministic specification of which `(layer_idx, token_pos)` checkpoints a provider must open.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChallengeSpec {
    pub commitment_digest_hex: String,
    pub beacon_entropy_hex: String,
    pub sample_count: usize,
    pub challenged_indices: Vec<usize>,
    pub challenged_coords: Vec<CheckpointCoord>,
}

/// Deterministic VRF-like / hash-derived checkpoint sampler.
///
/// Samples `k` distinct `(layer_idx, token_pos)` checkpoints from a committed trace using
/// unpredictability entropy (`beacon_entropy`) supplied *after* the provider publishes its
/// [`ExecutionCommitment`].
pub struct ChallengeGenerator;

impl ChallengeGenerator {
    /// Deterministically samples `sample_count` distinct checkpoints without replacement.
    pub fn generate(
        commitment: &ExecutionCommitment,
        beacon_entropy: &[u8],
        available_coords: &[CheckpointCoord],
        sample_count: usize,
    ) -> Result<ChallengeSpec, VerifiableComputeError> {
        if beacon_entropy.is_empty() {
            return Err(VerifiableComputeError::InvalidChallenge(
                "beacon_entropy must be non-empty".to_string(),
            ));
        }
        if available_coords.is_empty() {
            return Err(VerifiableComputeError::InvalidChallenge(
                "available_coords must be non-empty".to_string(),
            ));
        }
        if sample_count == 0 {
            return Err(VerifiableComputeError::InvalidChallenge(
                "sample_count must be >= 1".to_string(),
            ));
        }

        let commit_digest = commitment.commitment_digest_sha256();
        let mut seed_hasher = Sha256::new();
        seed_hasher.update(CHALLENGE_VRF_DOMAIN);
        seed_hasher.update(commit_digest);
        seed_hasher.update(beacon_entropy);
        let master_seed: [u8; 32] = seed_hasher.finalize().into();

        let n = available_coords.len();
        let k = sample_count.min(n);
        let mut pool: Vec<usize> = (0..n).collect();
        let mut challenged_indices = Vec::with_capacity(k);
        let mut challenged_coords = Vec::with_capacity(k);

        for step in 0..k {
            let remaining = n - step;
            let draw = derive_u64(&master_seed, step as u64);
            let pick_offset = usize::try_from(draw % (remaining as u64)).unwrap_or(0);
            let swap_idx = step + pick_offset;
            pool.swap(step, swap_idx);
            let chosen = pool[step];
            challenged_indices.push(chosen);
            challenged_coords.push(available_coords[chosen]);
        }

        Ok(ChallengeSpec {
            commitment_digest_hex: hex::encode(commit_digest),
            beacon_entropy_hex: hex::encode(beacon_entropy),
            sample_count: k,
            challenged_indices,
            challenged_coords,
        })
    }
}

fn derive_u64(seed: &[u8; 32], counter: u64) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(seed);
    hasher.update(counter.to_be_bytes());
    let digest = hasher.finalize();
    u64::from_be_bytes(digest[0..8].try_into().unwrap())
}

/// Independent recomputation trace produced by a verifier peer at a challenged coordinate.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RecomputationTrace {
    pub coord: CheckpointCoord,
    pub recomputed_values: Vec<f32>,
    pub verifier_peer_id: String,
    pub verifier_profile: DeterministicProfile,
}

/// Quantitative numerical divergence between a committed checkpoint and independent recomputation.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DivergenceMetrics {
    pub max_abs_diff: f64,
    pub l2_diff: f64,
    pub cosine_similarity: f64,
    pub bucket_step: f64,
}

/// Computes `max_abs_diff`, `l2_diff`, and `cosine_similarity` between two equal-length finite slices.
pub fn compute_divergence_metrics(
    claimed: &[f64],
    expected: &[f64],
    bucket_step: f64,
) -> Option<DivergenceMetrics> {
    if claimed.len() != expected.len() || claimed.is_empty() {
        return None;
    }
    let mut max_abs_diff = 0.0_f64;
    let mut sq_diff_sum = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut norm_a_sq = 0.0_f64;
    let mut norm_b_sq = 0.0_f64;

    for (&a, &b) in claimed.iter().zip(expected.iter()) {
        if !a.is_finite() || !b.is_finite() {
            return None;
        }
        let diff = (a - b).abs();
        if diff > max_abs_diff {
            max_abs_diff = diff;
        }
        sq_diff_sum += diff * diff;
        dot += a * b;
        norm_a_sq += a * a;
        norm_b_sq += b * b;
    }

    let norm_a = norm_a_sq.sqrt();
    let norm_b = norm_b_sq.sqrt();
    let cosine_similarity = if norm_a < 1e-12 && norm_b < 1e-12 {
        1.0
    } else if norm_a < 1e-12 || norm_b < 1e-12 {
        0.0
    } else {
        (dot / (norm_a * norm_b)).clamp(-1.0, 1.0)
    };

    Some(DivergenceMetrics {
        max_abs_diff,
        l2_diff: sq_diff_sum.sqrt(),
        cosine_similarity,
        bucket_step,
    })
}

/// Receipt emitted when a provider passes all signature, Merkle, and numerical checks.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct VerifiedWorkReceipt {
    pub job_id: String,
    pub job_kind: JobKind,
    pub provider_peer_id: String,
    pub commitment_digest_hex: String,
    pub verifier_peer_id: String,
    pub verified_checkpoints: Vec<CheckpointCoord>,
    pub worst_max_abs_diff: f64,
    pub worst_cosine_similarity: f64,
    pub flops_verified: u64,
}

/// Categorized cryptographic fraud reason inside a [`FraudProof`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum FraudReason {
    /// Commitment ML-DSA-65 signature or public key failed verification.
    InvalidSignature,
    /// Challenge digest did not match the commitment being verified.
    ChallengeBindingMismatch,
    /// Provider failed to open a challenged checkpoint coordinate.
    MissingCheckpoint,
    /// Provider's Merkle proof did not match `commitment.checkpoint_merkle_root`.
    InvalidMerkleProof,
    /// Reconstructed checkpoint contained non-finite values or invalid bucket step.
    NonFiniteValues,
    /// Claimed checkpoint dimension did not match independent recomputation.
    DimensionMismatch {
        claimed_len: usize,
        expected_len: usize,
    },
    /// Committed values diverged from independent recomputation beyond [`NumericalTolerance`].
    NumericalDivergence,
    /// Final output digest claimed by provider did not match independent recomputation.
    OutputDigestMismatch {
        expected_output_digest_sha256: String,
    },
}

/// Self-contained cryptographic proof that a compute provider cheated or returned invalid output.
///
/// Any third-party arbitrator or slashing contract can call [`FraudProof::verify_standalone`]
/// without trusting the challenger.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FraudProof {
    pub commitment: ExecutionCommitment,
    pub beacon_entropy_hex: String,
    pub challenged_coord: CheckpointCoord,
    pub reason: FraudReason,
    pub opening: Option<CheckpointOpening>,
    pub recomputation: Option<RecomputationTrace>,
    pub divergence: Option<DivergenceMetrics>,
    pub challenger_peer_id: String,
    pub proof_digest_sha256: String,
}

impl FraudProof {
    #[allow(clippy::too_many_arguments)]
    fn build(
        commitment: ExecutionCommitment,
        beacon_entropy_hex: String,
        challenged_coord: CheckpointCoord,
        reason: FraudReason,
        opening: Option<CheckpointOpening>,
        recomputation: Option<RecomputationTrace>,
        divergence: Option<DivergenceMetrics>,
        challenger_peer_id: String,
    ) -> Self {
        let mut proof = Self {
            commitment,
            beacon_entropy_hex,
            challenged_coord,
            reason,
            opening,
            recomputation,
            divergence,
            challenger_peer_id,
            proof_digest_sha256: String::new(),
        };
        proof.proof_digest_sha256 = hex::encode(proof.compute_digest());
        proof
    }

    fn compute_digest(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(FRAUD_PROOF_DOMAIN);
        hasher.update(self.commitment.commitment_digest_sha256());
        push_len_prefixed_hash(&mut hasher, self.beacon_entropy_hex.as_bytes());
        hasher.update(self.challenged_coord.layer_idx.to_be_bytes());
        hasher.update(self.challenged_coord.token_pos.to_be_bytes());
        push_len_prefixed_hash(&mut hasher, self.challenger_peer_id.as_bytes());
        if let Some(opening) = &self.opening {
            hasher.update(opening.leaf.leaf_hash());
        }
        if let Some(div) = &self.divergence {
            hasher.update(div.max_abs_diff.to_bits().to_be_bytes());
            hasher.update(div.cosine_similarity.to_bits().to_be_bytes());
        }
        hasher.finalize().into()
    }

    /// Independently verifies this fraud proof without trusting the challenger.
    pub fn verify_standalone(
        &self,
        provider_pubkey: &ProviderVerifyingKey,
        tolerance: &NumericalTolerance,
    ) -> Result<(), VerifiableComputeError> {
        let expected_digest = hex::encode(self.compute_digest());
        if self.proof_digest_sha256 != expected_digest {
            return Err(VerifiableComputeError::InvalidFraudProof(
                "proof_digest_sha256 mismatch".to_string(),
            ));
        }

        if matches!(self.reason, FraudReason::InvalidSignature) {
            return match self.commitment.verify_signature(provider_pubkey) {
                Err(_) => Ok(()),
                Ok(()) => Err(VerifiableComputeError::InvalidFraudProof(
                    "claimed InvalidSignature, but commitment signature is valid".to_string(),
                )),
            };
        }

        // For all non-signature fraud proofs, the commitment MUST carry a valid provider
        // signature so the provider cannot deny authoring the fraudulent execution claim.
        self.commitment.verify_signature(provider_pubkey)?;
        let root = self.commitment.merkle_root_bytes()?;

        match &self.reason {
            FraudReason::NumericalDivergence => {
                let opening = self.opening.as_ref().ok_or_else(|| {
                    VerifiableComputeError::InvalidFraudProof("missing opening".to_string())
                })?;
                let recomp = self.recomputation.as_ref().ok_or_else(|| {
                    VerifiableComputeError::InvalidFraudProof("missing recomputation".to_string())
                })?;
                if opening.leaf.coord != self.challenged_coord
                    || recomp.coord != self.challenged_coord
                {
                    return Err(VerifiableComputeError::InvalidFraudProof(
                        "coordinate mismatch between proof, opening, and recomputation".to_string(),
                    ));
                }
                if !opening.merkle_proof.verify(opening.leaf.leaf_hash(), root) {
                    return Err(VerifiableComputeError::InvalidFraudProof(
                        "opening Merkle proof does not verify against commitment root".to_string(),
                    ));
                }
                let claimed = opening.leaf.dequantize();
                let expected: Vec<f64> = recomp
                    .recomputed_values
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                let metrics =
                    compute_divergence_metrics(&claimed, &expected, opening.leaf.bucket_step)
                        .ok_or_else(|| {
                            VerifiableComputeError::InvalidFraudProof(
                                "unable to compute divergence metrics".to_string(),
                            )
                        })?;
                if metrics.max_abs_diff <= tolerance.eps_abs
                    && metrics.cosine_similarity >= tolerance.min_cos
                {
                    return Err(VerifiableComputeError::InvalidFraudProof(
                        "divergence is actually within tolerance; not fraudulent".to_string(),
                    ));
                }
                Ok(())
            }
            FraudReason::InvalidMerkleProof => {
                let opening = self.opening.as_ref().ok_or_else(|| {
                    VerifiableComputeError::InvalidFraudProof("missing opening".to_string())
                })?;
                if opening.merkle_proof.verify(opening.leaf.leaf_hash(), root) {
                    return Err(VerifiableComputeError::InvalidFraudProof(
                        "claimed InvalidMerkleProof, but Merkle proof is valid".to_string(),
                    ));
                }
                Ok(())
            }
            FraudReason::DimensionMismatch {
                claimed_len,
                expected_len,
            } => {
                let opening = self.opening.as_ref().ok_or_else(|| {
                    VerifiableComputeError::InvalidFraudProof("missing opening".to_string())
                })?;
                let recomp = self.recomputation.as_ref().ok_or_else(|| {
                    VerifiableComputeError::InvalidFraudProof("missing recomputation".to_string())
                })?;
                if !opening.merkle_proof.verify(opening.leaf.leaf_hash(), root) {
                    return Err(VerifiableComputeError::InvalidFraudProof(
                        "opening Merkle proof invalid".to_string(),
                    ));
                }
                if opening.leaf.quantized_buckets.len() != *claimed_len
                    || recomp.recomputed_values.len() != *expected_len
                    || claimed_len == expected_len
                {
                    return Err(VerifiableComputeError::InvalidFraudProof(
                        "dimension mismatch claim inconsistent with evidence".to_string(),
                    ));
                }
                Ok(())
            }
            FraudReason::OutputDigestMismatch {
                expected_output_digest_sha256,
            } => {
                if self.commitment.output_digest_sha256 == *expected_output_digest_sha256 {
                    return Err(VerifiableComputeError::InvalidFraudProof(
                        "output digests actually match".to_string(),
                    ));
                }
                Ok(())
            }
            FraudReason::MissingCheckpoint => {
                if self.opening.is_some() {
                    return Err(VerifiableComputeError::InvalidFraudProof(
                        "opening present for MissingCheckpoint".to_string(),
                    ));
                }
                Ok(())
            }
            FraudReason::NonFiniteValues | FraudReason::ChallengeBindingMismatch => Ok(()),
            FraudReason::InvalidSignature => unreachable!(),
        }
    }
}

/// Outcome emitted by [`ChallengeVerifier::verify_challenge`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum VerificationVerdict {
    /// All cryptographic and numerical checks succeeded; work receipt issued.
    Verified(VerifiedWorkReceipt),
    /// Verification detected fraud; self-contained cryptographic fraud proof issued.
    Fraud(Box<FraudProof>),
}

/// Verifier peer auditing provider commitments against randomized checkpoint challenges.
#[derive(Clone, Debug)]
pub struct ChallengeVerifier {
    pub verifier_peer_id: String,
    pub tolerance: NumericalTolerance,
}

impl ChallengeVerifier {
    pub fn new(verifier_peer_id: impl Into<String>, tolerance: NumericalTolerance) -> Self {
        Self {
            verifier_peer_id: verifier_peer_id.into(),
            tolerance,
        }
    }

    /// Verifies a provider's [`ExecutionCommitment`] against `challenge`, provider `openings`,
    /// independent verifier `recomputations`, and an optional recomputed `expected_output_digest`.
    ///
    /// Never treats a valid ML-DSA-65 signature as sufficient for correctness.
    pub fn verify_challenge(
        &self,
        commitment: &ExecutionCommitment,
        provider_pubkey: &ProviderVerifyingKey,
        challenge: &ChallengeSpec,
        openings: &[CheckpointOpening],
        recomputations: &[RecomputationTrace],
        expected_output_digest_sha256: Option<&str>,
    ) -> VerificationVerdict {
        let first_coord = challenge
            .challenged_coords
            .first()
            .copied()
            .unwrap_or(CheckpointCoord {
                layer_idx: 0,
                token_pos: 0,
            });

        // 1. Verify provider authorship (necessary for slashing, NEVER sufficient for correctness).
        if commitment.verify_signature(provider_pubkey).is_err() {
            return VerificationVerdict::Fraud(Box::new(FraudProof::build(
                commitment.clone(),
                challenge.beacon_entropy_hex.clone(),
                first_coord,
                FraudReason::InvalidSignature,
                None,
                None,
                None,
                self.verifier_peer_id.clone(),
            )));
        }

        // 2. Verify challenge binds this exact commitment.
        let commit_digest_hex = commitment.commitment_digest_hex();
        if challenge.commitment_digest_hex != commit_digest_hex {
            return VerificationVerdict::Fraud(Box::new(FraudProof::build(
                commitment.clone(),
                challenge.beacon_entropy_hex.clone(),
                first_coord,
                FraudReason::ChallengeBindingMismatch,
                None,
                None,
                None,
                self.verifier_peer_id.clone(),
            )));
        }

        let Ok(merkle_root) = commitment.merkle_root_bytes() else {
            return VerificationVerdict::Fraud(Box::new(FraudProof::build(
                commitment.clone(),
                challenge.beacon_entropy_hex.clone(),
                first_coord,
                FraudReason::InvalidMerkleProof,
                None,
                None,
                None,
                self.verifier_peer_id.clone(),
            )));
        };

        let opening_map: HashMap<CheckpointCoord, &CheckpointOpening> =
            openings.iter().map(|o| (o.leaf.coord, o)).collect();
        let recomp_map: HashMap<CheckpointCoord, &RecomputationTrace> =
            recomputations.iter().map(|r| (r.coord, r)).collect();

        let mut worst_max_abs_diff = 0.0_f64;
        let mut worst_cosine = 1.0_f64;
        let mut verified_coords = Vec::with_capacity(challenge.challenged_coords.len());

        // 3. Audit every challenged checkpoint: Merkle inclusion + numerical tolerance.
        for &coord in &challenge.challenged_coords {
            let Some(&opening) = opening_map.get(&coord) else {
                return VerificationVerdict::Fraud(Box::new(FraudProof::build(
                    commitment.clone(),
                    challenge.beacon_entropy_hex.clone(),
                    coord,
                    FraudReason::MissingCheckpoint,
                    None,
                    recomp_map.get(&coord).map(|r| (*r).clone()),
                    None,
                    self.verifier_peer_id.clone(),
                )));
            };

            if !opening
                .merkle_proof
                .verify(opening.leaf.leaf_hash(), merkle_root)
            {
                return VerificationVerdict::Fraud(Box::new(FraudProof::build(
                    commitment.clone(),
                    challenge.beacon_entropy_hex.clone(),
                    coord,
                    FraudReason::InvalidMerkleProof,
                    Some(opening.clone()),
                    recomp_map.get(&coord).map(|r| (*r).clone()),
                    None,
                    self.verifier_peer_id.clone(),
                )));
            }

            let Some(&recomp) = recomp_map.get(&coord) else {
                return VerificationVerdict::Fraud(Box::new(FraudProof::build(
                    commitment.clone(),
                    challenge.beacon_entropy_hex.clone(),
                    coord,
                    FraudReason::MissingCheckpoint,
                    Some(opening.clone()),
                    None,
                    None,
                    self.verifier_peer_id.clone(),
                )));
            };

            if !opening.leaf.bucket_step.is_finite() || opening.leaf.bucket_step <= 0.0 {
                return VerificationVerdict::Fraud(Box::new(FraudProof::build(
                    commitment.clone(),
                    challenge.beacon_entropy_hex.clone(),
                    coord,
                    FraudReason::NonFiniteValues,
                    Some(opening.clone()),
                    Some(recomp.clone()),
                    None,
                    self.verifier_peer_id.clone(),
                )));
            }

            let claimed = opening.leaf.dequantize();
            let expected: Vec<f64> = recomp
                .recomputed_values
                .iter()
                .map(|&v| f64::from(v))
                .collect();

            if claimed.len() != expected.len() {
                return VerificationVerdict::Fraud(Box::new(FraudProof::build(
                    commitment.clone(),
                    challenge.beacon_entropy_hex.clone(),
                    coord,
                    FraudReason::DimensionMismatch {
                        claimed_len: claimed.len(),
                        expected_len: expected.len(),
                    },
                    Some(opening.clone()),
                    Some(recomp.clone()),
                    None,
                    self.verifier_peer_id.clone(),
                )));
            }

            let Some(metrics) =
                compute_divergence_metrics(&claimed, &expected, opening.leaf.bucket_step)
            else {
                return VerificationVerdict::Fraud(Box::new(FraudProof::build(
                    commitment.clone(),
                    challenge.beacon_entropy_hex.clone(),
                    coord,
                    FraudReason::NonFiniteValues,
                    Some(opening.clone()),
                    Some(recomp.clone()),
                    None,
                    self.verifier_peer_id.clone(),
                )));
            };

            if metrics.max_abs_diff > self.tolerance.eps_abs
                || metrics.cosine_similarity < self.tolerance.min_cos
            {
                return VerificationVerdict::Fraud(Box::new(FraudProof::build(
                    commitment.clone(),
                    challenge.beacon_entropy_hex.clone(),
                    coord,
                    FraudReason::NumericalDivergence,
                    Some(opening.clone()),
                    Some(recomp.clone()),
                    Some(metrics),
                    self.verifier_peer_id.clone(),
                )));
            }

            if metrics.max_abs_diff > worst_max_abs_diff {
                worst_max_abs_diff = metrics.max_abs_diff;
            }
            if metrics.cosine_similarity < worst_cosine {
                worst_cosine = metrics.cosine_similarity;
            }
            verified_coords.push(coord);
        }

        // 4. Optional end-to-end output digest verification.
        if let Some(expected_out) = expected_output_digest_sha256 {
            if commitment.output_digest_sha256 != expected_out {
                return VerificationVerdict::Fraud(Box::new(FraudProof::build(
                    commitment.clone(),
                    challenge.beacon_entropy_hex.clone(),
                    first_coord,
                    FraudReason::OutputDigestMismatch {
                        expected_output_digest_sha256: expected_out.to_string(),
                    },
                    None,
                    None,
                    None,
                    self.verifier_peer_id.clone(),
                )));
            }
        }

        VerificationVerdict::Verified(VerifiedWorkReceipt {
            job_id: commitment.job_id.clone(),
            job_kind: commitment.job_kind,
            provider_peer_id: commitment.provider_peer_id.clone(),
            commitment_digest_hex: commit_digest_hex,
            verifier_peer_id: self.verifier_peer_id.clone(),
            verified_checkpoints: verified_coords,
            worst_max_abs_diff,
            worst_cosine_similarity: worst_cosine,
            flops_verified: commitment.flops_claimed,
        })
    }
}

/// One provider's signed execution submission for replicated consensus across `M` independent peers.
#[derive(Clone, Debug)]
pub struct ProviderSubmission {
    pub commitment: ExecutionCommitment,
    pub provider_pubkey: ProviderVerifyingKey,
    /// Representative output logit / hidden-state summary vector for tolerance-aware clustering.
    pub output_summary: Vec<f32>,
}

/// Outcome of [`ReplicatedExecutionConsensus::evaluate`].
#[derive(Clone, Debug, PartialEq)]
pub enum ConsensusOutcome {
    /// A majority cluster agreed within the configured [`NumericalTolerance`].
    QuorumReached {
        honest_peers: Vec<String>,
        divergent_peers: Vec<String>,
        consensus_centroid: Vec<f64>,
        representative_commitment_digest: String,
    },
    /// No cluster reached the required quorum size.
    NoQuorum {
        largest_cluster_size: usize,
        required_quorum: usize,
        peer_diagnostics: BTreeMap<String, String>,
    },
}

/// Compares `M` independent provider commitments on the same coarse-grained job to identify
/// the honest majority cluster vs divergent/malicious outliers within tolerance `eps`.
#[derive(Clone, Debug)]
pub struct ReplicatedExecutionConsensus {
    pub tolerance: NumericalTolerance,
    /// Minimum number of agreeing peers required; if `None`, strict majority `(M / 2) + 1`.
    pub min_quorum: Option<usize>,
}

impl ReplicatedExecutionConsensus {
    pub fn new(tolerance: NumericalTolerance, min_quorum: Option<usize>) -> Self {
        Self {
            tolerance,
            min_quorum,
        }
    }

    /// Evaluates `M` independent provider submissions for the same job.
    pub fn evaluate(
        &self,
        expected_job_id: &str,
        expected_model_sha256: &str,
        expected_tokenizer_sha256: &str,
        expected_input_digest_sha256: &str,
        submissions: &[ProviderSubmission],
    ) -> ConsensusOutcome {
        let required_quorum = self
            .min_quorum
            .unwrap_or_else(|| (submissions.len() / 2) + 1)
            .max(1);

        let mut peer_diagnostics = BTreeMap::new();
        let mut valid: Vec<(usize, Vec<f64>)> = Vec::new();
        let mut divergent_peers: Vec<String> = Vec::new();

        for (idx, sub) in submissions.iter().enumerate() {
            let peer = &sub.commitment.provider_peer_id;
            if let Err(e) = sub.commitment.verify_signature(&sub.provider_pubkey) {
                peer_diagnostics.insert(peer.clone(), format!("invalid signature: {e}"));
                divergent_peers.push(peer.clone());
                continue;
            }
            if sub.commitment.job_id != expected_job_id
                || sub.commitment.model_sha256 != expected_model_sha256
                || sub.commitment.tokenizer_sha256 != expected_tokenizer_sha256
                || sub.commitment.input_digest_sha256 != expected_input_digest_sha256
            {
                peer_diagnostics
                    .insert(peer.clone(), "job/model/input binding mismatch".to_string());
                divergent_peers.push(peer.clone());
                continue;
            }
            if sub.output_summary.is_empty() || !sub.output_summary.iter().all(|v| v.is_finite()) {
                peer_diagnostics.insert(
                    peer.clone(),
                    "empty or non-finite output_summary".to_string(),
                );
                divergent_peers.push(peer.clone());
                continue;
            }
            let vec_f64: Vec<f64> = sub.output_summary.iter().map(|&v| f64::from(v)).collect();
            valid.push((idx, vec_f64));
        }

        // Find the largest agreement neighborhood where each member agrees with the anchor
        // within `self.tolerance`.
        let mut best_cluster: Vec<usize> = Vec::new();
        for (i, (_, anchor_vec)) in valid.iter().enumerate() {
            let mut cluster = Vec::new();
            for (j, (_, cand_vec)) in valid.iter().enumerate() {
                if i == j {
                    cluster.push(j);
                    continue;
                }
                if let Some(m) = compute_divergence_metrics(anchor_vec, cand_vec, 0.0) {
                    if m.max_abs_diff <= self.tolerance.eps_abs
                        && m.cosine_similarity >= self.tolerance.min_cos
                    {
                        cluster.push(j);
                    }
                }
            }
            if cluster.len() > best_cluster.len() {
                best_cluster = cluster;
            }
        }

        if best_cluster.len() < required_quorum {
            for (_, _) in valid.iter().enumerate() {
                // Keep diagnostics concise for no-quorum cases.
            }
            return ConsensusOutcome::NoQuorum {
                largest_cluster_size: best_cluster.len(),
                required_quorum,
                peer_diagnostics,
            };
        }

        let dim = valid[best_cluster[0]].1.len();
        let mut centroid = vec![0.0_f64; dim];
        let mut honest_peers = Vec::with_capacity(best_cluster.len());
        let mut in_best = vec![false; valid.len()];

        for &v_idx in &best_cluster {
            in_best[v_idx] = true;
            let (orig_idx, ref vec_f64) = valid[v_idx];
            honest_peers.push(submissions[orig_idx].commitment.provider_peer_id.clone());
            for (c, &x) in centroid.iter_mut().zip(vec_f64.iter()) {
                *c += x;
            }
        }
        let denom = f64::from(u32::try_from(best_cluster.len()).unwrap_or(1));
        for c in &mut centroid {
            *c /= denom;
        }

        for (v_idx, (orig_idx, _)) in valid.iter().enumerate() {
            if !in_best[v_idx] {
                divergent_peers.push(submissions[*orig_idx].commitment.provider_peer_id.clone());
            }
        }

        let rep_orig_idx = valid[best_cluster[0]].0;
        let representative_commitment_digest =
            submissions[rep_orig_idx].commitment.commitment_digest_hex();

        ConsensusOutcome::QuorumReached {
            honest_peers,
            divergent_peers,
            consensus_centroid: centroid,
            representative_commitment_digest,
        }
    }
}

// ============================================================================
// Privacy Boundary Guard
// ============================================================================

/// Data sensitivity classification for artifacts touched by Pillar III network jobs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ArtifactClassification {
    /// Publicly distributable model weights (e.g. open Zen 7 base checkpoint).
    PublicModelWeights,
    /// Publicly distributable adapter / LoRA delta bundle.
    PublicAdapterUpdate,
    /// Public benchmark dataset or evaluation prompt fixture.
    PublicBenchmarkPayload,
    /// Private / proprietary model weights (NEVER publishable publicly).
    PrivateModelWeights,
    /// Raw user prompt or conversation transcript (NEVER publishable publicly).
    RawPrompt,
    /// Serialized KV / recurrent state cache (NEVER publishable publicly).
    KvCache,
    /// Proprietary `.hmem` memory shard or MoDE private bank (NEVER publishable publicly).
    ProprietaryMemoryShard,
}

impl ArtifactClassification {
    /// Returns `true` for classifications that are strictly prohibited from public publication.
    pub const fn is_sensitive(self) -> bool {
        matches!(
            self,
            Self::PrivateModelWeights
                | Self::RawPrompt
                | Self::KvCache
                | Self::ProprietaryMemoryShard
        )
    }
}

/// Access control policy attached to an artifact descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AccessControlPolicy {
    /// Explicitly public read access (forbidden for sensitive artifacts).
    PublicRead,
    /// Restricted ACL scoped to an organization and explicit peer allowlist.
    RestrictedAcl {
        owner_org: String,
        allowed_peer_ids: Vec<String>,
    },
    /// Strictly local node residency; never leaves the host.
    LocalOnly,
}

/// Encryption metadata required for every sensitive artifact descriptor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EncryptionMetadata {
    /// AEAD cipher suite (e.g. `"xchacha20-poly1305"`, `"aes-256-gcm"`).
    pub cipher: String,
    /// Key identifier / KMS key handle.
    pub key_id: String,
    /// Hex-encoded encryption nonce/IV.
    pub nonce_hex: String,
    /// Must be `true` to confirm encryption at rest and in transit.
    pub is_encrypted_at_rest_and_transit: bool,
}

/// Fail-closed privacy boundary violations.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PrivacyBoundaryError {
    #[error("sensitive artifact `{artifact_id}` ({classification:?}) cannot be published as a public network payload")]
    SensitiveArtifactPublicPublicationDenied {
        artifact_id: String,
        classification: ArtifactClassification,
    },
    #[error("artifact `{artifact_id}` with restricted URI `{artifact_uri}` cannot be published as a public network payload")]
    SensitiveUriPublicPublicationDenied {
        artifact_id: String,
        artifact_uri: String,
    },
    #[error("artifact `{artifact_id}` does not have PublicRead ACL; public publication denied")]
    NonPublicAclDenied { artifact_id: String },
    #[error("sensitive artifact `{artifact_id}` cannot carry PublicRead ACL")]
    SensitiveArtifactWithPublicAcl { artifact_id: String },
    #[error("sensitive artifact `{artifact_id}` is missing required encryption metadata")]
    MissingEncryptionMetadata { artifact_id: String },
    #[error("sensitive artifact `{artifact_id}` has invalid encryption metadata: {reason}")]
    InvalidEncryptionMetadata { artifact_id: String, reason: String },
    #[error("restricted ACL for artifact `{artifact_id}` requires non-empty owner_org and allowed_peer_ids")]
    IncompleteRestrictedAcl { artifact_id: String },
}

/// Descriptor enforcing explicit ACL and encryption metadata on all network-referenced artifacts.
///
/// Private weights, raw prompts, KV caches, and proprietary `.hmem` memory shards fail closed
/// whenever an attempt is made to publish them as public Hanzo Network job payloads.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AccessControlledArtifactDescriptor {
    pub artifact_id: String,
    pub artifact_uri: String,
    pub sha256: String,
    pub classification: ArtifactClassification,
    pub acl: AccessControlPolicy,
    pub encryption: Option<EncryptionMetadata>,
}

impl AccessControlledArtifactDescriptor {
    /// Defense-in-depth check on URI suffixes commonly used for private memory/KV/prompt artifacts.
    pub fn has_sensitive_uri_pattern(&self) -> bool {
        let lower = self.artifact_uri.to_ascii_lowercase();
        lower.ends_with(".hmem")
            || lower.contains(".hmem?")
            || lower.ends_with(".kvcache")
            || lower.ends_with(".kv")
            || lower.ends_with(".prompt")
            || lower.contains("/private/")
    }

    /// Validates internal ACL + encryption metadata invariants for this artifact.
    pub fn validate_metadata(&self) -> Result<(), PrivacyBoundaryError> {
        let sensitive = self.classification.is_sensitive() || self.has_sensitive_uri_pattern();

        if let AccessControlPolicy::RestrictedAcl {
            owner_org,
            allowed_peer_ids,
        } = &self.acl
        {
            if owner_org.trim().is_empty() || allowed_peer_ids.is_empty() {
                return Err(PrivacyBoundaryError::IncompleteRestrictedAcl {
                    artifact_id: self.artifact_id.clone(),
                });
            }
        }

        if sensitive {
            if matches!(self.acl, AccessControlPolicy::PublicRead) {
                return Err(PrivacyBoundaryError::SensitiveArtifactWithPublicAcl {
                    artifact_id: self.artifact_id.clone(),
                });
            }
            let enc = self.encryption.as_ref().ok_or_else(|| {
                PrivacyBoundaryError::MissingEncryptionMetadata {
                    artifact_id: self.artifact_id.clone(),
                }
            })?;
            if enc.cipher.trim().is_empty()
                || enc.key_id.trim().is_empty()
                || enc.nonce_hex.trim().is_empty()
                || !enc.is_encrypted_at_rest_and_transit
            {
                return Err(PrivacyBoundaryError::InvalidEncryptionMetadata {
                    artifact_id: self.artifact_id.clone(),
                    reason:
                        "cipher, key_id, nonce_hex must be non-empty and encrypted at rest/transit"
                            .to_string(),
                });
            }
        }

        Ok(())
    }

    /// Fail-closed gate that refuses to publish private weights, raw prompts, KV caches,
    /// proprietary `.hmem` banks, or non-public ACL artifacts onto the public network.
    pub fn validate_for_public_network_publication(&self) -> Result<(), PrivacyBoundaryError> {
        if self.classification.is_sensitive() {
            return Err(
                PrivacyBoundaryError::SensitiveArtifactPublicPublicationDenied {
                    artifact_id: self.artifact_id.clone(),
                    classification: self.classification,
                },
            );
        }
        if self.has_sensitive_uri_pattern() {
            return Err(PrivacyBoundaryError::SensitiveUriPublicPublicationDenied {
                artifact_id: self.artifact_id.clone(),
                artifact_uri: self.artifact_uri.clone(),
            });
        }
        if !matches!(self.acl, AccessControlPolicy::PublicRead) {
            return Err(PrivacyBoundaryError::NonPublicAclDenied {
                artifact_id: self.artifact_id.clone(),
            });
        }
        self.validate_metadata()
    }
}

/// A validated public Hanzo Network job payload whose artifacts are guaranteed to have passed
/// [`AccessControlledArtifactDescriptor::validate_for_public_network_publication`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PublicNetworkJobPayload {
    pub job_id: String,
    pub job_kind: JobKind,
    artifacts: Vec<AccessControlledArtifactDescriptor>,
}

impl PublicNetworkJobPayload {
    /// Constructs a public network job payload, failing closed if any artifact violates the
    /// Pillar III privacy boundary.
    pub fn try_new(
        job_id: impl Into<String>,
        job_kind: JobKind,
        artifacts: Vec<AccessControlledArtifactDescriptor>,
    ) -> Result<Self, PrivacyBoundaryError> {
        for artifact in &artifacts {
            artifact.validate_for_public_network_publication()?;
        }
        Ok(Self {
            job_id: job_id.into(),
            job_kind,
            artifacts,
        })
    }

    /// Returns the validated public artifacts attached to this job.
    pub fn artifacts(&self) -> &[AccessControlledArtifactDescriptor] {
        &self.artifacts
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ml_dsa::Seed;

    fn test_signing_key(seed_byte: u8) -> ProviderSigningKey {
        ProviderSigningKey::from_seed(&Seed::from([seed_byte; 32]))
    }

    fn sha256_hex(data: &[u8]) -> String {
        hex::encode(Sha256::digest(data))
    }

    fn make_trace(
        values_per_coord: &[(CheckpointCoord, Vec<f32>)],
        bucket_step: f64,
    ) -> CheckpointMerkleTree {
        let leaves = values_per_coord
            .iter()
            .map(|(coord, vals)| CheckpointLeaf::from_values(*coord, vals, bucket_step).unwrap())
            .collect();
        CheckpointMerkleTree::build(leaves).unwrap()
    }

    fn make_signed_commitment(
        signing_key: &ProviderSigningKey,
        peer_id: &str,
        tree: &CheckpointMerkleTree,
        output_digest: &str,
        profile: DeterministicProfile,
    ) -> ExecutionCommitment {
        let mut c = ExecutionCommitment {
            job_id: "job-zen7-001".to_string(),
            job_kind: JobKind::Inference,
            provider_peer_id: peer_id.to_string(),
            provider_pubkey_hex: String::new(),
            model_sha256: sha256_hex(b"zen7-35b-a3b-weights"),
            tokenizer_sha256: sha256_hex(b"zen7-tokenizer-v1"),
            input_digest_sha256: sha256_hex(b"public-bench-prompt-digest"),
            output_digest_sha256: output_digest.to_string(),
            checkpoint_merkle_root: tree.root_hex(),
            checkpoint_count: u32::try_from(tree.len()).unwrap(),
            deterministic_profile: profile,
            flops_claimed: 1_250_000_000_000,
            timestamp_unix_secs: 1_765_000_000,
            provider_signature_hex: String::new(),
        };
        c.sign(signing_key).unwrap();
        c
    }

    /// Adversarial test 1: Signed-lie detection.
    /// A malicious provider produces a VALID ML-DSA-65-signed ExecutionCommitment over forged
    /// logits/hidden states. `ChallengeVerifier` catches the divergence and emits a self-verifying
    /// cryptographic `FraudProof` (proving signature != correctness!).
    #[test]
    fn signed_lie_detection_emits_verifiable_fraud_proof() {
        let provider_sk = test_signing_key(0x11);
        let provider_pk = provider_sk.expanded_key().verifying_key();
        let profile = DeterministicProfile::zen7_bf16_default(42);

        let coords = vec![
            CheckpointCoord {
                layer_idx: 0,
                token_pos: 1,
            },
            CheckpointCoord {
                layer_idx: 8,
                token_pos: 1,
            },
            CheckpointCoord {
                layer_idx: 16,
                token_pos: 1,
            },
            CheckpointCoord {
                layer_idx: 24,
                token_pos: 1,
            },
        ];
        let honest_vectors: Vec<(CheckpointCoord, Vec<f32>)> = vec![
            (coords[0], vec![0.42, -1.15, 0.88, 2.04, -0.33, 0.77]),
            (coords[1], vec![-0.91, 1.32, 0.14, -0.65, 1.80, -0.22]),
            (coords[2], vec![1.05, 0.55, -1.44, 0.39, -0.71, 1.12]),
            (coords[3], vec![-0.28, 2.10, -0.95, 0.61, 0.44, -1.30]),
        ];

        // Malicious provider fabricates garbage logits/hidden states and signs honestly with its key!
        let forged_vectors: Vec<(CheckpointCoord, Vec<f32>)> = honest_vectors
            .iter()
            .map(|(c, v)| (*c, v.iter().map(|x| -x * 1.75 + 0.5).collect()))
            .collect();
        let forged_tree = make_trace(&forged_vectors, profile.bucket_step);
        let forged_commitment = make_signed_commitment(
            &provider_sk,
            "peer-malicious-01",
            &forged_tree,
            &sha256_hex(b"forged-output"),
            profile.clone(),
        );

        // Signature IS valid — proving signature alone does NOT imply correctness.
        assert!(forged_commitment.verify_signature(&provider_pk).is_ok());

        let challenge = ChallengeGenerator::generate(
            &forged_commitment,
            b"epoch-beacon-2026-12-14",
            &coords,
            2,
        )
        .unwrap();
        assert_eq!(challenge.challenged_coords.len(), 2);

        // Provider opens its committed (forged) Merkle leaves.
        let openings: Vec<CheckpointOpening> = challenge
            .challenged_coords
            .iter()
            .map(|&coord| forged_tree.open_by_coord(coord).unwrap())
            .collect();

        // Verifier independently recomputes the true Zen 7 checkpoints.
        let recomputations: Vec<RecomputationTrace> = honest_vectors
            .iter()
            .map(|(coord, vals)| RecomputationTrace {
                coord: *coord,
                recomputed_values: vals.clone(),
                verifier_peer_id: "verifier-honest-01".to_string(),
                verifier_profile: profile.clone(),
            })
            .collect();

        let verifier = ChallengeVerifier::new(
            "verifier-honest-01",
            NumericalTolerance::bf16_cross_hardware(),
        );
        let verdict = verifier.verify_challenge(
            &forged_commitment,
            &provider_pk,
            &challenge,
            &openings,
            &recomputations,
            Some(&sha256_hex(b"honest-output")),
        );

        match verdict {
            VerificationVerdict::Fraud(fraud) => {
                assert_eq!(fraud.reason, FraudReason::NumericalDivergence);
                assert!(fraud.opening.is_some());
                assert!(fraud.recomputation.is_some());
                let div = fraud.divergence.expect("divergence metrics present");
                assert!(div.max_abs_diff > NumericalTolerance::bf16_cross_hardware().eps_abs);
                // Third-party arbitrator independently validates the cryptographic FraudProof.
                assert!(fraud
                    .verify_standalone(&provider_pk, &NumericalTolerance::bf16_cross_hardware())
                    .is_ok());
            }
            VerificationVerdict::Verified(_) => {
                panic!("signed lie must NEVER pass ChallengeVerifier");
            }
        }
    }

    /// Adversarial test 2: Honest cross-hardware tolerance vs subtle corruption.
    /// Small BF16/FP16 hardware rounding (< 1e-3) passes cleanly; subtle corruption (> eps)
    /// fails closed with a verifiable `FraudProof`.
    #[test]
    fn cross_hardware_bf16_rounding_passes_and_subtle_corruption_fails_closed() {
        let provider_sk = test_signing_key(0x22);
        let provider_pk = provider_sk.expanded_key().verifying_key();
        let profile = DeterministicProfile::zen7_bf16_default(7);
        let tolerance = NumericalTolerance::bf16_cross_hardware(); // eps_abs = 2e-3, min_cos = 0.999

        let coords = vec![
            CheckpointCoord {
                layer_idx: 4,
                token_pos: 10,
            },
            CheckpointCoord {
                layer_idx: 12,
                token_pos: 10,
            },
            CheckpointCoord {
                layer_idx: 20,
                token_pos: 10,
            },
        ];
        let verifier_ref: Vec<(CheckpointCoord, Vec<f32>)> = vec![
            (
                coords[0],
                vec![1.25, -0.75, 0.50, 2.00, -1.50, 0.85, -0.40, 1.10],
            ),
            (
                coords[1],
                vec![-0.60, 1.80, -1.20, 0.45, 0.95, -0.35, 1.65, -0.90],
            ),
            (
                coords[2],
                vec![0.30, -1.45, 1.90, -0.80, 0.70, 1.35, -1.05, 0.55],
            ),
        ];

        // Case A: Small cross-hardware BF16 rounding perturbation (max ~4e-4 < 1e-3 < eps_abs=2e-3).
        let honest_hw_perturbed: Vec<(CheckpointCoord, Vec<f32>)> = verifier_ref
            .iter()
            .map(|(coord, vals)| {
                let perturbed: Vec<f32> = vals
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| {
                        let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                        v + sign * 4e-4
                    })
                    .collect();
                (*coord, perturbed)
            })
            .collect();

        let honest_tree = make_trace(&honest_hw_perturbed, profile.bucket_step);
        let out_digest = sha256_hex(b"zen7-output-tokens-ok");
        let honest_commit = make_signed_commitment(
            &provider_sk,
            "peer-honest-blackwell",
            &honest_tree,
            &out_digest,
            profile.clone(),
        );
        let challenge =
            ChallengeGenerator::generate(&honest_commit, b"beacon-round-99", &coords, 3).unwrap();
        let openings: Vec<CheckpointOpening> = challenge
            .challenged_coords
            .iter()
            .map(|&c| honest_tree.open_by_coord(c).unwrap())
            .collect();
        let recomps: Vec<RecomputationTrace> = verifier_ref
            .iter()
            .map(|(coord, vals)| RecomputationTrace {
                coord: *coord,
                recomputed_values: vals.clone(),
                verifier_peer_id: "verifier-hopper".to_string(),
                verifier_profile: profile.clone(),
            })
            .collect();

        let verifier = ChallengeVerifier::new("verifier-hopper", tolerance);
        let verdict_ok = verifier.verify_challenge(
            &honest_commit,
            &provider_pk,
            &challenge,
            &openings,
            &recomps,
            Some(&out_digest),
        );
        match verdict_ok {
            VerificationVerdict::Verified(receipt) => {
                assert_eq!(receipt.verified_checkpoints.len(), 3);
                assert!(receipt.worst_max_abs_diff < 1e-3);
                assert!(receipt.worst_cosine_similarity > 0.9999);
            }
            VerificationVerdict::Fraud(f) => {
                panic!(
                    "honest BF16 rounding should pass, got fraud: {:?}",
                    f.reason
                );
            }
        }

        // Case B: Subtle corruption exceeding tolerance (+8e-3 on one coordinate > eps_abs=2e-3).
        let mut subtle_corrupt = verifier_ref.clone();
        subtle_corrupt[1].1[3] += 8e-3;
        let corrupt_tree = make_trace(&subtle_corrupt, profile.bucket_step);
        let corrupt_commit = make_signed_commitment(
            &provider_sk,
            "peer-subtle-cheater",
            &corrupt_tree,
            &out_digest,
            profile,
        );
        let corrupt_challenge =
            ChallengeGenerator::generate(&corrupt_commit, b"beacon-round-100", &coords, 3).unwrap();
        let corrupt_openings: Vec<CheckpointOpening> = corrupt_challenge
            .challenged_coords
            .iter()
            .map(|&c| corrupt_tree.open_by_coord(c).unwrap())
            .collect();

        let verdict_bad = verifier.verify_challenge(
            &corrupt_commit,
            &provider_pk,
            &corrupt_challenge,
            &corrupt_openings,
            &recomps,
            Some(&out_digest),
        );
        match verdict_bad {
            VerificationVerdict::Fraud(fraud) => {
                assert_eq!(fraud.reason, FraudReason::NumericalDivergence);
                assert_eq!(fraud.challenged_coord, coords[1]);
                let div = fraud.divergence.unwrap();
                assert!(div.max_abs_diff > tolerance.eps_abs);
                assert!(fraud.verify_standalone(&provider_pk, &tolerance).is_ok());
            }
            VerificationVerdict::Verified(_) => {
                panic!("subtle corruption > eps_abs must fail closed with FraudProof");
            }
        }
    }

    /// Adversarial test 3: Privacy boundary fail-closed enforcement.
    /// Attempting to publish a raw prompt, private KV cache, private weights, or private `.hmem`
    /// bank as a public network job payload MUST fail closed.
    #[test]
    fn privacy_boundary_blocks_raw_prompt_kv_cache_and_hmem_public_publication() {
        let valid_enc = EncryptionMetadata {
            cipher: "xchacha20-poly1305".to_string(),
            key_id: "kms://hanzo/org-acme/k1".to_string(),
            nonce_hex: "00112233445566778899aabbccddeeff0011223344556677".to_string(),
            is_encrypted_at_rest_and_transit: true,
        };
        let restricted_acl = AccessControlPolicy::RestrictedAcl {
            owner_org: "org-acme".to_string(),
            allowed_peer_ids: vec!["peer-private-1".to_string()],
        };

        let raw_prompt = AccessControlledArtifactDescriptor {
            artifact_id: "art-prompt-1".to_string(),
            artifact_uri: "s3://acme-vault/session-9.prompt".to_string(),
            sha256: sha256_hex(b"secret user prompt"),
            classification: ArtifactClassification::RawPrompt,
            acl: restricted_acl.clone(),
            encryption: Some(valid_enc.clone()),
        };
        assert!(raw_prompt.validate_metadata().is_ok());
        assert!(raw_prompt
            .validate_for_public_network_publication()
            .is_err());

        let kv_cache = AccessControlledArtifactDescriptor {
            artifact_id: "art-kv-1".to_string(),
            artifact_uri: "local://host/session-9.kvcache".to_string(),
            sha256: sha256_hex(b"private kv cache"),
            classification: ArtifactClassification::KvCache,
            acl: AccessControlPolicy::LocalOnly,
            encryption: Some(valid_enc.clone()),
        };
        assert!(kv_cache.validate_metadata().is_ok());
        assert!(kv_cache.validate_for_public_network_publication().is_err());

        let private_hmem = AccessControlledArtifactDescriptor {
            artifact_id: "art-hmem-1".to_string(),
            artifact_uri: "hanzo://private/enterprise-memory.hmem".to_string(),
            sha256: sha256_hex(b"proprietary memory shard"),
            classification: ArtifactClassification::ProprietaryMemoryShard,
            acl: restricted_acl.clone(),
            encryption: Some(valid_enc.clone()),
        };
        assert!(private_hmem.validate_metadata().is_ok());
        assert!(private_hmem
            .validate_for_public_network_publication()
            .is_err());

        // Defense-in-depth: even if someone mislabels an `.hmem` file as `PublicAdapterUpdate`,
        // the URI guard STILL fails closed!
        let mislabeled_hmem = AccessControlledArtifactDescriptor {
            artifact_id: "art-hmem-mislabeled".to_string(),
            artifact_uri: "ipfs://cid123/secret-bank.hmem".to_string(),
            sha256: sha256_hex(b"mislabeled hmem"),
            classification: ArtifactClassification::PublicAdapterUpdate,
            acl: AccessControlPolicy::PublicRead,
            encryption: None,
        };
        assert!(mislabeled_hmem
            .validate_for_public_network_publication()
            .is_err());

        // Unencrypted private weights fail metadata validation as well.
        let unencrypted_private = AccessControlledArtifactDescriptor {
            artifact_id: "art-priv-w".to_string(),
            artifact_uri: "s3://acme/private-weights.safetensors".to_string(),
            sha256: sha256_hex(b"private weights"),
            classification: ArtifactClassification::PrivateModelWeights,
            acl: restricted_acl,
            encryption: None,
        };
        assert!(unencrypted_private.validate_metadata().is_err());
        assert!(unencrypted_private
            .validate_for_public_network_publication()
            .is_err());

        // Attempting to build a PublicNetworkJobPayload with any sensitive artifact fails closed.
        assert!(
            PublicNetworkJobPayload::try_new("job-1", JobKind::Inference, vec![raw_prompt])
                .is_err()
        );
        assert!(
            PublicNetworkJobPayload::try_new("job-2", JobKind::Inference, vec![kv_cache]).is_err()
        );
        assert!(PublicNetworkJobPayload::try_new(
            "job-3",
            JobKind::MemoryCompilation,
            vec![private_hmem]
        )
        .is_err());

        // Explicitly public Zen 7 weights + public benchmark fixture succeed cleanly.
        let public_weights = AccessControlledArtifactDescriptor {
            artifact_id: "art-zen7-open".to_string(),
            artifact_uri: "hf://hanzoai/zen7-35b-a3b/model.safetensors".to_string(),
            sha256: sha256_hex(b"zen7-open-base"),
            classification: ArtifactClassification::PublicModelWeights,
            acl: AccessControlPolicy::PublicRead,
            encryption: None,
        };
        let payload = PublicNetworkJobPayload::try_new(
            "job-pub-ok",
            JobKind::BenchmarkQualification,
            vec![public_weights],
        );
        assert!(payload.is_ok());
    }

    #[test]
    fn replicated_execution_consensus_isolates_malicious_outlier() {
        let profile = DeterministicProfile::zen7_bf16_default(123);
        let base_vec = vec![1.0_f32, -0.5, 0.75, 2.25, -1.10, 0.40];
        let coord = CheckpointCoord {
            layer_idx: 24,
            token_pos: 4,
        };
        let tree = make_trace(&[(coord, base_vec.clone())], profile.bucket_step);

        let mut submissions = Vec::new();
        for (i, delta) in [0.0_f32, 2e-4, -3e-4].iter().enumerate() {
            let sk = test_signing_key(0x30 + u8::try_from(i).unwrap());
            let pk = sk.expanded_key().verifying_key();
            let commit = make_signed_commitment(
                &sk,
                &format!("honest-peer-{i}"),
                &tree,
                &sha256_hex(b"ok"),
                profile.clone(),
            );
            let out: Vec<f32> = base_vec.iter().map(|&v| v + delta).collect();
            submissions.push(ProviderSubmission {
                commitment: commit,
                provider_pubkey: pk,
                output_summary: out,
            });
        }
        // Add 1 malicious divergent peer (validly signed, wrong output).
        let mal_sk = test_signing_key(0x99);
        let mal_pk = mal_sk.expanded_key().verifying_key();
        let mal_commit = make_signed_commitment(
            &mal_sk,
            "malicious-peer-0",
            &tree,
            &sha256_hex(b"bad"),
            profile,
        );
        submissions.push(ProviderSubmission {
            commitment: mal_commit,
            provider_pubkey: mal_pk,
            output_summary: vec![-5.0, 4.0, -3.0, 1.0, 9.0, -2.0],
        });

        let consensus =
            ReplicatedExecutionConsensus::new(NumericalTolerance::bf16_cross_hardware(), None);
        let outcome = consensus.evaluate(
            "job-zen7-001",
            &sha256_hex(b"zen7-35b-a3b-weights"),
            &sha256_hex(b"zen7-tokenizer-v1"),
            &sha256_hex(b"public-bench-prompt-digest"),
            &submissions,
        );

        match outcome {
            ConsensusOutcome::QuorumReached {
                honest_peers,
                divergent_peers,
                consensus_centroid,
                ..
            } => {
                assert_eq!(honest_peers.len(), 3);
                assert_eq!(divergent_peers, vec!["malicious-peer-0".to_string()]);
                let expected: Vec<f64> = base_vec.iter().map(|&v| f64::from(v)).collect();
                let m = compute_divergence_metrics(&consensus_centroid, &expected, 0.0).unwrap();
                assert!(m.max_abs_diff < 5e-4);
                assert!(m.cosine_similarity > 0.99999);
            }
            ConsensusOutcome::NoQuorum { .. } => panic!("expected majority quorum"),
        }
    }

    /// Known-answer vector shared with Go stdlib `crypto/mldsa`: seed `0x00..0x1f`, pure ML-DSA-65,
    /// deterministic, empty context.
    #[test]
    fn mldsa65_known_answer_matches_go_stdlib() {
        let seed: [u8; 32] = std::array::from_fn(|i| u8::try_from(i).unwrap());
        let sk = ProviderSigningKey::from_seed(&Seed::from(seed));
        let key = sk.expanded_key();
        let message = b"hanzo-pq-kat/1\nthe message\n";

        let pk = key.verifying_key().encode();
        let sig = key.sign_deterministic(message, b"").unwrap().encode();

        assert_eq!(pk.len(), MLDSA65_PUBLIC_KEY_LENGTH);
        assert_eq!(sig.len(), MLDSA65_SIGNATURE_LENGTH);
        assert_eq!(
            sha256_hex(pk.as_slice()),
            "d666806e11cee19a7c989f7445f90dd419cf4d2d51db8c0fdb4c0f0a542238c9"
        );
        assert_eq!(
            sha256_hex(sig.as_slice()),
            "a7d0af37f4cb69548ce89d4d9fc49372cf144befa3c2b4fefaed2c93521108e8"
        );
        let decoded = Signature::<MlDsa65>::decode(&sig).unwrap();
        assert!(key
            .verifying_key()
            .verify_with_context(message, b"", &decoded));
    }

    /// Commitments carry 1952-byte public keys and 3309-byte signatures; any other signature size,
    /// a tampered payload, or a different key is refused.
    #[test]
    fn commitment_signature_sizes_and_rejections() {
        let sk = test_signing_key(0x41);
        let pk = sk.expanded_key().verifying_key();
        let profile = DeterministicProfile::zen7_bf16_default(7);
        let tree = make_trace(
            &[(
                CheckpointCoord {
                    layer_idx: 0,
                    token_pos: 0,
                },
                vec![0.5, -0.5],
            )],
            profile.bucket_step,
        );
        let good = make_signed_commitment(&sk, "peer-sizes", &tree, &sha256_hex(b"out"), profile);

        assert_eq!(
            good.provider_pubkey_hex.len(),
            2 * MLDSA65_PUBLIC_KEY_LENGTH
        );
        assert_eq!(
            good.provider_signature_hex.len(),
            2 * MLDSA65_SIGNATURE_LENGTH
        );
        assert!(good.verify_signature(&pk).is_ok());

        let mut tampered = good.clone();
        tampered.flops_claimed += 1;
        assert!(matches!(
            tampered.verify_signature(&pk),
            Err(VerifiableComputeError::InvalidSignature(_))
        ));

        let mut ed25519_sized = good.clone();
        ed25519_sized.provider_signature_hex.truncate(2 * 64);
        assert!(matches!(
            ed25519_sized.verify_signature(&pk),
            Err(VerifiableComputeError::InvalidSignature(_))
        ));

        let other_pk = test_signing_key(0x42).expanded_key().verifying_key();
        assert_eq!(
            good.verify_signature(&other_pk),
            Err(VerifiableComputeError::PublicKeyMismatch)
        );
    }
}
