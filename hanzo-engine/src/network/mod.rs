// Copyright (C) 2026, Hanzo AI, Inc. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Pillar III — Hanzo Network: Proof of Useful AI Computation & Byzantine-Robust
//! Decentralized Aggregation.
//!
//! # Architectural Separation (Threat Model Boundary)
//!
//! This module implements primitives exclusively for **Pillar III (adversarial, permissionless
//! decentralized networks)** over coarse-grained Zen 7 jobs (`Inference`, `TrainingStep`,
//! `MemoryCompilation`, `BenchmarkQualification`) and composable low-rank adapter updates.
//!
//! It is strictly decoupled from:
//! - Core local Zen 7 inference and execution kernels.
//! - Pillar II trusted private clusters (RDMA / NCCL / ring / pipeline-parallel private fabrics).
//!
//! # Core Invariants
//! 1. **Signature != Correctness:** An ML-DSA-65 signature over an [`ExecutionCommitment`] proves
//!    provider identity and non-repudiation for slashing, never that the claimed AI computation
//!    was executed honestly. Correctness is verified via deterministic checkpoint Merkle openings,
//!    randomized spot-check recomputation, and verifiable cryptographic [`FraudProof`]s.
//! 2. **Explicit Cross-Hardware Numerical Tolerance:** Floating-point hidden states and logits are
//!    committed in deterministic quantized buckets and verified under explicit
//!    `max_abs_diff <= eps_abs` and `cosine_sim >= min_cos` tolerances.
//! 3. **Fail-Closed Privacy Boundary:** Private weights, raw prompts, KV caches, and proprietary
//!    `.hmem` memory shards must carry explicit ACL and encryption metadata via
//!    [`AccessControlledArtifactDescriptor`] and can never be published as public network payloads.
//! 4. **Byzantine-Robust Low-Rank Aggregation:** Decentralized contributors synchronize compact
//!    low-rank `(A, B)` adapter deltas aggregated under [`AggregationRule`] defenses
//!    (`CoordinateTrimmedMean`, `MultiKrum`, `NormClippedCosineMedian`) with automatic
//!    [`PeerQuarantine`] tracking.

pub mod byzantine;
pub mod verifiable_compute;

pub use byzantine::{
    AdapterDeltaSubmission, AggregationResult, AggregationRule, AnomalyKind, AnomalyStrike,
    ByzantineAggregator, ByzantineError, LowRankModuleDelta, PeerQuarantine, PeerRecord,
    QuarantinePolicy,
};
pub use verifiable_compute::{
    AccessControlPolicy, AccessControlledArtifactDescriptor, ArtifactClassification,
    ChallengeGenerator, ChallengeSpec, ChallengeVerifier, CheckpointCoord, CheckpointLeaf,
    CheckpointMerkleTree, CheckpointOpening, ConsensusOutcome, DeterministicProfile,
    DivergenceMetrics, EncryptionMetadata, ExecutionCommitment, FraudProof, FraudReason, JobKind,
    MerkleProof, MerkleProofStep, NumericalTolerance, PrivacyBoundaryError, ProviderSigningKey,
    ProviderSubmission, ProviderVerifyingKey, PublicNetworkJobPayload, RecomputationTrace,
    ReplicatedExecutionConsensus, VerifiableComputeError, VerificationVerdict, VerifiedWorkReceipt,
};
