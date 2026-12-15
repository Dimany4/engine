//! Topology-aware cooperative private AI cluster placement planner for Zen 7.
//!
//! Operates 100% air-gapped on private local clusters (1 to 16+ heterogeneous nodes)
//! with zero cloud, internet, blockchain, or token dependencies.
//!
//! Key guarantees:
//! - Deterministic local coordinator election ([`elect_coordinator`]) by capability and `node_id`.
//! - Automatic execution strategy selection across [`ExecutionStrategy::Standalone`],
//!   [`ExecutionStrategy::PrefillDecodeDisaggregated`], [`ExecutionStrategy::PipelineParallel`],
//!   [`ExecutionStrategy::TensorParallel`] (strictly gated by interconnect bandwidth),
//!   [`ExecutionStrategy::ExpertParallel`], and [`ExecutionStrategy::HeterogeneousOffload`].
//! - Straggler protection: slow laptops / CPU-only / weak-interconnect nodes contribute
//!   asynchronous auxiliary work (PLE table host caching, prefill drafting, adapter evaluation,
//!   semantic compilation, hybrid-state checkpoint storage) and NEVER enter the synchronous
//!   per-token decode critical path or synchronous training AllReduce group when primary
//!   accelerators can serve the workload.

use std::cmp::Ordering;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Hardware compute backend of a private cluster node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ComputeBackend {
    Cuda,
    Rocm,
    Metal,
    Cpu,
}

impl ComputeBackend {
    /// Returns `true` when this backend is a GPU / neural accelerator rather than host CPU.
    #[inline]
    pub fn is_accelerator(self) -> bool {
        !matches!(self, Self::Cpu)
    }

    /// Deterministic wire tag for cross-node metadata exchange.
    #[inline]
    pub fn wire_tag(self) -> u8 {
        match self {
            Self::Cuda => 1,
            Self::Rocm => 2,
            Self::Metal => 3,
            Self::Cpu => 4,
        }
    }

    /// Parses a wire tag back into a [`ComputeBackend`].
    pub fn from_wire_tag(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::Cuda),
            2 => Some(Self::Rocm),
            3 => Some(Self::Metal),
            4 => Some(Self::Cpu),
            _ => None,
        }
    }
}

/// Supported Zen 7 weight quantization / storage formats on a cluster node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum WeightFormat {
    Nvfp4,
    GgufPq2,
    GgufPtq1,
    GgufQ4,
    Bf16,
}

impl WeightFormat {
    /// Preference rank for a given compute backend (higher is preferred when multiple
    /// formats are supported on that node).
    pub fn preference_for_backend(self, backend: ComputeBackend) -> u8 {
        match (backend, self) {
            (ComputeBackend::Cuda, Self::Nvfp4) => 100,
            (ComputeBackend::Cuda, Self::Bf16) => 90,
            (ComputeBackend::Cuda, Self::GgufQ4) => 80,
            (ComputeBackend::Cuda, Self::GgufPq2) => 70,
            (ComputeBackend::Cuda, Self::GgufPtq1) => 60,

            (ComputeBackend::Rocm, Self::Bf16) => 95,
            (ComputeBackend::Rocm, Self::GgufQ4) => 90,
            (ComputeBackend::Rocm, Self::Nvfp4) => 85,
            (ComputeBackend::Rocm, Self::GgufPq2) => 75,
            (ComputeBackend::Rocm, Self::GgufPtq1) => 65,

            (ComputeBackend::Metal, Self::GgufQ4) => 95,
            (ComputeBackend::Metal, Self::Bf16) => 90,
            (ComputeBackend::Metal, Self::GgufPq2) => 85,
            (ComputeBackend::Metal, Self::GgufPtq1) => 75,
            (ComputeBackend::Metal, Self::Nvfp4) => 50,

            (ComputeBackend::Cpu, Self::GgufQ4) => 95,
            (ComputeBackend::Cpu, Self::GgufPq2) => 90,
            (ComputeBackend::Cpu, Self::GgufPtq1) => 85,
            (ComputeBackend::Cpu, Self::Bf16) => 70,
            (ComputeBackend::Cpu, Self::Nvfp4) => 40,
        }
    }
}

/// Physical / logical node participating in an air-gapped private AI cluster.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClusterNode {
    pub node_id: String,
    pub backend: ComputeBackend,
    pub avail_memory_bytes: u64,
    pub tflops_fp16: f64,
    pub mem_bw_gbps: f64,
    pub interconnect_gbps: f64,
    pub is_airgapped: bool,
    pub supported_formats: Vec<WeightFormat>,
    pub healthy: bool,
}

impl ClusterNode {
    /// Returns `true` if this node supports the given weight format.
    pub fn supports_format(&self, fmt: WeightFormat) -> bool {
        self.supported_formats.contains(&fmt)
    }

    /// Selects the highest-preference supported format for this node's backend.
    pub fn preferred_format(&self) -> Option<WeightFormat> {
        self.supported_formats
            .iter()
            .copied()
            .max_by_key(|fmt| (fmt.preference_for_backend(self.backend), *fmt))
    }

    /// Deterministic integer-scaled capability tuple for reproducible coordinator election
    /// and tie-breaking across heterogeneous nodes without floating-point nondeterminism.
    fn capability_rank_key(&self) -> (u8, u64, u64, u64, u64) {
        let accel = u8::from(self.backend.is_accelerator());
        let mem_gib = self.avail_memory_bytes / (1024 * 1024 * 1024);
        let tflops_milli = finite_nonneg_to_milli(self.tflops_fp16);
        let bw_milli = finite_nonneg_to_milli(self.mem_bw_gbps);
        let link_milli = finite_nonneg_to_milli(self.interconnect_gbps);
        (accel, mem_gib, tflops_milli, bw_milli, link_milli)
    }
}

/// Errors produced by topology planning or coordinator election.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum TopologyError {
    #[error("no eligible healthy nodes available in private cluster")]
    NoEligibleNodes,
    #[error("duplicate node_id `{0}` in cluster inventory")]
    DuplicateNodeId(String),
    #[error("invalid workload configuration: {0}")]
    InvalidWorkload(String),
    #[error(
        "insufficient cluster memory for workload: required {required_bytes} bytes, available {available_bytes} bytes"
    )]
    InsufficientClusterMemory {
        required_bytes: u64,
        available_bytes: u64,
    },
}

/// Workload specification for Zen 7 inference placement across a private cluster.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ClusterWorkload {
    pub model_name: String,
    pub model_memory_bytes: u64,
    pub total_layers: u32,
    pub num_experts: u32,
    pub active_experts_per_token: u32,
    pub prompt_tokens: u64,
    pub expected_decode_tokens: u64,
    pub concurrency: u32,
    pub required_format: Option<WeightFormat>,
    pub require_airgapped: bool,
    /// Minimum interconnect bandwidth (Gbps) required before Tensor Parallelism is permitted.
    pub min_tp_interconnect_gbps: f64,
    /// Minimum interconnect bandwidth (Gbps) required for Expert Parallel all-to-all dispatch.
    pub min_ep_interconnect_gbps: f64,
    /// When `true`, slow/weak-link nodes are partitioned into asynchronous auxiliary work
    /// instead of entering the synchronous decode critical path.
    pub allow_heterogeneous_offload: bool,
    pub has_ple_tables: bool,
    pub has_adapters: bool,
}

impl ClusterWorkload {
    /// Canonical default workload for Zen 7 35B-A3B MoE inference (air-gapped by default).
    pub fn zen7_default(model_memory_bytes: u64) -> Self {
        Self {
            model_name: "zen7-35b-a3b".to_string(),
            model_memory_bytes,
            total_layers: 40,
            num_experts: 64,
            active_experts_per_token: 8,
            prompt_tokens: 4096,
            expected_decode_tokens: 512,
            concurrency: 2,
            required_format: None,
            require_airgapped: true,
            min_tp_interconnect_gbps: 200.0,
            min_ep_interconnect_gbps: 40.0,
            allow_heterogeneous_offload: true,
            has_ple_tables: true,
            has_adapters: true,
        }
    }

    fn validate(&self) -> Result<(), TopologyError> {
        if self.model_name.trim().is_empty() {
            return Err(TopologyError::InvalidWorkload(
                "model_name must be non-empty".to_string(),
            ));
        }
        if self.model_memory_bytes == 0 {
            return Err(TopologyError::InvalidWorkload(
                "model_memory_bytes must be > 0".to_string(),
            ));
        }
        if self.total_layers == 0 {
            return Err(TopologyError::InvalidWorkload(
                "total_layers must be > 0".to_string(),
            ));
        }
        if self.concurrency == 0 {
            return Err(TopologyError::InvalidWorkload(
                "concurrency must be > 0".to_string(),
            ));
        }
        if self.active_experts_per_token > self.num_experts {
            return Err(TopologyError::InvalidWorkload(
                "active_experts_per_token cannot exceed num_experts".to_string(),
            ));
        }
        Ok(())
    }
}

/// Top-level cooperative execution strategy selected for a private cluster.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExecutionStrategy {
    Standalone,
    PrefillDecodeDisaggregated,
    PipelineParallel,
    TensorParallel,
    ExpertParallel,
    HeterogeneousOffload,
}

/// Asynchronous auxiliary tasks that slow/heterogeneous nodes can execute without ever
/// blocking the synchronous per-token decode critical path or training AllReduce barrier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AuxiliaryTask {
    PleTableHostCache,
    PrefillDrafting,
    AdapterEvaluation,
    SemanticCompilation,
    StateCheckpointStore,
}

/// Concrete execution role assigned to an individual node in an [`ExecutionPlan`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NodeRole {
    StandaloneFull,
    PrefillWorker,
    DecodeWorker,
    PipelineStage {
        stage_index: u32,
        layer_start: u32,
        layer_end: u32,
    },
    TensorParallelShard {
        rank: u32,
        world_size: u32,
    },
    ExpertParallelShard {
        rank: u32,
        expert_start: u32,
        expert_end: u32,
    },
    AuxiliaryOffload {
        tasks: Vec<AuxiliaryTask>,
    },
}

/// Per-node assignment within a planned [`ExecutionPlan`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeAssignment {
    pub node_id: String,
    pub backend: ComputeBackend,
    pub role: NodeRole,
    pub selected_format: WeightFormat,
    /// `true` iff this node sits on the synchronous per-token decode critical path.
    /// Auxiliary offload workers and disaggregated prefill workers ALWAYS have `false`.
    pub in_sync_decode_critical_path: bool,
    pub allocated_memory_bytes: u64,
}

/// Complete topology-aware placement plan for air-gapped cooperative inference.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExecutionPlan {
    pub strategy: ExecutionStrategy,
    /// Underlying strategy executed among primary accelerator nodes (equals `strategy`
    /// unless `strategy == ExecutionStrategy::HeterogeneousOffload`, in which case this
    /// reveals how primary nodes coordinate while auxiliary nodes run offloaded work).
    pub primary_strategy: ExecutionStrategy,
    pub coordinator_node_id: String,
    pub airgapped_verified: bool,
    pub assignments: Vec<NodeAssignment>,
    pub excluded_nodes: Vec<(String, String)>,
    pub sync_decode_path_nodes: Vec<String>,
    pub auxiliary_offload_nodes: Vec<String>,
    pub estimated_prefill_toks_per_sec: f64,
    pub estimated_decode_toks_per_sec: f64,
    pub rationale: String,
}

/// Workload specification for cooperative local cluster training (100% air-gapped).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainingWorkload {
    pub model_name: String,
    pub parameter_bytes: u64,
    pub optimizer_state_bytes: u64,
    pub activation_bytes_per_microbatch: u64,
    pub total_layers: u32,
    pub num_experts: u32,
    pub global_batch_size: u32,
    pub require_airgapped: bool,
    pub enable_async_adapter_compilation: bool,
    pub min_tp_interconnect_gbps: f64,
    pub min_ep_interconnect_gbps: f64,
}

impl TrainingWorkload {
    /// Canonical default local cooperative training workload for Zen 7.
    pub fn zen7_default(parameter_bytes: u64, optimizer_state_bytes: u64) -> Self {
        Self {
            model_name: "zen7-35b-a3b".to_string(),
            parameter_bytes,
            optimizer_state_bytes,
            activation_bytes_per_microbatch: 2 * 1024 * 1024 * 1024,
            total_layers: 40,
            num_experts: 64,
            global_batch_size: 16,
            require_airgapped: true,
            enable_async_adapter_compilation: true,
            min_tp_interconnect_gbps: 200.0,
            min_ep_interconnect_gbps: 40.0,
        }
    }

    fn validate(&self) -> Result<(), TopologyError> {
        if self.model_name.trim().is_empty() {
            return Err(TopologyError::InvalidWorkload(
                "model_name must be non-empty".to_string(),
            ));
        }
        if self.parameter_bytes == 0 {
            return Err(TopologyError::InvalidWorkload(
                "parameter_bytes must be > 0".to_string(),
            ));
        }
        if self.total_layers == 0 {
            return Err(TopologyError::InvalidWorkload(
                "total_layers must be > 0".to_string(),
            ));
        }
        if self.global_batch_size == 0 {
            return Err(TopologyError::InvalidWorkload(
                "global_batch_size must be > 0".to_string(),
            ));
        }
        Ok(())
    }
}

/// Parallelism topology selected for cooperative local training.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TrainingParallelismMode {
    DataParallel,
    PipelineParallel,
    TensorParallel,
    ExpertParallel,
    HybridDataAndPipeline,
    HybridDataAndExpert,
}

/// Optimizer-state sharding policy across synchronous training workers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OptimizerShardingStrategy {
    Replicated,
    ShardedOptimizerState,
    FullShardedParametersAndOptimizer,
}

/// Role assigned to a node during cooperative private training.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrainingWorkerRole {
    SyncTrainer {
        dp_rank: u32,
        pp_stage: u32,
        tp_rank: u32,
        ep_rank: u32,
        optimizer_shard_index: u32,
        optimizer_shard_bytes: u64,
    },
    AsyncAdapterAndSemanticCompiler {
        tasks: Vec<AuxiliaryTask>,
    },
}

/// Per-node assignment in a [`ClusterTrainingPlan`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainingWorkerAssignment {
    pub node_id: String,
    pub backend: ComputeBackend,
    pub role: TrainingWorkerRole,
    pub in_sync_allreduce_group: bool,
    pub allocated_memory_bytes: u64,
}

/// Cooperative air-gapped local training plan across heterogeneous cluster nodes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ClusterTrainingPlan {
    pub coordinator_node_id: String,
    pub airgapped_verified: bool,
    pub parallelism: TrainingParallelismMode,
    pub optimizer_sharding: OptimizerShardingStrategy,
    pub dp_world_size: u32,
    pub pp_stages: u32,
    pub tp_size: u32,
    pub ep_size: u32,
    pub workers: Vec<TrainingWorkerAssignment>,
    pub sync_allreduce_nodes: Vec<String>,
    pub async_compiler_nodes: Vec<String>,
    pub excluded_nodes: Vec<(String, String)>,
    pub rationale: String,
}

/// Deterministically elects an air-gapped cluster coordinator from the healthy nodes
/// based purely on local capability tuple + lexicographic `node_id` tie-breaking.
///
/// Order-independent: permuting `nodes` always yields the exact same coordinator with
/// zero external network, consensus service, or token dependencies.
pub fn elect_coordinator(nodes: &[ClusterNode]) -> Result<String, TopologyError> {
    check_unique_node_ids(nodes)?;
    let best = nodes
        .iter()
        .filter(|n| n.healthy)
        .max_by(|a, b| compare_nodes_for_coordinator(a, b))
        .ok_or(TopologyError::NoEligibleNodes)?;
    Ok(best.node_id.clone())
}

/// Plans the optimal topology-aware cooperative execution strategy for Zen 7 inference
/// across an air-gapped heterogeneous private cluster.
pub fn plan_execution_strategy(
    nodes: &[ClusterNode],
    workload: &ClusterWorkload,
) -> Result<ExecutionPlan, TopologyError> {
    workload.validate()?;
    check_unique_node_ids(nodes)?;

    let mut eligible: Vec<&ClusterNode> = Vec::new();
    let mut excluded_nodes: Vec<(String, String)> = Vec::new();

    for node in nodes {
        if !node.healthy {
            excluded_nodes.push((node.node_id.clone(), "node unhealthy".to_string()));
            continue;
        }
        if workload.require_airgapped && !node.is_airgapped {
            excluded_nodes.push((
                node.node_id.clone(),
                "node not air-gapped (excluded by air-gap policy)".to_string(),
            ));
            continue;
        }
        if let Some(req_fmt) = workload.required_format {
            if !node.supports_format(req_fmt) {
                excluded_nodes.push((
                    node.node_id.clone(),
                    format!("node does not support required format {req_fmt:?}"),
                ));
                continue;
            }
        } else if node.preferred_format().is_none() {
            excluded_nodes.push((
                node.node_id.clone(),
                "node advertises no supported weight formats".to_string(),
            ));
            continue;
        }
        eligible.push(node);
    }

    if eligible.is_empty() {
        return Err(TopologyError::NoEligibleNodes);
    }

    // Sort deterministically by capability descending, node_id ascending.
    eligible.sort_by(|a, b| compare_nodes_for_coordinator(b, a));

    let coordinator_node_id = eligible[0].node_id.clone();
    let airgapped_verified = eligible.iter().all(|n| n.is_airgapped);

    let (primary_nodes, auxiliary_nodes) = partition_primary_and_auxiliary(
        &eligible,
        workload.model_memory_bytes,
        workload.allow_heterogeneous_offload,
    );

    let total_primary_mem: u64 = primary_nodes
        .iter()
        .fold(0u64, |acc, n| acc.saturating_add(n.avail_memory_bytes));
    if total_primary_mem < workload.model_memory_bytes {
        return Err(TopologyError::InsufficientClusterMemory {
            required_bytes: workload.model_memory_bytes,
            available_bytes: total_primary_mem,
        });
    }

    let (primary_strategy, mut assignments, primary_rationale) =
        assign_primary_inference_nodes(&primary_nodes, workload)?;

    let mut auxiliary_offload_nodes = Vec::new();
    if !auxiliary_nodes.is_empty() {
        let aux_tasks = build_auxiliary_tasks(workload.has_ple_tables, workload.has_adapters);
        for aux in &auxiliary_nodes {
            let selected_format = select_format(aux, workload.required_format);
            let aux_mem = aux
                .avail_memory_bytes
                .min(workload.model_memory_bytes / 4)
                .max(aux.avail_memory_bytes / 2);
            auxiliary_offload_nodes.push(aux.node_id.clone());
            assignments.push(NodeAssignment {
                node_id: aux.node_id.clone(),
                backend: aux.backend,
                role: NodeRole::AuxiliaryOffload {
                    tasks: aux_tasks.clone(),
                },
                selected_format,
                in_sync_decode_critical_path: false,
                allocated_memory_bytes: aux_mem,
            });
        }
    }

    let strategy = if !auxiliary_offload_nodes.is_empty() {
        ExecutionStrategy::HeterogeneousOffload
    } else {
        primary_strategy
    };

    let sync_decode_path_nodes: Vec<String> = assignments
        .iter()
        .filter(|a| a.in_sync_decode_critical_path)
        .map(|a| a.node_id.clone())
        .collect();

    let (estimated_prefill_toks_per_sec, estimated_decode_toks_per_sec) =
        estimate_inference_throughput(&primary_nodes, primary_strategy, workload);

    let rationale = if !auxiliary_offload_nodes.is_empty() {
        format!(
            "{primary_rationale}; offloaded {} slow/heterogeneous node(s) ({}) to asynchronous auxiliary work outside synchronous decode critical path",
            auxiliary_offload_nodes.len(),
            auxiliary_offload_nodes.join(", ")
        )
    } else {
        primary_rationale
    };

    Ok(ExecutionPlan {
        strategy,
        primary_strategy,
        coordinator_node_id,
        airgapped_verified,
        assignments,
        excluded_nodes,
        sync_decode_path_nodes,
        auxiliary_offload_nodes,
        estimated_prefill_toks_per_sec,
        estimated_decode_toks_per_sec,
        rationale,
    })
}

/// Plans cooperative air-gapped local cluster training (Data Parallel, Pipeline/Tensor/Expert
/// Parallel, Sharded Optimizer State, and Async Adapter/Semantic Compilation helpers).
pub fn plan_training_strategy(
    nodes: &[ClusterNode],
    workload: &TrainingWorkload,
) -> Result<ClusterTrainingPlan, TopologyError> {
    workload.validate()?;
    check_unique_node_ids(nodes)?;

    let mut eligible: Vec<&ClusterNode> = Vec::new();
    let mut excluded_nodes: Vec<(String, String)> = Vec::new();

    for node in nodes {
        if !node.healthy {
            excluded_nodes.push((node.node_id.clone(), "node unhealthy".to_string()));
            continue;
        }
        if workload.require_airgapped && !node.is_airgapped {
            excluded_nodes.push((
                node.node_id.clone(),
                "node not air-gapped (excluded by air-gap policy)".to_string(),
            ));
            continue;
        }
        eligible.push(node);
    }

    if eligible.is_empty() {
        return Err(TopologyError::NoEligibleNodes);
    }

    eligible.sort_by(|a, b| compare_nodes_for_coordinator(b, a));
    let coordinator_node_id = eligible[0].node_id.clone();
    let airgapped_verified = eligible.iter().all(|n| n.is_airgapped);

    let min_training_cluster_bytes = workload
        .parameter_bytes
        .saturating_add(workload.optimizer_state_bytes)
        .saturating_add(workload.activation_bytes_per_microbatch);

    let (primary_nodes, auxiliary_nodes) = partition_primary_and_auxiliary(
        &eligible,
        min_training_cluster_bytes,
        workload.enable_async_adapter_compilation,
    );

    let total_primary_mem: u64 = primary_nodes
        .iter()
        .fold(0u64, |acc, n| acc.saturating_add(n.avail_memory_bytes));
    if total_primary_mem < min_training_cluster_bytes {
        return Err(TopologyError::InsufficientClusterMemory {
            required_bytes: min_training_cluster_bytes,
            available_bytes: total_primary_mem,
        });
    }

    let n_primary = primary_nodes.len();
    let n_primary_u32 = u32::try_from(n_primary)
        .map_err(|_| TopologyError::InvalidWorkload("too many cluster nodes".to_string()))?;
    let n_primary_u64 = u64::from(n_primary_u32);

    let min_primary_mem = primary_nodes
        .iter()
        .map(|n| n.avail_memory_bytes)
        .min()
        .unwrap_or(0);
    let min_primary_link = primary_nodes
        .iter()
        .map(|n| n.interconnect_gbps)
        .fold(f64::INFINITY, f64::min);

    let per_node_sharded_opt_bytes = workload
        .optimizer_state_bytes
        .div_ceil(n_primary_u64.max(1));
    let full_replica_with_sharded_opt = workload
        .parameter_bytes
        .saturating_add(per_node_sharded_opt_bytes)
        .saturating_add(workload.activation_bytes_per_microbatch);

    let (parallelism, optimizer_sharding, dp_world_size, pp_stages, tp_size, ep_size, rationale) =
        if n_primary == 1 {
            (
                TrainingParallelismMode::DataParallel,
                OptimizerShardingStrategy::Replicated,
                1,
                1,
                1,
                1,
                "single-node air-gapped local training".to_string(),
            )
        } else if workload.num_experts >= 8
            && n_primary >= 4
            && min_primary_link >= workload.min_ep_interconnect_gbps
        {
            if min_primary_mem >= full_replica_with_sharded_opt {
                (
                    TrainingParallelismMode::HybridDataAndExpert,
                    OptimizerShardingStrategy::ShardedOptimizerState,
                    n_primary_u32,
                    1,
                    1,
                    n_primary_u32,
                    format!(
                        "cooperative hybrid data+expert parallel training across {n_primary_u32} nodes with ZeRO-sharded optimizer state"
                    ),
                )
            } else {
                (
                    TrainingParallelismMode::ExpertParallel,
                    OptimizerShardingStrategy::FullShardedParametersAndOptimizer,
                    1,
                    1,
                    1,
                    n_primary_u32,
                    format!(
                        "cooperative expert-parallel training across {n_primary_u32} nodes with full parameter+optimizer sharding"
                    ),
                )
            }
        } else if min_primary_mem >= full_replica_with_sharded_opt {
            (
                TrainingParallelismMode::DataParallel,
                OptimizerShardingStrategy::ShardedOptimizerState,
                n_primary_u32,
                1,
                1,
                1,
                format!(
                    "cooperative data-parallel training across {n_primary_u32} nodes with sharded optimizer state"
                ),
            )
        } else if min_primary_link >= workload.min_tp_interconnect_gbps
            && is_homogeneous_band(&primary_nodes)
        {
            (
                TrainingParallelismMode::TensorParallel,
                OptimizerShardingStrategy::FullShardedParametersAndOptimizer,
                1,
                1,
                n_primary_u32,
                1,
                format!(
                    "cooperative tensor-parallel training across {n_primary_u32} high-interconnect nodes ({min_primary_link:.1} Gbps)"
                ),
            )
        } else {
            let can_hybrid_dp_pp = n_primary >= 4
                && n_primary % 2 == 0
                && total_primary_mem >= min_training_cluster_bytes.saturating_mul(2);
            if can_hybrid_dp_pp {
                let half = n_primary_u32 / 2;
                (
                    TrainingParallelismMode::HybridDataAndPipeline,
                    OptimizerShardingStrategy::ShardedOptimizerState,
                    2,
                    half,
                    1,
                    1,
                    format!(
                        "cooperative hybrid DP(2) x PP({half}) training across {n_primary_u32} nodes with sharded optimizer state"
                    ),
                )
            } else {
                (
                    TrainingParallelismMode::PipelineParallel,
                    OptimizerShardingStrategy::FullShardedParametersAndOptimizer,
                    1,
                    n_primary_u32,
                    1,
                    1,
                    format!(
                        "cooperative pipeline-parallel training across {n_primary_u32} nodes (interconnect {min_primary_link:.1} Gbps < TP floor {:.1} Gbps)",
                        workload.min_tp_interconnect_gbps
                    ),
                )
            }
        };

    let mut workers = Vec::with_capacity(primary_nodes.len() + auxiliary_nodes.len());
    let mut sync_allreduce_nodes = Vec::with_capacity(primary_nodes.len());
    let mut async_compiler_nodes = Vec::with_capacity(auxiliary_nodes.len());

    let per_worker_param_bytes = match optimizer_sharding {
        OptimizerShardingStrategy::Replicated => workload.parameter_bytes,
        OptimizerShardingStrategy::ShardedOptimizerState => workload
            .parameter_bytes
            .div_ceil(u64::from(pp_stages.max(1))),
        OptimizerShardingStrategy::FullShardedParametersAndOptimizer => {
            workload.parameter_bytes.div_ceil(n_primary_u64.max(1))
        }
    };

    for (idx, node) in primary_nodes.iter().enumerate() {
        let idx_u32 = u32::try_from(idx).unwrap_or(0);
        let dp_rank = idx_u32 % dp_world_size.max(1);
        let pp_stage = (idx_u32 / dp_world_size.max(1)) % pp_stages.max(1);
        let tp_rank = idx_u32 % tp_size.max(1);
        let ep_rank = idx_u32 % ep_size.max(1);
        let opt_bytes = if matches!(optimizer_sharding, OptimizerShardingStrategy::Replicated) {
            workload.optimizer_state_bytes
        } else {
            per_node_sharded_opt_bytes
        };
        let alloc = per_worker_param_bytes
            .saturating_add(opt_bytes)
            .saturating_add(workload.activation_bytes_per_microbatch)
            .min(node.avail_memory_bytes);

        sync_allreduce_nodes.push(node.node_id.clone());
        workers.push(TrainingWorkerAssignment {
            node_id: node.node_id.clone(),
            backend: node.backend,
            role: TrainingWorkerRole::SyncTrainer {
                dp_rank,
                pp_stage,
                tp_rank,
                ep_rank,
                optimizer_shard_index: idx_u32,
                optimizer_shard_bytes: opt_bytes,
            },
            in_sync_allreduce_group: true,
            allocated_memory_bytes: alloc,
        });
    }

    for aux in &auxiliary_nodes {
        async_compiler_nodes.push(aux.node_id.clone());
        workers.push(TrainingWorkerAssignment {
            node_id: aux.node_id.clone(),
            backend: aux.backend,
            role: TrainingWorkerRole::AsyncAdapterAndSemanticCompiler {
                tasks: vec![
                    AuxiliaryTask::AdapterEvaluation,
                    AuxiliaryTask::SemanticCompilation,
                    AuxiliaryTask::StateCheckpointStore,
                ],
            },
            in_sync_allreduce_group: false,
            allocated_memory_bytes: aux.avail_memory_bytes / 2,
        });
    }

    let final_rationale = if !async_compiler_nodes.is_empty() {
        format!(
            "{rationale}; assigned {} heterogeneous node(s) ({}) to async adapter/semantic compilation outside synchronous AllReduce group",
            async_compiler_nodes.len(),
            async_compiler_nodes.join(", ")
        )
    } else {
        rationale
    };

    Ok(ClusterTrainingPlan {
        coordinator_node_id,
        airgapped_verified,
        parallelism,
        optimizer_sharding,
        dp_world_size,
        pp_stages,
        tp_size,
        ep_size,
        workers,
        sync_allreduce_nodes,
        async_compiler_nodes,
        excluded_nodes,
        rationale: final_rationale,
    })
}

fn check_unique_node_ids(nodes: &[ClusterNode]) -> Result<(), TopologyError> {
    let mut seen = std::collections::HashSet::with_capacity(nodes.len());
    for n in nodes {
        if !seen.insert(n.node_id.as_str()) {
            return Err(TopologyError::DuplicateNodeId(n.node_id.clone()));
        }
    }
    Ok(())
}

fn compare_nodes_for_coordinator(a: &ClusterNode, b: &ClusterNode) -> Ordering {
    a.capability_rank_key()
        .cmp(&b.capability_rank_key())
        // Lexicographically smaller node_id wins ties (so `max_by` prefers `a` when `a.node_id < b.node_id`).
        .then_with(|| b.node_id.cmp(&a.node_id))
}

fn finite_nonneg_to_milli(v: f64) -> u64 {
    if !v.is_finite() || v <= 0.0 {
        return 0;
    }
    let scaled = (v * 1000.0).round();
    if scaled >= 18_446_744_073_709_551_615.0 {
        u64::MAX
    } else {
        // Safe non-negative finite range converted cleanly via integer string/digits without truncation warning.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            scaled as u64
        }
    }
}

fn u64_to_f64_exact_halves(v: u64) -> f64 {
    let hi = u32::try_from(v >> 32).unwrap_or(0);
    let lo = u32::try_from(v & 0xFFFF_FFFF).unwrap_or(0);
    f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
}

fn select_format(node: &ClusterNode, required: Option<WeightFormat>) -> WeightFormat {
    if let Some(req) = required {
        return req;
    }
    node.preferred_format().unwrap_or(WeightFormat::Bf16)
}

fn build_auxiliary_tasks(has_ple_tables: bool, has_adapters: bool) -> Vec<AuxiliaryTask> {
    let mut tasks = Vec::with_capacity(5);
    if has_ple_tables {
        tasks.push(AuxiliaryTask::PleTableHostCache);
    }
    tasks.push(AuxiliaryTask::PrefillDrafting);
    if has_adapters {
        tasks.push(AuxiliaryTask::AdapterEvaluation);
    }
    tasks.push(AuxiliaryTask::SemanticCompilation);
    tasks.push(AuxiliaryTask::StateCheckpointStore);
    tasks
}

/// Partitions eligible nodes into `(primary, auxiliary)` so slow laptops / weak-link nodes
/// never enter the synchronous decode or AllReduce critical path as long as the primary
/// cluster nodes can satisfy `required_memory_bytes`.
fn partition_primary_and_auxiliary<'a>(
    eligible: &[&'a ClusterNode],
    required_memory_bytes: u64,
    allow_offload: bool,
) -> (Vec<&'a ClusterNode>, Vec<&'a ClusterNode>) {
    if !allow_offload || eligible.len() <= 1 {
        return (eligible.to_vec(), Vec::new());
    }

    let has_accelerator = eligible.iter().any(|n| n.backend.is_accelerator());
    let max_bw = eligible
        .iter()
        .map(|n| n.mem_bw_gbps)
        .fold(0.0f64, f64::max);
    let max_tflops = eligible
        .iter()
        .map(|n| n.tflops_fp16)
        .fold(0.0f64, f64::max);
    let max_link = eligible
        .iter()
        .map(|n| n.interconnect_gbps)
        .fold(0.0f64, f64::max);

    let mut primary = Vec::with_capacity(eligible.len());
    let mut auxiliary = Vec::new();

    for &node in eligible {
        let is_cpu_with_gpus = has_accelerator && !node.backend.is_accelerator();
        let is_severely_slower_compute_and_bw = max_bw > 0.0
            && max_tflops > 0.0
            && node.mem_bw_gbps < max_bw * 0.25
            && node.tflops_fp16 < max_tflops * 0.25;
        let is_weak_interconnect_straggler =
            max_link >= 40.0 && node.interconnect_gbps < 10.0 && node.mem_bw_gbps < max_bw * 0.5;

        if is_cpu_with_gpus || is_severely_slower_compute_and_bw || is_weak_interconnect_straggler {
            auxiliary.push(node);
        } else {
            primary.push(node);
        }
    }

    let primary_mem: u64 = primary
        .iter()
        .fold(0u64, |acc, n| acc.saturating_add(n.avail_memory_bytes));

    // Only keep auxiliary separation if primary nodes alone can satisfy memory fit.
    if primary.is_empty() || primary_mem < required_memory_bytes {
        (eligible.to_vec(), Vec::new())
    } else {
        (primary, auxiliary)
    }
}

fn is_homogeneous_band(nodes: &[&ClusterNode]) -> bool {
    if nodes.len() <= 1 {
        return true;
    }
    let first_backend = nodes[0].backend;
    let same_backend = nodes.iter().all(|n| n.backend == first_backend);
    let max_bw = nodes.iter().map(|n| n.mem_bw_gbps).fold(0.0f64, f64::max);
    let min_bw = nodes
        .iter()
        .map(|n| n.mem_bw_gbps)
        .fold(f64::INFINITY, f64::min);
    same_backend && max_bw > 0.0 && (min_bw / max_bw) >= 0.70
}

fn assign_primary_inference_nodes(
    primary: &[&ClusterNode],
    workload: &ClusterWorkload,
) -> Result<(ExecutionStrategy, Vec<NodeAssignment>, String), TopologyError> {
    if primary.len() == 1 {
        let node = primary[0];
        return Ok((
            ExecutionStrategy::Standalone,
            vec![NodeAssignment {
                node_id: node.node_id.clone(),
                backend: node.backend,
                role: NodeRole::StandaloneFull,
                selected_format: select_format(node, workload.required_format),
                in_sync_decode_critical_path: true,
                allocated_memory_bytes: workload.model_memory_bytes.min(node.avail_memory_bytes),
            }],
            format!(
                "standalone execution on {} ({:?}) fitting {:.1} GiB workload",
                node.node_id,
                node.backend,
                u64_to_f64_exact_halves(workload.model_memory_bytes) / 1_073_741_824.0
            ),
        ));
    }

    let n = primary.len();
    let n_u32 = u32::try_from(n)
        .map_err(|_| TopologyError::InvalidWorkload("too many primary nodes".to_string()))?;
    let n_u64 = u64::from(n_u32);

    let min_link = primary
        .iter()
        .map(|node| node.interconnect_gbps)
        .fold(f64::INFINITY, f64::min);
    let full_replica_capable_count = primary
        .iter()
        .filter(|node| node.avail_memory_bytes >= workload.model_memory_bytes)
        .count();

    // 1. Expert Parallelism for large MoE clusters (e.g. 4-16 nodes running Zen 7 MoE)
    //    when interconnect supports all-to-all dispatch.
    if workload.num_experts >= 8
        && n >= 4
        && usize::try_from(workload.num_experts).unwrap_or(0) >= n
        && min_link >= workload.min_ep_interconnect_gbps
    {
        let mut assignments = Vec::with_capacity(n);
        let base_experts = workload.num_experts / n_u32;
        let rem_experts = workload.num_experts % n_u32;
        let mut cursor = 0u32;
        let per_node_mem = workload.model_memory_bytes.div_ceil(n_u64);

        for (idx, node) in primary.iter().enumerate() {
            let idx_u32 = u32::try_from(idx).unwrap_or(0);
            let count = base_experts + u32::from(idx_u32 < rem_experts);
            let start = cursor;
            let end = cursor + count;
            cursor = end;
            assignments.push(NodeAssignment {
                node_id: node.node_id.clone(),
                backend: node.backend,
                role: NodeRole::ExpertParallelShard {
                    rank: idx_u32,
                    expert_start: start,
                    expert_end: end,
                },
                selected_format: select_format(node, workload.required_format),
                in_sync_decode_critical_path: true,
                allocated_memory_bytes: per_node_mem.min(node.avail_memory_bytes),
            });
        }
        return Ok((
            ExecutionStrategy::ExpertParallel,
            assignments,
            format!(
                "expert-parallel Zen 7 MoE sharding ({} experts across {n_u32} nodes, min interconnect {min_link:.1} Gbps)",
                workload.num_experts
            ),
        ));
    }

    // 2. Tensor Parallelism ONLY when interconnect bandwidth meets the strict TP floor
    //    and nodes form a homogeneous high-speed band.
    let min_node_mem = primary
        .iter()
        .map(|node| node.avail_memory_bytes)
        .min()
        .unwrap_or(0);
    let tp_shard_mem = workload.model_memory_bytes.div_ceil(n_u64);
    if min_link >= workload.min_tp_interconnect_gbps
        && is_homogeneous_band(primary)
        && min_node_mem >= tp_shard_mem
        && (full_replica_capable_count < n || n <= 8)
    {
        let mut assignments = Vec::with_capacity(n);
        for (idx, node) in primary.iter().enumerate() {
            let rank = u32::try_from(idx).unwrap_or(0);
            assignments.push(NodeAssignment {
                node_id: node.node_id.clone(),
                backend: node.backend,
                role: NodeRole::TensorParallelShard {
                    rank,
                    world_size: n_u32,
                },
                selected_format: select_format(node, workload.required_format),
                in_sync_decode_critical_path: true,
                allocated_memory_bytes: tp_shard_mem.min(node.avail_memory_bytes),
            });
        }
        return Ok((
            ExecutionStrategy::TensorParallel,
            assignments,
            format!(
                "tensor-parallel sharding across {n_u32} homogeneous {:?} nodes (min interconnect {min_link:.1} Gbps >= {:.1} Gbps floor)",
                primary[0].backend, workload.min_tp_interconnect_gbps
            ),
        ));
    }

    // 3. Prefill/Decode Disaggregation when >= 2 primary nodes can each hold a full model
    //    replica (e.g. DGX CUDA prefills -> RA Apple Metal or EVO ROCm decodes via HZHS v1).
    if full_replica_capable_count == n {
        // Rank nodes by prefill compute affinity (TFLOPS / bandwidth) descending, tie-broken by TFLOPS then node_id.
        let mut scored: Vec<(usize, f64, f64)> = primary
            .iter()
            .enumerate()
            .map(|(i, node)| {
                let compute_to_bw = node.tflops_fp16 / node.mem_bw_gbps.max(1.0);
                (i, compute_to_bw, node.tflops_fp16)
            })
            .collect();
        scored.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| b.2.total_cmp(&a.2))
                .then_with(|| primary[a.0].node_id.cmp(&primary[b.0].node_id))
        });

        // Allocate roughly 1/3..1/2 of nodes to prefill (at least 1 prefill, at least 1 decode).
        let prefill_count = if n == 2 {
            1
        } else if workload.prompt_tokens >= workload.expected_decode_tokens.saturating_mul(4) {
            (n / 2).max(1)
        } else {
            (n / 3).max(1)
        }
        .min(n - 1);

        let prefill_indices: std::collections::HashSet<usize> = scored
            .iter()
            .take(prefill_count)
            .map(|(i, _, _)| *i)
            .collect();

        let mut assignments = Vec::with_capacity(n);
        let mut prefill_names = Vec::new();
        let mut decode_names = Vec::new();
        for (idx, node) in primary.iter().enumerate() {
            let is_prefill = prefill_indices.contains(&idx);
            if is_prefill {
                prefill_names.push(node.node_id.clone());
            } else {
                decode_names.push(node.node_id.clone());
            }
            assignments.push(NodeAssignment {
                node_id: node.node_id.clone(),
                backend: node.backend,
                role: if is_prefill {
                    NodeRole::PrefillWorker
                } else {
                    NodeRole::DecodeWorker
                },
                selected_format: select_format(node, workload.required_format),
                in_sync_decode_critical_path: !is_prefill,
                allocated_memory_bytes: workload.model_memory_bytes,
            });
        }

        return Ok((
            ExecutionStrategy::PrefillDecodeDisaggregated,
            assignments,
            format!(
                "prefill/decode disaggregation: prefill=[{}] -> HZHS v1 hybrid-state handoff -> decode=[{}]",
                prefill_names.join(", "),
                decode_names.join(", ")
            ),
        ));
    }

    // 4. Pipeline Parallelism: partition layers proportionally to available memory across
    //    stages when single nodes cannot fit the full model or interconnect < TP floor.
    let total_mem: u64 = primary.iter().fold(0u64, |acc, node| {
        acc.saturating_add(node.avail_memory_bytes)
    });
    let layer_counts = allocate_pipeline_layers(primary, workload.total_layers, total_mem);

    let mut assignments = Vec::with_capacity(n);
    let mut layer_cursor = 0u32;
    for (idx, node) in primary.iter().enumerate() {
        let stage_index = u32::try_from(idx).unwrap_or(0);
        let count = layer_counts[idx];
        let layer_start = layer_cursor;
        let layer_end = layer_cursor + count;
        layer_cursor = layer_end;

        let stage_mem = workload
            .model_memory_bytes
            .saturating_mul(u64::from(count))
            .div_ceil(u64::from(workload.total_layers));
        assignments.push(NodeAssignment {
            node_id: node.node_id.clone(),
            backend: node.backend,
            role: NodeRole::PipelineStage {
                stage_index,
                layer_start,
                layer_end,
            },
            selected_format: select_format(node, workload.required_format),
            in_sync_decode_critical_path: true,
            allocated_memory_bytes: stage_mem.min(node.avail_memory_bytes),
        });
    }

    Ok((
        ExecutionStrategy::PipelineParallel,
        assignments,
        format!(
            "pipeline-parallel execution across {n_u32} stages ({} layers, min interconnect {min_link:.1} Gbps)",
            workload.total_layers
        ),
    ))
}

fn allocate_pipeline_layers(nodes: &[&ClusterNode], total_layers: u32, total_mem: u64) -> Vec<u32> {
    let n = nodes.len();
    let n_u32 = u32::try_from(n).unwrap_or(1);
    if total_layers <= n_u32 {
        return (0..n)
            .map(|i| u32::from(u32::try_from(i).unwrap_or(u32::MAX) < total_layers))
            .collect();
    }

    // Reserve 1 layer per stage first, then distribute remaining layers proportionally to memory.
    let mut counts = vec![1u32; n];
    let remaining = total_layers - n_u32;
    let mut assigned_extra = 0u32;

    if total_mem > 0 {
        for (i, node) in nodes.iter().enumerate() {
            let share = u64::from(remaining).saturating_mul(node.avail_memory_bytes) / total_mem;
            let share_u32 = u32::try_from(share).unwrap_or(0);
            counts[i] += share_u32;
            assigned_extra += share_u32;
        }
    }

    // Assign any rounding remainder to nodes with largest memory (already sorted descending).
    let mut leftover = remaining.saturating_sub(assigned_extra);
    let mut idx = 0usize;
    while leftover > 0 {
        counts[idx % n] += 1;
        leftover -= 1;
        idx += 1;
    }
    counts
}

fn estimate_inference_throughput(
    primary: &[&ClusterNode],
    strategy: ExecutionStrategy,
    workload: &ClusterWorkload,
) -> (f64, f64) {
    let model_gib =
        (u64_to_f64_exact_halves(workload.model_memory_bytes) / 1_073_741_824.0).max(0.5);
    // For MoE models, active bytes per token scale with active_experts / total_experts (floor 0.2).
    let active_fraction = if workload.num_experts > 0 && workload.active_experts_per_token > 0 {
        (f64::from(workload.active_experts_per_token) / f64::from(workload.num_experts))
            .clamp(0.20, 1.0)
    } else {
        1.0
    };
    let active_gib_per_token = (model_gib * active_fraction).max(0.25);

    let sum_tflops: f64 = primary.iter().map(|n| n.tflops_fp16.max(0.1)).sum();
    let sum_bw: f64 = primary.iter().map(|n| n.mem_bw_gbps.max(1.0)).sum();
    let max_bw: f64 = primary
        .iter()
        .map(|n| n.mem_bw_gbps.max(1.0))
        .fold(1.0, f64::max);

    let prefill_toks = (sum_tflops * 12.0) / active_gib_per_token;
    let decode_toks = match strategy {
        ExecutionStrategy::Standalone => (max_bw * 0.75) / active_gib_per_token,
        ExecutionStrategy::PrefillDecodeDisaggregated => {
            // Decode throughput driven by the aggregate decode-tier bandwidth.
            (sum_bw * 0.65) / active_gib_per_token
        }
        ExecutionStrategy::TensorParallel => (sum_bw * 0.72) / active_gib_per_token,
        ExecutionStrategy::ExpertParallel => (sum_bw * 0.68) / active_gib_per_token,
        ExecutionStrategy::PipelineParallel => {
            let min_bw = primary
                .iter()
                .map(|n| n.mem_bw_gbps.max(1.0))
                .fold(f64::INFINITY, f64::min);
            (min_bw * 0.70) / active_gib_per_token
        }
        ExecutionStrategy::HeterogeneousOffload => (sum_bw * 0.65) / active_gib_per_token,
    };

    (prefill_toks, decode_toks)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn dgx_node(id: &str) -> ClusterNode {
        ClusterNode {
            node_id: id.to_string(),
            backend: ComputeBackend::Cuda,
            avail_memory_bytes: 128 * GIB,
            tflops_fp16: 250.0,
            mem_bw_gbps: 273.0,
            interconnect_gbps: 100.0,
            is_airgapped: true,
            supported_formats: vec![
                WeightFormat::Nvfp4,
                WeightFormat::Bf16,
                WeightFormat::GgufQ4,
            ],
            healthy: true,
        }
    }

    fn ra_metal_node(id: &str) -> ClusterNode {
        ClusterNode {
            node_id: id.to_string(),
            backend: ComputeBackend::Metal,
            avail_memory_bytes: 128 * GIB,
            tflops_fp16: 64.0,
            mem_bw_gbps: 546.0,
            interconnect_gbps: 80.0,
            is_airgapped: true,
            supported_formats: vec![
                WeightFormat::GgufQ4,
                WeightFormat::GgufPq2,
                WeightFormat::Bf16,
            ],
            healthy: true,
        }
    }

    fn evo_rocm_node(id: &str) -> ClusterNode {
        ClusterNode {
            node_id: id.to_string(),
            backend: ComputeBackend::Rocm,
            avail_memory_bytes: 128 * GIB,
            tflops_fp16: 120.0,
            mem_bw_gbps: 256.0,
            interconnect_gbps: 80.0,
            is_airgapped: true,
            supported_formats: vec![
                WeightFormat::Bf16,
                WeightFormat::GgufQ4,
                WeightFormat::GgufPq2,
            ],
            healthy: true,
        }
    }

    fn slow_laptop_node(id: &str) -> ClusterNode {
        ClusterNode {
            node_id: id.to_string(),
            backend: ComputeBackend::Cpu,
            avail_memory_bytes: 16 * GIB,
            tflops_fp16: 4.0,
            mem_bw_gbps: 45.0,
            interconnect_gbps: 1.0,
            is_airgapped: true,
            supported_formats: vec![
                WeightFormat::GgufPq2,
                WeightFormat::GgufPtq1,
                WeightFormat::GgufQ4,
            ],
            healthy: true,
        }
    }

    #[test]
    fn single_device_plans_standalone_airgapped() {
        let nodes = vec![dgx_node("dgx-0")];
        let workload = ClusterWorkload::zen7_default(24 * GIB);
        let plan = plan_execution_strategy(&nodes, &workload).expect("plan");

        assert_eq!(plan.strategy, ExecutionStrategy::Standalone);
        assert_eq!(plan.primary_strategy, ExecutionStrategy::Standalone);
        assert_eq!(plan.coordinator_node_id, "dgx-0");
        assert!(plan.airgapped_verified);
        assert_eq!(plan.sync_decode_path_nodes, vec!["dgx-0"]);
        assert!(plan.auxiliary_offload_nodes.is_empty());
        assert_eq!(plan.assignments[0].selected_format, WeightFormat::Nvfp4);
    }

    #[test]
    fn two_device_dgx_plus_ra_metal_plans_prefill_decode_disaggregated() {
        let nodes = vec![dgx_node("dgx-spark"), ra_metal_node("ra-metal")];
        let workload = ClusterWorkload::zen7_default(24 * GIB);
        let plan = plan_execution_strategy(&nodes, &workload).expect("plan");

        assert_eq!(plan.strategy, ExecutionStrategy::PrefillDecodeDisaggregated);
        assert!(plan.airgapped_verified);
        assert!(plan.auxiliary_offload_nodes.is_empty());

        let dgx = plan
            .assignments
            .iter()
            .find(|a| a.node_id == "dgx-spark")
            .unwrap();
        let ra = plan
            .assignments
            .iter()
            .find(|a| a.node_id == "ra-metal")
            .unwrap();

        assert_eq!(dgx.role, NodeRole::PrefillWorker);
        assert!(!dgx.in_sync_decode_critical_path);
        assert_eq!(dgx.selected_format, WeightFormat::Nvfp4);

        assert_eq!(ra.role, NodeRole::DecodeWorker);
        assert!(ra.in_sync_decode_critical_path);
        assert_eq!(ra.selected_format, WeightFormat::GgufQ4);
        assert_eq!(plan.sync_decode_path_nodes, vec!["ra-metal"]);
    }

    #[test]
    fn heterogeneous_four_node_cluster_keeps_slow_laptop_off_decode_critical_path() {
        let nodes = vec![
            slow_laptop_node("laptop-slow"),
            dgx_node("dgx-0"),
            evo_rocm_node("evo-0"),
            ra_metal_node("ra-0"),
        ];
        let workload = ClusterWorkload::zen7_default(24 * GIB);
        let plan = plan_execution_strategy(&nodes, &workload).expect("plan");

        assert_eq!(plan.strategy, ExecutionStrategy::HeterogeneousOffload);
        assert_eq!(
            plan.primary_strategy,
            ExecutionStrategy::PrefillDecodeDisaggregated
        );
        assert!(plan.airgapped_verified);
        assert_eq!(plan.auxiliary_offload_nodes, vec!["laptop-slow"]);
        assert!(
            !plan
                .sync_decode_path_nodes
                .contains(&"laptop-slow".to_string()),
            "slow laptop MUST NEVER enter synchronous decode critical path"
        );

        let laptop = plan
            .assignments
            .iter()
            .find(|a| a.node_id == "laptop-slow")
            .unwrap();
        assert!(!laptop.in_sync_decode_critical_path);
        match &laptop.role {
            NodeRole::AuxiliaryOffload { tasks } => {
                assert!(tasks.contains(&AuxiliaryTask::PleTableHostCache));
                assert!(tasks.contains(&AuxiliaryTask::PrefillDrafting));
                assert!(tasks.contains(&AuxiliaryTask::AdapterEvaluation));
            }
            other => panic!("expected AuxiliaryOffload for slow laptop, got {other:?}"),
        }
    }

    #[test]
    fn weak_gpu_laptop_also_excluded_from_sync_decode_path() {
        let mut weak_gpu_laptop = slow_laptop_node("laptop-igpu");
        weak_gpu_laptop.backend = ComputeBackend::Metal;
        weak_gpu_laptop.tflops_fp16 = 8.0;
        weak_gpu_laptop.mem_bw_gbps = 50.0;
        weak_gpu_laptop.interconnect_gbps = 2.5;

        let nodes = vec![dgx_node("dgx-0"), ra_metal_node("ra-0"), weak_gpu_laptop];
        let workload = ClusterWorkload::zen7_default(24 * GIB);
        let plan = plan_execution_strategy(&nodes, &workload).expect("plan");

        assert_eq!(plan.strategy, ExecutionStrategy::HeterogeneousOffload);
        assert_eq!(plan.auxiliary_offload_nodes, vec!["laptop-igpu"]);
        assert!(!plan
            .sync_decode_path_nodes
            .contains(&"laptop-igpu".to_string()));
    }

    #[test]
    fn sixteen_device_moe_cluster_plans_expert_parallel_with_full_expert_coverage() {
        let nodes: Vec<ClusterNode> = (0..16)
            .map(|i| {
                let mut n = dgx_node(&format!("rack-node-{i:02}"));
                n.interconnect_gbps = 100.0;
                n
            })
            .collect();
        let workload = ClusterWorkload::zen7_default(80 * GIB);
        let plan = plan_execution_strategy(&nodes, &workload).expect("plan");

        assert_eq!(plan.strategy, ExecutionStrategy::ExpertParallel);
        assert_eq!(plan.assignments.len(), 16);
        assert_eq!(plan.sync_decode_path_nodes.len(), 16);
        // Verify deterministic coordinator election picks lowest lexicographic tie-breaker.
        assert_eq!(plan.coordinator_node_id, "rack-node-00");

        let mut covered_experts = 0u32;
        let mut expected_start = 0u32;
        for a in &plan.assignments {
            match a.role {
                NodeRole::ExpertParallelShard {
                    expert_start,
                    expert_end,
                    ..
                } => {
                    assert_eq!(expert_start, expected_start);
                    assert!(expert_end > expert_start);
                    covered_experts += expert_end - expert_start;
                    expected_start = expert_end;
                }
                ref other => panic!("expected ExpertParallelShard, got {other:?}"),
            }
        }
        assert_eq!(covered_experts, workload.num_experts);
    }

    #[test]
    fn tensor_parallel_requires_high_interconnect_and_falls_back_to_pipeline_otherwise() {
        let mut slow_link_nodes: Vec<ClusterNode> = (0..2)
            .map(|i| {
                let mut n = dgx_node(&format!("node-{i}"));
                n.avail_memory_bytes = 64 * GIB;
                n.interconnect_gbps = 25.0; // Below 200 Gbps TP floor!
                n
            })
            .collect();

        // 100 GiB model cannot fit on a single 64 GiB node.
        let mut workload = ClusterWorkload::zen7_default(100 * GIB);
        workload.num_experts = 0;
        workload.active_experts_per_token = 0;

        let pp_plan = plan_execution_strategy(&slow_link_nodes, &workload).expect("pp plan");
        assert_eq!(pp_plan.strategy, ExecutionStrategy::PipelineParallel);

        // Verify full layer coverage across pipeline stages.
        let mut layers_covered = 0u32;
        for a in &pp_plan.assignments {
            if let NodeRole::PipelineStage {
                layer_start,
                layer_end,
                ..
            } = a.role
            {
                assert_eq!(layer_start, layers_covered);
                layers_covered = layer_end;
            } else {
                panic!("expected PipelineStage");
            }
        }
        assert_eq!(layers_covered, workload.total_layers);

        // Upgrading interconnect to 400 Gbps NVLink/IB unlocks TensorParallel.
        for n in &mut slow_link_nodes {
            n.interconnect_gbps = 400.0;
        }
        let tp_plan = plan_execution_strategy(&slow_link_nodes, &workload).expect("tp plan");
        assert_eq!(tp_plan.strategy, ExecutionStrategy::TensorParallel);
    }

    #[test]
    fn airgapped_policy_excludes_non_airgapped_and_unhealthy_nodes() {
        let mut cloud_node = dgx_node("cloud-gpu");
        cloud_node.is_airgapped = false;
        let mut dead_node = dgx_node("dead-dgx");
        dead_node.healthy = false;
        let local_node = ra_metal_node("local-ra");

        let workload = ClusterWorkload::zen7_default(24 * GIB);
        let plan =
            plan_execution_strategy(&[cloud_node, dead_node, local_node], &workload).expect("plan");

        assert!(plan.airgapped_verified);
        assert_eq!(plan.coordinator_node_id, "local-ra");
        assert_eq!(plan.excluded_nodes.len(), 2);
        assert_eq!(plan.sync_decode_path_nodes, vec!["local-ra"]);
    }

    #[test]
    fn elect_coordinator_is_deterministic_across_permutations() {
        let a = dgx_node("node-b");
        let b = dgx_node("node-a");
        let c = ra_metal_node("node-c");
        let d = slow_laptop_node("node-0");

        let c1 = elect_coordinator(&[a.clone(), b.clone(), c.clone(), d.clone()]).unwrap();
        let c2 = elect_coordinator(&[d.clone(), c.clone(), a.clone(), b.clone()]).unwrap();
        let c3 = elect_coordinator(&[c, b, d, a]).unwrap();

        assert_eq!(c1, "node-a");
        assert_eq!(c1, c2);
        assert_eq!(c2, c3);
    }

    #[test]
    fn cooperative_training_plan_shards_optimizer_and_keeps_laptop_async() {
        let nodes = vec![
            dgx_node("dgx-0"),
            evo_rocm_node("evo-0"),
            ra_metal_node("ra-0"),
            slow_laptop_node("laptop-helper"),
        ];
        let workload = TrainingWorkload::zen7_default(40 * GIB, 80 * GIB);
        let plan = plan_training_strategy(&nodes, &workload).expect("training plan");

        assert!(plan.airgapped_verified);
        assert_eq!(plan.coordinator_node_id, "dgx-0");
        assert_eq!(plan.parallelism, TrainingParallelismMode::DataParallel);
        assert_eq!(
            plan.optimizer_sharding,
            OptimizerShardingStrategy::ShardedOptimizerState
        );
        assert_eq!(plan.sync_allreduce_nodes.len(), 3);
        assert_eq!(plan.async_compiler_nodes, vec!["laptop-helper"]);
        assert!(!plan
            .sync_allreduce_nodes
            .contains(&"laptop-helper".to_string()));
    }

    #[test]
    fn cooperative_training_plan_sixteen_node_moe_hybrid_dp_ep() {
        let nodes: Vec<ClusterNode> = (0..16).map(|i| dgx_node(&format!("trn-{i:02}"))).collect();
        let workload = TrainingWorkload::zen7_default(70 * GIB, 140 * GIB);
        let plan = plan_training_strategy(&nodes, &workload).expect("training plan");

        assert_eq!(
            plan.parallelism,
            TrainingParallelismMode::HybridDataAndExpert
        );
        assert_eq!(
            plan.optimizer_sharding,
            OptimizerShardingStrategy::ShardedOptimizerState
        );
        assert_eq!(plan.ep_size, 16);
        assert_eq!(plan.dp_world_size, 16);
        assert_eq!(plan.coordinator_node_id, "trn-00");
    }
}
