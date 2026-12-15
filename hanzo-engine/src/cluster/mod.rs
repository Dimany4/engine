//! Pillar II — Cooperative Private AI Clusters for Zen 7.
//!
//! Provides two 100% air-gapped foundational subsystems with zero cloud, internet,
//! blockchain, or token dependencies:
//! - [`hybrid_state`]: Zen 7 Distributed Hybrid-State Cache Contract covering all 7 execution
//!   state planes, strict F32 GDN recurrent floor enforcement, cryptographic fail-closed
//!   multi-tenant admission, deterministic `HZHS` v1 wire format, and local/cluster store
//!   with speculative commit & rollback.
//! - [`topology`]: Topology-aware cooperative cluster placement and local training planner
//!   across heterogeneous CUDA / ROCm / Metal / CPU nodes with deterministic coordinator
//!   election and straggler protection keeping slow laptops off synchronous critical paths.

pub mod hybrid_state;
pub mod topology;

pub use hybrid_state::{
    hash_token_ids, AdapterStateBinding, AttentionKvLayerState, AttentionKvPlane,
    Conv1dLayerState, Conv1dStatePlane, DistributedHybridStateStore, GdnRecurrentLayerState,
    GdnRecurrentPlane, HybridStateContractKey, HybridStateError, HybridStateSnapshot, KvLayout,
    MigrationReceipt, NodeCapabilities, PleOverlayBinding, PositionRange, QsaSparseHistoryPlane,
    QsaSparseLayerState, SpeculativeStatePlane, StateDType, StateIncompatibilityReason,
    TenantScope, HZHS_FORMAT_VERSION, HZHS_HEADER_BYTES, HZHS_MAGIC, MAX_HZHS_PAYLOAD_BYTES,
};
pub use topology::{
    elect_coordinator, plan_execution_strategy, plan_training_strategy, AuxiliaryTask,
    ClusterNode, ClusterTrainingPlan, ClusterWorkload, ComputeBackend, ExecutionPlan,
    ExecutionStrategy, NodeAssignment, NodeRole, OptimizerShardingStrategy, TopologyError,
    TrainingParallelismMode, TrainingWorkerAssignment, TrainingWorkerRole, TrainingWorkload,
    WeightFormat,
};
