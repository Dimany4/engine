//! Canonical single-flight `Weak<T>` resident registry for `hanzo-engine`.
//!
//! Consolidates ALL large shared resident weight caches across `hanzo-quant` and `hanzo-engine`
//! behind one unified primitive (`hanzo_quant::ResidentRegistry`):
//! - NVFP4 fused Blackwell expert banks (`Weak<Nvfp4FusedExperts>`) in `hanzo-quant`
//! - NVFP4 stacked expert banks (`Weak<NVFP4Layer>`) in `hanzo-quant`
//! - FP8 PLE host-mmap n-gram tables (`Weak<Fp8Table>`)
//! - AFQ PLE host-mmap n-gram tables (`Weak<AfqTable>`)
//! - Shared GGUF quantized tensors (`Weak<QTensor>`)
//!
//! Every registry enforces:
//! 1. **Weak ownership (`Weak<T>`):** dropping the last model `Arc<T>` frees VRAM/mmaps
//!    immediately with automatic dead-entry pruning.
//! 2. **True single-flight loading:** concurrent callers requesting the same key synchronize on a
//!    per-key `Condvar` slot so the loader executes exactly once (zero TOCTOU double-load race).

use std::path::PathBuf;
use std::sync::OnceLock;

use hanzo_ml::quantized::QTensor;
pub use hanzo_quant::resident_registry::{RegistryStats, ResidentRegistry};

use crate::models::ngram::{AfqTable, Fp8Table};

/// Canonical file-identity key for host-mapped PLE tables (used for path-level single-flight).
#[derive(Clone, Hash, PartialEq, Eq, Debug)]
pub(crate) struct PleFileSetKey {
    pub(crate) prefix: String,
    pub(crate) files: Vec<((u64, u64), Option<PathBuf>)>,
}

/// Canonical key for AFQ PLE host-mmap tables.
#[derive(Clone, Hash, PartialEq, Eq, Debug)]
pub(crate) struct AfqTableKey {
    pub(crate) prefix: String,
    pub(crate) num_heads: usize,
    pub(crate) bits: usize,
    pub(crate) group_size: usize,
    pub(crate) files: Vec<((u64, u64), Option<PathBuf>)>,
}

/// Canonical key for shared GGUF quantized tensors deduplicated by `(dev, ino)` + offset + device.
#[derive(Clone, Hash, PartialEq, Eq, Debug)]
pub(crate) struct SharedGgufKey {
    pub(crate) file_id: (u64, u64),
    pub(crate) fallback_path: Option<PathBuf>,
    pub(crate) abs_offset: u64,
    pub(crate) dtype: u32,
    pub(crate) dims: Vec<usize>,
    pub(crate) device_key: String,
}

/// Unified runtime statistics across every canonical resident registry in the process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CanonicalResidentStats {
    pub nvfp4_fused: RegistryStats,
    pub nvfp4_stacked: RegistryStats,
    pub fp8_ple: RegistryStats,
    pub afq_ple: RegistryStats,
    pub gguf_tensors: RegistryStats,
}

/// Path-level single-flight gate for `Fp8Table::open_shared` so concurrent callers opening the
/// same files never perform duplicate header scans or mmaps.
pub(crate) fn fp8_ple_open_flight() -> &'static ResidentRegistry<PleFileSetKey, Fp8Table> {
    static REGISTRY: OnceLock<ResidentRegistry<PleFileSetKey, Fp8Table>> = OnceLock::new();
    REGISTRY.get_or_init(ResidentRegistry::new)
}

/// Content-addressed canonical registry for `Fp8Table` (shares 1-file merged & 5-file split layouts).
pub(crate) fn fp8_ple_tables() -> &'static ResidentRegistry<[u8; 32], Fp8Table> {
    static REGISTRY: OnceLock<ResidentRegistry<[u8; 32], Fp8Table>> = OnceLock::new();
    REGISTRY.get_or_init(ResidentRegistry::new)
}

/// Canonical single-flight `Weak<AfqTable>` registry.
pub(crate) fn afq_ple_tables() -> &'static ResidentRegistry<AfqTableKey, AfqTable> {
    static REGISTRY: OnceLock<ResidentRegistry<AfqTableKey, AfqTable>> = OnceLock::new();
    REGISTRY.get_or_init(ResidentRegistry::new)
}

/// Canonical single-flight `Weak<QTensor>` registry for shared GGUF tensors.
pub(crate) fn gguf_tensors() -> &'static ResidentRegistry<SharedGgufKey, QTensor> {
    static REGISTRY: OnceLock<ResidentRegistry<SharedGgufKey, QTensor>> = OnceLock::new();
    REGISTRY.get_or_init(ResidentRegistry::new)
}

/// Snapshot unified statistics across all 5 canonical resident registries.
pub fn canonical_stats() -> CanonicalResidentStats {
    CanonicalResidentStats {
        nvfp4_fused: hanzo_quant::nvfp4::fused_experts_registry_stats(),
        nvfp4_stacked: hanzo_quant::nvfp4::stacked_experts_registry_stats(),
        fp8_ple: fp8_ple_tables().stats(),
        afq_ple: afq_ple_tables().stats(),
        gguf_tensors: gguf_tensors().stats(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    use std::time::Duration;

    /// Proves:
    /// 1. 100 consecutive load -> use -> drop cycles release cleanly with 0 leaked strong refs.
    /// 2. 16 concurrent threads requesting the exact same key execute the loader **exactly once**
    ///    (zero TOCTOU race), all receiving the identical `Arc` pointer, and dropping all 16 drops
    ///    `live_count()` back to `0`.
    #[test]
    fn resident_registry_100_cycle_and_single_flight_test() {
        let reg: Arc<ResidentRegistry<String, Vec<u64>>> = Arc::new(ResidentRegistry::new());
        let drop_counter = Arc::new(AtomicUsize::new(0));

        struct TrackedBuffer {
            _data: Vec<u64>,
            drops: Arc<AtomicUsize>,
        }
        impl Drop for TrackedBuffer {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::SeqCst);
            }
        }

        let tracked_reg: Arc<ResidentRegistry<String, TrackedBuffer>> =
            Arc::new(ResidentRegistry::new());

        // Part 1: 100 load -> use -> drop residency cycles.
        for cycle in 0..100usize {
            let key = format!("zen7-layer-{}", cycle % 8);
            let drops = Arc::clone(&drop_counter);
            let (handle, hit) = tracked_reg
                .get_or_try_init(key.clone(), move || {
                    Ok(TrackedBuffer {
                        _data: vec![cycle as u64; 128],
                        drops,
                    })
                })
                .expect("cycle load must succeed");
            assert!(!hit, "cycle {cycle} must reload after prior drop");
            assert_eq!(tracked_reg.live_count(), 1);

            // Second lookup while live MUST be a hit returning the exact same Arc.
            let (handle2, hit2) = tracked_reg
                .get_or_try_init(key, || unreachable!("live entry must not reload"))
                .expect("live lookup must hit");
            assert!(hit2);
            assert!(Arc::ptr_eq(&handle, &handle2));

            drop(handle2);
            assert_eq!(tracked_reg.live_count(), 1);
            drop(handle);
            assert_eq!(
                tracked_reg.live_count(),
                0,
                "cycle {cycle}: weak registry leaked strong reference"
            );
        }

        assert_eq!(
            drop_counter.load(Ordering::SeqCst),
            100,
            "all 100 allocations must be dropped"
        );
        let tracked_stats = tracked_reg.stats();
        assert_eq!(tracked_stats.misses, 100);
        assert_eq!(tracked_stats.hits, 100);
        assert_eq!(tracked_stats.live_entries, 0);

        // Part 2: 16 concurrent threads racing on the exact same key -> single-flight loader runs 1x.
        let loader_calls = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(16));
        let mut threads = Vec::with_capacity(16);
        for _ in 0..16 {
            let reg = Arc::clone(&reg);
            let calls = Arc::clone(&loader_calls);
            let barrier = Arc::clone(&barrier);
            threads.push(std::thread::spawn(move || {
                barrier.wait();
                reg.get_or_try_init("zen7-shared-ple".to_string(), || {
                    calls.fetch_add(1, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(20));
                    Ok(vec![0x7E77u64; 256])
                })
                .expect("single-flight load must succeed")
            }));
        }

        let results: Vec<(Arc<Vec<u64>>, bool)> =
            threads.into_iter().map(|t| t.join().unwrap()).collect();
        assert_eq!(
            loader_calls.load(Ordering::SeqCst),
            1,
            "16 concurrent callers must execute loader exactly 1 time"
        );
        for (arc, _) in &results {
            assert!(Arc::ptr_eq(arc, &results[0].0));
            assert_eq!(arc.len(), 256);
        }
        assert_eq!(results.iter().filter(|(_, hit)| !*hit).count(), 1);
        assert_eq!(reg.live_count(), 1);
        let st = reg.stats();
        assert_eq!(st.misses, 1);
        assert_eq!(st.inflight_waits + st.hits, 15);
        assert!(
            st.inflight_waits > 0,
            "expected concurrent waiters on inflight condvar"
        );

        drop(results);
        assert_eq!(reg.live_count(), 0);
    }
}
