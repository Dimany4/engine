use serde::Serialize;

use super::{Catalog, ZenError, ZenPin};
use crate::SystemInfo;

/// The most memory one place (RAM or a discrete device) has free now; RAM alone under `--cpu`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Hardware {
    pub memory_budget_bytes: u64,
}

impl Hardware {
    pub fn from_system(info: &SystemInfo, cpu_only: bool) -> Self {
        let device_max = info
            .devices
            .iter()
            .filter(|d| !cpu_only && d.kind != "cpu")
            .filter_map(|d| {
                // Unified memory is the same RAM other processes use, whatever the device reports.
                let unified = d.unified_memory == Some(true);
                d.available_memory_bytes.map(|b| {
                    if unified {
                        b.min(info.memory.available_bytes)
                    } else {
                        b
                    }
                })
            })
            .max()
            .unwrap_or(0);
        Self {
            memory_budget_bytes: info.memory.available_bytes.max(device_max),
        }
    }

    pub fn fits(&self, pin: &ZenPin) -> Result<(), ZenError> {
        if pin.memory_bytes <= self.memory_budget_bytes {
            Ok(())
        } else {
            Err(ZenError::InsufficientMemory {
                id: pin.id.clone(),
                needed: pin.memory_bytes,
                budget: self.memory_budget_bytes,
            })
        }
    }
}

/// The highest-ranked active pin that fits, or an error naming the smallest active pin and the shortfall.
///
/// Candidate and safety-restricted pins are intentionally excluded from automatic hardware
/// selection so unqualified or restricted models never receive default traffic.
pub fn select<'a>(catalog: &'a Catalog, hw: &Hardware) -> Result<&'a ZenPin, ZenError> {
    let active_pins = || {
        catalog
            .pins
            .iter()
            .filter(|p| p.activation.is_auto_selectable())
    };
    if let Some(best) = active_pins().filter(|p| hw.fits(p).is_ok()).max_by(|a, b| {
        a.rank
            .cmp(&b.rank)
            .then(b.memory_bytes.cmp(&a.memory_bytes))
    }) {
        return Ok(best);
    }
    let smallest = active_pins()
        .min_by_key(|p| p.memory_bytes)
        .or_else(|| catalog.pins.iter().min_by_key(|p| p.memory_bytes))
        .expect("a validated catalog has pins");
    Err(ZenError::NoFit {
        smallest: smallest.id.clone(),
        needed: smallest.memory_bytes,
        budget: hw.memory_budget_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BuildInfo, CpuInfo, DeviceInfo, MemoryInfo};

    const GIB: u64 = 1 << 30;

    fn catalog() -> Catalog {
        let pin = |id: &str, rank: u32, gib: u64| {
            serde_json::json!({
                "id": id, "repo": "zenlm/x", "revision": "a".repeat(40), "license": "mit",
                "params": "1B", "rank": rank, "memory_bytes": gib * GIB,
                "weights": {"path": format!("{id}.gguf"), "size": 1, "sha256": "a".repeat(64)},
                "files": []
            })
        };
        Catalog::parse(
            &serde_json::json!({
                "version": 1,
                "pins": [pin("small", 1, 1), pin("mid", 2, 3), pin("large", 3, 6)]
            })
            .to_string(),
        )
        .unwrap()
    }

    fn system(available: u64, devices: Vec<DeviceInfo>) -> SystemInfo {
        SystemInfo {
            os: None,
            kernel: None,
            cpu: CpuInfo {
                brand: None,
                logical_cores: 1,
                physical_cores: None,
                avx: false,
                avx2: false,
                avx512: false,
                fma: false,
            },
            memory: MemoryInfo {
                total_bytes: available,
                available_bytes: available,
            },
            devices,
            build: BuildInfo {
                cuda: false,
                metal: false,
                cudnn: false,
                flash_attn: false,
                flash_attn_v3: false,
                accelerate: false,
                mkl: false,
                git_revision: String::new(),
            },
            hf_cache_path: None,
        }
    }

    fn gpu(available: u64) -> DeviceInfo {
        DeviceInfo {
            kind: "cuda".into(),
            ordinal: Some(0),
            name: None,
            total_memory_bytes: Some(available),
            available_memory_bytes: Some(available),
            compute_capability: None,
            flash_attn_compatible: None,
            flash_attn_v3_compatible: None,
            unified_memory: None,
        }
    }

    fn pick(available: u64, devices: Vec<DeviceInfo>) -> Result<String, ZenError> {
        let catalog = catalog();
        let hw = Hardware::from_system(&system(available, devices), false);
        select(&catalog, &hw).map(|p| p.id.clone())
    }

    #[test]
    fn picks_the_best_pin_that_fits() {
        assert_eq!(pick(8 * GIB, vec![]).unwrap(), "large");
        assert_eq!(pick(4 * GIB, vec![]).unwrap(), "mid");
        assert_eq!(pick(GIB, vec![]).unwrap(), "small");
    }

    #[test]
    fn a_device_with_more_free_memory_raises_the_budget() {
        assert_eq!(pick(2 * GIB, vec![gpu(7 * GIB)]).unwrap(), "large");
    }

    #[test]
    fn unified_memory_counts_no_more_than_free_ram() {
        let metal = DeviceInfo {
            kind: "metal".into(),
            unified_memory: Some(true),
            ..gpu(6 * GIB)
        };
        assert_eq!(pick(2 * GIB, vec![metal]).unwrap(), "small");
    }

    #[test]
    fn cpu_only_ignores_device_memory() {
        let hw = Hardware::from_system(&system(2 * GIB, vec![gpu(7 * GIB)]), true);
        assert_eq!(select(&catalog(), &hw).unwrap().id, "small");
    }

    #[test]
    fn too_little_memory_is_an_error_naming_the_shortfall() {
        let err = pick(GIB / 2, vec![]).unwrap_err();
        match err {
            ZenError::NoFit {
                smallest,
                needed,
                budget,
            } => {
                assert_eq!(smallest, "small");
                assert_eq!(needed, GIB);
                assert_eq!(budget, GIB / 2);
            }
            other => panic!("{other}"),
        }
    }

    #[test]
    fn candidate_and_restricted_pins_are_skipped_by_auto_select() {
        let make_pin = |id: &str, rank: u32, activation: &str| {
            serde_json::json!({
                "id": id,
                "canonical_model": "zen7",
                "format": "gguf",
                "activation": activation,
                "repo": "zenlm/x",
                "revision": "a".repeat(40),
                "license": "mit",
                "params": "35B",
                "rank": rank,
                "memory_bytes": 2 * GIB,
                "weights": {"path": format!("{id}.gguf"), "size": 1, "sha256": "a".repeat(64)},
                "files": []
            })
        };
        let cat = Catalog::parse(
            &serde_json::json!({
                "version": 1,
                "pins": [
                    make_pin("zen7-active", 1, "active"),
                    make_pin("zen7-mini-pq2", 5, "candidate"),
                    make_pin("zen7-cyber-nvfp4", 9, "restricted")
                ]
            })
            .to_string(),
        )
        .unwrap();
        let hw = Hardware::from_system(&system(64 * GIB, vec![]), false);
        let picked = select(&cat, &hw).unwrap();
        assert_eq!(picked.id, "zen7-active");
        assert_eq!(picked.canonical_id(), "zen7");
    }
}
