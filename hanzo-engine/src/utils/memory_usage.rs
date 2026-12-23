use hanzo_ml::{Device, Result};
use sysinfo::System;
#[cfg(feature = "metal")]
use tracing::warn;

#[cfg(feature = "metal")]
const SIZE_IN_MB: usize = 1024 * 1024;

#[derive(Debug, Clone, Copy)]
pub enum DeviceMemory {
    Discrete { total: usize, free: usize },
    Unified { budget: usize, allocated: usize },
}

impl DeviceMemory {
    pub fn total(&self) -> usize {
        match *self {
            Self::Discrete { total, .. } => total,
            Self::Unified { budget, .. } => budget,
        }
    }

    pub fn available(&self) -> usize {
        match *self {
            Self::Discrete { free, .. } => free,
            Self::Unified { budget, allocated } => budget.saturating_sub(allocated),
        }
    }

    pub fn is_unified(&self) -> bool {
        matches!(self, Self::Unified { .. })
    }
}

/// `(total, available)` system RAM in bytes via a memory-only `sysinfo` refresh.
/// `System::new_all()` also scans every process/CPU (~110ms on GB10); we only need memory.
#[cfg(any(feature = "cuda", feature = "rocm", feature = "vulkan", feature = "wgpu", test))]
fn system_memory_bytes() -> Result<(usize, usize)> {
    use sysinfo::{MemoryRefreshKind, RefreshKind};
    let sys = System::new_with_specifics(
        RefreshKind::nothing().with_memory(MemoryRefreshKind::nothing().with_ram()),
    );
    Ok((
        usize::try_from(sys.total_memory())?,
        usize::try_from(sys.available_memory())?,
    ))
}

/// Linux DRM/AMDGPU sysfs memory counters (`mem_info_{vram,gtt}_{total,used}`).
#[cfg(any(feature = "rocm", feature = "vulkan", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DrmGpuMemory {
    pub vram_total: usize,
    pub vram_used: usize,
    pub gtt_total: usize,
    pub gtt_used: usize,
}

#[cfg(any(feature = "rocm", feature = "vulkan", test))]
impl DrmGpuMemory {
    pub(crate) fn total_pool(&self) -> usize {
        self.vram_total.saturating_add(self.gtt_total)
    }

    pub(crate) fn total_used(&self) -> usize {
        self.vram_used.saturating_add(self.gtt_used)
    }

    pub(crate) fn total_free(&self) -> usize {
        self.vram_total
            .saturating_sub(self.vram_used)
            .saturating_add(self.gtt_total.saturating_sub(self.gtt_used))
    }
}

/// Reads Linux `/sys/class/drm/card*/device/mem_info_{vram,gtt}_{total,used}` for the first DRM
/// render card exposing AMDGPU/TTM memory counters (e.g. Strix Halo `gfx1151` where BIOS carves
/// 1 GiB VRAM and exposes ~122 GiB GTT).
#[cfg(all(target_os = "linux", any(feature = "rocm", feature = "vulkan")))]
pub(crate) fn read_linux_drm_gpu_memory() -> Option<DrmGpuMemory> {
    let mut cards: Vec<_> = std::fs::read_dir("/sys/class/drm")
        .ok()?
        .flatten()
        .filter(|e| {
            let name = e.file_name();
            let s = name.to_string_lossy();
            s.starts_with("card") && !s.contains('-')
        })
        .collect();
    cards.sort_by_key(|e| e.file_name());
    let read_u64 = |dir: &std::path::Path, file: &str| -> Option<usize> {
        std::fs::read_to_string(dir.join(file))
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()
            .and_then(|v| usize::try_from(v).ok())
    };
    for card in cards {
        let dev = card.path().join("device");
        let Some(gtt_total) = read_u64(&dev, "mem_info_gtt_total") else {
            continue;
        };
        let Some(gtt_used) = read_u64(&dev, "mem_info_gtt_used") else {
            continue;
        };
        let vram_total = read_u64(&dev, "mem_info_vram_total").unwrap_or(0);
        let vram_used = read_u64(&dev, "mem_info_vram_used").unwrap_or(0);
        if gtt_total > 0 || vram_total > 0 {
            return Some(DrmGpuMemory {
                vram_total,
                vram_used,
                gtt_total,
                gtt_used,
            });
        }
    }
    None
}

/// Computes the unified-memory budget & availability for a ROCm/Vulkan APU (e.g. Strix Halo
/// `gfx1151` with 1 GiB carved VRAM + 122 GiB GTT, or Intel Xe2 iGPU).
///
/// Enforces BOTH:
/// 1. Physical RAM ceiling (`sys_total * fraction`, `sys_avail * fraction`) so `earlyoom` / OS
///    services are never starved under `c=10` multi-user load; and
/// 2. Kernel TTM GTT+VRAM ceiling when DRM sysfs counters are available (e.g. stock kernels where
///    `amdttm.pages_limit` caps GTT at 50% of RAM, or when live GTT usage is high), preventing
///    AMDGPU VM faults / `hipErrorOutOfMemory`.
#[cfg(any(feature = "rocm", feature = "vulkan", test))]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub(crate) fn unified_apu_device_memory(
    drm: Option<DrmGpuMemory>,
    sys_total: usize,
    sys_avail: usize,
    fraction: f64,
) -> DeviceMemory {
    let pool_total = match drm {
        Some(d) if d.total_pool() > 0 => sys_total.min(d.total_pool()),
        _ => sys_total,
    };
    let budget = (pool_total as f64 * fraction) as usize;
    let sys_free = (sys_avail as f64 * fraction) as usize;
    let free = match drm {
        Some(d) if d.total_pool() > 0 => {
            // Bound by both remaining budget above live GTT+VRAM usage and raw hardware free GTT+VRAM.
            let budget_headroom = budget.saturating_sub(d.total_used());
            let hw_headroom = (d.total_free() as f64 * fraction) as usize;
            sys_free.min(budget_headroom).min(hw_headroom)
        }
        _ => sys_free,
    };
    DeviceMemory::Unified {
        budget,
        allocated: budget.saturating_sub(free),
    }
}

pub struct MemoryUsage;

/// macOS total physical RAM via the `hw.memsize` sysctl. Used as a fallback when
/// sysinfo reports 0 on macOS 26 (see `MemoryUsage::query` `Device::Cpu` arm).
#[cfg(target_os = "macos")]
fn macos_total_memory() -> Option<usize> {
    let out = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    String::from_utf8(out.stdout)
        .ok()?
        .trim()
        .parse::<usize>()
        .ok()
}

impl MemoryUsage {
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn query(&self, device: &Device) -> Result<DeviceMemory> {
        match device {
            Device::Cpu => {
                let sys = System::new_all();
                #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
                let mut total = usize::try_from(sys.total_memory())?;
                #[cfg_attr(not(target_os = "macos"), allow(unused_mut))]
                let mut free = usize::try_from(sys.available_memory())?;
                // sysinfo 0.36 reports 0 for system RAM on macOS 26 (the mach
                // host_statistics path it uses returns nothing there), which makes
                // auto device mapping think nothing fits. `total` and `available`
                // can each independently read 0, so patch them separately: total
                // from the `hw.memsize` sysctl (always works), and available as
                // ~90% of total (a safe device-fit budget on a 64GB box).
                #[cfg(target_os = "macos")]
                {
                    if total == 0 {
                        total = macos_total_memory().unwrap_or(0);
                    }
                    if free == 0 {
                        free = total - total / 10;
                    }
                }
                Ok(DeviceMemory::Discrete { total, free })
            }
            #[cfg(feature = "vulkan")]
            Device::Vulkan(_) => {
                // Distinguish discrete Vulkan GPUs (e.g. Intel Arc B580 12GB, Arc Pro B50 16GB,
                // Arc Pro B60 24GB) from unified-memory iGPUs/APUs (Core Ultra Xe2/Xe3, AMD 8060S).
                if let Some(info) = crate::vulkan::device_info::vulkan_device_info(device) {
                    if !info.is_unified_memory() && info.device_local_bytes > 0 {
                        let total = usize::try_from(info.device_local_bytes).unwrap_or(usize::MAX);
                        let free = info
                            .available_memory_bytes
                            .and_then(|b| usize::try_from(b).ok())
                            .map(|b| b.min(total))
                            .unwrap_or(total);
                        return Ok(DeviceMemory::Discrete { total, free });
                    }
                    // Integrated/unified Vulkan GPU: share host RAM with OS/CPU using the same
                    // unified-pool budget fraction, bounded by both driver DEVICE_LOCAL aperture
                    // and live Linux DRM GTT+VRAM headroom when available.
                    let (total_bytes, avail_bytes) = system_memory_bytes()?;
                    let fraction = igpu_memory_fraction();
                    #[cfg(target_os = "linux")]
                    let drm = read_linux_drm_gpu_memory();
                    #[cfg(not(target_os = "linux"))]
                    let drm = None;
                    let DeviceMemory::Unified {
                        mut budget,
                        allocated,
                    } = unified_apu_device_memory(drm, total_bytes, avail_bytes, fraction)
                    else {
                        unreachable!()
                    };
                    let mut free = budget.saturating_sub(allocated);
                    if info.device_local_bytes > 0 {
                        let vk_cap = usize::try_from(info.device_local_bytes).unwrap_or(usize::MAX);
                        budget = budget.min(vk_cap);
                        if let Some(vk_avail) = info
                            .available_memory_bytes
                            .and_then(|b| usize::try_from(b).ok())
                        {
                            free = free.min(vk_avail);
                        }
                        free = free.min(budget);
                    }
                    return Ok(DeviceMemory::Unified {
                        budget,
                        allocated: budget.saturating_sub(free),
                    });
                }
                // Fallback when physical-device probe is unavailable: assume unified APU pool
                // bounded by IGPU_MEMORY_FRACTION and live DRM GTT+VRAM ceiling.
                let (total_bytes, avail_bytes) = system_memory_bytes()?;
                let fraction = igpu_memory_fraction();
                #[cfg(target_os = "linux")]
                let drm = read_linux_drm_gpu_memory();
                #[cfg(not(target_os = "linux"))]
                let drm = None;
                Ok(unified_apu_device_memory(
                    drm,
                    total_bytes,
                    avail_bytes,
                    fraction,
                ))
            }
            #[cfg(feature = "wgpu")]
            Device::Wgpu(dev) => {
                let (total_bytes, avail_bytes) = system_memory_bytes()?;
                if dev.is_integrated() {
                    let fraction = igpu_memory_fraction();
                    let budget = (total_bytes as f64 * fraction) as usize;
                    let free = (avail_bytes as f64 * fraction) as usize;
                    Ok(DeviceMemory::Unified {
                        budget,
                        allocated: budget.saturating_sub(free),
                    })
                } else {
                    Ok(DeviceMemory::Discrete {
                        total: total_bytes,
                        free: avail_bytes,
                    })
                }
            }
            #[cfg(feature = "rocm")]
            Device::Rocm(dev) => {
                // Distinguish discrete Instinct HBM cards (MI210/MI250X/MI300X/MI325X/MI350X/MI355X)
                // and discrete Radeon GPUs from unified-memory APUs (MI300A, Strix Halo gfx1151).
                let info = crate::rocm::device_info::rocm_device_info(device);
                let is_unified = info
                    .as_ref()
                    .map(|i| i.is_unified_memory())
                    .unwrap_or_else(|| dev.is_integrated());
                if is_unified {
                    // Unified APU (MI300A, Strix Halo gfx1151): bound by IGPU_MEMORY_FRACTION
                    // and live DRM GTT+VRAM headroom so concurrent users cannot exhaust TTM GTT.
                    let (total_bytes, avail_bytes) = system_memory_bytes()?;
                    let fraction = igpu_memory_fraction();
                    #[cfg(target_os = "linux")]
                    let drm = read_linux_drm_gpu_memory();
                    #[cfg(not(target_os = "linux"))]
                    let drm = None;
                    Ok(unified_apu_device_memory(
                        drm,
                        total_bytes,
                        avail_bytes,
                        fraction,
                    ))
                } else {
                    use hanzo_ml::rocm_backend::rocm_rs::hip::bindings as hip;
                    let mut free: usize = 0;
                    let mut total: usize = 0;
                    let rc = unsafe { hip::hipMemGetInfo(&mut free, &mut total) };
                    if rc == hip::hipError_t_hipSuccess && total > 0 {
                        Ok(DeviceMemory::Discrete { total, free })
                    } else if let Some(ref i) = info {
                        if i.vram_bytes > 0 {
                            let total = usize::try_from(i.vram_bytes).unwrap_or(usize::MAX);
                            let free = i
                                .available_vram_bytes
                                .and_then(|b| usize::try_from(b).ok())
                                .map(|b| b.min(total))
                                .unwrap_or(total);
                            return Ok(DeviceMemory::Discrete { total, free });
                        }
                        let (total_bytes, avail_bytes) = system_memory_bytes()?;
                        Ok(DeviceMemory::Discrete {
                            total: total_bytes,
                            free: avail_bytes,
                        })
                    } else {
                        #[cfg(target_os = "linux")]
                        if let Some(drm) = read_linux_drm_gpu_memory() {
                            if drm.vram_total > 0 {
                                return Ok(DeviceMemory::Discrete {
                                    total: drm.vram_total,
                                    free: drm.vram_total.saturating_sub(drm.vram_used),
                                });
                            }
                        }
                        let (total_bytes, avail_bytes) = system_memory_bytes()?;
                        Ok(DeviceMemory::Discrete {
                            total: total_bytes,
                            free: avail_bytes,
                        })
                    }
                }
            }
            #[cfg(feature = "cuda")]
            Device::Cuda(dev) => {
                if super::normal::is_integrated_gpu(device) {
                    let (total_bytes, avail_bytes) = system_memory_bytes()?;
                    let fraction = igpu_memory_fraction();
                    let budget = (total_bytes as f64 * fraction) as usize;
                    let free = (avail_bytes as f64 * fraction) as usize;
                    Ok(DeviceMemory::Unified {
                        budget,
                        allocated: budget.saturating_sub(free),
                    })
                } else {
                    use hanzo_ml::cuda::cudarc::driver::result;
                    use hanzo_ml::cuda_backend::WrapErr;

                    dev.cuda_stream().context().bind_to_thread().w()?;
                    let (free, total) = result::mem_get_info().w()?;
                    Ok(DeviceMemory::Discrete { total, free })
                }
            }
            #[cfg(not(feature = "cuda"))]
            Device::Cuda(_) => {
                hanzo_ml::bail!("Cannot query memory for CUDA device")
            }
            #[cfg(feature = "metal")]
            Device::Metal(dev) => {
                let sysctl_floor = metal_sysctl_floor_bytes()?;
                let device_max = dev.device().recommended_max_working_set_size();
                let budget = sysctl_floor.max(device_max);
                let allocated = dev.current_allocated_size();

                // recommendedMaxWorkingSetSize is dynamic and can underreport on small/pressured Apple Silicon.
                // Dividing by 2 here is a heuristic to indicate that we are now below an expected value.
                // See: https://github.com/hanzoai/engine/issues/2127
                if device_max < sysctl_floor / 2 {
                    warn!(
                        "Metal recommendedMaxWorkingSetSize ({} MB) is much smaller than the system-RAM floor ({} MB); currentAllocatedSize = {} MB. Using the floor.",
                        device_max / SIZE_IN_MB,
                        sysctl_floor / SIZE_IN_MB,
                        allocated / SIZE_IN_MB,
                    );
                }

                Ok(DeviceMemory::Unified { budget, allocated })
            }
            #[cfg(not(feature = "metal"))]
            Device::Metal(_) => {
                hanzo_ml::bail!("Cannot query memory for Metal device")
            }
        }
    }
}

#[cfg(any(feature = "cuda", feature = "rocm", feature = "vulkan", feature = "wgpu", test))]
fn igpu_memory_fraction() -> f64 {
    // Fraction of the unified pool the GPU may use on an integrated/UMA device
    // (NVIDIA GB10/DGX Spark, Apple Silicon, Strix Halo). On true unified memory
    // the weights + KV + activations all share one pool, so a higher fraction is
    // safe and necessary to fit large (e.g. DeepSeek-V4 86GB) models on a 121GB
    // box. Override with `IGPU_MEMORY_FRACTION` (e.g. 0.95 on a freed box, lower
    // if co-resident services need the headroom).
    std::env::var("IGPU_MEMORY_FRACTION")
        .ok()
        .and_then(|s| s.parse::<f64>().ok())
        .and_then(|f| {
            if (0.0..=1.0).contains(&f) {
                Some(f)
            } else {
                None
            }
        })
        .unwrap_or(0.85)
}

#[cfg(feature = "metal")]
fn metal_sysctl_floor_bytes() -> Result<usize> {
    let sys = System::new_all();
    let system_ram_mb = usize::try_from(sys.total_memory())? / SIZE_IN_MB;

    let sysctl_mb = std::process::Command::new("sysctl")
        .arg("-n")
        .arg("iogpu.wired_limit_mb")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .and_then(|s| s.trim().parse::<usize>().ok());

    let default_cap_mb = match system_ram_mb {
        x if x <= 36 * 1024 => (system_ram_mb * 2) / 3,
        x if x > 36 * 1024 => (system_ram_mb * 3) / 4,
        x => {
            return Err(hanzo_ml::Error::Msg(format!(
                "Invalid system ram mb value {x}."
            )))
        }
    };

    let floor_mb = match sysctl_mb {
        Some(0) | None => default_cap_mb,
        Some(x) => x,
    };
    Ok(floor_mb * SIZE_IN_MB)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: usize = 1024 * 1024 * 1024;

    #[test]
    fn strix_halo_apu_reports_unified_with_gtt_and_fraction_headroom() {
        // Real evo (gfx1151 Strix Halo) snapshot: 1 GiB carved VRAM + 122.2 GiB GTT,
        // 40 GiB GTT used, 49.3 GiB MemAvailable.
        let drm = DrmGpuMemory {
            vram_total: GIB,
            vram_used: 731 * 1024 * 1024,
            gtt_total: 122 * GIB,
            gtt_used: 40 * GIB,
        };
        let mem = unified_apu_device_memory(Some(drm), 122 * GIB, 49 * GIB, 0.85);
        assert!(mem.is_unified());
        // Budget is 85% of min(122 GiB, 123 GiB) = ~103.7 GiB.
        assert_eq!(mem.total(), (122.0 * GIB as f64 * 0.85) as usize);
        // Available is bounded by min(49*0.85, 103.7-40.71, 82.29*0.85) = ~41.65 GiB.
        assert_eq!(mem.available(), (49.0 * GIB as f64 * 0.85) as usize);
    }

    #[test]
    fn stock_linux_kernel_half_ram_gtt_cap_bounds_budget_and_prevents_faults() {
        // Default Linux kernel without amdttm.pages_limit: 128 GiB RAM, 1 GiB VRAM, 64 GiB GTT.
        let drm = DrmGpuMemory {
            vram_total: GIB,
            vram_used: GIB / 2,
            gtt_total: 64 * GIB,
            gtt_used: 48 * GIB,
        };
        let mem = unified_apu_device_memory(Some(drm), 128 * GIB, 75 * GIB, 0.85);
        assert!(mem.is_unified());
        // Pool capped at 65 GiB (not 128 GiB!), budget = 55.25 GiB.
        let expected_budget = (65.0 * GIB as f64 * 0.85) as usize;
        assert_eq!(mem.total(), expected_budget);
        // Remaining budget above 48.5 GiB used is only ~6.75 GiB (far less than 75*0.85 GiB RAM!).
        let expected_free = expected_budget - (48 * GIB + GIB / 2);
        assert_eq!(mem.available(), expected_free);
    }

    #[test]
    fn vulkan_apu_without_drm_sysfs_applies_igpu_fraction() {
        let mem = unified_apu_device_memory(None, 64 * GIB, 40 * GIB, 0.85);
        assert!(mem.is_unified());
        assert_eq!(mem.total(), (64.0 * GIB as f64 * 0.85) as usize);
        assert_eq!(mem.available(), (40.0 * GIB as f64 * 0.85) as usize);
    }
}
