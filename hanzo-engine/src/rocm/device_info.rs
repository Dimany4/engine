//! AMD ROCm / Instinct physical-device identity, HBM/VRAM vs unified-APU classification,
//! Linux KFD topology / `rocm-smi` / HIP runtime introspection, and startup banner formatting.
//!
//! Mirrors [`crate::utils::normal::CudaDeviceSelectionInfo`] and
//! [`crate::vulkan::device_info::VulkanDeviceInfo`] with first-class support for:
//! - AMD Instinct `CDNA4` (`gfx950`: MI350X, MI355X) — discrete HBM3E, Wave64, FP8 + MXFP4 MFMA ready
//! - AMD Instinct `CDNA3` (`gfx942`: MI300X, MI325X discrete HBM3/3E; MI300A unified APU) — Wave64, FP8 MFMA ready
//! - AMD Instinct `CDNA2` (`gfx90a`: MI210, MI250, MI250X) — discrete HBM2e, Wave64, BF16 MFMA
//! - AMD Radeon `RDNA4` (`gfx1200`/`gfx1201`: RX 9070 / RX 9070 XT) — discrete GDDR6, Wave32, FP8 WMMA ready
//! - AMD Ryzen AI `RDNA3.5` (`gfx1150`/`gfx1151`: Strix Point / Strix Halo Radeon 8060S) — unified APU, Wave32
//! - AMD Radeon `RDNA3` (`gfx1100`–`gfx1103`: RX 7900 XTX/XT, W7900) — discrete GDDR6, Wave32

use std::collections::HashMap;

use hanzo_ml::Device;
use hanzo_quant::log::once_log_info;
use hanzo_quant::rocm_dispatch::{
    classify_rocm_is_unified_apu, kfd_gfx_target_version_to_name, strip_gcn_target_features,
    RocmArch, RocmGpuCaps,
};
use serde::{Deserialize, Serialize};

/// GiB in bytes.
const GIB: u64 = 1024 * 1024 * 1024;
/// MiB in bytes.
const MIB: u64 = 1024 * 1024;

/// Parsed Linux KFD topology GPU node from `/sys/class/kfd/kfd/topology/nodes/<N>/properties`
/// and `/sys/class/kfd/kfd/topology/nodes/<N>/mem_banks/*/properties`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KfdNodeInfo {
    pub simd_count: u32,
    pub compute_units: u32,
    pub wave_front_size: u32,
    pub gfx_target_version: u32,
    pub gcn_arch_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub domain: u32,
    pub location_id: u32,
    pub pci_bus_id: Option<String>,
    pub local_mem_size: u64,
    pub fb_mem_bank_bytes: u64,
    pub vram_bytes: u64,
    pub drm_render_minor: i32,
}

/// Parsed GPU entry from `rocm-smi --showproductname --showmeminfo vram`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RocmSmiEntry {
    pub gpu_index: usize,
    pub product_name: Option<String>,
    pub vram_total_bytes: Option<u64>,
    pub vram_used_bytes: Option<u64>,
}

/// Runtime identity and hardware capabilities of a selected AMD ROCm GPU.
///
/// Explicitly distinguishes hardware capability readiness flags (`fp8_mfma_ready`,
/// `mxfp4_mfma_ready`, `bf16_mfma_ready`) from compiled HIP kernel availability
/// (`hanzo_quant::rocm_dispatch::RocmCompiledKernels`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RocmDeviceInfo {
    pub ordinal: usize,
    pub name: String,
    pub gcn_arch_name: String,
    pub arch: RocmArch,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pci_bus_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_id: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compute_units: Option<u32>,
    /// Native wavefront width (`64` on CDNA2/3/4, `32` on RDNA3/3.5/4).
    pub wavefront_size: u32,
    /// Total HBM / VRAM / unified aperture capacity in bytes.
    pub vram_bytes: u64,
    /// Live available memory bytes reported by `hipMemGetInfo` / `rocm-smi`, if available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub available_vram_bytes: Option<u64>,
    /// `true` for unified-memory APUs (`MI300A`, `Strix Halo` `gfx1150`/`gfx1151`);
    /// `false` for discrete HBM Instinct (`MI210`/`MI250X`/`MI300X`/`MI325X`/`MI350X`/`MI355X`)
    /// and discrete Radeon cards.
    pub is_unified_apu: bool,
    /// Hardware readiness for native FP8 matrix instructions (CDNA3 `gfx942`, CDNA4 `gfx950`, RDNA4 `gfx120x`).
    pub fp8_mfma_ready: bool,
    /// Hardware readiness for native MXFP4 matrix instructions (CDNA4 `gfx950`).
    pub mxfp4_mfma_ready: bool,
    /// Hardware readiness for native BF16 MFMA instructions (CDNA2/3/4).
    pub bf16_mfma_ready: bool,
}

/// Format a Linux KFD `(domain, location_id)` pair into canonical PCI BDF (`DDDD:BB:DD.F`).
fn format_kfd_pci_bus_id(domain: u32, location_id: u32) -> Option<String> {
    if location_id == 0 {
        return None;
    }
    let bus = (location_id >> 8) & 0xff;
    let dev = (location_id >> 3) & 0x1f;
    let func = location_id & 0x7;
    Some(format!("{domain:04x}:{bus:02x}:{dev:02x}.{func}"))
}

/// Parse a single Linux KFD topology node's `properties` file and optional `mem_banks/*/properties`
/// contents. Returns `None` for CPU-only KFD nodes (`simd_count == 0`).
pub fn parse_kfd_topology(properties_text: &str, mem_banks: &[&str]) -> Option<KfdNodeInfo> {
    let mut kv: HashMap<&str, u64> = HashMap::new();
    for line in properties_text.lines() {
        let mut parts = line.split_whitespace();
        if let (Some(k), Some(v)) = (parts.next(), parts.next()) {
            if let Ok(parsed) = v.parse::<u64>() {
                kv.insert(k, parsed);
            }
        }
    }

    let simd_count = *kv.get("simd_count").unwrap_or(&0) as u32;
    if simd_count == 0 {
        // CPU-only NUMA node in KFD topology.
        return None;
    }

    let gfx_target_version = *kv.get("gfx_target_version").unwrap_or(&0) as u32;
    let gcn_arch_name = kfd_gfx_target_version_to_name(gfx_target_version)?;
    let wave_front_size = *kv.get("wave_front_size").unwrap_or(&0) as u32;
    let simd_per_cu = (*kv.get("simd_per_cu").unwrap_or(&0) as u32).max(1);
    let compute_units = if kv.contains_key("simd_per_cu") {
        simd_count / simd_per_cu
    } else {
        let arrays = *kv.get("array_count").unwrap_or(&0) as u32;
        let cu_per_array = *kv.get("cu_per_simd_array").unwrap_or(&0) as u32;
        arrays.saturating_mul(cu_per_array)
    };
    let vendor_id = *kv.get("vendor_id").unwrap_or(&0) as u32;
    let device_id = *kv.get("device_id").unwrap_or(&0) as u32;
    let domain = *kv.get("domain").unwrap_or(&0) as u32;
    let location_id = *kv.get("location_id").unwrap_or(&0) as u32;
    let local_mem_size = *kv.get("local_mem_size").unwrap_or(&0);
    let drm_render_minor = *kv.get("drm_render_minor").unwrap_or(&0) as i32;

    // KFD heap_type: 1 = HSA_KFD_MEM_HEAP_TYPE_FB_PUBLIC, 2 = HSA_KFD_MEM_HEAP_TYPE_FB_PRIVATE.
    let mut fb_mem_bank_bytes = 0u64;
    for bank in mem_banks {
        let mut heap_type: Option<u64> = None;
        let mut size_in_bytes: Option<u64> = None;
        for line in bank.lines() {
            let mut parts = line.split_whitespace();
            match (parts.next(), parts.next()) {
                (Some("heap_type"), Some(v)) => heap_type = v.parse::<u64>().ok(),
                (Some("size_in_bytes"), Some(v)) => size_in_bytes = v.parse::<u64>().ok(),
                _ => {}
            }
        }
        if matches!(heap_type, Some(1 | 2)) {
            fb_mem_bank_bytes = fb_mem_bank_bytes.saturating_add(size_in_bytes.unwrap_or(0));
        }
    }

    let vram_bytes = if local_mem_size > 0 {
        local_mem_size
    } else {
        fb_mem_bank_bytes
    };

    Some(KfdNodeInfo {
        simd_count,
        compute_units,
        wave_front_size,
        gfx_target_version,
        gcn_arch_name,
        vendor_id,
        device_id,
        domain,
        location_id,
        pci_bus_id: format_kfd_pci_bus_id(domain, location_id),
        local_mem_size,
        fb_mem_bank_bytes,
        vram_bytes,
        drm_render_minor,
    })
}

/// Parse `rocm-smi --showproductname --showmeminfo vram` text output into per-GPU entries.
pub fn parse_rocm_smi_output(stdout: &str) -> Vec<RocmSmiEntry> {
    let mut map: HashMap<usize, RocmSmiEntry> = HashMap::new();
    for line in stdout.lines() {
        let trimmed = line.trim();
        let Some(rest) = trimmed.strip_prefix("GPU[") else {
            continue;
        };
        let Some((idx_str, after_bracket)) = rest.split_once(']') else {
            continue;
        };
        let Ok(gpu_index) = idx_str.trim().parse::<usize>() else {
            continue;
        };
        let Some((_, field_and_val)) = after_bracket.split_once(':') else {
            continue;
        };
        let Some((field, raw_val)) = field_and_val.split_once(':') else {
            continue;
        };
        let field = field.trim();
        let val = raw_val.trim();
        let entry = map.entry(gpu_index).or_insert_with(|| RocmSmiEntry {
            gpu_index,
            ..Default::default()
        });
        match field {
            "Card Series" | "Card series" if !val.is_empty() && !val.starts_with("0x") => {
                entry.product_name = Some(val.to_string());
            }
            "Card Model" | "Card model"
                if entry.product_name.is_none() && !val.is_empty() && !val.starts_with("0x") =>
            {
                entry.product_name = Some(val.to_string());
            }
            "VRAM Total Memory (B)" => {
                if let Ok(b) = val.parse::<u64>() {
                    entry.vram_total_bytes = Some(b);
                }
            }
            "VRAM Total Used Memory (B)" => {
                if let Ok(b) = val.parse::<u64>() {
                    entry.vram_used_bytes = Some(b);
                }
            }
            _ => {}
        }
    }
    let mut out: Vec<RocmSmiEntry> = map.into_values().collect();
    out.sort_by_key(|e| e.gpu_index);
    out
}

/// Infer a clean AMD GPU product name from PCI device ID, architecture, and VRAM when the OS/KFD
/// name is empty or a generic placeholder like `"ip discovery"`.
fn infer_rocm_device_name(
    raw_name: &str,
    arch: &RocmArch,
    device_id: Option<u32>,
    vram_bytes: u64,
    hip_integrated: Option<bool>,
) -> String {
    let trimmed = raw_name.trim();
    let is_placeholder = trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("ip discovery")
        || trimmed.eq_ignore_ascii_case("unknown")
        || trimmed.starts_with("0x");
    if !is_placeholder {
        return trimmed.to_string();
    }

    if let Some(did) = device_id {
        let by_id = match did {
            0x75a0 | 0x75b0 => Some("AMD Instinct MI355X"),
            0x75a3 | 0x75b3 => Some("AMD Instinct MI350X"),
            0x74a5 | 0x74b5 => Some("AMD Instinct MI325X"),
            0x74a1 | 0x74b1 | 0x74a9 | 0x74bd => Some("AMD Instinct MI300X"),
            0x74a0 | 0x74b0 => Some("AMD Instinct MI300A"),
            0x7408 => Some("AMD Instinct MI250X"),
            0x740c => Some("AMD Instinct MI250"),
            0x740f => Some("AMD Instinct MI210"),
            0x1586 => Some("AMD Radeon 8060S Graphics"),
            0x7550 => Some("AMD Radeon RX 9070 XT"),
            0x744c => Some("AMD Radeon RX 7900 XTX"),
            _ => None,
        };
        if let Some(name) = by_id {
            return name.to_string();
        }
    }

    match arch {
        RocmArch::Cdna4 => {
            if vram_bytes >= 256 * GIB {
                "AMD Instinct MI355X".to_string()
            } else {
                "AMD Instinct CDNA4".to_string()
            }
        }
        RocmArch::Cdna3 => {
            if hip_integrated == Some(true) {
                "AMD Instinct MI300A".to_string()
            } else if vram_bytes >= 220 * GIB {
                "AMD Instinct MI325X".to_string()
            } else {
                "AMD Instinct MI300X".to_string()
            }
        }
        RocmArch::Cdna2 => "AMD Instinct CDNA2".to_string(),
        RocmArch::Rdna4 => "AMD Radeon RDNA4".to_string(),
        RocmArch::Rdna35 => "AMD Radeon Strix Halo".to_string(),
        RocmArch::Rdna3 => "AMD Radeon RDNA3".to_string(),
        RocmArch::Other(ref s) if !s.is_empty() => format!("AMD ROCm ({s})"),
        RocmArch::Other(_) => "AMD ROCm GPU".to_string(),
    }
}

/// Pure deterministic classifier turning raw HIP / KFD / `rocm-smi` attributes into a
/// [`RocmDeviceInfo`] with accurate unified-APU vs discrete-HBM classification and hardware
/// MFMA readiness flags.
#[allow(clippy::too_many_arguments)]
pub fn classify_rocm_device(
    ordinal: usize,
    raw_name: &str,
    gcn_arch_name: &str,
    vram_bytes: u64,
    available_vram_bytes: Option<u64>,
    wavefront_size: Option<u32>,
    hip_integrated: Option<bool>,
    device_id: Option<u32>,
    compute_units: Option<u32>,
    pci_bus_id: Option<String>,
) -> RocmDeviceInfo {
    let base = strip_gcn_target_features(gcn_arch_name);
    let arch = RocmArch::from_gcn_arch_name(&base);
    let name = infer_rocm_device_name(raw_name, &arch, device_id, vram_bytes, hip_integrated);
    let is_unified_apu = classify_rocm_is_unified_apu(&arch, &base, &name, hip_integrated);
    let wave = match wavefront_size {
        Some(32 | 64) => wavefront_size.unwrap(),
        _ => arch.wavefront_size(),
    };
    let clean_gcn = if gcn_arch_name.trim().is_empty() {
        arch.canonical_gfx_target().to_string()
    } else {
        gcn_arch_name.trim().to_string()
    };

    RocmDeviceInfo {
        ordinal,
        name,
        gcn_arch_name: clean_gcn,
        arch: arch.clone(),
        pci_bus_id,
        device_id,
        compute_units,
        wavefront_size: wave,
        vram_bytes,
        available_vram_bytes,
        is_unified_apu,
        fp8_mfma_ready: arch.supports_fp8_mfma(),
        mxfp4_mfma_ready: arch.supports_mxfp4_mfma(),
        bf16_mfma_ready: arch.supports_bf16_mfma(),
    }
}

impl RocmDeviceInfo {
    /// Convert into [`RocmGpuCaps`] for `hanzo-quant` dispatch planning.
    pub fn to_gpu_caps(&self) -> RocmGpuCaps {
        RocmGpuCaps {
            arch: self.arch.clone(),
            gcn_arch_name: self.gcn_arch_name.clone(),
            device_name: self.name.clone(),
            wavefront_size: self.wavefront_size,
            vram_bytes: self.vram_bytes,
            is_unified_apu: self.is_unified_apu,
            supports_fp8_mfma: self.fp8_mfma_ready,
            supports_mxfp4_mfma: self.mxfp4_mfma_ready,
            supports_bf16_mfma: self.bf16_mfma_ready,
        }
    }

    /// Returns `true` for unified-memory APUs (`MI300A`, `Strix Halo` `gfx1150`/`gfx1151`),
    /// and `false` for discrete HBM Instinct cards (`MI210`/`MI250X`/`MI300X`/`MI325X`/`MI350X`/`MI355X`)
    /// and discrete Radeon cards.
    pub const fn is_unified_memory(&self) -> bool {
        self.is_unified_apu
    }

    /// Returns `true` for AMD Instinct datacenter CDNA accelerators (`CDNA2`, `CDNA3`, `CDNA4`).
    pub const fn is_instinct(&self) -> bool {
        self.arch.is_cdna()
    }

    /// Total reported device memory in MiB.
    pub const fn vram_mib(&self) -> u64 {
        self.vram_bytes / MIB
    }

    /// Canonical short GCN architecture target without `:sramecc+:xnack-` suffixes (e.g. `"gfx942"`).
    pub fn short_gcn_arch(&self) -> &str {
        let base = self.gcn_arch_name.split(':').next().unwrap_or("").trim();
        if base.is_empty() {
            self.arch.canonical_gfx_target()
        } else {
            base
        }
    }

    /// Memory pool label for startup banners (`"HBM"` for discrete Instinct, `"unified"` for APUs,
    /// `"VRAM"` for discrete Radeon).
    pub const fn memory_kind_label(&self) -> &'static str {
        if self.is_unified_apu {
            "unified"
        } else if self.arch.is_cdna() {
            "HBM"
        } else {
            "VRAM"
        }
    }

    /// Recommended hardware profile slug for `AutoHardwareProfile` and `/health`.
    pub fn recommended_profile_name(&self) -> &'static str {
        let lower = self.name.to_ascii_lowercase();
        match self.arch {
            RocmArch::Cdna4 => {
                if self.vram_bytes >= 256 * GIB
                    || lower.contains("mi355")
                    || lower.contains("mi350")
                {
                    "amd-instinct-mi355x-rocm"
                } else {
                    "amd-instinct-cdna4-rocm"
                }
            }
            RocmArch::Cdna3 => {
                if self.is_unified_apu || lower.contains("mi300a") {
                    "amd-instinct-mi300a-rocm"
                } else if self.vram_bytes >= 220 * GIB || lower.contains("mi325") {
                    "amd-instinct-mi325x-rocm"
                } else {
                    "amd-instinct-mi300x-rocm"
                }
            }
            RocmArch::Cdna2 => "amd-instinct-cdna2-rocm",
            RocmArch::Rdna4 => "amd-radeon-rdna4-rocm",
            RocmArch::Rdna35 => "amd-strix-halo-rocm",
            RocmArch::Rdna3 => "amd-radeon-rdna3-rocm",
            RocmArch::Other(_) => {
                if self.is_unified_apu {
                    "amd-strix-halo-rocm"
                } else {
                    "amd-rocm-generic"
                }
            }
        }
    }

    /// Recommended concurrent sequence cap tuned to Instinct HBM capacity vs RDNA / APU pools.
    pub fn recommended_max_seqs(&self) -> usize {
        match self.recommended_profile_name() {
            "amd-instinct-mi355x-rocm" => 128,
            "amd-instinct-mi325x-rocm" => 96,
            "amd-instinct-mi300x-rocm" => 64,
            "amd-instinct-mi300a-rocm" | "amd-instinct-cdna2-rocm" | "amd-instinct-cdna4-rocm" => {
                32
            }
            "amd-radeon-rdna4-rocm" | "amd-strix-halo-rocm" | "amd-radeon-rdna3-rocm" => 16,
            _ => 16,
        }
    }

    /// Recommended default context budget in tokens for this ROCm hardware class.
    pub fn recommended_max_context_len(&self) -> usize {
        match self.recommended_profile_name() {
            "amd-instinct-mi355x-rocm"
            | "amd-instinct-mi325x-rocm"
            | "amd-instinct-mi300x-rocm" => 262_144,
            "amd-instinct-mi300a-rocm"
            | "amd-instinct-cdna2-rocm"
            | "amd-instinct-cdna4-rocm"
            | "amd-strix-halo-rocm" => 131_072,
            _ => 65_536,
        }
    }

    /// Recommended KV cache dtype string (`"F8E4M3"` on discrete CDNA3/CDNA4 Instinct HBM cards,
    /// `"Auto"` on MI300A / CDNA2 / RDNA).
    pub fn recommended_kv_cache_dtype(&self) -> &'static str {
        if self.arch.is_cdna() && !self.is_unified_apu && self.fp8_mfma_ready {
            "F8E4M3"
        } else {
            "Auto"
        }
    }

    /// PagedAttention default on ROCm (ON for discrete Instinct HBM cards and ROCm decode graphs).
    pub const fn paged_attn_default(&self) -> bool {
        true
    }

    /// Driver capability tag for [`crate::models::compiled_graph::detect_hw_profile`].
    pub const fn compiled_graph_driver_tag(&self) -> &'static str {
        self.arch.compiled_graph_tag()
    }

    /// Format a clear, single-line startup identity banner, e.g.:
    /// `ROCm device selected: rocm:0 "AMD Instinct MI300X" (arch=gfx942 [CDNA3], wave64, 192.0 GB HBM, fp8_mfma=ready, mxfp4_mfma=false)`
    #[allow(clippy::cast_precision_loss)]
    pub fn format_banner(&self) -> String {
        let mem_gb = self.vram_bytes as f64 / GIB as f64;
        let fp8_status = if self.fp8_mfma_ready {
            "ready"
        } else {
            "false"
        };
        let mxfp4_status = if self.mxfp4_mfma_ready {
            "ready"
        } else {
            "false"
        };
        format!(
            "ROCm device selected: rocm:{} \"{}\" (arch={} [{}], wave{}, {:.1} GB {}, fp8_mfma={}, mxfp4_mfma={})",
            self.ordinal,
            self.name,
            self.short_gcn_arch(),
            self.arch.family_name(),
            self.wavefront_size,
            mem_gb,
            self.memory_kind_label(),
            fp8_status,
            mxfp4_status,
        )
    }
}

/// Enumerate GPU nodes from Linux `/sys/class/kfd/kfd/topology/nodes` in deterministic numeric order.
#[cfg(target_os = "linux")]
pub fn scan_linux_kfd_gpu_nodes() -> Vec<KfdNodeInfo> {
    use std::path::Path;

    let root = Path::new("/sys/class/kfd/kfd/topology/nodes");
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    let mut node_dirs: Vec<(u32, std::path::PathBuf)> = entries
        .flatten()
        .filter_map(|e| {
            let num = e.file_name().to_str()?.parse::<u32>().ok()?;
            Some((num, e.path()))
        })
        .collect();
    node_dirs.sort_by_key(|(num, _)| *num);

    let mut gpus = Vec::new();
    for (_, dir) in node_dirs {
        let Ok(props) = std::fs::read_to_string(dir.join("properties")) else {
            continue;
        };
        let mut bank_texts = Vec::new();
        if let Ok(banks) = std::fs::read_dir(dir.join("mem_banks")) {
            let mut bank_paths: Vec<std::path::PathBuf> = banks
                .flatten()
                .map(|b| b.path().join("properties"))
                .collect();
            bank_paths.sort();
            for p in bank_paths {
                if let Ok(text) = std::fs::read_to_string(p) {
                    bank_texts.push(text);
                }
            }
        }
        let bank_refs: Vec<&str> = bank_texts.iter().map(String::as_str).collect();
        if let Some(info) = parse_kfd_topology(&props, &bank_refs) {
            gpus.push(info);
        }
    }
    gpus
}

#[cfg(not(target_os = "linux"))]
pub fn scan_linux_kfd_gpu_nodes() -> Vec<KfdNodeInfo> {
    Vec::new()
}

/// Query `rocm-smi --showproductname --showmeminfo vram` if installed (Linux fallback enrichment).
#[cfg(target_os = "linux")]
fn query_rocm_smi_entries() -> Vec<RocmSmiEntry> {
    let Ok(out) = std::process::Command::new("rocm-smi")
        .args(["--showproductname", "--showmeminfo", "vram"])
        .output()
    else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    parse_rocm_smi_output(&String::from_utf8_lossy(&out.stdout))
}

#[cfg(feature = "rocm")]
fn c_char_array_to_string(buf: &[std::os::raw::c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).trim().to_string()
}

/// Query live `(free, total)` memory bytes from HIP `hipMemGetInfo` for `ordinal`.
#[cfg(feature = "rocm")]
pub fn query_hip_mem_info(ordinal: usize) -> Option<(u64, u64)> {
    use hanzo_ml::rocm_backend::rocm_rs::hip::bindings as hip;

    let mut prev_dev: i32 = -1;
    let had_prev = unsafe { hip::hipGetDevice(&mut prev_dev) } == hip::hipError_t_hipSuccess;
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    let target = ordinal as i32;
    let switched = if !had_prev || prev_dev != target {
        if unsafe { hip::hipSetDevice(target) } != hip::hipError_t_hipSuccess {
            return None;
        }
        true
    } else {
        false
    };

    let mut free: usize = 0;
    let mut total: usize = 0;
    let status = unsafe { hip::hipMemGetInfo(&mut free, &mut total) };

    if switched && had_prev {
        unsafe {
            let _ = hip::hipSetDevice(prev_dev);
        }
    }

    if status == hip::hipError_t_hipSuccess && total > 0 {
        Some((free as u64, total as u64))
    } else {
        None
    }
}

/// Probe runtime ROCm device properties for `ordinal` via HIP (`hipGetDevicePropertiesR0600` when
/// compiled with `--features rocm`) and/or Linux KFD topology + `rocm-smi`.
pub fn query_rocm_device_info(ordinal: usize) -> Option<RocmDeviceInfo> {
    let kfd_nodes = scan_linux_kfd_gpu_nodes();
    let kfd_match = kfd_nodes.get(ordinal);

    #[cfg(feature = "rocm")]
    {
        use hanzo_ml::rocm_backend::rocm_rs::hip::bindings as hip;

        let mut props = unsafe { std::mem::zeroed::<hip::hipDeviceProp_tR0600>() };
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let status = unsafe { hip::hipGetDevicePropertiesR0600(&mut props, ordinal as i32) };
        if status == hip::hipError_t_hipSuccess {
            let hip_name = c_char_array_to_string(&props.name);
            let hip_arch = c_char_array_to_string(&props.gcnArchName);
            let pci_bus_id = Some(format!(
                "{:04x}:{:02x}:{:02x}.0",
                props.pciDomainID.max(0),
                props.pciBusID.max(0),
                props.pciDeviceID.max(0),
            ));
            // Match KFD node by PCI domain/bus/device when available, else ordinal.
            let kfd_by_pci = kfd_nodes
                .iter()
                .find(|n| n.pci_bus_id.as_deref() == pci_bus_id.as_deref())
                .or(kfd_match);
            let device_id = kfd_by_pci.map(|n| n.device_id);
            let mem_info = query_hip_mem_info(ordinal);
            let total_vram = mem_info
                .map(|(_, total)| total)
                .filter(|&t| t > 0)
                .unwrap_or(props.totalGlobalMem as u64)
                .max(kfd_by_pci.map(|n| n.vram_bytes).unwrap_or(0));
            let avail_vram = mem_info.map(|(free, _)| free);
            let wave = (props.warpSize > 0).then_some(props.warpSize as u32);
            let cus = (props.multiProcessorCount > 0).then_some(props.multiProcessorCount as u32);
            return Some(classify_rocm_device(
                ordinal,
                &hip_name,
                &hip_arch,
                total_vram,
                avail_vram,
                wave,
                Some(props.integrated != 0),
                device_id,
                cus,
                pci_bus_id,
            ));
        }
    }

    #[cfg(target_os = "linux")]
    if let Some(kfd) = kfd_match {
        let smi_entries = query_rocm_smi_entries();
        let smi = smi_entries
            .iter()
            .find(|e| e.gpu_index == ordinal)
            .or_else(|| smi_entries.get(ordinal));
        let raw_name = smi.and_then(|s| s.product_name.as_deref()).unwrap_or("");
        let vram_bytes = kfd
            .vram_bytes
            .max(smi.and_then(|s| s.vram_total_bytes).unwrap_or(0));
        let avail = smi.and_then(|s| {
            let total = s.vram_total_bytes?;
            let used = s.vram_used_bytes?;
            Some(total.saturating_sub(used))
        });
        return Some(classify_rocm_device(
            ordinal,
            raw_name,
            &kfd.gcn_arch_name,
            vram_bytes,
            avail,
            (kfd.wave_front_size > 0).then_some(kfd.wave_front_size),
            None,
            Some(kfd.device_id),
            (kfd.compute_units > 0).then_some(kfd.compute_units),
            kfd.pci_bus_id.clone(),
        ));
    }

    let _ = kfd_match;
    None
}

/// Query runtime identity & capabilities for a concrete [`Device::Rocm`] handle.
#[cfg(feature = "rocm")]
pub fn rocm_device_info(device: &Device) -> Option<RocmDeviceInfo> {
    let hanzo_ml::DeviceLocation::Rocm { gpu_id } = device.location() else {
        return None;
    };
    query_rocm_device_info(gpu_id)
}

/// Non-ROCm build stub: always returns `None`.
#[cfg(not(feature = "rocm"))]
pub fn rocm_device_info(_device: &Device) -> Option<RocmDeviceInfo> {
    None
}

/// Returns `true` for unified-memory ROCm APUs (`MI300A`, `Strix Halo` `gfx1150`/`gfx1151`),
/// and `false` for discrete HBM Instinct cards (`MI210`/`MI250X`/`MI300X`/`MI325X`/`MI350X`/`MI355X`)
/// and discrete Radeon cards.
///
/// Conservatively returns `true` when the runtime ROCm probe is unavailable so unified APUs
/// never attempt a 90% discrete-VRAM allocation.
#[cfg(feature = "rocm")]
pub fn rocm_device_is_unified(device: &Device) -> bool {
    rocm_device_info(device)
        .map(|info| info.is_unified_memory())
        .unwrap_or_else(|| match device {
            Device::Rocm(dev) => dev.is_integrated(),
            _ => true,
        })
}

/// Log the selected AMD ROCm GPU identity, architecture generation, wavefront width, memory pool,
/// and hardware MFMA readiness flags once at startup (mirrors `log_selected_cuda_device`).
pub fn log_selected_rocm_device(device: &Device) {
    let Some(info) = rocm_device_info(device) else {
        return;
    };
    once_log_info(info.format_banner());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_kfd_topology_strix_halo_and_instinct() {
        // Real KFD node properties captured from AMD Strix Halo (gfx1151) APU
        let cpu_props = "cpu_cores_count 32\nsimd_count 0\n";
        assert!(parse_kfd_topology(cpu_props, &[]).is_none());

        let halo_props = "\
cpu_cores_count 0
simd_count 80
mem_banks_count 1
wave_front_size 32
array_count 4
cu_per_simd_array 10
simd_per_cu 2
gfx_target_version 110501
vendor_id 4098
device_id 5510
location_id 50688
domain 0
drm_render_minor 128
local_mem_size 0
";
        let halo_bank = "heap_type 1\nsize_in_bytes 133143986176\nflags 0\n";
        let halo_kfd = parse_kfd_topology(halo_props, &[halo_bank]).expect("halo gpu node");
        assert_eq!(halo_kfd.gcn_arch_name, "gfx1151");
        assert_eq!(halo_kfd.wave_front_size, 32);
        assert_eq!(halo_kfd.compute_units, 40);
        assert_eq!(halo_kfd.device_id, 0x1586);
        assert_eq!(halo_kfd.vram_bytes, 133_143_986_176);
        assert_eq!(halo_kfd.pci_bus_id.as_deref(), Some("0000:c6:00.0"));

        let halo_info = classify_rocm_device(
            0,
            "ip discovery",
            &halo_kfd.gcn_arch_name,
            halo_kfd.vram_bytes,
            None,
            Some(halo_kfd.wave_front_size),
            None,
            Some(halo_kfd.device_id),
            Some(halo_kfd.compute_units),
            halo_kfd.pci_bus_id.clone(),
        );
        assert_eq!(halo_info.name, "AMD Radeon 8060S Graphics");
        assert_eq!(halo_info.arch, RocmArch::Rdna35);
        assert!(halo_info.is_unified_memory());
        assert_eq!(halo_info.recommended_profile_name(), "amd-strix-halo-rocm");

        // Synthetic Linux KFD topology for AMD Instinct MI300X (CDNA3 gfx942, 192 GiB HBM3)
        let mi300x_props = "\
cpu_cores_count 0
simd_count 1216
mem_banks_count 1
wave_front_size 64
simd_per_cu 4
gfx_target_version 90402
vendor_id 4098
device_id 29857
location_id 2560
domain 0
drm_render_minor 128
local_mem_size 206158430208
";
        let mi300x_kfd = parse_kfd_topology(mi300x_props, &[]).expect("mi300x gpu node");
        assert_eq!(mi300x_kfd.gcn_arch_name, "gfx942");
        assert_eq!(mi300x_kfd.compute_units, 304);
        assert_eq!(mi300x_kfd.device_id, 0x74a1);
        assert_eq!(mi300x_kfd.vram_bytes, 192 * GIB);

        let mi300x = classify_rocm_device(
            0,
            "",
            &mi300x_kfd.gcn_arch_name,
            mi300x_kfd.vram_bytes,
            Some(190 * GIB),
            Some(mi300x_kfd.wave_front_size),
            Some(false),
            Some(mi300x_kfd.device_id),
            Some(mi300x_kfd.compute_units),
            mi300x_kfd.pci_bus_id.clone(),
        );
        assert_eq!(mi300x.name, "AMD Instinct MI300X");
        assert_eq!(mi300x.arch, RocmArch::Cdna3);
        assert!(!mi300x.is_unified_memory());
        assert!(mi300x.is_instinct());
        assert!(mi300x.fp8_mfma_ready);
        assert!(!mi300x.mxfp4_mfma_ready);
        assert!(mi300x.bf16_mfma_ready);
        assert_eq!(
            mi300x.format_banner(),
            "ROCm device selected: rocm:0 \"AMD Instinct MI300X\" (arch=gfx942 [CDNA3], wave64, 192.0 GB HBM, fp8_mfma=ready, mxfp4_mfma=false)"
        );
    }

    #[test]
    fn classifies_all_instinct_and_radeon_devices_and_formats_banners() {
        let mi355x = classify_rocm_device(
            0,
            "AMD Instinct MI355X",
            "gfx950:sramecc+:xnack-",
            288 * GIB,
            None,
            Some(64),
            Some(false),
            Some(0x75a0),
            Some(256),
            None,
        );
        assert_eq!(mi355x.arch, RocmArch::Cdna4);
        assert!(!mi355x.is_unified_memory());
        assert!(mi355x.fp8_mfma_ready);
        assert!(mi355x.mxfp4_mfma_ready);
        assert!(mi355x.bf16_mfma_ready);
        assert_eq!(
            mi355x.recommended_profile_name(),
            "amd-instinct-mi355x-rocm"
        );
        assert_eq!(mi355x.recommended_max_seqs(), 128);
        assert_eq!(mi355x.recommended_max_context_len(), 262_144);
        assert_eq!(mi355x.recommended_kv_cache_dtype(), "F8E4M3");
        assert_eq!(mi355x.compiled_graph_driver_tag(), "rocm-cdna4-w64");
        assert_eq!(
            mi355x.format_banner(),
            "ROCm device selected: rocm:0 \"AMD Instinct MI355X\" (arch=gfx950 [CDNA4], wave64, 288.0 GB HBM, fp8_mfma=ready, mxfp4_mfma=ready)"
        );

        let mi325x = classify_rocm_device(
            0,
            "AMD Instinct MI325X",
            "gfx942:sramecc+:xnack-",
            256 * GIB,
            None,
            Some(64),
            Some(false),
            Some(0x74a5),
            Some(304),
            None,
        );
        assert!(!mi325x.is_unified_memory());
        assert_eq!(
            mi325x.recommended_profile_name(),
            "amd-instinct-mi325x-rocm"
        );
        assert_eq!(mi325x.recommended_max_seqs(), 96);
        assert_eq!(mi325x.recommended_max_context_len(), 262_144);
        assert_eq!(mi325x.recommended_kv_cache_dtype(), "F8E4M3");

        let mi300a = classify_rocm_device(
            0,
            "AMD Instinct MI300A",
            "gfx942:sramecc+:xnack+",
            128 * GIB,
            None,
            Some(64),
            Some(true),
            Some(0x74a0),
            Some(228),
            None,
        );
        assert!(mi300a.is_unified_memory());
        assert_eq!(
            mi300a.recommended_profile_name(),
            "amd-instinct-mi300a-rocm"
        );
        assert_eq!(mi300a.recommended_max_seqs(), 32);
        assert_eq!(mi300a.recommended_kv_cache_dtype(), "Auto");
        assert!(mi300a.format_banner().contains("128.0 GB unified"));

        let mi250x = classify_rocm_device(
            0,
            "AMD Instinct MI250X",
            "gfx90a:sramecc+:xnack-",
            64 * GIB,
            None,
            Some(64),
            Some(false),
            Some(0x7408),
            Some(110),
            None,
        );
        assert_eq!(mi250x.arch, RocmArch::Cdna2);
        assert!(!mi250x.is_unified_memory());
        assert!(!mi250x.fp8_mfma_ready);
        assert!(!mi250x.mxfp4_mfma_ready);
        assert!(mi250x.bf16_mfma_ready);
        assert_eq!(mi250x.recommended_profile_name(), "amd-instinct-cdna2-rocm");
        assert_eq!(mi250x.recommended_max_seqs(), 32);
        assert_eq!(mi250x.recommended_kv_cache_dtype(), "Auto");
        assert_eq!(mi250x.compiled_graph_driver_tag(), "rocm-cdna2-w64");

        let rx9070 = classify_rocm_device(
            0,
            "AMD Radeon RX 9070 XT",
            "gfx1201",
            16 * GIB,
            None,
            Some(32),
            Some(false),
            Some(0x7550),
            Some(64),
            None,
        );
        assert_eq!(rx9070.arch, RocmArch::Rdna4);
        assert!(!rx9070.is_unified_memory());
        assert!(rx9070.fp8_mfma_ready);
        assert!(!rx9070.mxfp4_mfma_ready);
        assert_eq!(rx9070.recommended_profile_name(), "amd-radeon-rdna4-rocm");
        assert_eq!(rx9070.compiled_graph_driver_tag(), "rocm-rdna4-w32");
        assert!(rx9070.format_banner().contains("16.0 GB VRAM"));

        let rx7900 = classify_rocm_device(
            0,
            "AMD Radeon RX 7900 XTX",
            "gfx1100",
            24 * GIB,
            None,
            Some(32),
            Some(false),
            Some(0x744c),
            Some(96),
            None,
        );
        assert_eq!(rx7900.arch, RocmArch::Rdna3);
        assert!(!rx7900.is_unified_memory());
        assert!(!rx7900.fp8_mfma_ready);
        assert_eq!(rx7900.recommended_profile_name(), "amd-radeon-rdna3-rocm");
        assert_eq!(rx7900.compiled_graph_driver_tag(), "rocm-rdna3-w32");
    }

    #[test]
    fn parses_rocm_smi_product_and_vram_output() {
        let sample = "\
GPU[0]\t\t: VRAM Total Memory (B): 206158430208
GPU[0]\t\t: VRAM Total Used Memory (B): 1073741824
GPU[0]\t\t: Card Series: \t\tAMD Instinct MI300X
GPU[1]\t\t: VRAM Total Memory (B): 1073741824
GPU[1]\t\t: Card Series: \t\tRadeon 8060S Graphics
";
        let parsed = parse_rocm_smi_output(sample);
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].gpu_index, 0);
        assert_eq!(
            parsed[0].product_name.as_deref(),
            Some("AMD Instinct MI300X")
        );
        assert_eq!(parsed[0].vram_total_bytes, Some(206_158_430_208));
        assert_eq!(parsed[0].vram_used_bytes, Some(1_073_741_824));
        assert_eq!(
            parsed[1].product_name.as_deref(),
            Some("Radeon 8060S Graphics")
        );
    }
}
