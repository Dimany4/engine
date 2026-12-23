use anyhow::Result;
use serde::Serialize;
use std::process::Command;

use hanzo_engine::{run_doctor as run_doctor_report, DoctorCheck, DoctorStatus, SystemInfo};

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct PlatformInfo {
    pub os: String,
    pub arch: String,
    pub target: String,
    pub git_revision: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub compiled_cuda_archs: Vec<String>,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct CompiledFeatures {
    pub cuda: bool,
    pub metal: bool,
    pub accelerate: bool,
    pub flash_attn: bool,
    pub flash_attn_v3: bool,
    pub cudnn: bool,
    pub nccl: bool,
    pub cutlass_nvfp4: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cutlass_nvfp4_archs: Vec<String>,
    pub cutlass_fp8: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cutlass_fp8_archs: Vec<String>,
    pub rocm: bool,
    pub vulkan: bool,
    pub mkl: bool,
}

fn parse_build_csv(raw: Option<&'static str>) -> Vec<String> {
    raw.unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

impl CompiledFeatures {
    pub fn current() -> Self {
        Self {
            cuda: cfg!(feature = "cuda"),
            metal: cfg!(feature = "metal"),
            accelerate: cfg!(feature = "accelerate"),
            flash_attn: cfg!(feature = "flash-attn"),
            flash_attn_v3: cfg!(feature = "flash-attn-v3"),
            cudnn: cfg!(feature = "cudnn"),
            nccl: cfg!(feature = "nccl"),
            cutlass_nvfp4: cfg!(has_cutlass_nvfp4),
            cutlass_nvfp4_archs: parse_build_csv(option_env!("HANZO_BUILD_CUTLASS_NVFP4_ARCHS")),
            cutlass_fp8: cfg!(has_cutlass_fp8),
            cutlass_fp8_archs: parse_build_csv(option_env!("HANZO_BUILD_CUTLASS_FP8_ARCHS")),
            rocm: cfg!(feature = "rocm"),
            vulkan: cfg!(feature = "vulkan"),
            mkl: cfg!(feature = "mkl"),
        }
    }

    pub fn enabled_names(&self) -> Vec<&'static str> {
        let pairs = [
            ("cuda", self.cuda),
            ("metal", self.metal),
            ("accelerate", self.accelerate),
            ("flash-attn", self.flash_attn),
            ("flash-attn-v3", self.flash_attn_v3),
            ("cudnn", self.cudnn),
            ("nccl", self.nccl),
            ("cutlass-nvfp4", self.cutlass_nvfp4),
            ("cutlass-fp8", self.cutlass_fp8),
            ("rocm", self.rocm),
            ("vulkan", self.vulkan),
            ("mkl", self.mkl),
        ];
        pairs
            .into_iter()
            .filter_map(|(name, enabled)| enabled.then_some(name))
            .collect()
    }

    pub fn core_matrix(&self) -> [(&'static str, bool); 6] {
        [
            ("cuda", self.cuda),
            ("metal", self.metal),
            ("flash-attn", self.flash_attn),
            ("cudnn", self.cudnn),
            ("cutlass-nvfp4", self.cutlass_nvfp4),
            ("cutlass-fp8", self.cutlass_fp8),
        ]
    }

    pub fn format_core_matrix(&self) -> String {
        let fmt_bool = |on: bool| {
            if on {
                "on".to_string()
            } else {
                "off".to_string()
            }
        };
        let fmt_cutlass = |on: bool, archs: &[String]| {
            if !on {
                "off".to_string()
            } else if archs.is_empty() {
                "on".to_string()
            } else {
                archs.join(",")
            }
        };
        [
            format!("cuda={}", fmt_bool(self.cuda)),
            format!("metal={}", fmt_bool(self.metal)),
            format!("flash-attn={}", fmt_bool(self.flash_attn)),
            format!("cudnn={}", fmt_bool(self.cudnn)),
            format!(
                "cutlass-nvfp4={}",
                fmt_cutlass(self.cutlass_nvfp4, &self.cutlass_nvfp4_archs)
            ),
            format!(
                "cutlass-fp8={}",
                fmt_cutlass(self.cutlass_fp8, &self.cutlass_fp8_archs)
            ),
        ]
        .join("  ")
    }
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct DetectedGpu {
    pub backend: String,
    pub index: usize,
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub compute_cap: Option<(u32, u32)>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sm_arch: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_total_mib: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vram_free_mib: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pci_bus_id: Option<String>,
    pub unified_memory: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct CudaEnvInfo {
    pub cuda_device_order: Option<String>,
    pub cuda_device_order_source: String,
    pub cuda_visible_devices: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cuda_home: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cuda_compute_cap: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hanzo_cuda_archs: Option<String>,
    pub heterogeneous_gpus: bool,
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub struct RecommendedServe {
    pub command: String,
    pub flags: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rebuild_command: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
struct ExtendedDoctorReport {
    system: SystemInfo,
    checks: Vec<DoctorCheck>,
    platform: PlatformInfo,
    compiled_features: CompiledFeatures,
    detected_gpus: Vec<DetectedGpu>,
    cuda_env: CudaEnvInfo,
    recommended_serve: RecommendedServe,
}

pub fn run_doctor(json: bool) -> Result<()> {
    let mut report = run_doctor_report();
    if let Some(npu_check) = check_amd_xdna_npu_readiness() {
        report.checks.push(npu_check);
    }
    let platform = collect_platform_info(&report.system);
    let compiled = CompiledFeatures::current();
    let detected_gpus = detect_gpus(&report.system);
    let cuda_env = collect_cuda_env(&detected_gpus);
    let recommended_serve =
        recommend_serve_command(&platform, &compiled, &detected_gpus, &cuda_env);

    if json {
        let extended = ExtendedDoctorReport {
            system: report.system,
            checks: report.checks,
            platform,
            compiled_features: compiled,
            detected_gpus,
            cuda_env,
            recommended_serve,
        };
        let out = serde_json::to_string_pretty(&extended)?;
        println!("{out}");
        return Ok(());
    }

    let system = &report.system;

    // Header
    println!();
    println!("Environment Diagnosis");
    println!("---------------------");
    println!(
        "[INFO] Platform: {}/{} ({})",
        platform.os, platform.arch, platform.target
    );
    println!(
        "[INFO] OS: {} ({})",
        system.os.as_deref().unwrap_or("unknown"),
        system.kernel.as_deref().unwrap_or("unknown")
    );

    // CPU info with extensions
    let mut cpu_ext = Vec::new();
    if system.cpu.avx {
        cpu_ext.push("AVX");
    }
    if system.cpu.avx2 {
        cpu_ext.push("AVX2");
    }
    if system.cpu.fma {
        cpu_ext.push("FMA");
    }
    if system.cpu.avx512 {
        cpu_ext.push("AVX-512");
    }
    let ext_str = if cpu_ext.is_empty() {
        "none".to_string()
    } else {
        cpu_ext.join(", ")
    };

    println!(
        "[INFO] CPU: {} ({} cores, extensions: {})",
        system.cpu.brand.as_deref().unwrap_or("unknown"),
        system.cpu.logical_cores,
        ext_str
    );
    println!(
        "[INFO] RAM: {:.1} GB total, {:.1} GB available",
        system.memory.total_bytes as f64 / 1e9,
        system.memory.available_bytes as f64 / 1e9
    );

    // Accelerator section
    println!();
    println!("Accelerator Check");
    println!("-----------------");
    if detected_gpus.is_empty() {
        println!("[INFO] No GPUs detected (CPU mode)");
    } else {
        for gpu in &detected_gpus {
            let sm = gpu
                .sm_arch
                .as_deref()
                .map(|s| format!(" [{s}]"))
                .unwrap_or_default();
            let vram = match (gpu.vram_total_mib, gpu.vram_free_mib) {
                (Some(total), Some(free)) => format!(
                    "{:.1} GB total, {:.1} GB free{}",
                    total as f64 / 1024.0,
                    free as f64 / 1024.0,
                    if gpu.unified_memory { " (unified)" } else { "" }
                ),
                (Some(total), None) => format!(
                    "{:.1} GB total{}",
                    total as f64 / 1024.0,
                    if gpu.unified_memory { " (unified)" } else { "" }
                ),
                _ => {
                    if gpu.unified_memory {
                        "unified memory".to_string()
                    } else {
                        "VRAM unknown".to_string()
                    }
                }
            };
            let pci = gpu
                .pci_bus_id
                .as_deref()
                .map(|b| format!(" | PCI {b}"))
                .unwrap_or_default();
            println!(
                "[INFO] {}[{}]: {}{} - {}{}",
                gpu.backend.to_uppercase(),
                gpu.index,
                gpu.name,
                sm,
                vram,
                pci
            );
        }

        let has_nvidia = detected_gpus.iter().any(|g| g.backend == "cuda");
        if has_nvidia {
            let nvcc = nvcc_version().unwrap_or_else(|| "not found".to_string());
            let driver = nvidia_driver_version().unwrap_or_else(|| "unknown".to_string());
            println!("[INFO] CUDA: nvcc {nvcc}, driver {driver}");
            println!(
                "[INFO] CUDA_DEVICE_ORDER: {} ({})",
                cuda_env.cuda_device_order.as_deref().unwrap_or("unset"),
                cuda_env.cuda_device_order_source
            );
            println!(
                "[INFO] CUDA_VISIBLE_DEVICES: {}",
                cuda_env
                    .cuda_visible_devices
                    .as_deref()
                    .unwrap_or("unset (all GPUs visible, PCI bus order)")
            );
            if cuda_env.heterogeneous_gpus {
                println!(
                    "[WARN] Heterogeneous NVIDIA GPUs detected — pin a single GPU with CUDA_VISIBLE_DEVICES=<idx> or build a multi-SM fat binary via ./scripts/build.sh"
                );
            }
        }
        if cfg!(feature = "metal") || detected_gpus.iter().any(|g| g.backend == "metal") {
            let xcode = xcode_version().unwrap_or_else(|| "unknown".to_string());
            if xcode.starts_with("Xcode") {
                println!("[INFO] Metal: {xcode}");
            } else {
                println!("[INFO] Metal: Xcode {xcode}");
            }
        }
    }

    // Installation / Compiled features section
    println!();
    println!("Hanzo Engine Installation");
    println!("-------------------------");
    println!("[INFO] Git revision: {}", platform.git_revision);

    let enabled = compiled.enabled_names();
    let enabled_str = if enabled.is_empty() {
        "none (CPU-only)".to_string()
    } else {
        enabled.join(", ")
    };
    println!("[INFO] Compiled features: {enabled_str}");
    let matrix = compiled.format_core_matrix();
    println!("[INFO] Feature matrix:    {matrix}");
    if !platform.compiled_cuda_archs.is_empty() {
        println!(
            "[INFO] Compiled CUDA SMs: {}",
            platform.compiled_cuda_archs.join(", ")
        );
    }

    // Checks section
    println!();
    println!("System Checks");
    println!("-------------");

    let mut warn_count = 0;
    let mut error_count = 0;

    for check in &report.checks {
        let (status_str, emoji) = match check.status {
            DoctorStatus::Ok => ("PASS", "✅"),
            DoctorStatus::Warn => {
                warn_count += 1;
                ("WARN", "⚠️")
            }
            DoctorStatus::Error => {
                error_count += 1;
                ("ERROR", "❌")
            }
        };
        println!("[{status_str}] {emoji} {}", check.message);
        if let Some(suggestion) = &check.suggestion {
            println!("       hint: {suggestion}");
        }
    }

    // Recommended serve section
    println!();
    println!("Recommended Serve Command");
    println!("-------------------------");
    if let Some(rebuild) = &recommended_serve.rebuild_command {
        println!("[HINT] Rebuild first: {rebuild}");
    }
    println!("  {}", recommended_serve.command);
    for note in &recommended_serve.notes {
        println!("  note: {note}");
    }

    // Summary
    println!();
    println!("Summary");
    println!("-------");
    if error_count > 0 {
        println!(
            "❌ {} error(s) found. Please address the issues above.",
            error_count
        );
    } else if warn_count > 0 {
        println!(
            "⚠️ {} warning(s) found. System is functional but may have issues.",
            warn_count
        );
    } else {
        println!("✅ Your system is healthy. Ready to infer! 🚀");
    }
    println!();

    Ok(())
}

fn collect_platform_info(system: &SystemInfo) -> PlatformInfo {
    let compiled_cuda_archs = option_env!("HANZO_BUILD_CUDA_ARCHS")
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    PlatformInfo {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        target: option_env!("HANZO_BUILD_TARGET")
            .unwrap_or("unknown")
            .to_string(),
        git_revision: system.build.git_revision.clone(),
        compiled_cuda_archs,
    }
}

/// Parse `nvidia-smi --query-gpu=index,name,compute_cap,memory.total,memory.free,pci.bus_id --format=csv,noheader,nounits`.
pub(crate) fn parse_nvidia_smi_gpus(
    output: &str,
    system_ram_bytes: Option<u64>,
) -> Vec<DetectedGpu> {
    let mut gpus = Vec::new();
    for raw_line in output.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        if cols.len() < 3 {
            continue;
        }
        let Ok(index) = cols[0].parse::<usize>() else {
            continue;
        };
        let name = cols[1].to_string();
        let compute_cap = parse_compute_cap(cols[2]);
        let sm_arch = compute_cap.map(|(maj, min)| format!("sm_{maj}{min}"));
        let raw_total = cols.get(3).copied().unwrap_or("");
        let raw_free = cols.get(4).copied().unwrap_or("");
        let mut vram_total_mib = parse_optional_u64(raw_total);
        let vram_free_mib = parse_optional_u64(raw_free);
        let pci_bus_id = cols
            .get(5)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("[n/a]"))
            .map(str::to_string);

        // Unified-memory NVIDIA parts (e.g. GB10 / DGX Spark) report `[N/A]` for dedicated VRAM.
        let unified_memory = vram_total_mib.is_none()
            && (raw_total.eq_ignore_ascii_case("[n/a]") || raw_total.eq_ignore_ascii_case("n/a"));
        if unified_memory {
            vram_total_mib = system_ram_bytes.map(|b| b / (1024 * 1024));
        }

        gpus.push(DetectedGpu {
            backend: "cuda".to_string(),
            index,
            name,
            compute_cap,
            sm_arch,
            vram_total_mib,
            vram_free_mib,
            pci_bus_id,
            unified_memory,
        });
    }
    gpus.sort_by_key(|g| g.index);
    gpus
}

fn parse_compute_cap(s: &str) -> Option<(u32, u32)> {
    let mut parts = s.trim().split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    Some((major, minor))
}

fn parse_optional_u64(s: &str) -> Option<u64> {
    let trimmed = s.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("[n/a]")
        || trimmed.eq_ignore_ascii_case("n/a")
    {
        return None;
    }
    trimmed.parse::<u64>().ok().or_else(|| {
        trimmed
            .parse::<f64>()
            .ok()
            .filter(|v| v.is_finite() && *v >= 0.0)
            .map(|v| v as u64)
    })
}

fn detect_gpus(system: &SystemInfo) -> Vec<DetectedGpu> {
    // 1. NVIDIA via nvidia-smi (works even if binary was compiled without `cuda`).
    if let Some(out) = command_stdout_any(
        &["nvidia-smi", "nvidia-smi.exe"],
        &[
            "--query-gpu=index,name,compute_cap,memory.total,memory.free,pci.bus_id",
            "--format=csv,noheader,nounits",
        ],
    ) {
        let mut gpus = parse_nvidia_smi_gpus(&out, Some(system.memory.total_bytes));
        // Backfill free memory for unified-memory GPUs from SystemInfo when available.
        for gpu in &mut gpus {
            if gpu.unified_memory && gpu.vram_free_mib.is_none() {
                gpu.vram_free_mib = Some(system.memory.available_bytes / (1024 * 1024));
            }
        }
        if !gpus.is_empty() {
            return gpus;
        }
    }

    // 2. Metal devices reported by hanzo-engine (or Apple Silicon host without metal feature).
    let metal_devs: Vec<_> = system
        .devices
        .iter()
        .filter(|d| d.kind == "metal")
        .collect();
    if !metal_devs.is_empty() {
        let default_name = system
            .cpu
            .brand
            .clone()
            .unwrap_or_else(|| "Apple Silicon GPU".to_string());
        return metal_devs
            .into_iter()
            .enumerate()
            .map(|(i, dev)| DetectedGpu {
                backend: "metal".to_string(),
                index: dev.ordinal.unwrap_or(i),
                name: dev.name.clone().unwrap_or_else(|| default_name.clone()),
                compute_cap: None,
                sm_arch: None,
                vram_total_mib: dev.total_memory_bytes.map(|b| b / (1024 * 1024)),
                vram_free_mib: dev.available_memory_bytes.map(|b| b / (1024 * 1024)),
                pci_bus_id: None,
                unified_memory: dev.unified_memory.unwrap_or(true),
            })
            .collect();
    }

    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        return vec![DetectedGpu {
            backend: "metal".to_string(),
            index: 0,
            name: system
                .cpu
                .brand
                .clone()
                .unwrap_or_else(|| "Apple Silicon GPU".to_string()),
            compute_cap: None,
            sm_arch: None,
            vram_total_mib: Some(system.memory.total_bytes / (1024 * 1024)),
            vram_free_mib: Some(system.memory.available_bytes / (1024 * 1024)),
            pci_bus_id: None,
            unified_memory: true,
        }];
    }

    // 3. AMD ROCm via rocminfo / offload-arch on Linux.
    if let Some(gfx) = detect_rocm_gfx() {
        return vec![DetectedGpu {
            backend: "rocm".to_string(),
            index: 0,
            name: format!("AMD ROCm GPU ({gfx})"),
            compute_cap: None,
            sm_arch: Some(gfx),
            vram_total_mib: None,
            vram_free_mib: None,
            pci_bus_id: None,
            unified_memory: false,
        }];
    }

    Vec::new()
}

fn detect_rocm_gfx() -> Option<String> {
    if let Some(out) = command_stdout("offload-arch", &[]) {
        if let Some(first) = out.lines().map(str::trim).find(|l| l.starts_with("gfx")) {
            return Some(first.to_string());
        }
    }
    let out = command_stdout("rocminfo", &[])
        .or_else(|| command_stdout("/opt/rocm/bin/rocminfo", &[]))?;
    for line in out.lines() {
        if let Some(pos) = line.find("gfx") {
            let token: String = line[pos..]
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric())
                .collect();
            if token.len() > 3 {
                return Some(token);
            }
        }
    }
    None
}

fn collect_cuda_env(gpus: &[DetectedGpu]) -> CudaEnvInfo {
    let mut unique_caps: Vec<(u32, u32)> = gpus
        .iter()
        .filter(|g| g.backend == "cuda")
        .filter_map(|g| g.compute_cap)
        .collect();
    unique_caps.sort_unstable();
    unique_caps.dedup();

    let cuda_device_order = std::env::var("CUDA_DEVICE_ORDER")
        .ok()
        .filter(|s| !s.is_empty());
    let cuda_device_order_source = if crate::cuda_device_order_was_defaulted() {
        "CLI default".to_string()
    } else if cuda_device_order.is_some() {
        "from env".to_string()
    } else {
        "unset".to_string()
    };

    CudaEnvInfo {
        cuda_device_order,
        cuda_device_order_source,
        cuda_visible_devices: std::env::var("CUDA_VISIBLE_DEVICES")
            .ok()
            .filter(|s| !s.is_empty()),
        cuda_home: std::env::var("CUDA_HOME").ok().filter(|s| !s.is_empty()),
        cuda_compute_cap: std::env::var("CUDA_COMPUTE_CAP")
            .ok()
            .filter(|s| !s.is_empty()),
        hanzo_cuda_archs: std::env::var("HANZO_CUDA_ARCHS")
            .ok()
            .filter(|s| !s.is_empty()),
        heterogeneous_gpus: unique_caps.len() > 1,
    }
}

pub(crate) fn recommend_serve_command(
    _platform: &PlatformInfo,
    compiled: &CompiledFeatures,
    gpus: &[DetectedGpu],
    cuda_env: &CudaEnvInfo,
) -> RecommendedServe {
    let mut flags = Vec::new();
    let mut notes = Vec::new();
    let mut rebuild_command = None;

    let cuda_gpus: Vec<&DetectedGpu> = gpus.iter().filter(|g| g.backend == "cuda").collect();
    if !cuda_gpus.is_empty() {
        if !compiled.cuda {
            rebuild_command = Some("./scripts/build.sh".to_string());
            notes.push(
                "NVIDIA GPU detected but binary was compiled without `cuda`; rebuild with `./scripts/build.sh` (or `make build`).".to_string(),
            );
        }

        // Pick best GPU by highest compute capability, then largest VRAM, then lowest index.
        let best = cuda_gpus
            .iter()
            .copied()
            .max_by_key(|g| {
                (
                    g.compute_cap.unwrap_or((0, 0)),
                    g.vram_total_mib.unwrap_or(0),
                    std::cmp::Reverse(g.index),
                )
            })
            .expect("cuda_gpus is non-empty");

        let max_cc = best
            .compute_cap
            .map(|(maj, min)| maj * 10 + min)
            .unwrap_or(0);
        flags.push("--paged-attn on".to_string());
        if max_cc >= 89 {
            flags.push("--pa-cache-type f8e4m3".to_string());
        }
        if best.unified_memory {
            flags.push("--pa-memory-fraction 0.80".to_string());
            notes.push(
                "Unified-memory NVIDIA GPU detected; 0.80 KV-cache fraction leaves headroom for host OS.".to_string(),
            );
        } else {
            flags.push("--pa-memory-fraction 0.90".to_string());
        }

        let mut env_prefix = String::new();
        if cuda_env.heterogeneous_gpus {
            env_prefix = format!(
                "CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={} ",
                best.index
            );
            notes.push(format!(
                "Heterogeneous GPUs detected; pinned to GPU {} ({}{}) by PCI bus order. Drop CUDA_VISIBLE_DEVICES only when serving across matched GPUs.",
                best.index,
                best.name,
                best.sm_arch
                    .as_deref()
                    .map(|s| format!(", {s}"))
                    .unwrap_or_default()
            ));
        } else if cuda_gpus.len() > 1 {
            notes.push(format!(
                "{} NVIDIA GPUs detected; CLI defaults CUDA_DEVICE_ORDER=PCI_BUS_ID so CUDA_VISIBLE_DEVICES matches nvidia-smi indices.",
                cuda_gpus.len()
            ));
        }

        if compiled.cuda && max_cc >= 80 && !compiled.flash_attn {
            notes.push(
                "GPU supports FlashAttention v2; rebuild with `./scripts/build.sh` to enable `flash-attn`.".to_string(),
            );
        }

        let command = format!(
            "{env_prefix}hanzo-engine serve -m <MODEL> {}",
            flags.join(" ")
        );
        return RecommendedServe {
            command,
            flags,
            rebuild_command,
            notes,
        };
    }

    if let Some(metal) = gpus.iter().find(|g| g.backend == "metal") {
        if !compiled.metal {
            rebuild_command = Some("./scripts/build.sh".to_string());
            notes.push(
                "Apple Silicon GPU detected but binary was compiled without `metal`; rebuild with `./scripts/build.sh` (or `make build`).".to_string(),
            );
        }
        flags.push("--paged-attn on".to_string());
        flags.push("--pa-memory-fraction 0.80".to_string());
        if metal.vram_total_mib.is_some_and(|m| m <= 24 * 1024) {
            flags.push("--isq q4k".to_string());
            notes.push(
                "<=24 GiB unified memory detected; `--isq q4k` fits larger models comfortably."
                    .to_string(),
            );
        }
        let command = format!("hanzo-engine serve -m <MODEL> {}", flags.join(" "));
        return RecommendedServe {
            command,
            flags,
            rebuild_command,
            notes,
        };
    }

    if gpus.iter().any(|g| g.backend == "rocm") {
        if !compiled.rocm {
            rebuild_command = Some("./scripts/build.sh".to_string());
            notes.push(
                "AMD ROCm GPU detected but binary was compiled without `rocm`; rebuild with `./scripts/build.sh`.".to_string(),
            );
        }
        flags.push("--paged-attn on".to_string());
        let command = format!("hanzo-engine serve -m <MODEL> {}", flags.join(" "));
        return RecommendedServe {
            command,
            flags,
            rebuild_command,
            notes,
        };
    }

    // CPU fallback
    flags.push("--cpu".to_string());
    flags.push("--isq q4k".to_string());
    notes.push("No GPU detected; using CPU inference with Q4K in-situ quantization.".to_string());
    let command = format!("hanzo-engine serve -m <MODEL> {}", flags.join(" "));
    RecommendedServe {
        command,
        flags,
        rebuild_command,
        notes,
    }
}

fn command_stdout(cmd: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(cmd).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8(output.stdout).ok()?;
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

#[cfg(target_os = "windows")]
fn command_stdout_any(cmds: &[&str], args: &[&str]) -> Option<String> {
    for cmd in cmds {
        if let Some(output) = command_stdout(cmd, args) {
            return Some(output);
        }
    }
    None
}

#[cfg(not(target_os = "windows"))]
fn command_stdout_any(cmds: &[&str], args: &[&str]) -> Option<String> {
    command_stdout(cmds.first()?, args)
}

fn nvcc_version() -> Option<String> {
    let output = command_stdout_any(&["nvcc", "nvcc.exe"], &["--version"])?;
    for line in output.lines() {
        let trimmed = line.trim();
        if trimmed.contains("release") {
            // Extract just the version part like "12.2"
            if let Some(idx) = trimmed.find("release") {
                let after = &trimmed[idx + 8..];
                if let Some(end) = after.find(',') {
                    return Some(after[..end].trim().to_string());
                }
            }
            return Some(trimmed.to_string());
        }
    }
    output.lines().next().map(|line| line.trim().to_string())
}

fn nvidia_driver_version() -> Option<String> {
    let output = command_stdout_any(
        &["nvidia-smi", "nvidia-smi.exe"],
        &["--query-gpu=driver_version", "--format=csv,noheader"],
    )?;
    let mut versions: Vec<&str> = output
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect();
    versions.sort();
    versions.dedup();
    if versions.is_empty() {
        return None;
    }
    Some(versions.join(", "))
}

fn xcode_version() -> Option<String> {
    let output = command_stdout("xcodebuild", &["-version"])?;
    let mut lines = output
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty());
    let xcode = lines.next()?;
    let build = lines.next();
    let mut version = xcode.to_string();
    if let Some(build) = build {
        version.push_str(" (");
        version.push_str(build);
        version.push(')');
    }
    Some(version)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_platform(os: &str, arch: &str) -> PlatformInfo {
        PlatformInfo {
            os: os.to_string(),
            arch: arch.to_string(),
            target: format!("{arch}-unknown-{os}"),
            git_revision: "deadbeef".to_string(),
            compiled_cuda_archs: vec![],
        }
    }

    fn empty_features() -> CompiledFeatures {
        CompiledFeatures {
            cuda: false,
            metal: false,
            accelerate: false,
            flash_attn: false,
            flash_attn_v3: false,
            cudnn: false,
            nccl: false,
            cutlass_nvfp4: false,
            cutlass_nvfp4_archs: vec![],
            cutlass_fp8: false,
            cutlass_fp8_archs: vec![],
            rocm: false,
            vulkan: false,
            mkl: false,
        }
    }

    fn default_cuda_env(heterogeneous_gpus: bool) -> CudaEnvInfo {
        CudaEnvInfo {
            cuda_device_order: Some("PCI_BUS_ID".to_string()),
            cuda_device_order_source: "CLI default".to_string(),
            cuda_visible_devices: None,
            cuda_home: Some("/usr/local/cuda".to_string()),
            cuda_compute_cap: None,
            hanzo_cuda_archs: None,
            heterogeneous_gpus,
        }
    }

    #[test]
    fn parse_nvidia_smi_heterogeneous_discrete_gpus() {
        let csv = "\
0, NVIDIA GeForce RTX 4090, 8.9, 24564, 24100, 00000000:01:00.0
1, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 12.0, 97887, 96500, 00000000:41:00.0
";
        let gpus = parse_nvidia_smi_gpus(csv, None);
        assert_eq!(gpus.len(), 2);
        assert_eq!(gpus[0].index, 0);
        assert_eq!(gpus[0].sm_arch.as_deref(), Some("sm_89"));
        assert_eq!(gpus[0].vram_total_mib, Some(24564));
        assert_eq!(gpus[0].pci_bus_id.as_deref(), Some("00000000:01:00.0"));
        assert!(!gpus[0].unified_memory);

        assert_eq!(gpus[1].index, 1);
        assert_eq!(gpus[1].sm_arch.as_deref(), Some("sm_120"));
        assert_eq!(gpus[1].vram_total_mib, Some(97887));
        assert_eq!(gpus[1].pci_bus_id.as_deref(), Some("00000000:41:00.0"));
    }

    #[test]
    fn parse_nvidia_smi_unified_memory_gb10() {
        let csv = "0, NVIDIA GB10, 12.1, [N/A], [N/A], 0000000F:01:00.0\n";
        let ram_bytes = 128_u64 * 1024 * 1024 * 1024;
        let gpus = parse_nvidia_smi_gpus(csv, Some(ram_bytes));
        assert_eq!(gpus.len(), 1);
        assert_eq!(gpus[0].sm_arch.as_deref(), Some("sm_121"));
        assert!(gpus[0].unified_memory);
        assert_eq!(gpus[0].vram_total_mib, Some(128 * 1024));
        assert_eq!(gpus[0].pci_bus_id.as_deref(), Some("0000000F:01:00.0"));
    }

    #[test]
    fn recommend_serve_heterogeneous_cuda_pins_highest_sm_gpu() {
        let csv = "\
0, NVIDIA GeForce RTX 4090, 8.9, 24564, 24100, 00000000:01:00.0
1, NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 12.0, 97887, 96500, 00000000:41:00.0
";
        let gpus = parse_nvidia_smi_gpus(csv, None);
        let mut features = empty_features();
        features.cuda = true;
        features.flash_attn = true;
        features.cudnn = true;

        let rec = recommend_serve_command(
            &sample_platform("linux", "x86_64"),
            &features,
            &gpus,
            &default_cuda_env(true),
        );
        assert!(rec.rebuild_command.is_none());
        assert!(rec
            .command
            .starts_with("CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 hanzo-engine serve"));
        assert!(rec.flags.iter().any(|f| f == "--pa-cache-type f8e4m3"));
    }

    #[test]
    fn recommend_serve_cuda_gpu_on_cpu_build_prompts_rebuild() {
        let csv = "0, NVIDIA GB10, 12.1, [N/A], [N/A], 0000000F:01:00.0\n";
        let gpus = parse_nvidia_smi_gpus(csv, Some(128 * 1024 * 1024 * 1024));
        let rec = recommend_serve_command(
            &sample_platform("linux", "aarch64"),
            &empty_features(),
            &gpus,
            &default_cuda_env(false),
        );
        assert_eq!(rec.rebuild_command.as_deref(), Some("./scripts/build.sh"));
        assert!(rec.flags.iter().any(|f| f == "--pa-memory-fraction 0.80"));
    }

    #[test]
    fn recommend_serve_apple_metal_and_cpu_fallback() {
        let metal_gpu = vec![DetectedGpu {
            backend: "metal".to_string(),
            index: 0,
            name: "Apple M3 Max".to_string(),
            compute_cap: None,
            sm_arch: None,
            vram_total_mib: Some(64 * 1024),
            vram_free_mib: Some(48 * 1024),
            pci_bus_id: None,
            unified_memory: true,
        }];
        let mut metal_feats = empty_features();
        metal_feats.metal = true;
        metal_feats.accelerate = true;
        let rec_metal = recommend_serve_command(
            &sample_platform("macos", "aarch64"),
            &metal_feats,
            &metal_gpu,
            &default_cuda_env(false),
        );
        assert!(rec_metal.rebuild_command.is_none());
        assert!(rec_metal.command.contains("--paged-attn on"));
        assert!(!rec_metal.flags.iter().any(|f| f == "--isq q4k"));

        let rec_cpu = recommend_serve_command(
            &sample_platform("linux", "x86_64"),
            &empty_features(),
            &[],
            &default_cuda_env(false),
        );
        assert!(rec_cpu.command.contains("--cpu"));
        assert!(rec_cpu.command.contains("--isq q4k"));
    }

    #[test]
    fn core_feature_matrix_includes_all_expected_keys() {
        let mut f = empty_features();
        f.cuda = true;
        f.flash_attn = true;
        f.cudnn = true;
        f.cutlass_nvfp4 = true;
        f.cutlass_nvfp4_archs = vec!["sm120a".to_string(), "sm121a".to_string()];
        f.cutlass_fp8 = true;
        f.cutlass_fp8_archs = vec!["sm120a".to_string(), "sm121a".to_string()];
        let keys: Vec<&str> = f.core_matrix().into_iter().map(|(k, _)| k).collect();
        assert_eq!(
            keys,
            vec![
                "cuda",
                "metal",
                "flash-attn",
                "cudnn",
                "cutlass-nvfp4",
                "cutlass-fp8"
            ]
        );
        assert!(f.enabled_names().contains(&"cutlass-nvfp4"));
        assert!(f.enabled_names().contains(&"cutlass-fp8"));
        assert_eq!(
            f.format_core_matrix(),
            "cuda=on  metal=off  flash-attn=on  cudnn=on  cutlass-nvfp4=sm120a,sm121a  cutlass-fp8=sm120a,sm121a"
        );
    }

    #[test]
    fn core_feature_matrix_formats_single_sm_and_off_cleanly() {
        let mut f = empty_features();
        f.cuda = true;
        f.cutlass_nvfp4 = true;
        f.cutlass_nvfp4_archs = vec!["sm120a".to_string()];
        assert_eq!(
            f.format_core_matrix(),
            "cuda=on  metal=off  flash-attn=off  cudnn=off  cutlass-nvfp4=sm120a  cutlass-fp8=off"
        );
    }
}

/// Probe Linux `/dev/accel/accel0` (AMD XDNA / XDNA2 NPU) readiness: device access,
/// XRT userspace runtime (`xrt-smi` / `libxrt_coreutil.so`), and locked-memory limit.
fn check_amd_xdna_npu_readiness() -> Option<DoctorCheck> {
    #[cfg(target_os = "linux")]
    {
        let accel = std::path::Path::new("/dev/accel/accel0");
        if !accel.exists() {
            return None;
        }
        let accessible = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(accel)
            .is_ok();
        let has_xrt = Command::new("which")
            .arg("xrt-smi")
            .output()
            .is_ok_and(|o| o.status.success())
            || std::path::Path::new("/usr/lib/x86_64-linux-gnu/libxrt_coreutil.so").exists()
            || std::path::Path::new("/usr/lib/x86_64-linux-gnu/libxrt_coreutil.so.2").exists();
        let memlock_ok = {
            let mut rl = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            let ok = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rl) } == 0;
            ok && (rl.rlim_cur == libc::RLIM_INFINITY || rl.rlim_cur >= 1024 * 1024 * 1024)
        };
        let mut missing = Vec::new();
        if !accessible {
            missing.push("access to /dev/accel/accel0 (add user to `render` group)");
        }
        if !has_xrt {
            missing.push("XRT runtime (`sudo apt install libxrt2 libxrt-npu2 libxrt-dev libxrt-utils libxrt-utils-npu uuid-dev`)");
        }
        if !memlock_ok {
            missing.push("locked memory >= 1 GiB (`prlimit --pid $$ --memlock=unlimited:unlimited`)");
        }
        if missing.is_empty() {
            Some(DoctorCheck {
                name: "npu_xdna".to_string(),
                status: DoctorStatus::Ok,
                message: "AMD XDNA/XDNA2 NPU ready (/dev/accel/accel0 + XRT + memlock)".to_string(),
                suggestion: None,
            })
        } else {
            Some(DoctorCheck {
                name: "npu_xdna".to_string(),
                status: DoctorStatus::Warn,
                message: format!("AMD XDNA/XDNA2 NPU detected at /dev/accel/accel0, missing: {}", missing.join("; ")),
                suggestion: Some("Install XRT packages and raise RLIMIT_MEMLOCK to enable NPU offload.".to_string()),
            })
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}
