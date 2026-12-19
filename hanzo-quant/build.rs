#[cfg(feature = "cuda")]
#[allow(unused)]
fn cuda_version_from_build_system() -> (usize, usize) {
    let nvcc = std::env::var_os("NVCC").unwrap_or_else(|| std::ffi::OsString::from("nvcc"));
    let output = std::process::Command::new(&nvcc)
        .arg("--version")
        .output()
        .unwrap_or_else(|e| panic!("Failed to execute `{}`: {e}", nvcc.to_string_lossy()));

    if !output.status.success() {
        panic!(
            "`nvcc --version` failed.\nstdout:\n{}\n\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let version_number = stdout
        .lines()
        .find_map(|line| {
            let idx = line.find("release ")?;
            let rest = &line[idx + "release ".len()..];
            rest.split([',', ' ']).next()
        })
        .unwrap_or_else(|| panic!("Could not parse CUDA version from `nvcc --version`:\n{stdout}"));

    let mut parts = version_number.split('.');
    let major: usize = parts
        .next()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| panic!("Unsupported cuda toolkit version: `{version_number}`"));
    let minor: usize = parts
        .next()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| panic!("Unsupported cuda toolkit version: `{version_number}`"));
    if major < 11 || (major == 11 && minor < 4) {
        panic!("Unsupported cuda toolkit version: `{version_number}`. Minimum supported is 11.4.");
    }
    (major, minor)
}

/// CUTLASS commit carrying the sm_120 block-scaled and blockwise collectives
/// the NVFP4 and block-FP8 libs build on.
#[cfg(feature = "cuda")]
const CUTLASS_COMMIT: &str = "b46b16d003484063bca4ed365e44095c4c6ed633";

/// Canonical declarative specification for every NVIDIA GPU generation supported
/// by hanzo-engine's universal CUDA fat binary.
///
/// - `sm_80`: Ampere (A100), baseline + `compute_80` PTX forward-compat
/// - `sm_86`: Ampere Workstation/Consumer (RTX 3090 / RTX A6000 / A10 / A40)
/// - `sm_89`: Ada Lovelace (RTX 4090/L40S)
/// - `sm_90a`: Hopper (H100/H200)
/// - `sm_100a`: Blackwell Data Center (B200/GB200) — `cutlass_sm12x_minor: None` so
///   SM12x warp-level MMA collectives are cleanly excluded (avoids `INVALID_PTX`;
///   uses CUDA WMMA/vecmat & SIMT kernels until SM100 UMMA collectives land)
/// - `sm_103a`: Blackwell Ultra (B300/GB300 / DGX Station GB300, CUDA >= 13.0) —
///   `cutlass_sm12x_minor: None` (treated identically to `sm_100a`: PTX/cuBLASLt/WMMA,
///   never dispatched `sm_120a`/`sm_121a` warp-MMA cubins)
/// - `sm_110`: NVIDIA Thor / IGX Thor 7000 iGPU (CUDA >= 13.0) — `cutlass_sm12x_minor: None`
///   so SM12x warp-MMA cubins are never dispatched to Thor (uses native `sm_110` + `compute_80`
///   PTX standard kernels, while paired discrete `sm_120` GPUs in the same host dispatch `sm_120a`)
/// - `sm_120a`: Blackwell Workstation/Desktop (RTX PRO 6000 / RTX 5090, CUDA >= 12.8)
/// - `sm_121a`: Blackwell DGX Spark GB10 (CUDA >= 13.0)
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CudaArchSpec {
    base: usize,
    sm_arch: &'static str,
    compute_arch: &'static str,
    cudaforge_arch: &'static str,
    min_cuda: (usize, usize),
    emit_ptx: bool,
    cutlass_sm12x_minor: Option<usize>,
}

#[cfg(feature = "cuda")]
const UNIVERSAL_CUDA_ARCHS: &[CudaArchSpec] = &[
    CudaArchSpec {
        base: 80,
        sm_arch: "sm_80",
        compute_arch: "compute_80",
        cudaforge_arch: "80",
        min_cuda: (11, 4),
        emit_ptx: true,
        cutlass_sm12x_minor: None,
    },
    CudaArchSpec {
        base: 86,
        sm_arch: "sm_86",
        compute_arch: "compute_86",
        cudaforge_arch: "86",
        min_cuda: (11, 4),
        emit_ptx: false,
        cutlass_sm12x_minor: None,
    },
    CudaArchSpec {
        base: 89,
        sm_arch: "sm_89",
        compute_arch: "compute_89",
        cudaforge_arch: "89",
        min_cuda: (11, 8),
        emit_ptx: false,
        cutlass_sm12x_minor: None,
    },
    CudaArchSpec {
        base: 90,
        sm_arch: "sm_90a",
        compute_arch: "compute_90a",
        cudaforge_arch: "90a",
        min_cuda: (12, 0),
        emit_ptx: false,
        cutlass_sm12x_minor: None,
    },
    CudaArchSpec {
        base: 100,
        sm_arch: "sm_100a",
        compute_arch: "compute_100a",
        cudaforge_arch: "100a",
        min_cuda: (12, 8),
        emit_ptx: false,
        cutlass_sm12x_minor: None,
    },
    CudaArchSpec {
        base: 103,
        sm_arch: "sm_103a",
        compute_arch: "compute_103a",
        cudaforge_arch: "103a",
        min_cuda: (13, 0),
        emit_ptx: false,
        cutlass_sm12x_minor: None,
    },
    CudaArchSpec {
        base: 110,
        sm_arch: "sm_110",
        compute_arch: "compute_110",
        cudaforge_arch: "110",
        min_cuda: (13, 0),
        emit_ptx: false,
        cutlass_sm12x_minor: None,
    },
    CudaArchSpec {
        base: 120,
        sm_arch: "sm_120a",
        compute_arch: "compute_120a",
        cudaforge_arch: "120a",
        min_cuda: (12, 8),
        emit_ptx: false,
        cutlass_sm12x_minor: Some(0),
    },
    CudaArchSpec {
        base: 121,
        sm_arch: "sm_121a",
        compute_arch: "compute_121a",
        cudaforge_arch: "121a",
        min_cuda: (13, 0),
        emit_ptx: false,
        cutlass_sm12x_minor: Some(1),
    },
];

#[cfg(feature = "cuda")]
#[derive(Clone, Debug)]
struct ResolvedCudaArch {
    base: usize,
    sm_arch: String,
    compute_arch: String,
    cudaforge_arch: String,
    emit_ptx: bool,
    spec: Option<&'static CudaArchSpec>,
}

#[cfg(feature = "cuda")]
impl ResolvedCudaArch {
    fn from_spec(spec: &'static CudaArchSpec) -> Self {
        Self {
            base: spec.base,
            sm_arch: spec.sm_arch.to_string(),
            compute_arch: spec.compute_arch.to_string(),
            cudaforge_arch: spec.cudaforge_arch.to_string(),
            emit_ptx: spec.emit_ptx,
            spec: Some(spec),
        }
    }

    fn gencode_cubin(&self) -> String {
        format!("-gencode=arch={},code={}", self.compute_arch, self.sm_arch)
    }

    fn gencode_ptx(&self) -> String {
        format!(
            "-gencode=arch={},code={}",
            self.compute_arch, self.compute_arch
        )
    }
}

#[cfg(feature = "cuda")]
fn cuda_ver_ge(actual: (usize, usize), required: (usize, usize)) -> bool {
    actual.0 > required.0 || (actual.0 == required.0 && actual.1 >= required.1)
}

#[cfg(feature = "cuda")]
fn lookup_cuda_arch_spec(base: usize) -> Option<&'static CudaArchSpec> {
    UNIVERSAL_CUDA_ARCHS.iter().find(|s| s.base == base)
}

fn main() -> Result<(), String> {
    // Declare expected cfg values for check-cfg lint
    println!("cargo::rustc-check-cfg=cfg(has_marlin_kernels)");
    println!("cargo::rustc-check-cfg=cfg(has_blockwise_fp8_kernels)");
    println!("cargo::rustc-check-cfg=cfg(has_scalar_fp8_kernels)");
    println!("cargo::rustc-check-cfg=cfg(has_vector_fp8_kernels)");
    println!("cargo::rustc-check-cfg=cfg(has_mxfp4_kernels)");
    println!("cargo::rustc-check-cfg=cfg(has_mxfp4_wmma_kernels)");
    println!("cargo::rustc-check-cfg=cfg(has_nvfp4_kernels)");
    println!("cargo::rustc-check-cfg=cfg(has_nvfp4_wmma_kernels)");
    println!("cargo::rustc-check-cfg=cfg(has_nvfp4_cutlass_kernels)");
    println!("cargo::rustc-check-cfg=cfg(has_nvfp4_cutlass_sm120)");
    println!("cargo::rustc-check-cfg=cfg(has_nvfp4_cutlass_sm121)");
    println!("cargo::rustc-check-cfg=cfg(nvfp4_cutlass_sm, values(\"120\", \"121\"))");
    println!("cargo::rustc-check-cfg=cfg(has_blockwise_fp8_cutlass_kernels)");
    println!("cargo::rustc-check-cfg=cfg(has_blockwise_fp8_cutlass_sm120)");
    println!("cargo::rustc-check-cfg=cfg(has_blockwise_fp8_cutlass_sm121)");
    println!("cargo::rustc-check-cfg=cfg(blockwise_fp8_cutlass_sm, values(\"120\", \"121\"))");

    #[cfg(feature = "cuda")]
    {
        use std::{path::PathBuf, vec};
        const CUDA_NVCC_FLAGS: Option<&'static str> = option_env!("CUDA_NVCC_FLAGS");

        println!("cargo:rerun-if-changed=build.rs");
        println!("cargo:rerun-if-env-changed=CUDA_NVCC_FLAGS");
        ensure_real_nvcc();
        let build_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
        let target = std::env::var("TARGET").unwrap();
        let (cuda_major, cuda_minor) = cuda_version_from_build_system();

        let cuda_archs = resolve_cuda_archs((cuda_major, cuda_minor));
        if cuda_archs.len() > 1 {
            let list: Vec<&str> = cuda_archs.iter().map(|a| a.sm_arch.as_str()).collect();
            println!(
                "cargo:warning=hanzo-quant: building multi-SM CUDA fat binary for {}",
                list.join(", ")
            );
        }

        let mut builder = apply_cuda_archs(
            cudaforge::KernelBuilder::new()
                .source_glob("kernels/*/*.cu")
                .out_dir(build_dir.join("quant"))
                .arg("-std=c++17")
                .arg("-O3")
                .arg("-U__CUDA_NO_HALF_OPERATORS__")
                .arg("-U__CUDA_NO_HALF_CONVERSIONS__")
                .arg("-U__CUDA_NO_HALF2_OPERATORS__")
                .arg("-U__CUDA_NO_BFLOAT16_CONVERSIONS__")
                .arg("--expt-relaxed-constexpr")
                .arg("--expt-extended-lambda")
                .arg("--use_fast_math")
                .arg("--verbose")
                .arg("--compiler-options")
                .arg("-fPIC"),
            &cuda_archs,
        );

        let min_compute_cap = cuda_archs.first().map(|a| a.base).unwrap_or(80);
        // ======== Handle optional kernel compilation via rustc-cfg flags
        // Require the lowest target SM in a fat binary to be >= 80 before compiling
        // Ampere+ Marlin/FP8/WMMA kernels into the shared archive.
        let cc_over_80 = min_compute_cap >= 80;

        if cc_over_80 {
            println!("cargo:rustc-cfg=has_marlin_kernels");
            println!("cargo:rustc-cfg=has_blockwise_fp8_kernels");
            println!("cargo:rustc-cfg=has_scalar_fp8_kernels");
            println!("cargo:rustc-cfg=has_vector_fp8_kernels");
            // WMMA tensor core MXFP4 kernel (FP16/BF16 WMMA requires SM >= 80)
            println!("cargo:rustc-cfg=has_mxfp4_wmma_kernels");
            println!("cargo:rustc-cfg=has_nvfp4_wmma_kernels");
        }
        // MXFP4 and NVFP4 are always enabled with CUDA (LUT-based dequantization in registers)
        println!("cargo:rustc-cfg=has_mxfp4_kernels");
        println!("cargo:rustc-cfg=has_nvfp4_kernels");

        let mut excluded_files = if cc_over_80 {
            vec!["dummy_*.cu", "*_dummy.cu"]
        } else {
            vec!["marlin_*.cu", "*_fp8.cu", "*_fp8_gemm.cu", "*_wmma.cu"]
        };
        // The block-scaled path needs CUTLASS headers and sm_120a/sm_121a, so it has its own builder.
        excluded_files.push("nvfp4_cutlass.cu");
        excluded_files.push("nvfp4_quantize.cu");
        // The activation quantizers must not take --use_fast_math: they have their own builder.
        excluded_files.push("quantize/*");
        excluded_files.push("blockwise_fp8_cutlass/*");
        // Routed experts build without fast math (route/combine in quantize lib, CUTLASS grouped GEMMs per SM12x).
        excluded_files.push("moe/*");
        builder = builder.exclude(&excluded_files);

        // https://github.com/hanzoai/engine/issues/286
        if let Some(cuda_nvcc_flags_env) = CUDA_NVCC_FLAGS {
            builder = builder.arg("--compiler-options");
            builder = builder.arg(cuda_nvcc_flags_env);
        }

        // https://github.com/hanzoai/engine/issues/588
        let out_file = if target.contains("msvc") {
            // Windows case
            build_dir.join("hanzoquant.lib")
        } else {
            build_dir.join("libhanzoquant.a")
        };
        builder
            .build_lib(out_file)
            .expect("Build mistral quant lib failed!");

        // Activation quantizers + SM-agnostic MoE helpers (route, combine, nvfp4 activation quantizer):
        // bit-exact with the served kernels, so no --use_fast_math and --fmad=false.
        // Compiled once across ALL target SMs so dual sm_120a + sm_121a CUTLASS libs share them
        // with zero symbol collisions.
        let mut quantize_builder = apply_cuda_archs(
            cudaforge::KernelBuilder::new()
                .source_files([
                    "kernels/quantize/fp8.cu",
                    "kernels/quantize/nvfp4.cu",
                    "kernels/nvfp4_cutlass/nvfp4_quantize.cu",
                    "kernels/moe/route.cu",
                    "kernels/moe/combine.cu",
                ])
                .watch(["kernels/quantize", "kernels/moe", "kernels/nvfp4_cutlass"])
                .out_dir(build_dir.join("quantize"))
                .arg("-std=c++17")
                .arg("-O3")
                .arg("-U__CUDA_NO_HALF_OPERATORS__")
                .arg("-U__CUDA_NO_HALF_CONVERSIONS__")
                .arg("-U__CUDA_NO_HALF2_OPERATORS__")
                .arg("-U__CUDA_NO_BFLOAT16_CONVERSIONS__")
                .arg("--expt-relaxed-constexpr")
                .arg("--expt-extended-lambda")
                .arg("--fmad=false")
                .arg("--compiler-options")
                .arg("-fPIC"),
            &cuda_archs,
        );
        if let Some(cuda_nvcc_flags_env) = CUDA_NVCC_FLAGS {
            quantize_builder = quantize_builder
                .arg("--compiler-options")
                .arg(cuda_nvcc_flags_env);
        }
        let quantize_lib = if target.contains("msvc") {
            build_dir.join("hanzoquantize.lib")
        } else {
            build_dir.join("libhanzoquantize.a")
        };
        quantize_builder
            .build_lib(quantize_lib)
            .expect("Build hanzo activation quantizers failed!");

        println!("cargo:rustc-link-search={}", build_dir.display());
        println!("cargo:rustc-cfg=feature=\"cuda-{cuda_major}0{cuda_minor}0\"");

        // Collect all Linux SM12x CUTLASS targets (sm_120a and/or sm_121a) present in `cuda_archs`.
        // `sm_100a` has `cutlass_sm12x_minor: None` and is cleanly excluded here.
        let cutlass_targets: Vec<&CudaArchSpec> = if target.contains("linux") {
            cuda_archs
                .iter()
                .filter_map(|a| a.spec)
                .filter(|s| {
                    s.cutlass_sm12x_minor.is_some()
                        && cuda_ver_ge((cuda_major, cuda_minor), s.min_cuda)
                })
                .collect()
        } else {
            Vec::new()
        };

        if !cutlass_targets.is_empty() {
            let mut nvfp4_libs = Vec::new();
            let mut fp8_libs = Vec::new();
            let blockwise_pool = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .map_err(|e| e.to_string())?;

            for spec in &cutlass_targets {
                let sm_minor = spec.cutlass_sm12x_minor.expect("filtered above");
                let sm_tag = match sm_minor {
                    0 => "sm120a",
                    1 => "sm121a",
                    other => panic!("unexpected SM12x minor version: {other}"),
                };
                let nvfp4_define = format!("-DHANZO_NVFP4_TARGET_SM_MINOR={sm_minor}");
                let nvfp4_lib_name = format!("hanzonvfp4_{sm_tag}");
                let mut nvfp4_builder = cudaforge::KernelBuilder::new()
                    .source_files([
                        "kernels/nvfp4_cutlass/nvfp4_cutlass.cu",
                        "kernels/moe/nvfp4.cu",
                        "kernels/moe/fp8.cu",
                    ])
                    .watch(["kernels/nvfp4_cutlass", "kernels/quantize", "kernels/moe"])
                    .out_dir(build_dir.join(format!("nvfp4_cutlass_{sm_tag}")))
                    // Block-scaled MMA is a family-specific feature: plain sm_120/sm_121 will not do.
                    .compute_cap_arch(spec.cudaforge_arch)
                    .arg("-std=c++17")
                    .arg("-O3")
                    .arg(&nvfp4_define)
                    .arg("-U__CUDA_NO_BFLOAT16_CONVERSIONS__")
                    .arg("--expt-relaxed-constexpr")
                    .arg("--expt-extended-lambda")
                    // The epilogue folds the two global scales with explicit round-to-nearest
                    // multiplies, which a contraction would silently change.
                    .arg("--fmad=false")
                    .arg("--compiler-options")
                    .arg("-fPIC")
                    .with_cutlass(Some(CUTLASS_COMMIT));
                if let Some(cuda_nvcc_flags_env) = CUDA_NVCC_FLAGS {
                    nvfp4_builder = nvfp4_builder
                        .arg("--compiler-options")
                        .arg(cuda_nvcc_flags_env);
                }
                nvfp4_builder
                    .build_lib(build_dir.join(format!("lib{nvfp4_lib_name}.a")))
                    .unwrap_or_else(|e| {
                        panic!("Build hanzo NVFP4 block-scaled lib ({sm_tag}) failed: {e}")
                    });
                nvfp4_libs.push(nvfp4_lib_name);
                println!("cargo:rustc-cfg=has_nvfp4_cutlass_sm12{sm_minor}");
                println!("cargo:rustc-cfg=nvfp4_cutlass_sm=\"12{sm_minor}\"");

                let fp8_define = format!("-DHANZO_BLOCKWISE_FP8_TARGET_SM_MINOR={sm_minor}");
                let fp8_lib_name = format!("hanzoblockwisefp8_{sm_tag}");
                // The three sm_12x blockwise FP8 tiles (swap-AB, pingpong, cooperative), one per
                // translation unit. Default contraction (--fmad=true, no fast-math): the mainloop's
                // per-128-K promotion is a single FFMA, and splitting it rounds twice.
                let mut blockwise_builder = cudaforge::KernelBuilder::new()
                    .source_files([
                        "kernels/blockwise_fp8_cutlass/blockwise_fp8_cutlass.cu",
                        "kernels/blockwise_fp8_cutlass/swap.cu",
                        "kernels/blockwise_fp8_cutlass/pingpong.cu",
                        "kernels/blockwise_fp8_cutlass/cooperative.cu",
                    ])
                    .watch(["kernels/blockwise_fp8_cutlass"])
                    .out_dir(build_dir.join(format!("blockwise_fp8_cutlass_{sm_tag}")))
                    // Blockwise sm120 MMA is a family-specific feature: plain sm_120/sm_121 will not do.
                    .compute_cap_arch(spec.cudaforge_arch)
                    .arg("-std=c++17")
                    .arg("-O3")
                    .arg(&fp8_define)
                    .arg("-U__CUDA_NO_BFLOAT16_CONVERSIONS__")
                    .arg("--expt-relaxed-constexpr")
                    .arg("--expt-extended-lambda")
                    .arg("--compiler-options")
                    .arg("-fPIC")
                    .with_cutlass(Some(CUTLASS_COMMIT));
                if let Some(cuda_nvcc_flags_env) = CUDA_NVCC_FLAGS {
                    blockwise_builder = blockwise_builder
                        .arg("--compiler-options")
                        .arg(cuda_nvcc_flags_env);
                }
                // cudaforge compiles on rayon's global pool, which the main builder already
                // sized; a local one-thread pool keeps these multi-GB CUTLASS units serial.
                blockwise_pool
                    .install(|| {
                        blockwise_builder.build_lib(build_dir.join(format!("lib{fp8_lib_name}.a")))
                    })
                    .unwrap_or_else(|e| {
                        panic!("Build hanzo block-FP8 CUTLASS lib ({sm_tag}) failed: {e}")
                    });
                fp8_libs.push(fp8_lib_name);
                println!("cargo:rustc-cfg=has_blockwise_fp8_cutlass_sm12{sm_minor}");
                println!("cargo:rustc-cfg=blockwise_fp8_cutlass_sm=\"12{sm_minor}\"");
            }

            // Emit CUTLASS libs BEFORE `hanzoquantize` so GNU ld resolves `hanzo_moe_route` /
            // `hanzo_moe_combine` from `libhanzoquantize.a` cleanly in one pass.
            for lib in nvfp4_libs {
                println!("cargo:rustc-link-lib={lib}");
            }
            for lib in fp8_libs {
                println!("cargo:rustc-link-lib={lib}");
            }
            println!("cargo:rustc-cfg=has_nvfp4_cutlass_kernels");
            println!("cargo:rustc-cfg=has_blockwise_fp8_cutlass_kernels");
        } else if cuda_archs.iter().any(|a| matches!(a.base, 100 | 103)) {
            println!(
                "cargo:warning=CUDA sm_100a/sm_103a (B200/GB200/GB300) detected: CUTLASS NVFP4/FP8 SM12x warp-MMA kernels target sm_120a/sm_121a (`cutlass::arch::Sm120`), not SM100/SM103 UMMA; sm_100a/sm_103a use CUDA WMMA/vecmat & SIMT kernels cleanly."
            );
        }

        println!("cargo:rustc-link-lib=hanzoquant");
        println!("cargo:rustc-link-lib=hanzoquantize");
        println!("cargo:rustc-link-lib=dylib=cudart");

        if target.contains("msvc") {
            // nothing to link to
        } else if target.contains("apple")
            || target.contains("freebsd")
            || target.contains("openbsd")
        {
            println!("cargo:rustc-link-lib=dylib=c++");
        } else if target.contains("android") {
            println!("cargo:rustc-link-lib=dylib=c++_shared");
        } else {
            println!("cargo:rustc-link-lib=dylib=stdc++");
        }

        // cuTile needs CUDA >= 13.1: its JIT toolchain (`tileiras`) ships with 13.1+, not 13.0, so a
        // 13.0 build compiles but fails to JIT at runtime.
        let cuda_ge_131 = cuda_major > 13 || (cuda_major == 13 && cuda_minor >= 1);
        if std::env::var("CARGO_FEATURE_CUTILE").is_ok() {
            if !cuda_ge_131 {
                panic!(
                    "the `cutile` feature requires CUDA >= 13.1 to build (found {cuda_major}.{cuda_minor}); \
                     build without `--features cutile`"
                );
            }
        } else if cuda_ge_131 {
            println!(
                "cargo:warning=CUDA {cuda_major}.{cuda_minor} detected: enable the `cutile` feature for \
                 optimized kernels."
            );
        }

        Ok(())
    }

    #[cfg(feature = "metal")]
    {
        use std::path::PathBuf;
        use std::process::Command;
        use std::{env, str};

        const METAL_SOURCES: &[&str] = &[
            "bitwise",
            "blockwise_fp8",
            "bnb_dequantize",
            "f8q8",
            "flash_attn",
            "fused_glu",
            "hqq_dequantize",
            "hqq_bitpack",
            "moe",
            "mxfp4",
            "quantized",
            "rotary",
            "rmsnorm_residual",
            "scalar_fp8",
            "scan",
            "sdpa_with_sinks",
            "softcap",
            "softmax_with_sinks",
            "sort",
            "copy",
            "topk_logits",
            "lowbit_residual",
        ];
        const HEADER_SOURCES: [&str; 5] = ["utils", "bf16", "scan_impl", "sort_impl", "copy_impl"];
        // Include-only headers (not compiled directly, just tracked for changes)
        const INCLUDE_ONLY: [&str; 2] = ["float8", "float4"];
        for src in METAL_SOURCES {
            println!("cargo::rerun-if-changed=src/metal_kernels/{src}.metal");
        }
        for src in HEADER_SOURCES {
            println!("cargo::rerun-if-changed=src/metal_kernels/{src}.metal");
        }
        for src in INCLUDE_ONLY {
            println!("cargo::rerun-if-changed=src/metal_kernels/{src}.metal");
        }
        println!("cargo::rerun-if-changed=build.rs");

        // Check if precompilation should be skipped
        // https://github.com/hanzoai/engine/pull/1311#issuecomment-3001309885
        println!("cargo:rerun-if-env-changed=METAL_PRECOMPILE");
        let skip_precompile = env::var("METAL_PRECOMPILE")
            .map(|v| v == "0" || v.to_lowercase() == "false")
            .unwrap_or(false);

        if skip_precompile {
            println!("cargo:warning=Skipping Metal kernel precompilation (METAL_PRECOMPILE=0)");
            // Write a dummy metallib file to satisfy the include_bytes! macro
            let out_dir = PathBuf::from(std::env::var("OUT_DIR").map_err(|_| "OUT_DIR not set")?);
            std::fs::write(out_dir.join("hanzo_quant.metallib"), []).unwrap();
            std::fs::write(out_dir.join("hanzo_quant_ios.metallib"), []).unwrap();
            std::fs::write(out_dir.join("hanzo_quant_tvos.metallib"), []).unwrap();
            return Ok(());
        }

        /// The iOS simulator runs AIR built for its own platform, not the device's.
        fn ios_simulator() -> bool {
            std::env::var("TARGET").is_ok_and(|t| t.ends_with("-sim"))
        }

        enum Platform {
            MacOS,
            Ios,
            TvOS,
        }

        impl Platform {
            fn sdk(&self) -> &str {
                match self {
                    Platform::MacOS => "macosx",
                    Platform::Ios if ios_simulator() => "iphonesimulator",
                    Platform::Ios => "iphoneos",
                    Platform::TvOS => "appletvos",
                }
            }

            /// The oldest OS the library must load on. Without it the toolchain stamps the SDK's own
            /// version (Xcode 27 emits AIR v2.9 for iOS 27.2), which an iOS 26 device cannot load.
            fn min_os(&self) -> Option<&str> {
                match self {
                    Platform::MacOS => Some("-mmacosx-version-min=14.0"),
                    Platform::Ios if ios_simulator() => Some("-mios-simulator-version-min=18.0"),
                    Platform::Ios => Some("-mios-version-min=18.0"),
                    Platform::TvOS => Some("-mtvos-version-min=18.0"),
                }
            }

            fn metal_std(&self) -> &str {
                // Use Metal 3.1 unified standard for all platforms.
                // This fixes Xcode 26+ where the default Metal standard may be too low.
                // https://github.com/hanzoai/engine/issues/1844
                //
                // Note: tvOS devices with A15+ (Apple TV 4K 3rd gen) support Metal 3.1.
                match self {
                    Platform::MacOS | Platform::Ios | Platform::TvOS => "metal3.1",
                }
            }
        }

        fn compile(platform: Platform) -> Result<(), String> {
            let current_dir = env::current_dir().expect("Failed to get current directory");
            let out_dir = PathBuf::from(std::env::var("OUT_DIR").map_err(|_| "OUT_DIR not set")?);
            let working_directory = out_dir.to_string_lossy().to_string();
            let sources = current_dir.join("src").join("metal_kernels");

            // Compile metal to air
            let mut compile_air_cmd = Command::new("xcrun");
            compile_air_cmd
                .arg("--sdk")
                .arg(platform.sdk())
                .arg("metal")
                .arg(format!("-std={}", platform.metal_std()))
                .args(platform.min_os())
                .arg(format!("-working-directory={working_directory}"))
                .arg("-Wall")
                .arg("-Wextra")
                .arg("-O3")
                .arg("-c")
                .arg("-w");
            for metal_file in METAL_SOURCES {
                compile_air_cmd.arg(sources.join(format!("{metal_file}.metal")));
            }
            for metal_file in HEADER_SOURCES {
                compile_air_cmd.arg(sources.join(format!("{metal_file}.metal")));
            }
            // Run the Metal compiler once and fail the build on a nonzero exit.
            let status = compile_air_cmd
                .status()
                .expect("Failed to invoke metal compiler (metal -> air)");
            if !status.success() {
                panic!("Compiling metal -> air failed. Exit with status: {status}")
            }

            // Compile air to metallib
            let lib_name = match platform {
                Platform::MacOS => "hanzo_quant.metallib",
                Platform::Ios => "hanzo_quant_ios.metallib",
                Platform::TvOS => "hanzo_quant_tvos.metallib",
            };
            let metallib = out_dir.join(lib_name);
            let mut compile_metallib_cmd = Command::new("xcrun");
            // Keep the link step on the same SDK/std as the AIR compile step.
            compile_metallib_cmd
                .arg("--sdk")
                .arg(platform.sdk())
                .arg("metal")
                .arg(format!("-std={}", platform.metal_std()))
                .args(platform.min_os())
                .arg("-o")
                .arg(&metallib);

            for metal_file in METAL_SOURCES {
                compile_metallib_cmd.arg(out_dir.join(format!("{metal_file}.air")));
            }
            for metal_file in HEADER_SOURCES {
                compile_metallib_cmd.arg(out_dir.join(format!("{metal_file}.air")));
            }

            let status = compile_metallib_cmd
                .status()
                .expect("Failed to invoke metal linker (air -> metallib)");
            if !status.success() {
                panic!("Compiling air -> metallib failed. Exit with status: {status}")
            }

            Ok(())
        }

        compile(Platform::MacOS)?;
        compile(Platform::Ios)?;
        compile(Platform::TvOS)?;

        Ok(())
    }

    #[cfg(not(any(feature = "metal", feature = "cuda")))]
    Ok(())
}

#[cfg(feature = "cuda")]
fn parse_cuda_arch_token(raw: &str) -> Option<ResolvedCudaArch> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let normalized = if trimmed.contains('.') {
        trimmed.replace('.', "")
    } else {
        trimmed.to_string()
    };
    let parsed = cudaforge::GpuArch::parse(&normalized).ok()?;
    let base = parsed.base();
    if let Some(spec) = lookup_cuda_arch_spec(base) {
        return Some(ResolvedCudaArch::from_spec(spec));
    }
    let cudaforge_arch = parsed.to_string();
    Some(ResolvedCudaArch {
        base,
        sm_arch: format!("sm_{cudaforge_arch}"),
        compute_arch: format!("compute_{cudaforge_arch}"),
        cudaforge_arch,
        emit_ptx: false,
        spec: None,
    })
}

#[cfg(feature = "cuda")]
fn parse_cuda_arch_list(raw: &str, cuda_ver: (usize, usize)) -> Vec<ResolvedCudaArch> {
    let mut archs: Vec<ResolvedCudaArch> = raw
        .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
        .filter_map(parse_cuda_arch_token)
        .filter(|arch| {
            if let Some(spec) = arch.spec {
                if !cuda_ver_ge(cuda_ver, spec.min_cuda) {
                    println!(
                        "cargo:warning=hanzo-quant: skipping {} (requires CUDA >= {}.{}, found {}.{})",
                        spec.sm_arch, spec.min_cuda.0, spec.min_cuda.1, cuda_ver.0, cuda_ver.1
                    );
                    return false;
                }
            }
            true
        })
        .collect();
    archs.sort_by_key(|a| a.base);
    archs.dedup_by_key(|a| a.base);
    archs
}

#[cfg(feature = "cuda")]
fn detect_all_nvidia_smi_archs(cuda_ver: (usize, usize)) -> Vec<ResolvedCudaArch> {
    let output = match std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
        .output()
    {
        Ok(o) if o.status.success() => o,
        _ => return Vec::new(),
    };
    parse_cuda_arch_list(&String::from_utf8_lossy(&output.stdout), cuda_ver)
}

#[cfg(feature = "cuda")]
fn is_fatbin_enabled() -> bool {
    matches!(
        std::env::var("HANZO_CUDA_FATBIN").as_deref(),
        Ok("1" | "true" | "TRUE" | "yes" | "YES")
    )
}

#[cfg(feature = "cuda")]
fn resolve_cuda_archs(cuda_ver: (usize, usize)) -> Vec<ResolvedCudaArch> {
    println!("cargo:rerun-if-env-changed=HANZO_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=HANZO_CUDA_FATBIN");
    println!("cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP");

    if let Ok(raw) = std::env::var("HANZO_CUDA_ARCHS") {
        let archs = parse_cuda_arch_list(&raw, cuda_ver);
        if !archs.is_empty() {
            return archs;
        }
    }
    if is_fatbin_enabled() {
        let archs: Vec<ResolvedCudaArch> = UNIVERSAL_CUDA_ARCHS
            .iter()
            .filter(|s| cuda_ver_ge(cuda_ver, s.min_cuda))
            .map(ResolvedCudaArch::from_spec)
            .collect();
        if !archs.is_empty() {
            return archs;
        }
    }
    if let Ok(raw) = std::env::var("CUDA_COMPUTE_CAP") {
        let archs = parse_cuda_arch_list(&raw, cuda_ver);
        if !archs.is_empty() {
            return archs;
        }
    }
    let detected = detect_all_nvidia_smi_archs(cuda_ver);
    if !detected.is_empty() {
        return detected;
    }
    vec![ResolvedCudaArch::from_spec(&UNIVERSAL_CUDA_ARCHS[0])]
}

#[cfg(feature = "cuda")]
fn apply_cuda_archs(
    mut builder: cudaforge::KernelBuilder,
    archs: &[ResolvedCudaArch],
) -> cudaforge::KernelBuilder {
    if let Some((primary, extras)) = archs.split_last() {
        builder = builder.compute_cap_arch(&primary.cudaforge_arch);
        for arch in extras {
            builder = builder.arg(&arch.gencode_cubin());
        }
        for arch in archs {
            if arch.emit_ptx {
                builder = builder.arg(&arch.gencode_ptx());
            }
        }
    }
    builder
}

#[cfg(feature = "cuda")]
fn ensure_real_nvcc() {
    use std::path::PathBuf;
    if std::env::var_os("NVCC").is_some() {
        return;
    }
    let from_root = ["CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"]
        .iter()
        .filter_map(|k| std::env::var_os(k))
        .map(|r| PathBuf::from(r).join("bin").join("nvcc"))
        .find(|p| p.exists());
    let from_path = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths)
            .map(|d| d.join("nvcc"))
            .find(|p| p.exists())
    });
    if let Some(nvcc) = from_root.or(from_path) {
        if let Ok(real) = std::fs::canonicalize(&nvcc) {
            println!("cargo:warning=hanzo: pinning NVCC to {}", real.display());
            std::env::set_var("NVCC", real);
        }
    }
}
