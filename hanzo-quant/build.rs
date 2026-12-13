#[cfg(feature = "cuda")]
#[allow(unused)]
fn cuda_version_from_build_system() -> (usize, usize) {
    let output = std::process::Command::new("nvcc")
        .arg("--version")
        .output()
        .expect("Failed to execute `nvcc`");

    if !output.status.success() {
        panic!(
            "`nvcc --version` failed.\nstdout:\n{}\n\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    let version_line = stdout.lines().nth(3).unwrap();
    let release_section = version_line.split(", ").nth(1).unwrap();
    let version_number = release_section.split(' ').nth(1).unwrap();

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

/// Resolve the CUTLASS SM12x family-specific arch (`120a` for RTX 5090 / RTX PRO 6000 Blackwell,
/// `121a` for DGX Spark GB10) for block-scaled NVFP4 GEMM & fused MoE kernels.
///
/// - `sm_120a` (compute capability 12.0) requires CUDA >= 12.8 on Linux.
/// - `sm_121a` (compute capability 12.1, GB10) requires CUDA >= 13.0 on Linux.
/// - `sm_100a` (compute capability 10.0, B200/GB200) uses UMMA / tcgen05 (`cutlass::arch::Sm100`),
///   which is distinct from `cutlass::arch::Sm120` warp-level MMA; it returns `None` here so it
///   uses the CUDA WMMA/vecmat NVFP4 kernels cleanly with an explicit build & runtime warning.
#[cfg(feature = "cuda")]
fn cutlass_nvfp4_sm12x_arch(
    cuda_major: usize,
    cuda_minor: usize,
    compute_cap: usize,
    target: &str,
) -> Option<(&'static str, &'static str, usize)> {
    if !target.contains("linux") {
        return None;
    }
    match compute_cap {
        121 if cuda_major >= 13 => Some(("121a", "121", 1)),
        120 if cuda_major > 12 || (cuda_major == 12 && cuda_minor >= 8) => Some(("120a", "120", 0)),
        _ => None,
    }
}

/// The CUTLASS sm_121a block-FP8 lib needs Blackwell tensor cores and the CUDA 13 toolkit
/// that can target them. Measured on a GB10 with CUDA 13.0.
#[cfg(feature = "cuda")]
fn cutlass_sm121_supported(cuda_major: usize, compute_cap: usize, target: &str) -> bool {
    cuda_major >= 13 && compute_cap == 121 && target.contains("linux")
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
    println!("cargo::rustc-check-cfg=cfg(nvfp4_cutlass_sm, values(\"120\", \"121\"))");
    println!("cargo::rustc-check-cfg=cfg(has_blockwise_fp8_cutlass_kernels)");

    #[cfg(feature = "cuda")]
    {
        use std::{path::PathBuf, vec};
        const CUDA_NVCC_FLAGS: Option<&'static str> = option_env!("CUDA_NVCC_FLAGS");

        println!("cargo:rerun-if-changed=build.rs");
        println!("cargo:rerun-if-env-changed=CUDA_NVCC_FLAGS");
        ensure_real_nvcc();
        let build_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());

        let mut builder = cudaforge::KernelBuilder::new()
            .source_glob("kernels/*/*.cu")
            .out_dir(build_dir.clone())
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
            .arg("-fPIC");

        let compute_cap = builder.get_compute_cap().unwrap_or(80);
        // ======== Handle optional kernel compilation via rustc-cfg flags
        let cc_over_80 = compute_cap >= 80;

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
        // The block-scaled path needs CUTLASS headers and sm_121a, so it has its own builder.
        excluded_files.push("nvfp4_cutlass.cu");
        excluded_files.push("nvfp4_quantize.cu");
        // The activation quantizers must not take --use_fast_math: they have their own builder.
        excluded_files.push("quantize/*");
        excluded_files.push("blockwise_fp8_cutlass/*");
        // Routed experts build with CUTLASS for sm_121a, without fast math: their own builder.
        excluded_files.push("moe/*");
        builder = builder.exclude(&excluded_files);

        // https://github.com/hanzoai/engine/issues/286
        if let Some(cuda_nvcc_flags_env) = CUDA_NVCC_FLAGS {
            builder = builder.arg("--compiler-options");
            builder = builder.arg(cuda_nvcc_flags_env);
        }

        let target = std::env::var("TARGET").unwrap();
        let (cuda_major, cuda_minor) = cuda_version_from_build_system();
        let build_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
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
        println!("cargo:rustc-link-search={}", build_dir.display());
        println!("cargo:rustc-link-lib=hanzoquant");

        // Activation quantizers: bit-exact with the served kernels, so no --use_fast_math (every
        // division and reciprocal would become an approximation the server does not use) and no
        // contraction. The approximate instructions the server does use are inline PTX.
        let mut quantize_builder = cudaforge::KernelBuilder::new()
            .source_glob("kernels/quantize/*.cu")
            .watch(["kernels/quantize"])
            .out_dir(build_dir.clone())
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
            .arg("-fPIC");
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

        println!("cargo:rustc-cfg=feature=\"cuda-{cuda_major}0{cuda_minor}0\"");

        let nvfp4_sm12x = cutlass_nvfp4_sm12x_arch(cuda_major, cuda_minor, compute_cap, &target);
        if let Some((arch_flag, sm_cfg, sm_minor)) = nvfp4_sm12x {
            let sm_minor_define = match sm_minor {
                0 => "-DHANZO_NVFP4_TARGET_SM_MINOR=0",
                1 => "-DHANZO_NVFP4_TARGET_SM_MINOR=1",
                other => panic!("unexpected SM12x minor version: {other}"),
            };
            let mut nvfp4_builder = cudaforge::KernelBuilder::new()
                .source_files([
                    "kernels/nvfp4_cutlass/nvfp4_cutlass.cu",
                    "kernels/nvfp4_cutlass/nvfp4_quantize.cu",
                ])
                .source_glob("kernels/moe/*.cu")
                .watch(["kernels/nvfp4_cutlass", "kernels/quantize"])
                .watch(["kernels/moe"])
                .out_dir(build_dir.clone())
                // Block-scaled MMA is a family-specific feature: plain sm_120/sm_121 will not do.
                .compute_cap_arch(arch_flag)
                .arg("-std=c++17")
                .arg("-O3")
                .arg(sm_minor_define)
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
                .build_lib(build_dir.join("libhanzonvfp4.a"))
                .expect("Build hanzo NVFP4 block-scaled lib failed!");
            println!("cargo:rustc-link-lib=hanzonvfp4");
            println!("cargo:rustc-cfg=has_nvfp4_cutlass_kernels");
            println!("cargo:rustc-cfg=nvfp4_cutlass_sm=\"{sm_cfg}\"");
        } else if compute_cap == 100 {
            println!(
                "cargo:warning=CUDA sm_100 (B200/GB200) detected: CUTLASS NVFP4 block-scaled kernels currently target cutlass::arch::Sm120 (sm_120a/sm_121a); NVFP4 will use CUDA WMMA/vecmat kernels on sm_100 until SM100 UMMA collectives are added."
            );
        }

        let cutlass_sm121 = cutlass_sm121_supported(cuda_major, compute_cap, &target);

        if cutlass_sm121 {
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
                .out_dir(build_dir.clone())
                .compute_cap_arch("121a")
                .arg("-std=c++17")
                .arg("-O3")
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
            rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .map_err(|e| e.to_string())?
                .install(|| blockwise_builder.build_lib(build_dir.join("libhanzoblockwisefp8.a")))
                .expect("Build hanzo block-FP8 CUTLASS lib failed!");
            println!("cargo:rustc-link-lib=hanzoblockwisefp8");
            println!("cargo:rustc-cfg=has_blockwise_fp8_cutlass_kernels");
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
    }

    #[cfg(feature = "metal")]
    {
        use std::path::PathBuf;
        use std::process::Command;
        use std::{env, str};

        const METAL_SOURCES: [&str; 21] = [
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
    }

    #[cfg(feature = "rocm")]
    {
        use std::path::PathBuf;
        use std::process::Command;

        println!("cargo:rerun-if-changed=build.rs");
        println!("cargo:rerun-if-changed=kernels/lowbit_residual/csr_residual.hip");
        println!("cargo:rerun-if-env-changed=ROCM_PATH");
        println!("cargo:rerun-if-env-changed=ROCM_GFX_ARCH");

        let build_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
        let rocm_path = std::env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".to_string());
        let hipcc = {
            let bin = PathBuf::from(&rocm_path).join("bin");
            ["hipcc.exe", "hipcc.bat", "hipcc"]
                .iter()
                .map(|n| bin.join(n))
                .find(|p| p.exists())
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| "hipcc".to_string())
        };
        let gfx = std::env::var("ROCM_GFX_ARCH").unwrap_or_else(|_| "gfx1151".to_string());
        let is_windows = std::env::var("CARGO_CFG_TARGET_OS")
            .map(|s| s == "windows")
            .unwrap_or(cfg!(windows));

        let obj = build_dir.join("csr_residual.hip.o");
        let mut cmd = Command::new(&hipcc);
        cmd.args(["-x", "hip", "-c", "-std=c++17", "-O3"]);
        if !is_windows {
            cmd.arg("-fPIC");
        }
        let status = cmd
            .arg(format!("--offload-arch={gfx}"))
            .arg("kernels/lowbit_residual/csr_residual.hip")
            .arg("-o")
            .arg(&obj)
            .status()
            .expect("failed to invoke hipcc for kernels/lowbit_residual/csr_residual.hip");
        assert!(
            status.success(),
            "hipcc failed to compile kernels/lowbit_residual/csr_residual.hip"
        );

        let lib = build_dir.join(if is_windows {
            "hanzoquant_rocm.lib"
        } else {
            "libhanzoquant_rocm.a"
        });
        let _ = std::fs::remove_file(&lib);
        let ar = {
            let bin = PathBuf::from(&rocm_path).join("bin");
            let cands: &[&str] = if is_windows {
                &["llvm-ar.exe", "llvm-ar"]
            } else {
                &["ar"]
            };
            cands
                .iter()
                .map(|n| bin.join(n))
                .find(|p| p.exists())
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| {
                    if is_windows {
                        "llvm-ar".into()
                    } else {
                        "ar".into()
                    }
                })
        };
        let status = Command::new(&ar)
            .arg("rcs")
            .arg(&lib)
            .arg(&obj)
            .status()
            .expect("failed to invoke ar/llvm-ar to archive csr_residual.hip.o");
        assert!(
            status.success(),
            "ar/llvm-ar failed to archive csr_residual.hip.o"
        );

        println!("cargo:rustc-link-search=native={}", build_dir.display());
        println!("cargo:rustc-link-lib=static=hanzoquant_rocm");
        println!("cargo:rustc-link-search=native={rocm_path}/lib");
        println!("cargo:rustc-link-lib=dylib=amdhip64");
        if !is_windows {
            println!("cargo:rustc-link-lib=dylib=stdc++");
        }
    }

    Ok(())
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
