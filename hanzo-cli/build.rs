// Build script for hanzo-cli.
//
// When built with `--features rocm`, supply the ROCm/HIP import libraries for the
// final `hanzo` binary link. The `rocm-rs` crate is built with SKIP_BINDGEN=1 to
// avoid a libclang dependency (the Windows ROCm SDK ships only the clang driver,
// not libclang.dll); in that mode rocm-rs uses its committed bindings but does NOT
// emit these link directives itself. Emitting them here scopes the libraries to
// the binary link — putting them in global RUSTFLAGS would wrongly add an
// `amdhip64` import to every proc-macro dylib.
//
// Only the modules the active feature set compiles are linked. MIOpen and
// rocSOLVER are excluded: MIOpen is not in the Windows ROCm SDK (see the
// `rocm-miopen` feature in hanzo-ml) and rocSOLVER is feature-gated off in rocm-rs.
/// The commit this binary is built from: `HANZO_ENGINE_COMMIT` when the build has no git
/// checkout (images, source archives), else `git rev-parse`.
fn commit() -> String {
    if let Ok(sha) = std::env::var("HANZO_ENGINE_COMMIT") {
        if !sha.trim().is_empty() {
            return sha.trim().to_string();
        }
    }
    let git = |args: &[&str]| {
        std::process::Command::new("git")
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    if let Some(head) = git(&["rev-parse", "--git-path", "HEAD"]) {
        println!("cargo:rerun-if-changed={head}");
    }
    git(&["rev-parse", "--short=12", "HEAD"]).unwrap_or_else(|| "unknown".to_string())
}

fn parse_cuda_sm_bases(raw: &str) -> Vec<usize> {
    let mut caps: Vec<usize> = raw
        .split(|c: char| c == ',' || c == ';' || c.is_whitespace())
        .filter_map(|tok| {
            let s = tok.trim().to_ascii_lowercase();
            let s = s.strip_prefix("sm_").unwrap_or(&s);
            let s = s.trim_end_matches(['a', 'f']);
            let digits = s.replace('.', "");
            let v = digits.parse::<usize>().ok()?;
            Some(if v < 20 { v * 10 } else { v })
        })
        .collect();
    caps.sort_unstable();
    caps.dedup();
    caps
}

fn detect_cuda_toolkit_version() -> Option<(usize, usize)> {
    let nvcc = std::env::var_os("NVCC")
        .or_else(|| {
            ["CUDA_HOME", "CUDA_PATH", "CUDA_ROOT"]
                .iter()
                .filter_map(|k| std::env::var_os(k))
                .map(|r| std::path::PathBuf::from(r).join("bin").join("nvcc"))
                .find(|p| p.exists())
                .map(|p| p.into_os_string())
        })
        .unwrap_or_else(|| std::ffi::OsString::from("nvcc"));

    let output = std::process::Command::new(nvcc)
        .arg("--version")
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&output.stdout);
    for line in stdout.lines() {
        if let Some(idx) = line.find("release ") {
            let rest = &line[idx + "release ".len()..];
            let ver = rest.split([',', ' ']).next()?;
            let mut parts = ver.split('.');
            let major = parts.next()?.parse().ok()?;
            let minor = parts.next()?.parse().ok()?;
            return Some((major, minor));
        }
    }
    None
}

fn emit_cuda_build_metadata() {
    println!("cargo::rustc-check-cfg=cfg(has_cutlass_nvfp4)");
    println!("cargo::rustc-check-cfg=cfg(has_cutlass_fp8)");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_CUDA");
    println!("cargo:rerun-if-env-changed=CUDA_COMPUTE_CAP");
    println!("cargo:rerun-if-env-changed=HANZO_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=NVCC");

    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        println!("cargo:rustc-env=HANZO_BUILD_CUDA_ARCHS=");
        return;
    }

    let caps = std::env::var("HANZO_CUDA_ARCHS")
        .ok()
        .map(|s| parse_cuda_sm_bases(&s))
        .filter(|v| !v.is_empty())
        .or_else(|| {
            std::env::var("CUDA_COMPUTE_CAP")
                .ok()
                .map(|s| parse_cuda_sm_bases(&s))
                .filter(|v| !v.is_empty())
        })
        .or_else(|| {
            let output = std::process::Command::new("nvidia-smi")
                .args(["--query-gpu=compute_cap", "--format=csv,noheader"])
                .output()
                .ok()?;
            if !output.status.success() {
                return None;
            }
            let v = parse_cuda_sm_bases(&String::from_utf8_lossy(&output.stdout));
            (!v.is_empty()).then_some(v)
        })
        .unwrap_or_else(|| vec![80]);

    let archs_env = caps
        .iter()
        .map(|c| format!("sm_{c}"))
        .collect::<Vec<_>>()
        .join(",");
    println!("cargo:rustc-env=HANZO_BUILD_CUDA_ARCHS={archs_env}");

    let target = std::env::var("TARGET").unwrap_or_default();
    if target.contains("linux") {
        if let Some((cuda_major, cuda_minor)) = detect_cuda_toolkit_version() {
            // Mirrors hanzo-quant/build.rs cutlass_sm12x_arch (both NVFP4 and blockwise FP8).
            let has_sm12x_cutlass = caps.iter().any(|&cc| match cc {
                121 => cuda_major >= 13,
                120 => cuda_major > 12 || (cuda_major == 12 && cuda_minor >= 8),
                _ => false,
            });
            if has_sm12x_cutlass {
                println!("cargo:rustc-cfg=has_cutlass_nvfp4");
                println!("cargo:rustc-cfg=has_cutlass_fp8");
            }
        }
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=HANZO_ENGINE_COMMIT");
    println!("cargo:rustc-env=HANZO_ENGINE_COMMIT={}", commit());
    println!(
        "cargo:rustc-env=HANZO_BUILD_TARGET={}",
        std::env::var("TARGET").unwrap_or_else(|_| "unknown".to_string())
    );
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=CARGO_FEATURE_ROCM");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");

    emit_cuda_build_metadata();

    if std::env::var_os("CARGO_FEATURE_ROCM").is_some() {
        let rocm_path = std::env::var("ROCM_PATH")
            .unwrap_or_else(|_| "C:/Program Files/AMD/ROCm/7.1".to_string());
        println!("cargo:rustc-link-search=native={rocm_path}/lib");
        for lib in ["amdhip64", "rocblas", "rocfft", "rocrand", "rocsparse"] {
            println!("cargo:rustc-link-lib=dylib={lib}");
        }
    }
}
