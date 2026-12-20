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
fn normalize_version_tag(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix('v')
        .or_else(|| trimmed.strip_prefix('V'))
        .unwrap_or(trimmed);
    if stripped.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        Some(stripped.to_string())
    } else {
        None
    }
}

fn parse_semver_triple(v: &str) -> Option<(u64, u64, u64)> {
    let core = v.split(['-', '+']).next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next()?.parse().ok()?;
    let patch = parts.next()?.parse().ok()?;
    Some((major, minor, patch))
}

fn git(args: &[&str]) -> Option<String> {
    std::process::Command::new("git")
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
}

// HEAD normally just contains "ref: refs/heads/...". A commit updates that ref,
// not HEAD. Git resolves the right location for ordinary and linked checkouts.
fn watch_git_stamp() {
    let watch = |name: &str, fallback_to_parent: bool| {
        if let Some(raw) = git(&["rev-parse", "--git-path", name]) {
            let mut path = std::path::PathBuf::from(raw);
            // The branch may exist only in packed-refs. Watch for its first
            // loose update without watching the whole .git directory.
            if fallback_to_parent {
                while !path.exists() && path.pop() {}
            }
            if path.exists() {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }
    };
    watch("HEAD", false);
    watch("packed-refs", false);
    watch("refs/tags", false);
    watch("reftable/tables.list", false);
    if let Some(reference) = git(&["symbolic-ref", "--quiet", "HEAD"]) {
        watch(&reference, true);
    }
}

/// The release version stamped into `--version`:
/// 1. `HANZO_ENGINE_VERSION` env var (stripped of leading `v`), set by release workflows / Docker.
/// 2. Exact git tag on `HEAD` (`git describe --tags --exact-match HEAD`).
/// 3. Newest reachable `v*` git tag if strictly newer than `CARGO_PKG_VERSION`.
/// 4. `CARGO_PKG_VERSION` fallback from `Cargo.toml`.
fn version() -> String {
    if let Ok(raw) = std::env::var("HANZO_ENGINE_VERSION") {
        if let Some(v) = normalize_version_tag(&raw) {
            return v;
        }
    }
    let pkg_ver = std::env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.0.0".to_string());
    if let Some(exact) = git(&["describe", "--tags", "--exact-match", "HEAD"])
        .and_then(|t| normalize_version_tag(&t))
    {
        return exact;
    }
    if let Some(latest) = git(&["describe", "--tags", "--abbrev=0", "--match", "v[0-9]*"])
        .and_then(|t| normalize_version_tag(&t))
    {
        let pkg_tuple = parse_semver_triple(&pkg_ver);
        let tag_tuple = parse_semver_triple(&latest);
        if tag_tuple > pkg_tuple {
            return latest;
        }
    }
    pkg_ver
}

/// The commit this binary is built from: `HANZO_ENGINE_COMMIT` when the build has no git
/// checkout (images, source archives), else `git rev-parse`.
fn commit() -> String {
    if let Ok(sha) = std::env::var("HANZO_ENGINE_COMMIT") {
        if !sha.trim().is_empty() {
            return sha.trim().to_string();
        }
    }
    git(&["rev-parse", "--short=12", "HEAD"]).unwrap_or_else(|| "unknown".to_string())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CudaArchSpec {
    base: usize,
    sm_arch: &'static str,
    min_cuda: (usize, usize),
    cutlass_sm12x_tag: Option<&'static str>,
}

const UNIVERSAL_CUDA_ARCHS: &[CudaArchSpec] = &[
    CudaArchSpec {
        base: 80,
        sm_arch: "sm_80",
        min_cuda: (11, 4),
        cutlass_sm12x_tag: None,
    },
    CudaArchSpec {
        base: 86,
        sm_arch: "sm_86",
        min_cuda: (11, 4),
        cutlass_sm12x_tag: None,
    },
    CudaArchSpec {
        base: 89,
        sm_arch: "sm_89",
        min_cuda: (11, 8),
        cutlass_sm12x_tag: None,
    },
    CudaArchSpec {
        base: 90,
        sm_arch: "sm_90a",
        min_cuda: (12, 0),
        cutlass_sm12x_tag: None,
    },
    CudaArchSpec {
        base: 100,
        sm_arch: "sm_100a",
        min_cuda: (12, 8),
        cutlass_sm12x_tag: None,
    },
    CudaArchSpec {
        base: 103,
        sm_arch: "sm_103a",
        min_cuda: (13, 0),
        cutlass_sm12x_tag: None,
    },
    CudaArchSpec {
        base: 110,
        sm_arch: "sm_110",
        min_cuda: (13, 0),
        cutlass_sm12x_tag: None,
    },
    CudaArchSpec {
        base: 120,
        sm_arch: "sm_120a",
        min_cuda: (12, 8),
        cutlass_sm12x_tag: Some("sm120a"),
    },
    CudaArchSpec {
        base: 121,
        sm_arch: "sm_121a",
        min_cuda: (13, 0),
        cutlass_sm12x_tag: Some("sm121a"),
    },
];

fn cuda_ver_ge(actual: (usize, usize), required: (usize, usize)) -> bool {
    actual.0 > required.0 || (actual.0 == required.0 && actual.1 >= required.1)
}

fn is_fatbin_enabled() -> bool {
    matches!(
        std::env::var("HANZO_CUDA_FATBIN").as_deref(),
        Ok("1" | "true" | "TRUE" | "yes" | "YES")
    )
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
    println!("cargo:rerun-if-env-changed=HANZO_CUDA_FATBIN");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=NVCC");

    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        println!("cargo:rustc-env=HANZO_BUILD_CUDA_ARCHS=");
        println!("cargo:rustc-env=HANZO_BUILD_CUTLASS_NVFP4_ARCHS=");
        println!("cargo:rustc-env=HANZO_BUILD_CUTLASS_FP8_ARCHS=");
        return;
    }

    let cuda_ver = detect_cuda_toolkit_version();
    let filter_caps = |raw_caps: Vec<usize>| -> Vec<usize> {
        let Some(ver) = cuda_ver else {
            return raw_caps;
        };
        raw_caps
            .into_iter()
            .filter(|&cc| {
                UNIVERSAL_CUDA_ARCHS
                    .iter()
                    .find(|s| s.base == cc)
                    .is_none_or(|s| cuda_ver_ge(ver, s.min_cuda))
            })
            .collect()
    };

    let caps = std::env::var("HANZO_CUDA_ARCHS")
        .ok()
        .map(|s| filter_caps(parse_cuda_sm_bases(&s)))
        .filter(|v| !v.is_empty())
        .or_else(|| {
            if is_fatbin_enabled() {
                let all: Vec<usize> = UNIVERSAL_CUDA_ARCHS.iter().map(|s| s.base).collect();
                let filtered = filter_caps(all);
                (!filtered.is_empty()).then_some(filtered)
            } else {
                None
            }
        })
        .or_else(|| {
            std::env::var("CUDA_COMPUTE_CAP")
                .ok()
                .map(|s| filter_caps(parse_cuda_sm_bases(&s)))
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
            let v = filter_caps(parse_cuda_sm_bases(&String::from_utf8_lossy(
                &output.stdout,
            )));
            (!v.is_empty()).then_some(v)
        })
        .unwrap_or_else(|| vec![80]);

    let archs_env = caps
        .iter()
        .map(|&c| {
            UNIVERSAL_CUDA_ARCHS
                .iter()
                .find(|s| s.base == c)
                .map(|s| s.sm_arch.to_string())
                .unwrap_or_else(|| format!("sm_{c}"))
        })
        .collect::<Vec<_>>()
        .join(",");
    println!("cargo:rustc-env=HANZO_BUILD_CUDA_ARCHS={archs_env}");

    let target = std::env::var("TARGET").unwrap_or_default();
    let mut cutlass_tags: Vec<&'static str> = Vec::new();
    if target.contains("linux") {
        if let Some(ver) = cuda_ver {
            // Mirrors hanzo-quant/build.rs UNIVERSAL_CUDA_ARCHS cutlass_sm12x_minor.
            for &cc in &caps {
                if let Some(spec) = UNIVERSAL_CUDA_ARCHS.iter().find(|s| s.base == cc) {
                    if let Some(tag) = spec.cutlass_sm12x_tag {
                        if cuda_ver_ge(ver, spec.min_cuda) {
                            cutlass_tags.push(tag);
                        }
                    }
                }
            }
        }
    }

    let cutlass_env = cutlass_tags.join(",");
    println!("cargo:rustc-env=HANZO_BUILD_CUTLASS_NVFP4_ARCHS={cutlass_env}");
    println!("cargo:rustc-env=HANZO_BUILD_CUTLASS_FP8_ARCHS={cutlass_env}");
    if !cutlass_tags.is_empty() {
        println!("cargo:rustc-cfg=has_cutlass_nvfp4");
        println!("cargo:rustc-cfg=has_cutlass_fp8");
    }
}

fn main() {
    watch_git_stamp();
    println!("cargo:rerun-if-env-changed=HANZO_ENGINE_VERSION");
    println!("cargo:rustc-env=HANZO_ENGINE_VERSION={}", version());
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
