#[cfg(feature = "cuda")]
const CUDA_NVCC_FLAGS: Option<&'static str> = option_env!("CUDA_NVCC_FLAGS");

fn main() {
    set_git_revision();

    #[cfg(feature = "cudnn")]
    add_cudnn_link_search();

    #[cfg(feature = "cuda")]
    {
        use std::path::PathBuf;
        println!("cargo:rerun-if-changed=build.rs");
        println!("cargo:rerun-if-env-changed=CUDA_NVCC_FLAGS");
        ensure_real_nvcc();
        let build_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());
        let cuda_ver = cuda_version_from_build_system();
        let cuda_archs = resolve_cuda_archs(cuda_ver);
        if cuda_archs.len() > 1 {
            let list: Vec<&str> = cuda_archs.iter().map(|a| a.sm_arch.as_str()).collect();
            println!(
                "cargo:warning=hanzo-engine: building multi-SM CUDA fat binary for {}",
                list.join(", ")
            );
        }

        let mut builder = apply_cuda_archs(
            cudaforge::KernelBuilder::new()
                .source_glob("src/cuda/*.cu")
                .out_dir(build_dir.join("cuda"))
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

        // Check if lowest target SM < 80 and disable bf16 kernels if so.
        // bf16 WMMA operations and certain bf16 intrinsics are only available on sm_80+.
        let min_compute_cap = cuda_archs.first().map(|a| a.base).unwrap_or(80);
        if min_compute_cap < 80 {
            builder = builder.arg("-DNO_BF16_KERNEL");
        }

        // https://github.com/hanzoai/engine/issues/286
        if let Some(cuda_nvcc_flags_env) = CUDA_NVCC_FLAGS {
            builder = builder.arg("--compiler-options");
            builder = builder.arg(cuda_nvcc_flags_env);
        }

        let target = std::env::var("TARGET").unwrap();

        // https://github.com/hanzoai/engine/issues/588
        let out_file = if target.contains("msvc") {
            // Windows case
            build_dir.join("hanzocuda.lib")
        } else {
            build_dir.join("libhanzocuda.a")
        };

        builder
            .build_lib(out_file)
            .expect("Build hanzo-engine CUDA kernels failed!");

        // The exact lane: kernels held bitwise to their recorded reference outputs, built
        // without --use_fast_math (IEEE expf and division, no FTZ).
        let mut exact = apply_cuda_archs(
            cudaforge::KernelBuilder::new()
                .source_glob("src/cuda/exact/*.cu")
                .out_dir(build_dir.join("cuda_exact"))
                .arg("-std=c++17")
                .arg("-O3")
                .arg("-U__CUDA_NO_HALF_OPERATORS__")
                .arg("-U__CUDA_NO_HALF_CONVERSIONS__")
                .arg("-U__CUDA_NO_HALF2_OPERATORS__")
                .arg("-U__CUDA_NO_BFLOAT16_CONVERSIONS__")
                .arg("--expt-relaxed-constexpr")
                .arg("--expt-extended-lambda")
                .arg("--compiler-options")
                .arg("-fPIC"),
            &cuda_archs,
        );
        if let Some(cuda_nvcc_flags_env) = CUDA_NVCC_FLAGS {
            exact = exact.arg("--compiler-options").arg(cuda_nvcc_flags_env);
        }
        let exact_file = if target.contains("msvc") {
            build_dir.join("hanzocudaexact.lib")
        } else {
            build_dir.join("libhanzocudaexact.a")
        };
        exact
            .build_lib(exact_file)
            .expect("Build hanzo exact CUDA lane failed!");

        println!("cargo:rustc-link-search={}", build_dir.display());
        println!("cargo:rustc-link-lib=hanzocuda");
        println!("cargo:rustc-link-lib=hanzocudaexact");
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
    }

    #[cfg(feature = "rocm")]
    {
        use std::path::PathBuf;
        use std::process::Command;
        println!("cargo:rerun-if-changed=build.rs");
        println!("cargo:rerun-if-changed=src/rocm/sort.hip.cpp");
        println!("cargo:rerun-if-changed=src/rocm/qsa.hip.cpp");
        println!("cargo:rerun-if-changed=src/rocm/gdn.hip.cpp");
        println!("cargo:rerun-if-changed=src/rocm/moe.hip.cpp");
        println!("cargo:rerun-if-env-changed=ROCM_PATH");
        println!("cargo:rerun-if-env-changed=HIP_PATH");
        println!("cargo:rerun-if-env-changed=HANZO_ROCM_ARCHS");
        println!("cargo:rerun-if-env-changed=AMDGPU_TARGETS");
        println!("cargo:rerun-if-env-changed=ROCM_GFX_ARCH");
        let build_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());

        let rocm_path = std::env::var("ROCM_PATH")
            .or_else(|_| std::env::var("HIP_PATH"))
            .unwrap_or_else(|_| "/opt/rocm".to_string());
        // The Windows ROCm SDK ships hipcc.exe / hipcc.bat (not an extensionless
        // `hipcc`), so probe the real filenames before falling back to PATH.
        let hipcc = {
            let bin = PathBuf::from(&rocm_path).join("bin");
            ["hipcc.exe", "hipcc.bat", "hipcc"]
                .iter()
                .map(|n| bin.join(n))
                .find(|p| p.exists())
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_else(|| "hipcc".to_string())
        };
        let rocm_archs = resolve_rocm_archs(&hipcc, &build_dir);
        if rocm_archs.len() > 1 {
            println!(
                "cargo:warning=hanzo-engine: building multi-arch ROCm HIP fatbin for {}",
                rocm_archs.join(";")
            );
        }

        // Compile the HIP sort/topk/QSA/GDN kernels into relocatable objects.
        // `-fPIC` is rejected by the windows-msvc clang target ("unsupported
        // option '-fPIC'"); code there is position-independent by default.
        let is_windows = std::env::var("CARGO_CFG_TARGET_OS")
            .map(|s| s == "windows")
            .unwrap_or(cfg!(windows));
        let hip_sources = [
            ("src/rocm/sort.hip.cpp", "sort.hip.o"),
            ("src/rocm/qsa.hip.cpp", "qsa.hip.o"),
            ("src/rocm/gdn.hip.cpp", "gdn.hip.o"),
            ("src/rocm/moe.hip.cpp", "moe.hip.o"),
        ];
        let mut objs = Vec::with_capacity(hip_sources.len());
        for (src, obj_name) in hip_sources {
            let obj = build_dir.join(obj_name);
            let mut cmd = Command::new(&hipcc);
            cmd.args(["-c", "-std=c++17", "-O3"]);
            if !is_windows {
                cmd.arg("-fPIC");
            }
            for arch in &rocm_archs {
                cmd.arg(format!("--offload-arch={arch}"));
            }
            let status = cmd
                .arg(src)
                .arg("-o")
                .arg(&obj)
                .status()
                .unwrap_or_else(|e| panic!("failed to invoke hipcc for {src}: {e}"));
            assert!(status.success(), "hipcc failed to compile {src}");
            objs.push(obj);
        }

        // Archive into a static library so the Rust linker pulls in the fatbin.
        // windows-msvc rustc resolves `static=hanzorocm` to `hanzorocm.lib`, while
        // GNU targets want `libhanzorocm.a`. The Windows ROCm SDK ships `llvm-ar`
        // (there is no Unix `ar`); llvm-ar writes a COFF archive link.exe accepts.
        let lib = build_dir.join(if is_windows {
            "hanzorocm.lib"
        } else {
            "libhanzorocm.a"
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
        let mut ar_cmd = Command::new(&ar);
        ar_cmd.arg("rcs").arg(&lib);
        for obj in &objs {
            ar_cmd.arg(obj);
        }
        let status = ar_cmd
            .status()
            .expect("failed to invoke ar/llvm-ar to archive ROCm HIP objects");
        assert!(
            status.success(),
            "ar/llvm-ar failed to archive ROCm HIP objects"
        );

        println!("cargo:rustc-link-search=native={}", build_dir.display());
        println!("cargo:rustc-link-lib=static=hanzorocm");
        println!("cargo:rustc-link-search=native={rocm_path}/lib");
        println!("cargo:rustc-link-lib=dylib=amdhip64");
        // libstdc++ is the HIP/clang C++ runtime on GNU targets; windows-msvc
        // links the MSVC C++ runtime automatically and ships no stdc++.lib.
        if !is_windows {
            println!("cargo:rustc-link-lib=dylib=stdc++");
        }
    }
}

/// Default multi-arch AMD Instinct (CDNA2/3/4) + Radeon (RDNA3/3.5/4) HIP offload targets.
#[cfg(feature = "rocm")]
const DEFAULT_ROCM_ARCHS: &[&str] = &[
    "gfx90a", "gfx942", "gfx950", "gfx1100", "gfx1151", "gfx1201",
];

#[cfg(feature = "rocm")]
fn parse_rocm_arch_list(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    for tok in raw.split(|c: char| c == ';' || c == ',' || c.is_whitespace()) {
        let t = tok.trim();
        if !t.is_empty() && !out.iter().any(|existing: &String| existing == t) {
            out.push(t.to_string());
        }
    }
    out
}

/// Probe `hipcc` to keep only `--offload-arch` targets recognized by the installed ROCm toolchain
/// (automatically dropping e.g. `gfx950` on older ROCm 6.x so builds never fail).
#[cfg(feature = "rocm")]
fn filter_supported_rocm_archs(
    hipcc: &str,
    build_dir: &std::path::Path,
    candidates: &[String],
) -> Vec<String> {
    use std::process::{Command, Stdio};

    if candidates.is_empty() {
        return Vec::new();
    }

    let probe_src = build_dir.join("_hanzo_engine_rocm_probe.hip.cpp");
    let probe_obj = build_dir.join("_hanzo_engine_rocm_probe.o");
    if std::fs::write(
        &probe_src,
        "#include <hip/hip_runtime.h>\n__global__ void _hanzo_probe() {}\n",
    )
    .is_err()
    {
        return candidates.to_vec();
    }

    let run_probe = |archs: &[String]| -> bool {
        let mut cmd = Command::new(hipcc);
        cmd.args(["--cuda-device-only", "-c"]);
        for a in archs {
            cmd.arg(format!("--offload-arch={a}"));
        }
        cmd.arg(&probe_src)
            .arg("-o")
            .arg(&probe_obj)
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        cmd.status().map(|s| s.success()).unwrap_or(false)
    };

    // Fast path: if hipcc accepts the entire target list in one invocation, keep all of them.
    let supported = if run_probe(candidates) {
        candidates.to_vec()
    } else {
        let mut kept = Vec::with_capacity(candidates.len());
        for arch in candidates {
            if run_probe(std::slice::from_ref(arch)) {
                kept.push(arch.clone());
            } else {
                println!(
                    "cargo:warning=hanzo-engine: installed hipcc does not support --offload-arch={arch}; skipping"
                );
            }
        }
        kept
    };

    let _ = std::fs::remove_file(&probe_src);
    let _ = std::fs::remove_file(&probe_obj);
    supported
}

#[cfg(feature = "rocm")]
fn resolve_rocm_archs(hipcc: &str, build_dir: &std::path::Path) -> Vec<String> {
    for env_key in ["HANZO_ROCM_ARCHS", "AMDGPU_TARGETS"] {
        if let Ok(raw) = std::env::var(env_key) {
            let parsed = parse_rocm_arch_list(&raw);
            if !parsed.is_empty() {
                let probed = filter_supported_rocm_archs(hipcc, build_dir, &parsed);
                return if probed.is_empty() { parsed } else { probed };
            }
        }
    }
    if let Ok(raw) = std::env::var("ROCM_GFX_ARCH") {
        let parsed = parse_rocm_arch_list(&raw);
        if parsed.len() == 1 {
            return parsed;
        }
        if parsed.len() > 1 {
            let probed = filter_supported_rocm_archs(hipcc, build_dir, &parsed);
            return if probed.is_empty() { parsed } else { probed };
        }
    }

    let defaults: Vec<String> = DEFAULT_ROCM_ARCHS
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let probed = filter_supported_rocm_archs(hipcc, build_dir, &defaults);
    if !probed.is_empty() {
        return probed;
    }
    vec!["gfx1151".to_string()]
}

#[cfg(feature = "cudnn")]
fn add_cudnn_link_search() {
    use std::path::PathBuf;

    println!("cargo:rerun-if-env-changed=CUDNN_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");

    let target = std::env::var("TARGET").unwrap_or_default();
    if !target.contains("msvc") {
        return;
    }

    if let Ok(dir) = std::env::var("CUDNN_LIB_DIR") {
        println!("cargo:rustc-link-search=native={dir}");
        return;
    }

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(cuda_path) = std::env::var("CUDA_PATH") {
        candidates.push(PathBuf::from(&cuda_path).join("lib").join("x64"));
    }
    let cudnn_root = PathBuf::from(r"C:\Program Files\NVIDIA\CUDNN");
    if let Ok(versions) = std::fs::read_dir(&cudnn_root) {
        for version in versions.flatten() {
            let lib = version.path().join("lib");
            candidates.push(lib.join("x64"));
            if let Ok(cuda_vers) = std::fs::read_dir(&lib) {
                for cuda_ver in cuda_vers.flatten() {
                    candidates.push(cuda_ver.path().join("x64"));
                }
            }
        }
    }

    for dir in candidates {
        if dir.join("cudnn.lib").is_file() {
            println!("cargo:rustc-link-search=native={}", dir.display());
            return;
        }
    }

    println!(
        "cargo:warning=cudnn feature enabled but cudnn.lib not found; set CUDNN_LIB_DIR to its directory"
    );
}

fn set_git_revision() {
    use std::path::{Path, PathBuf};
    use std::process::Command;

    println!("cargo:rerun-if-changed=build.rs");

    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."));
    let workspace_root = manifest_dir
        .parent()
        .filter(|p| p.join("Cargo.toml").is_file())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| manifest_dir.clone());

    let run_git = |args: &[&str]| -> Option<String> {
        Command::new("git")
            .args(args)
            .current_dir(&workspace_root)
            .output()
            .ok()
            .filter(|output| output.status.success())
            .and_then(|output| String::from_utf8(output.stdout).ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    };

    // The checkout when there is one; a build without git (image, source archive) declares its
    // revision in `HANZO_ENGINE_COMMIT`, the variable the CLI build reads too.
    println!("cargo:rerun-if-env-changed=HANZO_ENGINE_COMMIT");
    let (commit, commit_source) = match run_git(&["rev-parse", "HEAD"]) {
        Some(sha) => (sha, "checkout"),
        None => match std::env::var("HANZO_ENGINE_COMMIT")
            .ok()
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
        {
            Some(sha) => (sha, "declared"),
            None => ("unknown".to_string(), "unknown"),
        },
    };

    // Check tracked working-tree modifications without letting untracked scratch files pollute provenance.
    let tracked_changes = Command::new("git")
        .args(["status", "--porcelain", "--untracked-files=no"])
        .current_dir(&workspace_root)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).into_owned());
    let git_dirty = match &tracked_changes {
        Some(changes) if changes.trim().is_empty() => "false",
        Some(_) => "true",
        None => "unknown",
    };

    let build_profile = std::env::var("PROFILE").unwrap_or_else(|_| "unknown".to_string());
    let hanzo_ml_dep_rev = resolve_hanzo_ml_dep_rev(&workspace_root);

    println!("cargo:rustc-env=GIT_REVISION={commit}");
    println!("cargo:rustc-env=HANZO_ENGINE_BUILD_GIT_SHA={commit}");
    println!("cargo:rustc-env=HANZO_ENGINE_BUILD_GIT_SOURCE={commit_source}");
    println!("cargo:rustc-env=HANZO_ENGINE_BUILD_GIT_DIRTY={git_dirty}");
    println!("cargo:rustc-env=HANZO_ENGINE_BUILD_PROFILE={build_profile}");
    println!("cargo:rustc-env=HANZO_ML_DEP_REV={hanzo_ml_dep_rev}");

    // Emit rerun-if-changed ONLY for paths that actually exist (supporting both normal repos and
    // git worktrees) so Cargo never triggers spurious rebuilds on non-existent files or .git/index.
    let resolve_git_path = |raw: &str| -> PathBuf {
        let p = PathBuf::from(raw);
        if p.is_absolute() {
            p
        } else {
            workspace_root.join(p)
        }
    };

    let git_dir = run_git(&["rev-parse", "--git-dir"]).map(|s| resolve_git_path(&s));
    let git_common_dir = run_git(&["rev-parse", "--git-common-dir"]).map(|s| resolve_git_path(&s));

    if let Some(ref gd) = git_dir {
        let head_path = gd.join("HEAD");
        if head_path.is_file() {
            println!("cargo:rerun-if-changed={}", head_path.display());
            if let Ok(head) = std::fs::read_to_string(&head_path) {
                if let Some(ref_path) = head.strip_prefix("ref:") {
                    let ref_path = ref_path.trim();
                    if !ref_path.is_empty() {
                        let local_ref = gd.join(ref_path);
                        if local_ref.is_file() {
                            println!("cargo:rerun-if-changed={}", local_ref.display());
                        } else if let Some(ref common) = git_common_dir {
                            let common_ref = common.join(ref_path);
                            if common_ref.is_file() {
                                println!("cargo:rerun-if-changed={}", common_ref.display());
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(ref common) = git_common_dir {
        let packed_refs = common.join("packed-refs");
        if packed_refs.is_file() {
            println!("cargo:rerun-if-changed={}", packed_refs.display());
        }
    }

    // `git_dirty` is only as fresh as this script's last run, so every input it describes wakes
    // it: the engine's own sources, the workspace crates it builds from, and each tracked file
    // that differed (reverting one rewrites it).
    let manifest = std::fs::read_to_string(manifest_dir.join("Cargo.toml")).unwrap_or_default();
    let builds_from = |name: &str| {
        manifest.lines().any(|line| {
            line.trim_start()
                .strip_prefix(name)
                .is_some_and(|rest| rest.starts_with([' ', '.', '=']))
        })
    };
    println!(
        "cargo:rerun-if-changed={}",
        manifest_dir.join("src").display()
    );
    if let Ok(members) = std::fs::read_dir(&workspace_root) {
        for member in members.flatten() {
            let src = member.path().join("src");
            let name = member.file_name().to_string_lossy().into_owned();
            if member.path().join("Cargo.toml").is_file() && src.is_dir() && builds_from(&name) {
                println!("cargo:rerun-if-changed={}", src.display());
            }
        }
    }
    for line in tracked_changes.iter().flat_map(|changes| changes.lines()) {
        let path = line
            .trim_start()
            .split_once(' ')
            .map_or("", |(_, path)| path.trim());
        let path = workspace_root.join(path.rsplit(" -> ").next().unwrap_or(path));
        if path.is_file() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }

    let lock_path = workspace_root.join("Cargo.lock");
    if lock_path.is_file() {
        println!("cargo:rerun-if-changed={}", lock_path.display());
    }
    let toml_path = workspace_root.join("Cargo.toml");
    if toml_path.is_file() {
        println!("cargo:rerun-if-changed={}", toml_path.display());
    }
}

fn extract_quoted_value<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let idx = line.find(key)?;
    let rest = line[idx + key.len()..].trim_start();
    let rest = rest.strip_prefix('=')?.trim_start();
    let rest = rest.strip_prefix('"')?;
    let end = rest.find('"')?;
    let val = &rest[..end];
    if val.is_empty() {
        None
    } else {
        Some(val)
    }
}

fn parse_hanzo_ml_from_cargo_lock(content: &str) -> Option<String> {
    let mut in_pkg = false;
    let mut version: Option<String> = None;
    let mut source: Option<String> = None;

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line == "[[package]]" {
            if in_pkg {
                break;
            }
            continue;
        }
        if !in_pkg {
            if line == r#"name = "hanzo-ml""# {
                in_pkg = true;
            }
            continue;
        }
        if let Some(v) = line
            .strip_prefix(r#"version = ""#)
            .and_then(|s| s.strip_suffix('"'))
        {
            version = Some(v.to_string());
        } else if let Some(s) = line
            .strip_prefix(r#"source = ""#)
            .and_then(|s| s.strip_suffix('"'))
        {
            source = Some(s.to_string());
        }
    }

    if !in_pkg {
        return None;
    }
    if let Some(src) = source {
        if let Some((_, rev)) = src.rsplit_once('#') {
            if !rev.is_empty() {
                return Some(rev.to_string());
            }
        }
        if let Some((_, after_rev)) = src.split_once("rev=") {
            let rev = after_rev.split(['#', '&']).next().unwrap_or("").trim();
            if !rev.is_empty() {
                return Some(rev.to_string());
            }
        }
        if let Some(ver) = version {
            return Some(format!("crates.io:{ver}"));
        }
        return Some(src);
    }
    version.map(|v| format!("path:{v}"))
}

fn parse_hanzo_ml_from_cargo_toml(content: &str) -> Option<String> {
    let mut fallback_version: Option<String> = None;
    for raw_line in content.lines() {
        let line = raw_line.trim();
        if !line.starts_with("hanzo-ml") {
            continue;
        }
        let after = line["hanzo-ml".len()..].trim_start();
        if !after.starts_with('=') {
            continue;
        }
        if let Some(rev) = extract_quoted_value(after, "rev") {
            return Some(rev.to_string());
        }
        if fallback_version.is_none() {
            if let Some(ver) = extract_quoted_value(after, "version") {
                fallback_version = Some(format!("version:{ver}"));
            }
        }
    }
    fallback_version
}

fn resolve_hanzo_ml_dep_rev(workspace_root: &std::path::Path) -> String {
    if let Ok(lock) = std::fs::read_to_string(workspace_root.join("Cargo.lock")) {
        if let Some(rev) = parse_hanzo_ml_from_cargo_lock(&lock) {
            return rev;
        }
    }
    if let Ok(toml) = std::fs::read_to_string(workspace_root.join("Cargo.toml")) {
        if let Some(rev) = parse_hanzo_ml_from_cargo_toml(&toml) {
            return rev;
        }
    }
    "unknown".to_string()
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CudaArchSpec {
    base: usize,
    sm_arch: &'static str,
    compute_arch: &'static str,
    cudaforge_arch: &'static str,
    min_cuda: (usize, usize),
    emit_ptx: bool,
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
    },
    CudaArchSpec {
        base: 86,
        sm_arch: "sm_86",
        compute_arch: "compute_86",
        cudaforge_arch: "86",
        min_cuda: (11, 4),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 89,
        sm_arch: "sm_89",
        compute_arch: "compute_89",
        cudaforge_arch: "89",
        min_cuda: (11, 8),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 90,
        sm_arch: "sm_90a",
        compute_arch: "compute_90a",
        cudaforge_arch: "90a",
        min_cuda: (12, 0),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 100,
        sm_arch: "sm_100a",
        compute_arch: "compute_100a",
        cudaforge_arch: "100a",
        min_cuda: (12, 8),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 103,
        sm_arch: "sm_103a",
        compute_arch: "compute_103a",
        cudaforge_arch: "103a",
        min_cuda: (13, 0),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 110,
        sm_arch: "sm_110",
        compute_arch: "compute_110",
        cudaforge_arch: "110",
        min_cuda: (13, 0),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 120,
        sm_arch: "sm_120a",
        compute_arch: "compute_120a",
        cudaforge_arch: "120a",
        min_cuda: (12, 8),
        emit_ptx: false,
    },
    CudaArchSpec {
        base: 121,
        sm_arch: "sm_121a",
        compute_arch: "compute_121a",
        cudaforge_arch: "121a",
        min_cuda: (13, 0),
        emit_ptx: false,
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
fn cuda_version_from_build_system() -> (usize, usize) {
    let nvcc = std::env::var_os("NVCC").unwrap_or_else(|| std::ffi::OsString::from("nvcc"));
    let output = match std::process::Command::new(&nvcc).arg("--version").output() {
        Ok(o) if o.status.success() => o,
        _ => return (12, 0),
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    for line in stdout.lines() {
        if let Some(idx) = line.find("release ") {
            let rest = &line[idx + "release ".len()..];
            if let Some(ver) = rest.split([',', ' ']).next() {
                let mut parts = ver.split('.');
                if let (Some(maj), Some(min)) = (
                    parts.next().and_then(|v| v.parse::<usize>().ok()),
                    parts.next().and_then(|v| v.parse::<usize>().ok()),
                ) {
                    return (maj, min);
                }
            }
        }
    }
    (12, 0)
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
    if let Some(spec) = UNIVERSAL_CUDA_ARCHS.iter().find(|s| s.base == base) {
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
                        "cargo:warning=hanzo-engine: skipping {} (requires CUDA >= {}.{}, found {}.{})",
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
