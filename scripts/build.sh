#!/usr/bin/env bash
# Zero-config hardware-aware build entrypoint for hanzo-engine.
#
# Auto-detects OS/arch, GPU backend (Apple Metal, NVIDIA CUDA, AMD ROCm, Vulkan,
# or CPU fallback), CUDA toolkit paths, multi-GPU compute capabilities, cuDNN,
# and NCCL in <200ms.
#
# Usage:
#   ./scripts/build.sh [OPTIONS] [-- EXTRA_CARGO_ARGS...]
#
# Options:
#   --dry-run             Print detected configuration and cargo command without running
#   --install             Run `cargo install --path hanzo-cli` instead of `cargo build`
#   --check               Run `cargo check` instead of `cargo build`
#   --profile <PROFILE>   Cargo profile (default: release; or HANZO_PROFILE)
#   --bin <BIN>           Binary target (default: hanzo-engine; or HANZO_BIN)
#   --package <PKG>       Cargo package (default: hanzo-cli; or HANZO_PACKAGE)
#   --features <FEATS>    Explicit comma-separated features (overrides auto-detect)
#   -h, --help            Show this help message
#
# Environment overrides:
#   HANZO_FEATURES        Comma-separated feature list (skips feature auto-detection)
#   CUDA_COMPUTE_CAP      Single SM (e.g. 120) or comma-separated SMs (e.g. 89,120)
#   HANZO_CUDA_ARCHS      Explicit multi-SM fat-binary list for hanzo-quant/hanzo-paged-attn
#   CUDA_HOME             CUDA toolkit root (auto-detected if unset)
#   HANZO_NCCL=1          Force-enable nccl feature when libnccl is available
#   HANZO_NO_NCCL=1       Disable auto-enabling nccl on multi-GPU hosts
#   HANZO_NO_CUDNN=1      Disable auto-enabling cudnn
#   HANZO_NO_VULKAN=1     Disable Vulkan fallback detection
#   ROCM_PATH             ROCm root (default: /opt/rocm)
#   ROCM_GFX_ARCH         Explicit AMD GPU target (e.g. gfx1151)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODE="build"
DRY_RUN=0
PROFILE="${HANZO_PROFILE:-release}"
BIN="${HANZO_BIN:-hanzo-engine}"
PACKAGE="${HANZO_PACKAGE:-hanzo-cli}"
USER_FEATURES="${HANZO_FEATURES:-}"
EXTRA_CARGO_ARGS=()

usage() {
    sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --install)
            MODE="install"
            shift
            ;;
        --check)
            MODE="check"
            shift
            ;;
        --profile)
            [ $# -ge 2 ] || { echo "error: --profile requires an argument" >&2; exit 2; }
            PROFILE="$2"
            shift 2
            ;;
        --profile=*)
            PROFILE="${1#*=}"
            shift
            ;;
        --bin)
            [ $# -ge 2 ] || { echo "error: --bin requires an argument" >&2; exit 2; }
            BIN="$2"
            shift 2
            ;;
        --bin=*)
            BIN="${1#*=}"
            shift
            ;;
        --package|-p)
            [ $# -ge 2 ] || { echo "error: $1 requires an argument" >&2; exit 2; }
            PACKAGE="$2"
            shift 2
            ;;
        --package=*)
            PACKAGE="${1#*=}"
            shift
            ;;
        --features)
            [ $# -ge 2 ] || { echo "error: --features requires an argument" >&2; exit 2; }
            USER_FEATURES="$2"
            shift 2
            ;;
        --features=*)
            USER_FEATURES="${1#*=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --)
            shift
            EXTRA_CARGO_ARGS+=("$@")
            break
            ;;
        *)
            EXTRA_CARGO_ARGS+=("$1")
            shift
            ;;
    esac
done

OS_RAW="$(uname -s)"
ARCH_RAW="$(uname -m)"
case "$OS_RAW" in
    Darwin) OS="darwin" ;;
    Linux)  OS="linux" ;;
    *)      OS="$(printf '%s' "$OS_RAW" | tr '[:upper:]' '[:lower:]')" ;;
esac

# Normalize a compute capability token ("8.9", "sm_120a", "121") -> numeric base ("89", "120", "121").
normalize_cc_base() {
    local tok="$1"
    tok="${tok#sm_}"
    tok="${tok#SM_}"
    tok="${tok//./}"
    tok="${tok%[aAfF]}"
    printf '%s' "$tok"
}

# Maximum CUDA toolkit version supported by pinned cudarc (0.19.10 -> CUDA 13.4).
CUDA_MAX_SUPPORTED_MAJOR=13
CUDA_MAX_SUPPORTED_MINOR=4

cuda_home_supported() {
    local dir="$1"
    [ -x "${dir}/bin/nvcc" ] || return 1
    local rel major minor
    rel="$("${dir}/bin/nvcc" --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1.\2/p' | head -n 1)"
    [ -n "$rel" ] || return 0
    major="${rel%%.*}"
    minor="${rel#*.}"
    if [ "$major" -gt "$CUDA_MAX_SUPPORTED_MAJOR" ] 2>/dev/null || \
       { [ "$major" -eq "$CUDA_MAX_SUPPORTED_MAJOR" ] && [ "$minor" -gt "$CUDA_MAX_SUPPORTED_MINOR" ]; } 2>/dev/null; then
        return 1
    fi
    return 0
}

# Locate CUDA_HOME containing bin/nvcc (prefers <= 13.4 when newer toolkits exist alongside it).
detect_cuda_home() {
    local candidate nvcc_path dir fallback=""
    for candidate in "${CUDA_HOME:-}" "${CUDA_PATH:-}" "${CUDA_ROOT:-}"; do
        if [ -n "$candidate" ] && [ -x "${candidate}/bin/nvcc" ]; then
            printf '%s' "$candidate"
            return 0
        fi
    done

    local candidates=()
    if nvcc_path="$(command -v nvcc 2>/dev/null)"; then
        if command -v readlink >/dev/null 2>&1; then
            nvcc_path="$(readlink -f "$nvcc_path" 2>/dev/null || printf '%s' "$nvcc_path")"
        fi
        dir="$(cd "$(dirname "$nvcc_path")/.." && pwd)"
        [ -x "${dir}/bin/nvcc" ] && candidates+=("$dir")
    fi

    [ -x "/usr/local/cuda/bin/nvcc" ] && candidates+=("/usr/local/cuda")

    # Versioned /usr/local/cuda-* toolkits newest-first (picks 13.4 when 13.5 is default).
    for candidate in $(ls -d /usr/local/cuda-* 2>/dev/null | sort -V -r); do
        [ -x "${candidate}/bin/nvcc" ] && candidates+=("$candidate")
    done

    for candidate in "${candidates[@]}"; do
        [ -z "$fallback" ] && fallback="$candidate"
        if cuda_home_supported "$candidate"; then
            printf '%s' "$candidate"
            return 0
        fi
    done

    if [ -n "$fallback" ]; then
        printf '%s' "$fallback"
        return 0
    fi

    return 1
}

# Fast filesystem probe for a shared library (avoids slow ldconfig unless needed).
LDCONFIG_CACHE=""
LDCONFIG_LOADED=0

probe_shared_lib() {
    local libname="$1"
    shift
    local dir
    for dir in "$@"; do
        [ -n "$dir" ] && [ -d "$dir" ] || continue
        if compgen -G "${dir}/${libname}.so*" >/dev/null 2>&1; then
            return 0
        fi
    done
    if [ "$LDCONFIG_LOADED" = "0" ]; then
        LDCONFIG_LOADED=1
        if command -v ldconfig >/dev/null 2>&1; then
            LDCONFIG_CACHE="$(ldconfig -p 2>/dev/null || true)"
        fi
    fi
    if [ -n "$LDCONFIG_CACHE" ] && printf '%s\n' "$LDCONFIG_CACHE" | grep -q "${libname}\\.so"; then
        return 0
    fi
    return 1
}

detect_cudnn() {
    local cuda_home="${1:-}"
    probe_shared_lib "libcudnn" \
        "${CUDNN_LIB_DIR:-}" \
        "${cuda_home:+${cuda_home}/lib64}" \
        "${cuda_home:+${cuda_home}/lib}" \
        "${cuda_home:+${cuda_home}/targets/sbsa-linux/lib}" \
        "${cuda_home:+${cuda_home}/targets/x86_64-linux/lib}" \
        "/usr/lib/x86_64-linux-gnu" \
        "/usr/lib/aarch64-linux-gnu" \
        "/usr/lib64" \
        "/usr/local/cuda/lib64"
}

detect_nccl() {
    local cuda_home="${1:-}"
    probe_shared_lib "libnccl" \
        "${NCCL_ROOT:+${NCCL_ROOT}/lib}" \
        "${NCCL_ROOT:+${NCCL_ROOT}/lib64}" \
        "${NCCL_HOME:+${NCCL_HOME}/lib}" \
        "${NCCL_HOME:+${NCCL_HOME}/lib64}" \
        "${cuda_home:+${cuda_home}/lib64}" \
        "${cuda_home:+${cuda_home}/lib}" \
        "${cuda_home:+${cuda_home}/targets/sbsa-linux/lib}" \
        "${cuda_home:+${cuda_home}/targets/x86_64-linux/lib}" \
        "/usr/lib/x86_64-linux-gnu" \
        "/usr/lib/aarch64-linux-gnu" \
        "/usr/lib64" \
        "/usr/local/lib" \
        "/usr/local/lib64"
}

detect_rocm_arch() {
    local rocm_root="${ROCM_PATH:-/opt/rocm}"
    local arch=""
    if command -v offload-arch >/dev/null 2>&1; then
        arch="$(offload-arch 2>/dev/null | head -n 1 || true)"
    fi
    if [ -z "$arch" ]; then
        local bin
        for bin in rocminfo "${rocm_root}/bin/rocminfo"; do
            if command -v "$bin" >/dev/null 2>&1 || [ -x "$bin" ]; then
                arch="$("$bin" 2>/dev/null | grep -oE 'gfx[0-9a-f]+' | head -n 1 || true)"
                [ -n "$arch" ] && break
            fi
        done
    fi
    printf '%s' "$arch"
}

detect_hipcc() {
    local rocm_root="${ROCM_PATH:-/opt/rocm}"
    command -v hipcc >/dev/null 2>&1 || [ -x "${rocm_root}/bin/hipcc" ]
}

detect_vulkan_hw() {
    [ "${HANZO_NO_VULKAN:-0}" = "1" ] && return 1
    local icd_dir f base
    for icd_dir in /usr/share/vulkan/icd.d /etc/vulkan/icd.d; do
        [ -d "$icd_dir" ] || continue
        for f in "$icd_dir"/*.json; do
            [ -f "$f" ] || continue
            base="$(basename "$f")"
            # Skip software rasterizers (lavapipe / swiftshader) so CPU hosts don't pick Vulkan.
            case "$base" in
                *lvp*|*swiftshader*|*lavapipe*) continue ;;
            esac
            if probe_shared_lib "libvulkan" /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu /usr/lib64 /usr/lib; then
                return 0
            fi
        done
    done
    return 1
}

GPU_SUMMARY="cpu"
FEATURES=""
EXTRA_BANNER=""
EXPORTED_ENV=()
CACHED_NVIDIA_CAPS=""
CACHED_NVIDIA_PROBED=0

probe_nvidia_caps() {
    if [ "$CACHED_NVIDIA_PROBED" = "0" ]; then
        CACHED_NVIDIA_PROBED=1
        if command -v nvidia-smi >/dev/null 2>&1; then
            CACHED_NVIDIA_CAPS="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || true)"
        fi
    fi
}

configure_nvidia_env() {
    local detected_cuda_home=""
    if detected_cuda_home="$(detect_cuda_home)"; then
        export CUDA_HOME="$detected_cuda_home"
        export CUDA_PATH="$detected_cuda_home"
        export CUDA_ROOT="$detected_cuda_home"
        case ":${PATH}:" in
            ":${CUDA_HOME}/bin:"*) ;;
            *) export PATH="${CUDA_HOME}/bin:${PATH}" ;;
        esac
        EXPORTED_ENV+=("CUDA_HOME=${CUDA_HOME}")
    else
        echo "warning: NVIDIA GPU detected but nvcc was not found in PATH or /usr/local/cuda*; CUDA build may fail" >&2
    fi

    # Query ALL GPUs in a single cached nvidia-smi invocation (<50ms).
    local raw_caps=""
    local gpu_count=0
    local unique_caps=()
    probe_nvidia_caps
    raw_caps="$CACHED_NVIDIA_CAPS"

    if [ -n "$raw_caps" ]; then
        local line cap
        local seen=" "
        while IFS= read -r line; do
            line="${line// /}"
            [ -n "$line" ] || continue
            cap="$(normalize_cc_base "$line")"
            if [[ "$cap" =~ ^[0-9]+$ ]]; then
                gpu_count=$((gpu_count + 1))
                case "$seen" in
                    *" ${cap} "*) ;;
                    *)
                        seen="${seen}${cap} "
                        unique_caps+=("$cap")
                        ;;
                esac
            fi
        done <<< "$raw_caps"

        if [ "${#unique_caps[@]}" -gt 1 ]; then
            IFS=$'\n' unique_caps=($(printf '%s\n' "${unique_caps[@]}" | sort -n))
            unset IFS
        fi
    fi

    local max_cc=""
    local all_caps_csv=""
    if [ "${#unique_caps[@]}" -gt 0 ]; then
        max_cc="${unique_caps[$((${#unique_caps[@]} - 1))]}"
        all_caps_csv="$(IFS=,; printf '%s' "${unique_caps[*]}")"
    fi

    if [ -n "${CUDA_COMPUTE_CAP:-}" ]; then
        # User explicitly set CUDA_COMPUTE_CAP. If comma-separated (e.g. 89,120),
        # keep the highest integer in CUDA_COMPUTE_CAP (required by bindgen_cuda)
        # and forward the full list via HANZO_CUDA_ARCHS for multi-SM fat binaries.
        if [[ "$CUDA_COMPUTE_CAP" == *","* ]]; then
            local user_list=()
            local tok norm
            IFS=',' read -ra _raw_toks <<< "$CUDA_COMPUTE_CAP"
            for tok in "${_raw_toks[@]}"; do
                norm="$(normalize_cc_base "${tok// /}")"
                if [[ "$norm" =~ ^[0-9]+$ ]]; then
                    user_list+=("$norm")
                fi
            done
            if [ "${#user_list[@]}" -gt 0 ]; then
                IFS=$'\n' user_list=($(printf '%s\n' "${user_list[@]}" | sort -n -u))
                unset IFS
                local highest="${user_list[$((${#user_list[@]} - 1))]}"
                if [ -z "${HANZO_CUDA_ARCHS:-}" ]; then
                    export HANZO_CUDA_ARCHS="$CUDA_COMPUTE_CAP"
                    EXPORTED_ENV+=("HANZO_CUDA_ARCHS=${HANZO_CUDA_ARCHS}")
                fi
                export CUDA_COMPUTE_CAP="$highest"
                EXPORTED_ENV+=("CUDA_COMPUTE_CAP=${CUDA_COMPUTE_CAP}")
                max_cc="$highest"
            fi
        else
            local norm_single
            norm_single="$(normalize_cc_base "${CUDA_COMPUTE_CAP// /}")"
            export CUDA_COMPUTE_CAP="$norm_single"
            EXPORTED_ENV+=("CUDA_COMPUTE_CAP=${CUDA_COMPUTE_CAP}")
            max_cc="$norm_single"
        fi
    elif [ -n "$max_cc" ]; then
        export CUDA_COMPUTE_CAP="$max_cc"
        EXPORTED_ENV+=("CUDA_COMPUTE_CAP=${CUDA_COMPUTE_CAP}")
        if [ "${#unique_caps[@]}" -gt 1 ]; then
            local sm_list=""
            local c
            for c in "${unique_caps[@]}"; do
                sm_list="${sm_list:+${sm_list}, }sm_${c}"
            done
            if [ -z "${HANZO_CUDA_ARCHS:-}" ]; then
                export HANZO_CUDA_ARCHS="$all_caps_csv"
                EXPORTED_ENV+=("HANZO_CUDA_ARCHS=${HANZO_CUDA_ARCHS}")
            fi
            echo "warning: heterogeneous NVIDIA GPUs detected (${sm_list}); setting CUDA_COMPUTE_CAP=${max_cc} (highest) and HANZO_CUDA_ARCHS=${HANZO_CUDA_ARCHS} for multi-SM fat binaries. Override with CUDA_COMPUTE_CAP=<sm> to target a single GPU." >&2
        fi
    fi

    local has_cudnn="no"
    local has_nccl="no"
    if [ "${HANZO_NO_CUDNN:-0}" != "1" ] && detect_cudnn "${CUDA_HOME:-}"; then
        has_cudnn="yes"
    fi
    if [ "${HANZO_NO_NCCL:-0}" != "1" ] && detect_nccl "${CUDA_HOME:-}"; then
        has_nccl="yes"
    fi

    if [ -z "$USER_FEATURES" ]; then
        local feat_list=("cuda")
        if [ -n "$max_cc" ] && [ "$max_cc" -ge 80 ] 2>/dev/null; then
            feat_list+=("flash-attn")
        fi
        if [ "$has_cudnn" = "yes" ]; then
            feat_list+=("cudnn")
        fi
        if [ "$has_nccl" = "yes" ] && { [ "$gpu_count" -gt 1 ] || [ "${HANZO_NCCL:-0}" = "1" ]; }; then
            feat_list+=("nccl")
        fi
        FEATURES="$(IFS=,; printf '%s' "${feat_list[*]}")"
    fi

    local sm_desc="unknown"
    if [ "${#unique_caps[@]}" -gt 0 ]; then
        sm_desc=""
        local c
        for c in "${unique_caps[@]}"; do
            sm_desc="${sm_desc:+${sm_desc},}sm_${c}"
        done
    elif [ -n "$max_cc" ]; then
        sm_desc="sm_${max_cc}"
    fi

    if [ "$gpu_count" -gt 0 ]; then
        GPU_SUMMARY="nvidia(${gpu_count}x ${sm_desc})"
    else
        GPU_SUMMARY="nvidia(${sm_desc})"
    fi

    EXTRA_BANNER=" | cuda=${CUDA_HOME:-not-found} | sm=${CUDA_COMPUTE_CAP:-auto}"
    if [ -n "${HANZO_CUDA_ARCHS:-}" ]; then
        EXTRA_BANNER="${EXTRA_BANNER} (archs=${HANZO_CUDA_ARCHS})"
    fi
    EXTRA_BANNER="${EXTRA_BANNER} | cudnn=${has_cudnn} nccl=${has_nccl}"
}

if [ -n "$USER_FEATURES" ]; then
    FEATURES="$USER_FEATURES"
    GPU_SUMMARY="override"
    # If the user explicitly asked for cuda/flash-attn/cudnn/nccl, still ensure CUDA_HOME & CUDA_COMPUTE_CAP are exported.
    case ",${USER_FEATURES}," in
        *,cuda,*|*,cuda-full,*|*,flash-attn,*|*,flash-attn-v3,*|*,cudnn,*|*,nccl,*)
            configure_nvidia_env
            FEATURES="$USER_FEATURES"
            ;;
    esac
else
    case "$OS" in
        darwin)
            case "$ARCH_RAW" in
                arm64|aarch64)
                    GPU_SUMMARY="apple-metal"
                    FEATURES="metal,accelerate"
                    ;;
                *)
                    GPU_SUMMARY="apple-cpu"
                    FEATURES="accelerate"
                    ;;
            esac
            ;;
        linux)
            HAS_NVIDIA=0
            probe_nvidia_caps
            if [ -n "$CACHED_NVIDIA_CAPS" ]; then
                HAS_NVIDIA=1
            elif [ -n "${CUDA_COMPUTE_CAP:-}" ] && detect_cuda_home >/dev/null 2>&1; then
                HAS_NVIDIA=1
            fi

            if [ "$HAS_NVIDIA" = "1" ]; then
                configure_nvidia_env
            else
                ROCM_ARCH="$(detect_rocm_arch)"
                if [ -n "$ROCM_ARCH" ] && detect_hipcc; then
                    export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
                    export ROCM_GFX_ARCH="${ROCM_GFX_ARCH:-$ROCM_ARCH}"
                    EXPORTED_ENV+=("ROCM_PATH=${ROCM_PATH}" "ROCM_GFX_ARCH=${ROCM_GFX_ARCH}")
                    GPU_SUMMARY="amd-rocm(${ROCM_GFX_ARCH})"
                    FEATURES="rocm"
                elif detect_vulkan_hw; then
                    GPU_SUMMARY="vulkan"
                    FEATURES="vulkan"
                else
                    GPU_SUMMARY="cpu"
                    FEATURES=""
                    if [ -n "${MKLROOT:-}" ] && [ -d "${MKLROOT}" ]; then
                        FEATURES="mkl"
                    fi
                fi
            fi
            ;;
        *)
            GPU_SUMMARY="cpu"
            FEATURES=""
            ;;
    esac
fi

CARGO_CMD=(cargo)
case "$MODE" in
    build)
        CARGO_CMD+=(build -p "$PACKAGE" --bin "$BIN" --profile "$PROFILE")
        ;;
    check)
        CARGO_CMD+=(check -p "$PACKAGE" --bin "$BIN" --profile "$PROFILE")
        ;;
    install)
        CARGO_CMD+=(install --path "${REPO_ROOT}/${PACKAGE}" --bin "$BIN" --profile "$PROFILE")
        ;;
esac

if [ -n "$FEATURES" ]; then
    CARGO_CMD+=(--features "$FEATURES")
fi
if [ "${#EXTRA_CARGO_ARGS[@]}" -gt 0 ]; then
    CARGO_CMD+=("${EXTRA_CARGO_ARGS[@]}")
fi

printf 'hanzo-build: %s/%s | gpu=%s%s | features=%s | profile=%s\n' \
    "$OS" "$ARCH_RAW" "$GPU_SUMMARY" "$EXTRA_BANNER" "${FEATURES:-none}" "$PROFILE"

if [ "$DRY_RUN" = "1" ]; then
    if [ "${#EXPORTED_ENV[@]}" -gt 0 ]; then
        printf 'env: %s\n' "${EXPORTED_ENV[*]}"
    fi
    printf 'cmd: %s\n' "${CARGO_CMD[*]}"
    exit 0
fi

cd "$REPO_ROOT"
exec "${CARGO_CMD[@]}"
