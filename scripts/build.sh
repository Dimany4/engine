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
#   HANZO_CUDA_ARCHS      Explicit multi-SM fat-binary list for hanzo-quant/hanzo-paged-attn/hanzo-engine
#   HANZO_CUDA_FATBIN=1   Build universal multi-SM fat binary (sm_80..sm_121a + dual CUTLASS)
#   CUDA_HOME             CUDA toolkit root (auto-detected, prefers <= 13.4 if unset)
#   HANZO_NCCL=1          Force-enable nccl feature when libnccl is available
#   HANZO_NO_NCCL=1       Disable auto-enabling nccl on multi-GPU hosts
#   HANZO_NO_CUDNN=1      Disable auto-enabling cudnn
#   HANZO_NO_VULKAN=1     Disable Vulkan fallback detection
#   ROCM_PATH             ROCm root (default: /opt/rocm)
#   ROCM_GFX_ARCH         Explicit AMD GPU target (e.g. gfx942, gfx950, gfx1151)
#   HANZO_ROCM_ARCHS      Explicit multi-arch HIP fatbin list (e.g. gfx90a;gfx942;gfx950;gfx1100;gfx1151;gfx1201)
#   AMDGPU_TARGETS        Standard ROCm multi-arch target override (honored when HANZO_ROCM_ARCHS is unset)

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
    sed -n '2,34p' "$0" | sed 's/^# \{0,1\}//'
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

detect_rocm_archs() {
    local rocm_root="${ROCM_PATH:-/opt/rocm}"
    local archs=""
    if command -v offload-arch >/dev/null 2>&1; then
        archs="$(offload-arch 2>/dev/null | grep -oE 'gfx[0-9][0-9a-f]{2,3}\b' | sort -u | tr '\n' ';' | sed 's/;$//' || true)"
    fi
    if [ -z "$archs" ]; then
        local bin
        for bin in rocminfo "${rocm_root}/bin/rocminfo"; do
            if command -v "$bin" >/dev/null 2>&1 || [ -x "$bin" ]; then
                archs="$("$bin" 2>/dev/null | grep -oE 'gfx[0-9][0-9a-f]{2,3}\b' | sort -u | tr '\n' ';' | sed 's/;$//' || true)"
                [ -n "$archs" ] && break
            fi
        done
    fi
    if [ -z "$archs" ] && [ -d "/sys/class/kfd/kfd/topology/nodes" ]; then
        local prop simd ver major minor step gfx found=""
        for prop in /sys/class/kfd/kfd/topology/nodes/*/properties; do
            [ -r "$prop" ] || continue
            simd="$(awk '$1 == "simd_count" { print $2; exit }' "$prop" 2>/dev/null || echo 0)"
            [ "${simd:-0}" -gt 0 ] 2>/dev/null || continue
            ver="$(awk '$1 == "gfx_target_version" { print $2; exit }' "$prop" 2>/dev/null || echo 0)"
            if [ "${ver:-0}" -gt 0 ] 2>/dev/null; then
                major=$((ver / 10000))
                minor=$(((ver / 100) % 100))
                step=$((ver % 100))
                gfx="$(printf 'gfx%d%x%x' "$major" "$minor" "$step")"
                case ";${found};" in
                    *";${gfx};"*) ;;
                    *) found="${found:+${found};}${gfx}" ;;
                esac
            fi
        done
        archs="$found"
    fi
    printf '%s' "$archs"
}

detect_rocm_arch() {
    local all
    all="$(detect_rocm_archs)"
    printf '%s' "${all%%;*}"
}

detect_hipcc() {
    local rocm_root="${ROCM_PATH:-/opt/rocm}"
    command -v hipcc >/dev/null 2>&1 || [ -x "${rocm_root}/bin/hipcc" ]
}

# Filter a semicolon-separated AMD target list against the installed hipcc so older ROCm 6.x
# toolchains automatically drop unrecognized targets (e.g. gfx950) instead of failing the build.
probe_hipcc_rocm_archs() {
    local requested="$1"
    local rocm_root="${ROCM_PATH:-/opt/rocm}"
    local hipcc_bin="hipcc"
    if [ -x "${rocm_root}/bin/hipcc" ]; then
        hipcc_bin="${rocm_root}/bin/hipcc"
    elif ! command -v hipcc >/dev/null 2>&1; then
        printf '%s' "$requested"
        return 0
    fi

    local tmp_src tmp_obj
    tmp_src="$(mktemp /tmp/hanzo-rocm-probe-XXXXXX.hip.cpp 2>/dev/null || true)"
    tmp_obj="$(mktemp /tmp/hanzo-rocm-probe-XXXXXX.o 2>/dev/null || true)"
    if [ -z "$tmp_src" ] || [ -z "$tmp_obj" ]; then
        rm -f "$tmp_src" "$tmp_obj" 2>/dev/null || true
        printf '%s' "$requested"
        return 0
    fi
    printf '#include <hip/hip_runtime.h>\n__global__ void _hanzo_probe() {}\n' > "$tmp_src"

    local archs=()
    local tok
    IFS=';, ' read -ra _raw_rocm <<< "$requested"
    for tok in "${_raw_rocm[@]}"; do
        [ -n "$tok" ] && archs+=("$tok")
    done

    local all_args=()
    for tok in "${archs[@]}"; do
        all_args+=("--offload-arch=${tok}")
    done

    local supported=""
    if [ "${#all_args[@]}" -gt 0 ] && "$hipcc_bin" --cuda-device-only -c "${all_args[@]}" "$tmp_src" -o "$tmp_obj" >/dev/null 2>&1; then
        supported="$(IFS=';'; printf '%s' "${archs[*]}")"
    else
        for tok in "${archs[@]}"; do
            if "$hipcc_bin" --cuda-device-only -c "--offload-arch=${tok}" "$tmp_src" -o "$tmp_obj" >/dev/null 2>&1; then
                supported="${supported:+${supported};}${tok}"
            fi
        done
    fi

    rm -f "$tmp_src" "$tmp_obj" 2>/dev/null || true
    printf '%s' "${supported:-$requested}"
}

configure_rocm_env() {
    export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
    local detected_archs="${1:-}"
    local explicit_multi="${HANZO_ROCM_ARCHS:-${AMDGPU_TARGETS:-}}"
    if [ -n "$explicit_multi" ]; then
        local probed
        probed="$(probe_hipcc_rocm_archs "$explicit_multi")"
        export HANZO_ROCM_ARCHS="$probed"
        export ROCM_GFX_ARCH="${ROCM_GFX_ARCH:-${probed%%;*}}"
        EXPORTED_ENV+=("ROCM_PATH=${ROCM_PATH}" "HANZO_ROCM_ARCHS=${HANZO_ROCM_ARCHS}" "ROCM_GFX_ARCH=${ROCM_GFX_ARCH}")
        GPU_SUMMARY="amd-rocm(${HANZO_ROCM_ARCHS})"
    elif [ -n "${ROCM_GFX_ARCH:-}" ]; then
        export ROCM_GFX_ARCH
        EXPORTED_ENV+=("ROCM_PATH=${ROCM_PATH}" "ROCM_GFX_ARCH=${ROCM_GFX_ARCH}")
        GPU_SUMMARY="amd-rocm(${ROCM_GFX_ARCH})"
    elif [ -n "$detected_archs" ]; then
        if [[ "$detected_archs" == *";"* ]]; then
            local probed
            probed="$(probe_hipcc_rocm_archs "$detected_archs")"
            export HANZO_ROCM_ARCHS="$probed"
            export ROCM_GFX_ARCH="${probed%%;*}"
            EXPORTED_ENV+=("ROCM_PATH=${ROCM_PATH}" "HANZO_ROCM_ARCHS=${HANZO_ROCM_ARCHS}" "ROCM_GFX_ARCH=${ROCM_GFX_ARCH}")
            GPU_SUMMARY="amd-rocm(${HANZO_ROCM_ARCHS})"
        else
            export ROCM_GFX_ARCH="$detected_archs"
            EXPORTED_ENV+=("ROCM_PATH=${ROCM_PATH}" "ROCM_GFX_ARCH=${ROCM_GFX_ARCH}")
            GPU_SUMMARY="amd-rocm(${ROCM_GFX_ARCH})"
        fi
    else
        local defaults="gfx90a;gfx942;gfx950;gfx1100;gfx1151;gfx1201"
        local probed
        probed="$(probe_hipcc_rocm_archs "$defaults")"
        export HANZO_ROCM_ARCHS="$probed"
        export ROCM_GFX_ARCH="${probed%%;*}"
        EXPORTED_ENV+=("ROCM_PATH=${ROCM_PATH}" "HANZO_ROCM_ARCHS=${HANZO_ROCM_ARCHS}" "ROCM_GFX_ARCH=${ROCM_GFX_ARCH}")
        GPU_SUMMARY="amd-rocm(${HANZO_ROCM_ARCHS})"
    fi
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

    local min_cc=""
    local max_cc=""
    local all_caps_csv=""
    if [ "${#unique_caps[@]}" -gt 0 ]; then
        min_cc="${unique_caps[0]}"
        max_cc="${unique_caps[$((${#unique_caps[@]} - 1))]}"
        all_caps_csv="$(IFS=,; printf '%s' "${unique_caps[*]}")"
    fi

    if [ "${HANZO_CUDA_FATBIN:-0}" = "1" ] || [ "${HANZO_CUDA_FATBIN:-}" = "true" ] || [ "${HANZO_CUDA_FATBIN:-}" = "TRUE" ]; then
        # Universal fat binary: pin bindgen_cuda (hanzo-ml) to sm_80 so PTX is
        # forward-compatible across Ampere..Blackwell/Thor, while hanzo-quant,
        # hanzo-paged-attn, and hanzo-engine embed all cubins + dual sm_120a/sm_121a CUTLASS.
        if [ -z "${CUDA_COMPUTE_CAP:-}" ]; then
            export CUDA_COMPUTE_CAP="80"
            EXPORTED_ENV+=("CUDA_COMPUTE_CAP=${CUDA_COMPUTE_CAP}")
        fi
        export HANZO_CUDA_FATBIN=1
        EXPORTED_ENV+=("HANZO_CUDA_FATBIN=1")
        max_cc="${max_cc:-121}"
    elif [ -n "${CUDA_COMPUTE_CAP:-}" ]; then
        # User explicitly set CUDA_COMPUTE_CAP. If comma-separated (e.g. 89,120 or 120,121),
        # keep the lowest integer in CUDA_COMPUTE_CAP (so bindgen_cuda PTX runs on every SM
        # in the list) and forward the full list via HANZO_CUDA_ARCHS for multi-SM fat binaries.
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
                local lowest="${user_list[0]}"
                local highest="${user_list[$((${#user_list[@]} - 1))]}"
                if [ -z "${HANZO_CUDA_ARCHS:-}" ]; then
                    export HANZO_CUDA_ARCHS="$CUDA_COMPUTE_CAP"
                    EXPORTED_ENV+=("HANZO_CUDA_ARCHS=${HANZO_CUDA_ARCHS}")
                fi
                export CUDA_COMPUTE_CAP="$lowest"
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
        if [ "${#unique_caps[@]}" -gt 1 ]; then
            local sm_list=""
            local c
            for c in "${unique_caps[@]}"; do
                sm_list="${sm_list:+${sm_list}, }sm_${c}"
            done
            export CUDA_COMPUTE_CAP="$min_cc"
            EXPORTED_ENV+=("CUDA_COMPUTE_CAP=${CUDA_COMPUTE_CAP}")
            if [ -z "${HANZO_CUDA_ARCHS:-}" ]; then
                export HANZO_CUDA_ARCHS="$all_caps_csv"
                EXPORTED_ENV+=("HANZO_CUDA_ARCHS=${HANZO_CUDA_ARCHS}")
            fi
            echo "warning: heterogeneous NVIDIA GPUs detected (${sm_list}); setting CUDA_COMPUTE_CAP=${min_cc} (PTX baseline) and HANZO_CUDA_ARCHS=${HANZO_CUDA_ARCHS} for multi-SM fat binaries. Override with CUDA_COMPUTE_CAP=<sm> to target a single GPU." >&2
        else
            export CUDA_COMPUTE_CAP="$max_cc"
            EXPORTED_ENV+=("CUDA_COMPUTE_CAP=${CUDA_COMPUTE_CAP}")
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
        *,rocm,*)
            configure_rocm_env "$(detect_rocm_archs)"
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
                ROCM_ARCHS="$(detect_rocm_archs)"
                if [ -n "$ROCM_ARCHS" ] && detect_hipcc; then
                    configure_rocm_env "$ROCM_ARCHS"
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
