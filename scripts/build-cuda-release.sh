#!/usr/bin/env bash
# Build and package ONE universal CUDA fat binary for hanzo-engine.
#
# UNIVERSAL CUDA FAT BINARY ARCHITECTURE:
#   One binary (`hanzo-engine-linux-<arch>-cuda.tar.gz`) embeds cubins + PTX
#   for every supported NVIDIA generation from Ampere through Blackwell & Thor,
#   and compiles BOTH Blackwell SM12x CUTLASS libraries (`sm_120a` AND `sm_121a`)
#   with distinct C ABI symbols + C++ namespaces, dispatching once per device
#   ordinal by `(major, minor)` with zero runtime overhead:
#
#     - `sm_80` (+ `compute_80` PTX): Ampere (A100) & forward-compat
#     - `sm_86`:  Ampere Workstation/Consumer (RTX 3090 / RTX A6000 / A10 / A40)
#     - `sm_89`:  Ada Lovelace (L4 / L40S / RTX 4090)
#     - `sm_90a`: Hopper (H100 / H200 / GH200)
#     - `sm_100a`: Blackwell DC (B200 / GB200; excludes SM12x warp-MMA cubins)
#     - `sm_103a`: Blackwell Ultra (B300 / GB300 / DGX Station GB300; excludes SM12x warp-MMA cubins)
#     - `sm_110`: NVIDIA Thor / IGX Thor 7000 iGPU (excludes SM12x warp-MMA cubins)
#     - `sm_120a`: Blackwell Workstation/Desktop (RTX PRO 4500/5000/6000 / RTX 5090, CUDA >= 12.8)
#     - `sm_121a`: Blackwell DGX Spark GB10 (CUDA >= 13.0)
#
# Usage:
#   ./scripts/build-cuda-release.sh                # universal fatbin -> hanzo-engine-linux-<arch>-cuda.tar.gz
#   ./scripts/build-cuda-release.sh --universal    # same as default
#   ./scripts/build-cuda-release.sh --sm 120       # optional single-SM dev build -> ...-cuda-sm120.tar.gz
#
# Environment overrides:
#   OUT_DIR           Directory for output tarballs (default: ./dist)
#   EXTRA_FEATURES    Additional cargo features beyond `cuda` (e.g. `flash-attn`)
#   HANZO_CUDA_ARCHS  Override target SM list in universal mode
#   CUDA_HOME         Explicit CUDA toolkit root (auto-selects highest <= 13.4 if unset)
#   UPLOAD_TAG        If set (e.g. `v1.7.114`), upload assets to that GitHub release via `gh`

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: build-cuda-release.sh [--universal | --sm <compute-cap>]

Modes:
  (default) / --universal   Build ONE universal CUDA fat binary covering all NVIDIA
                            generations (sm_80 + compute_80 PTX, sm_86, sm_89, sm_90a, sm_100a,
                            sm_103a, sm_110, sm_120a, sm_121a) with dual sm_120a + sm_121a CUTLASS:
                              -> hanzo-engine-linux-<arch>-cuda.tar.gz
  --sm <N>                  Optional single-SM local/dev build (e.g. --sm 120 or --sm 121):
                              -> hanzo-engine-linux-<arch>-cuda-sm<N>.tar.gz

Environment:
  OUT_DIR           Output directory for tarballs & sha256 files (default: ./dist)
  EXTRA_FEATURES    Extra cargo features appended after `cuda`
  HANZO_CUDA_ARCHS  Optional explicit comma-separated SM list for universal mode
  CUDA_HOME         Explicit CUDA toolkit root (prefers highest <= 13.4 when unset)
  UPLOAD_TAG        Optional git tag to upload artifacts to with `gh release upload`
EOF
}

MODE="universal"
SINGLE_CAP=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --universal)
      MODE="universal"
      shift
      ;;
    --sm)
      [[ $# -ge 2 ]] || { echo "error: --sm requires a compute capability argument" >&2; exit 2; }
      MODE="single"
      SINGLE_CAP="$2"
      shift 2
      ;;
    --sm=*)
      MODE="single"
      SINGLE_CAP="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

ARCH_RAW="$(uname -m)"
case "$ARCH_RAW" in
  aarch64|arm64) ARCH="arm64" ;;
  x86_64|amd64)  ARCH="amd64" ;;
  *)
    echo "Unsupported host architecture: $ARCH_RAW" >&2
    exit 1
    ;;
esac

# Auto-select highest cudarc-compatible CUDA toolkit (<= 13.4) if CUDA_HOME is unset.
CUDA_MAX_SUPPORTED_MAJOR=13
CUDA_MAX_SUPPORTED_MINOR=4

nvcc_version_pair() {
  local nvcc_bin="$1"
  "$nvcc_bin" --version 2>/dev/null \
    | sed -n 's/.*release \([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1 \2/p' \
    | head -n 1
}

cuda_home_supported() {
  local dir="$1"
  [[ -x "${dir}/bin/nvcc" ]] || return 1
  local pair major minor
  pair="$(nvcc_version_pair "${dir}/bin/nvcc")"
  [[ -n "$pair" ]] || return 0
  read -r major minor <<< "$pair"
  if (( major > CUDA_MAX_SUPPORTED_MAJOR )) || (( major == CUDA_MAX_SUPPORTED_MAJOR && minor > CUDA_MAX_SUPPORTED_MINOR )); then
    return 1
  fi
  return 0
}

detect_cuda_home() {
  local candidate nvcc_path dir fallback=""
  for candidate in "${CUDA_HOME:-}" "${CUDA_PATH:-}" "${CUDA_ROOT:-}"; do
    if [[ -n "$candidate" && -x "${candidate}/bin/nvcc" ]]; then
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
    [[ -x "${dir}/bin/nvcc" ]] && candidates+=("$dir")
  fi

  [[ -x "/usr/local/cuda/bin/nvcc" ]] && candidates+=("/usr/local/cuda")
  for candidate in $(ls -d /usr/local/cuda-* 2>/dev/null | sort -V -r); do
    [[ -x "${candidate}/bin/nvcc" ]] && candidates+=("$candidate")
  done

  for candidate in "${candidates[@]}"; do
    [[ -z "$fallback" ]] && fallback="$candidate"
    if cuda_home_supported "$candidate"; then
      printf '%s' "$candidate"
      return 0
    fi
  done

  if [[ -n "$fallback" ]]; then
    printf '%s' "$fallback"
    return 0
  fi
  return 1
}

if detected_cuda="$(detect_cuda_home)"; then
  export CUDA_HOME="$detected_cuda"
  export CUDA_PATH="$detected_cuda"
  export CUDA_ROOT="$detected_cuda"
  export PATH="${CUDA_HOME}/bin:${PATH}"
fi

if ! command -v nvcc >/dev/null 2>&1; then
  echo "nvcc not found on PATH; install CUDA Toolkit (>=13.0 for full universal fatbin including sm_121a)." >&2
  exit 1
fi

read -r CUDA_MAJOR CUDA_MINOR <<< "$(nvcc_version_pair "$(command -v nvcc)")"
echo "==> Using CUDA Toolkit ${CUDA_MAJOR}.${CUDA_MINOR} at $(command -v nvcc)"

OUT_DIR="${OUT_DIR:-dist}"
mkdir -p "$OUT_DIR"

FEATURES="cuda"
if [[ -n "${EXTRA_FEATURES:-}" ]]; then
  FEATURES="${FEATURES},${EXTRA_FEATURES}"
fi

package_and_upload() {
  local asset_id="$1"
  local target_dir="$2"
  local bin="${target_dir}/release/hanzo-engine"
  local asset="${OUT_DIR}/hanzo-engine-${asset_id}.tar.gz"

  test -f "${bin}"
  strip "${bin}" || true

  COPYFILE_DISABLE=1 tar -czf "${asset}" -C "${target_dir}/release" hanzo-engine
  if command -v sha256sum >/dev/null 2>&1; then
    (cd "${OUT_DIR}" && sha256sum "$(basename "${asset}")" > "$(basename "${asset}").sha256")
  else
    (cd "${OUT_DIR}" && shasum -a 256 "$(basename "${asset}")" > "$(basename "${asset}").sha256")
  fi

  echo "==> Packaged ${asset} ($(du -h "${asset}" | awk '{print $1}'))"
  cat "${asset}.sha256"

  if [[ -n "${UPLOAD_TAG:-}" ]]; then
    echo "==> Uploading ${asset} to release ${UPLOAD_TAG}"
    gh release view "${UPLOAD_TAG}" >/dev/null 2>&1 || \
      gh release create "${UPLOAD_TAG}" --title "hanzo-engine ${UPLOAD_TAG}" --generate-notes
    gh release upload "${UPLOAD_TAG}" "${asset}" "${asset}.sha256" --clobber
  fi
}

if [[ "$MODE" == "universal" ]]; then
  if [[ -z "${HANZO_CUDA_ARCHS:-}" ]]; then
    if (( CUDA_MAJOR >= 13 )); then
      HANZO_CUDA_ARCHS="80,86,89,90a,100a,103a,110,120a,121a"
    elif (( CUDA_MAJOR == 12 && CUDA_MINOR >= 8 )); then
      echo "warning: CUDA ${CUDA_MAJOR}.${CUDA_MINOR} < 13.0; building universal fatbin without sm_103a/sm_110/sm_121a" >&2
      HANZO_CUDA_ARCHS="80,86,89,90a,100a,120a"
    else
      echo "error: universal CUDA release requires CUDA >= 12.8 (found ${CUDA_MAJOR}.${CUDA_MINOR})" >&2
      exit 1
    fi
  fi

  asset_id="linux-${ARCH}-cuda"
  target_dir="target-cuda-universal"

  # CUDA_COMPUTE_CAP=80 ensures bindgen_cuda (hanzo-ml) emits forward-compatible compute_80 PTX
  # that runs on Ampere through Blackwell/Thor, while HANZO_CUDA_FATBIN=1 + HANZO_CUDA_ARCHS
  # embed native cubins for every generation plus dual sm_120a + sm_121a CUTLASS libraries.
  echo "==> Building universal ${asset_id} (HANZO_CUDA_ARCHS=${HANZO_CUDA_ARCHS}, CUDA_COMPUTE_CAP=80, features=${FEATURES})"
  HANZO_CUDA_FATBIN=1 \
  HANZO_CUDA_ARCHS="${HANZO_CUDA_ARCHS}" \
  CUDA_COMPUTE_CAP=80 \
  HANZO_ENGINE_VERSION="${HANZO_ENGINE_VERSION:-${UPLOAD_TAG:-}}" \
    cargo build --release \
      --target-dir "${target_dir}" \
      --package hanzo-cli \
      --bin hanzo-engine \
      --features "${FEATURES}"

  bin="${target_dir}/release/hanzo-engine"
  if command -v cuobjdump >/dev/null 2>&1; then
    echo "==> Verifying embedded cubin/PTX targets in ${bin}"
    elf_list="$(cuobjdump --list-elf "${bin}")"
    ptx_list="$(cuobjdump --list-ptx "${bin}")"
    echo "${elf_list}" | grep -oE 'sm_[0-9]+[af]?' | sort -u | tr '\n' ' '; echo ""
    echo "${ptx_list}" | grep -oE 'sm_[0-9]+[af]?' | sort -u | tr '\n' ' '; echo "(PTX)"

    IFS=',' read -ra expected_toks <<< "${HANZO_CUDA_ARCHS}"
    for tok in "${expected_toks[@]}"; do
      tok="${tok// /}"
      tok="${tok#sm_}"
      [[ -n "$tok" ]] || continue
      if ! echo "${elf_list}" | grep -q "sm_${tok}\.cubin"; then
        echo "error: expected cubin sm_${tok} missing from ${bin}!" >&2
        exit 1
      fi
    done
    if ! echo "${ptx_list}" | grep -q "sm_80\.ptx"; then
      echo "error: expected forward-compat compute_80 PTX missing from ${bin}!" >&2
      exit 1
    fi
  fi

  package_and_upload "${asset_id}" "${target_dir}"
else
  if ! [[ "$SINGLE_CAP" =~ ^[0-9]{2,3}$ ]]; then
    echo "Invalid CUDA compute capability '${SINGLE_CAP}' (expected numeric, e.g. 120 or 121)" >&2
    exit 1
  fi
  asset_id="linux-${ARCH}-cuda-sm${SINGLE_CAP}"
  target_dir="target-cuda-sm${SINGLE_CAP}"
  echo "==> Building single-SM ${asset_id} (CUDA_COMPUTE_CAP=${SINGLE_CAP}, features=${FEATURES})"
  CUDA_COMPUTE_CAP="${SINGLE_CAP}" \
  HANZO_ENGINE_VERSION="${HANZO_ENGINE_VERSION:-${UPLOAD_TAG:-}}" \
    cargo build --release \
      --target-dir "${target_dir}" \
      --package hanzo-cli \
      --bin hanzo-engine \
      --features "${FEATURES}"
  package_and_upload "${asset_id}" "${target_dir}"
fi
