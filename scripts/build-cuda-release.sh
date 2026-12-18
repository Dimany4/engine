#!/usr/bin/env bash
# Build and package architecture-explicit CUDA release binaries for hanzo-engine.
#
# WHY EXPLICIT SM SUFFIXES ARE MANDATORY ON BLACKWELL:
#   CUTLASS block-scaled NVFP4 / FP8 kernels compile for architecture-specific
#   targets (`sm_120a` vs `sm_121a`) that are NOT binary-compatible across
#   Blackwell compute capabilities:
#     - `sm120` (`CUDA_COMPUTE_CAP=120`, `sm_120a`): RTX PRO 6000 / RTX 5090 /
#       Blackwell Workstation & Desktop (requires CUDA >= 12.8).
#     - `sm121` (`CUDA_COMPUTE_CAP=121`, `sm_121a`): NVIDIA GB10 / DGX Spark
#       (requires CUDA >= 13.0).
#   Never ship an `sm_121a`-only binary labeled generically as `linux-arm64-cuda`:
#   always build and publish explicit `linux-<arch>-cuda-sm120` and
#   `linux-<arch>-cuda-sm121` tarballs (plus `.sha256` checksums).
#
# Usage:
#   ./scripts/build-cuda-release.sh 120          # -> hanzo-engine-linux-<arch>-cuda-sm120.tar.gz
#   ./scripts/build-cuda-release.sh 121          # -> hanzo-engine-linux-<arch>-cuda-sm121.tar.gz
#   ./scripts/build-cuda-release.sh --all-blackwell
#
# Environment overrides:
#   OUT_DIR          Directory for output tarballs (default: ./dist)
#   EXTRA_FEATURES   Additional cargo features beyond `cuda` (e.g. `flash-attn`)
#   UPLOAD_TAG       If set (e.g. `v1.7.113`), upload assets to that GitHub release via `gh`

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: build-cuda-release.sh <compute-cap | --all-blackwell>

Arguments:
  120               Build for Blackwell Workstation/Desktop (sm_120a: RTX PRO 6000 / RTX 5090)
  121               Build for Blackwell GB10 / DGX Spark (sm_121a)
  <N>               Build for explicit CUDA compute capability N (e.g. 80, 89, 90, 100)
  --all-blackwell   Build both sm120 (CUDA_COMPUTE_CAP=120) and sm121 (CUDA_COMPUTE_CAP=121)

Environment:
  OUT_DIR           Output directory for tarballs & sha256 files (default: ./dist)
  EXTRA_FEATURES    Extra cargo features appended after `cuda`
  UPLOAD_TAG        Optional git tag to upload artifacts to with `gh release upload`
EOF
}

if [[ $# -ne 1 ]] || [[ "$1" == "-h" ]] || [[ "$1" == "--help" ]]; then
  usage
  exit 1
fi

ARCH_RAW="$(uname -m)"
case "$ARCH_RAW" in
  aarch64|arm64) ARCH="arm64" ;;
  x86_64|amd64)  ARCH="amd64" ;;
  *)
    echo "Unsupported host architecture: $ARCH_RAW" >&2
    exit 1
    ;;
esac

if ! command -v nvcc >/dev/null 2>&1; then
  echo "nvcc not found on PATH; install CUDA Toolkit (>=12.8 for sm120, >=13.0 for sm121)." >&2
  exit 1
fi

OUT_DIR="${OUT_DIR:-dist}"
mkdir -p "$OUT_DIR"

FEATURES="cuda"
if [[ -n "${EXTRA_FEATURES:-}" ]]; then
  FEATURES="${FEATURES},${EXTRA_FEATURES}"
fi

build_one() {
  local cap="$1"
  if ! [[ "$cap" =~ ^[0-9]{2,3}$ ]]; then
    echo "Invalid CUDA compute capability '$cap' (expected numeric, e.g. 120 or 121)" >&2
    exit 1
  fi

  local asset_id="linux-${ARCH}-cuda-sm${cap}"
  local target_dir="target-cuda-sm${cap}"
  local bin="${target_dir}/release/hanzo-engine"
  local asset="${OUT_DIR}/hanzo-engine-${asset_id}.tar.gz"

  echo "==> Building ${asset_id} (CUDA_COMPUTE_CAP=${cap}, features=${FEATURES})"
  CUDA_COMPUTE_CAP="${cap}" \
    cargo build --release \
      --target-dir "${target_dir}" \
      --package hanzo-cli \
      --bin hanzo-engine \
      --features "${FEATURES}"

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

if [[ "$1" == "--all-blackwell" ]]; then
  build_one 120
  build_one 121
else
  build_one "$1"
fi
