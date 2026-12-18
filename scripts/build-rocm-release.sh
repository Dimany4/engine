#!/usr/bin/env bash
# Build and package AMD ROCm release binaries for hanzo-engine (default: gfx1151 Strix Halo).
#
# Usage:
#   ./scripts/build-rocm-release.sh                         # -> hanzo-engine-linux-amd64-rocm.tar.gz (gfx1151)
#   ./scripts/build-rocm-release.sh gfx1151,gfx1100,gfx1201 # -> multi-arch fatbin
#
# Environment overrides:
#   ROCM_PATH        ROCm installation root (default: /opt/rocm)
#   ROCM_GFX_ARCH    Comma-separated offload arches (default: arg1 or gfx1151)
#   OUT_DIR          Output directory for tarballs & sha256 files (default: ./dist)
#   EXTRA_FEATURES   Extra cargo features appended after `rocm`
#   UPLOAD_TAG       If set (e.g. `v1.7.113`), upload assets to that GitHub release via `gh`

set -euo pipefail

if [[ "${1:-}" == "-h" ]] || [[ "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: build-rocm-release.sh [gfx-arch-list]

Arguments:
  gfx-arch-list    Optional comma-separated AMD GPU targets (default: gfx1151)
                   e.g. gfx1151 (Strix Halo) or gfx1151,gfx1100,gfx1201

Environment:
  ROCM_PATH        ROCm installation root (default: /opt/rocm)
  ROCM_GFX_ARCH    Target GPU architecture(s) (overridden by positional argument)
  OUT_DIR          Output directory for tarballs & sha256 files (default: ./dist)
  EXTRA_FEATURES   Extra cargo features appended after `rocm`
  UPLOAD_TAG       Optional git tag to upload artifacts to with `gh release upload`
EOF
  exit 0
fi

ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
ROCM_GFX_ARCH="${1:-${ROCM_GFX_ARCH:-gfx1151}}"

if ! command -v hipcc >/dev/null 2>&1 && [[ ! -x "${ROCM_PATH}/bin/hipcc" ]]; then
  echo "hipcc not found on PATH or at ${ROCM_PATH}/bin/hipcc; install ROCm." >&2
  exit 1
fi

ARCH_RAW="$(uname -m)"
case "$ARCH_RAW" in
  x86_64|amd64)  ARCH="amd64" ;;
  aarch64|arm64) ARCH="arm64" ;;
  *)
    echo "Unsupported host architecture: $ARCH_RAW" >&2
    exit 1
    ;;
esac

OUT_DIR="${OUT_DIR:-dist}"
mkdir -p "$OUT_DIR"

FEATURES="rocm"
if [[ -n "${EXTRA_FEATURES:-}" ]]; then
  FEATURES="${FEATURES},${EXTRA_FEATURES}"
fi

ASSET_ID="linux-${ARCH}-rocm"
TARGET_DIR="${CARGO_TARGET_DIR:-target-rocm}"
BIN="${TARGET_DIR}/release/hanzo-engine"
ASSET="${OUT_DIR}/hanzo-engine-${ASSET_ID}.tar.gz"

echo "==> Building ${ASSET_ID} (ROCM_PATH=${ROCM_PATH}, ROCM_GFX_ARCH=${ROCM_GFX_ARCH}, features=${FEATURES})"
ROCM_PATH="${ROCM_PATH}" \
ROCM_GFX_ARCH="${ROCM_GFX_ARCH}" \
  cargo build --release \
    --target-dir "${TARGET_DIR}" \
    --package hanzo-cli \
    --bin hanzo-engine \
    --features "${FEATURES}"

test -f "${BIN}"
strip "${BIN}" || true

COPYFILE_DISABLE=1 tar -czf "${ASSET}" -C "${TARGET_DIR}/release" hanzo-engine
if command -v sha256sum >/dev/null 2>&1; then
  (cd "${OUT_DIR}" && sha256sum "$(basename "${ASSET}")" > "$(basename "${ASSET}").sha256")
else
  (cd "${OUT_DIR}" && shasum -a 256 "$(basename "${ASSET}")" > "$(basename "${ASSET}").sha256")
fi

echo "==> Packaged ${ASSET} ($(du -h "${ASSET}" | awk '{print $1}'))"
cat "${ASSET}.sha256"

if [[ -n "${UPLOAD_TAG:-}" ]]; then
  echo "==> Uploading ${ASSET} to release ${UPLOAD_TAG}"
  gh release view "${UPLOAD_TAG}" >/dev/null 2>&1 || \
    gh release create "${UPLOAD_TAG}" --title "hanzo-engine ${UPLOAD_TAG}" --generate-notes
  gh release upload "${UPLOAD_TAG}" "${ASSET}" "${ASSET}.sha256" --clobber
fi
