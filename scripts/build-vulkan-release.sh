#!/usr/bin/env bash
# Build and package portable Vulkan release binaries for hanzo-engine
# (Intel Arc / Xe2 DPAS coopmat + Wave32/64 DSL, AMD RADV, NVIDIA Vulkan).
#
# Usage:
#   ./scripts/build-vulkan-release.sh   # -> hanzo-engine-linux-amd64-vulkan.tar.gz
#
# Environment overrides:
#   OUT_DIR          Output directory for tarballs & sha256 files (default: ./dist)
#   EXTRA_FEATURES   Extra cargo features appended after `vulkan`
#   UPLOAD_TAG       If set (e.g. `v1.7.113`), upload assets to that GitHub release via `gh`

set -euo pipefail

if [[ "${1:-}" == "-h" ]] || [[ "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: build-vulkan-release.sh

Environment:
  OUT_DIR          Output directory for tarballs & sha256 files (default: ./dist)
  EXTRA_FEATURES   Extra cargo features appended after `vulkan`
  UPLOAD_TAG       Optional git tag to upload artifacts to with `gh release upload`
EOF
  exit 0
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

FEATURES="vulkan"
if [[ -n "${EXTRA_FEATURES:-}" ]]; then
  FEATURES="${FEATURES},${EXTRA_FEATURES}"
fi

ASSET_ID="linux-${ARCH}-vulkan"
TARGET_DIR="${CARGO_TARGET_DIR:-target-vulkan}"
BIN="${TARGET_DIR}/release/hanzo-engine"
ASSET="${OUT_DIR}/hanzo-engine-${ASSET_ID}.tar.gz"

echo "==> Building ${ASSET_ID} (features=${FEATURES})"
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
