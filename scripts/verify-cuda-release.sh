#!/usr/bin/env bash
# Shared CUDA release checks. Sourced by both the packager and CPU fixtures.
configure_universal() {
  local required_archs required arch
  if (( CUDA_MAJOR < 13 )); then
    echo "error: universal CUDA release requires CUDA >= 13.0. Use --sm for a local build." >&2
    return 1
  fi
  if [[ -z "$1" ]]; then
    echo "error: cuobjdump is required to verify universal CUDA releases" >&2
    return 1
  fi
  required_archs="80,86,89,90a,100a,103a,110,120a,121a"
  HANZO_CUDA_ARCHS="${HANZO_CUDA_ARCHS:-$required_archs}"
  HANZO_CUDA_ARCHS="${HANZO_CUDA_ARCHS// /}"
  if ! [[ "$HANZO_CUDA_ARCHS" =~ ^(sm_)?[0-9]{2,3}[af]?(,(sm_)?[0-9]{2,3}[af]?)*$ ]]; then
    echo "error: malformed HANZO_CUDA_ARCHS" >&2
    return 1
  fi
  HANZO_CUDA_ARCHS="${HANZO_CUDA_ARCHS//sm_/}"
  IFS=',' read -ra expected_archs <<< "$HANZO_CUDA_ARCHS"
  IFS=',' read -ra required <<< "$required_archs"
  for arch in "${required[@]}"; do
    if [[ ",$HANZO_CUDA_ARCHS," != *",$arch,"* ]]; then
      echo "error: universal build requires sm_$arch" >&2
      return 1
    fi
  done
}

# cuobjdump may omit the architecture-specific "a" from a cubin filename.
verify_universal() {
  local bin="$1" elf_list="$2" ptx_list="$3" arch pattern
  for arch in "${expected_archs[@]}"; do
    pattern="$arch"
    if [[ "$arch" == *a ]]; then
      pattern="${arch%a}a?"
    fi
    # Avoid echo | grep -q under pipefail: large fatbins can cause SIGPIPE.
    if ! grep -Eq "(^|[.[:space:]])sm_${pattern}\.cubin[[:space:]]*$" <<< "$elf_list"; then
      echo "error: expected cubin sm_${arch} missing from ${bin}!" >&2
      return 1
    fi
  done
  if ! grep -Eq '(^|[.[:space:]])sm_80\.ptx[[:space:]]*$' <<< "$ptx_list"; then
    echo "error: expected forward-compat compute_80 PTX missing from ${bin}!" >&2
    return 1
  fi
  echo "==> Verified cubins ${expected_archs[*]} and compute_80 PTX in ${bin}"
}
