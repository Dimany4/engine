#!/usr/bin/env bash
# From the repository root. No toolkit, GPU, build, or upload.
set -euo pipefail
source scripts/verify-cuda-release.sh
CUDA_MAJOR=13
unset HANZO_CUDA_ARCHS

reject_artifact() {
  if verify_universal fixture "$1" "$2" 2>/dev/null; then
    echo "Unexpectedly accepted incomplete artifact" >&2
    exit 1
  fi
}
reject_configuration() {
  if configure_universal "$1" 2>/dev/null; then
    echo "Unexpectedly accepted incomplete configuration" >&2
    exit 1
  fi
}

configure_universal /fixture/cuobjdump
elf="$(printf 'ELF file 1: test.sm_%s.cubin\n' 80 86 89 90a 100a 103a 110 120a 121a)"
ptx="PTX file 1: test.sm_80.ptx"
verify_universal fixture "$elf" "$ptx"
large="$(for ((i=0; i<10000; i++)); do echo "ELF file $i: test.sm_80.cubin"; done)"
verify_universal fixture "${elf//a.cubin/.cubin}
$large" "$ptx"
for sm in 86 110 120a 121a; do
  reject_artifact "${elf/sm_$sm.cubin/sm_${sm}0.cubin}" "$ptx"
done
reject_artifact "$elf" "test.sm_800.ptx"
reject_configuration ""
CUDA_MAJOR=12 reject_configuration /fixture/cuobjdump
HANZO_CUDA_ARCHS=80,89,90a,100a,103a,110,120a,121a reject_configuration /fixture/cuobjdump
HANZO_CUDA_ARCHS=80,86,89,90a,100a,103a,110,120a reject_configuration /fixture/cuobjdump
HANZO_CUDA_ARCHS=80,86,89,90a,100a,103a,110,120a,121a,130
configure_universal /fixture/cuobjdump
reject_artifact "$elf" "$ptx"
echo "Universal CUDA artifact gate fixtures passed."
