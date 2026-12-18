#!/usr/bin/env bash
# Resolve one unambiguous GPU and refuse to start beside any CUDA client.
set -euo pipefail
selector=${CUDA_VISIBLE_DEVICES:?select an idle GPU}
if [[ $selector =~ ^[0-9]+$ ]]; then
  devices=$(nvidia-smi --query-gpu=uuid --format=csv,noheader)
  if [[ $selector != 0 || $devices == *$'\n'* ]]; then
    echo 'Use the full GPU UUID on multi-GPU systems.' >&2
    exit 2
  fi
  selector=$devices
fi
if [[ ! $selector =~ ^GPU-[0-9a-fA-F-]+$ ]]; then
  echo 'Expected a single NVIDIA GPU UUID.' >&2
  exit 2
fi
uuid=$(nvidia-smi -i "$selector" --query-gpu=uuid --format=csv,noheader)
[[ $uuid == "$selector" ]] || { echo 'GPU selection did not resolve exactly.' >&2; exit 2; }
pids=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ -n $pids ]]; then
  echo "GPU $uuid is occupied. Skipping benchmark. Compute PIDs: ${pids//$'\n'/ }" >&2
  exit 1
fi
printf '%s\n' "$uuid"
