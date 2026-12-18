#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export PATH="$tmp:$PATH" GPU=GPU-1234 TEST_PIDS="" TEST_COUNT=1
cat >"$tmp/nvidia-smi" <<'MOCK'
#!/usr/bin/env bash
case "$*" in
  *query-compute-apps*) printf '%s\n' "$TEST_PIDS"; exit "${TEST_RC:-0}" ;;
  *query-gpu*) echo "$GPU"; if [[ $1 != -i && $TEST_COUNT == 2 ]]; then echo GPU-5678; fi ;;
  *) exit 2 ;;
esac
MOCK
chmod +x "$tmp/nvidia-smi"
export CUDA_VISIBLE_DEVICES=0
[[ $(bash idle_gpu.sh) == "$GPU" ]]
reject() {
  if bash idle_gpu.sh 2>/dev/null; then echo 'Unsafe GPU selection accepted' >&2; exit 1; fi
}
TEST_PIDS=345 reject
TEST_RC=1 reject
TEST_COUNT=2 reject
CUDA_VISIBLE_DEVICES=GPU-123 reject
CUDA_VISIBLE_DEVICES=0,1 reject
[[ $(CUDA_VISIBLE_DEVICES=$GPU TEST_COUNT=2 bash idle_gpu.sh) == "$GPU" ]]
echo "GPU preflight cases passed"
