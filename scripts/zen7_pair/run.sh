#!/usr/bin/env bash
# Run from an idle, explicitly selected GPU. No changes to existing servers.
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?select one GPU by UUID or ordinal}"
: "${MODEL:?set MODEL to your local NVFP4 checkpoint directory}"
case "$CUDA_VISIBLE_DEVICES" in *,*) echo 'select just one GPU' >&2; exit 2;; esac
here=$(cd "$(dirname "$0")" && pwd)
bin=${BIN:-"$here/../../target/release/hanzo-engine"}
port=${PORT:-18987}
out=${OUT:-"pair-$(date -u +%Y%m%dT%H%M%SZ)"}
passes=${PASSES:-1}
[[ $passes == 1 || $passes == 3 ]]
[[ -x $bin && -r $MODEL/tokenizer.json ]]
python3 -c 'import tokenizers'
gpu=$(bash "$here/idle_gpu.sh")
export CUDA_VISIBLE_DEVICES=$gpu
exec 9>>"${XDG_RUNTIME_DIR:-${TMPDIR:-/tmp}}/hanzo-pair-$UID-$gpu.lock"
flock -n 9 || { echo 'Another paired benchmark owns this GPU.' >&2; exit 1; }
mkdir -m 700 "$out"
sha256sum "$bin" "$MODEL/config.json" "$MODEL/tokenizer.json" >"$out/checksums"
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv >"$out/gpu.txt"
printf 'passes=%s\n' "$passes" >>"$out/gpu.txt"
export ENGINE_DFLASH=0 HF_HUB_OFFLINE=1
unset ENGINE_PREFILL_CHUNK_SIZE HANZO_PREFILL_CHUNK_SIZE
cleanup() {
  if [[ -n ${pid:-} ]]; then
    kill -TERM "$pid" 2>/dev/null || true
    for _ in {1..15}; do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    if [[ $(readlink "/proc/$pid/exe" || true) == "$(realpath "$bin")" ]]; then
      kill -KILL "$pid" 2>/dev/null || true
    fi
    wait "$pid" 2>/dev/null || true
    pid=
  fi
}
trap cleanup EXIT
trap 'exit 1' INT TERM
for mode in ${ORDER:-fixed priority}; do
  case "$mode" in
    fixed) export HANZO_PREFILL_TARGET_MS=0 ENGINE_DECODE_SHARE=0.50;;
    priority) export HANZO_PREFILL_TARGET_MS=250 ENGINE_DECODE_SHARE=0.90;;
    *) echo "unknown mode $mode" >&2; exit 2;;
  esac
  [[ ! -e $out/$mode.json ]]
  python3 -c 'import socket,sys; s=socket.socket(); s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1); s.bind(("127.0.0.1",int(sys.argv[1])))' "$port"
  bash "$here/idle_gpu.sh" >/dev/null
  echo "Starting $mode on port $port"
  "$bin" serve --host 127.0.0.1 --port "$port" --token-source none --no-ui --no-advertise --no-dflash \
    --served-model-name zen7 --max-seqs 24 --prefix-cache-n 32 text -m "$MODEL" \
    --num-loops "$passes" --paged-attn on --pa-cache-type f8e4m3 --pa-memory-mb 6144 \
    --max-seq-len 65536 >"$out/$mode.server" 2>&1 &
  pid=$!
  ready=0
  for i in {1..900}; do
    if ! kill -0 "$pid" 2>/dev/null; then tail -15 "$out/$mode.server"; exit 1; fi
    if curl -fs --noproxy '*' --max-time 2 "http://127.0.0.1:$port/v1/models" >/dev/null; then ready=1; break; fi
    sleep 2
  done
  [[ $ready == 1 ]] || { echo "Server readiness timed out" >&2; exit 1; }
  kill -0 "$pid"
  python3 -u "$here/measure.py" --port "$port" --out "$out/$mode.json" --passes "$passes" \
    --tokenizer "$MODEL/tokenizer.json" --trials "${TRIALS:-3}" --tokens "${TOKENS:-16384}"
  cleanup
done
echo "Results saved in $out"
