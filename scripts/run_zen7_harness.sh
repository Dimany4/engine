#!/usr/bin/env bash
set -euo pipefail
umask 077
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

# Bound the entire scope, including validation, cloud calls and child cleanup, inside the 600s tick.
exec timeout --kill-after=5s 550s systemd-run --user --scope --quiet --no-ask-password \
  --slice="${AGENT_SLICE:-app-hanzodev-agents-zen7.slice}" --property=RuntimeMaxSec=555s \
  python3 "$(dirname "$0")/run_zen7_harness.py"
