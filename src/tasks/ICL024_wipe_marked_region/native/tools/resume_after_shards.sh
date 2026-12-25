#!/usr/bin/env bash
set -uo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
socket="$root/tmp/icl024.tmux"
while tmux -S "$socket" list-sessions -F '#{session_name}' | rg -q '^collect[0123]$'; do
    sleep 45
done
bash tools/run_isolated.sh 0 tools/collect_clean.py --workers 0:6 1:5 2:5 3:5 --chunk 2 --rounds 5
bash tools/run_isolated.sh 0 tools/audit_clean.py --require-complete
