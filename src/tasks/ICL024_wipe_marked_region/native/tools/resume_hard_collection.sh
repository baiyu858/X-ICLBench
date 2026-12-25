#!/usr/bin/env bash
set -uo pipefail
trap 'exit 130' INT TERM
cd "$(dirname "$0")/.."
export ICL024_PROFILE=hard
export ICL024_MIN_HOST_KIB=${ICL024_MIN_HOST_KIB:-14680064}
log=reports/collection_hard/collection.log
workers=("$@")
if (( ${#workers[@]} == 0 )); then workers=(0:6 2:5 3:5 6:5); fi
while :; do
    bash tools/register_ready.sh >>"$log" 2>&1
    if bash tools/run_isolated.sh 0 tools/audit_clean.py --require-complete >>"$log" 2>&1; then
        exit 0
    fi
    bash tools/run_isolated.sh 0 tools/collect_clean.py --workers "${workers[@]}" --chunk 3 --rounds 12 >>"$log" 2>&1
    sleep 15 || true
done
