#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$root"
exec 9>clean_collection/delivery_audit.lock
flock -n 9 || exit 0
while true; do
    if python3 -B -c 'from collect_replays import EXPECTED, PROFILE, RUN, read; d=read(RUN/"status.json"); raise SystemExit(not (d.get("pipeline")==PROFILE and d.get("status")=="completed" and d.get("passed")==len(EXPECTED) and d.get("installed_sessions")==list(EXPECTED)))'; then
        bash run_native.sh audit_clean.py
        exit
    fi
    sleep 30
done
