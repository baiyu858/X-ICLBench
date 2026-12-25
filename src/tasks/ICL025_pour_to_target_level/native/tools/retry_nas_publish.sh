#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$task_root"
report="$task_root/reports/nas_upload"
task_python=/data0/ouziyi/miniconda3/envs/RoboDojo/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

exec 9>"$report/retry.lock"
flock -n 9
for ((attempt=1; attempt<=60; attempt++)); do
    if timeout 8 stat -L /nas/ouziyi/datasets/sim >/dev/null; then
        if ! flock -n "$report/publish.lock" true; then
            sleep 15
            continue
        fi
        if "$task_python" -B -u tools/publish_dataset.py; then
            exit 0
        fi
        if timeout 8 stat -L /nas/ouziyi/datasets/sim >/dev/null; then
            printf 'Publication stopped on a local validation or NAS write error. Review this log.\n'
            exit 1
        fi
    fi
    printf '%s NAS unavailable, check %s of 60.\n' "$(date -Is)" "$attempt"
    sleep 45
done
printf 'NAS remained unavailable during the retry window.\n'
exit 2
