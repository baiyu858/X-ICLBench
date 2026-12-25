#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$task_root"
collection=clean_collection
profile=()
if [[ "${1:-}" == --hard ]]; then
    collection=hard_collection
    profile=(--hard)
    shift
fi
: "${1:?Supply one to four GPU indices for the replay audit}"
exec 9>"$collection/finish.lock"
flock -n 9
task_python=/data0/ouziyi/miniconda3/envs/RoboDojo/bin/python
export PYTHONPATH="/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for (( ; ; )); do
    if ! state=$("$task_python" -B -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$collection/status.json"); then
        sleep 20 || true
        continue
    fi
    case "$state" in
        completed) break ;;
        collecting|auditing|draining|drained) sleep 20 || true ;;
        *) printf 'Collection requires attention (%s)\n' "$state"; exit 2 ;;
    esac
done
if [[ "$collection" == hard_collection ]]; then
    "$task_python" -B -u tools/verify_recorded_payloads.py --hard
else
    "$task_python" -B -u tools/audit.py
fi
"$task_python" -B -u tools/replay_clean.py "${profile[@]}" --gpus "$@"
