#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
task_reports=reports
if [[ "${ICL041_HARD:-0}" == 1 ]]; then
    task_reports=reports/hard
elif [[ "${ICL041_FAST_CLEAN:-0}" == 1 ]]; then
    task_reports=reports/fast_clean
fi
mkdir -p "$task_reports"
if [[ -e "$task_reports/STOP_CLEAN" ]]; then
    printf '%s\n' 'Clean stop marker exists. Clear the marker to resume.'
    exit 1
fi
if [[ -f "$task_reports/supervisor.pid" ]] && kill -0 "$(cat "$task_reports/supervisor.pid")" 2>/dev/null; then
    printf '%s\n' 'A clean supervisor is already active.'
    exit 1
fi
export PYTHONPATH="/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo:$PWD/tools"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
mkdir -p cache/supervisor_tmp
export TMPDIR="$PWD/cache/supervisor_tmp"
cd "$PWD"
setsid /data0/ouziyi/miniconda3/envs/RoboDojo/bin/python -B -u tools/supervisor.py "$@" </dev/null >>"$task_reports/supervisor.log" 2>&1 &
pid=$!
printf '%s\n' "$pid" >"$task_reports/supervisor.pid"
printf 'Clean collector PID %s\n' "$pid"
