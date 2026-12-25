#!/usr/bin/env bash
# Continue the remaining ICL022 Hard work after the running supervisor releases its lock.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
report=reports/hard_batch
python=/data0/ouziyi/miniconda3/envs/RoboDojo/bin/python
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
flock --exclusive "$report/supervisor.lock" true
if ! "$python" -B tools/audit_hard_archive.py; then
    "$python" -B -u tools/collect_hard.py --gpus 6 5 2 7 --max-attempts 18
fi
"$python" -B -u tools/audit_hard_archive.py --verify-bytes
