#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
gpu="$1"
slot="$2"
mode="$3"
seed="$4"
name="$5"
shift 5
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]]
out="$PWD/reports/$name"
mkdir "$out"
printf '{"gpu": %d, "slot": %d, "launcher_pid": %d}\n' "$gpu" "$slot" "$$" > "$out/manual_worker.json"
set +e
timeout -k 20s 2400s bash tools/run.sh "$gpu" "$slot" tools/scene.py \
  --gpu "$gpu" --seed "$seed" --mode "$mode" --output "$out" "$@" > "$out/run.log" 2>&1
code=$?
set -e
printf '{"process_exit_code": %d}\n' "$code" > "$out/exit_code.json"
exit "$code"
