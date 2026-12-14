#!/usr/bin/env bash
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
gpu=${1:?physical GPU required}
name=${2:?attempt name required}
shift 2
[[ "$gpu" =~ ^[0-7]$ && "$name" =~ ^expert_000_[0-9]{3}$ ]] || exit 2
[[ ! -e "reports/$name" && ! -e "reports/$name.log" ]] || exit 2
timeout -k 20 900 bash tools/run_probe.sh --gpu "$gpu" --expert --output "$PWD/reports/$name" "$@" >"reports/$name.log" 2>&1
code=$?
printf '%s\n' "$code" >"reports/$name.process_exit_code"
if (( code == 0 )) && [[ ! -f "reports/$name/diagnostic.json" ]]; then
    code=1
fi
printf '%s\n' "$code" >"reports/$name.exit_code"
exit "$code"
