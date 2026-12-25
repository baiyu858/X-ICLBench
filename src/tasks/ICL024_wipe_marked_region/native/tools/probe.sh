#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
gpu="$1"
session="$2"
tag="$3"
shift 3
exec bash tools/run_isolated.sh "$gpu" tools/run_episode.py --gpu "$gpu" --session "$session" --output "reports/$tag" "$@"
