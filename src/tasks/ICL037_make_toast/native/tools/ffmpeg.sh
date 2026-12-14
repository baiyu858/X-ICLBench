#!/usr/bin/env bash
set -euo pipefail
args=("$@")
for arg in "$@"; do
  if [[ "$arg" == -i ]]; then
    last=$(("${#args[@]}" - 1))
    exec /usr/bin/ffmpeg -filter_threads 1 -threads 2 "${args[@]:0:last}" -threads 2 "${args[last]}"
  fi
done
exec /usr/bin/ffmpeg "$@"
