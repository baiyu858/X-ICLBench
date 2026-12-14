#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
touch "$TASK_ROOT/automation/HARD_STOP"
echo '已请求停止新派发；已有worker继续完成。'
