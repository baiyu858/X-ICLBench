#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source=/nas/ouziyi/RoboDojo
official=/data0/ouziyi/workspace/RoboDojo
local_repo="$PWD/runtime/robodojo_snapshot"
mkdir -p "$local_repo"
for directory in env env_cfg task utils src; do
  mkdir -p "$local_repo/$directory"
  rsync -rtl --safe-links --exclude=__pycache__ --exclude='*.pyc' -- "$source/$directory/" "$local_repo/$directory/"
done
cp -- "$official/env/global_configs.py" "$local_repo/env/global_configs.py"
ln -sfn -- "$official/third_party" "$local_repo/third_party"
ln -sfn -- "$source/.cache/robodojo_assets_repo/Assets" "$local_repo/Assets"
test -s "$local_repo/env/environment/task_env.py"
test -s "$local_repo/env_cfg/arx_x5.yml"
test -s "$local_repo/task/RoboDojo/config/store_laptop_and_headphones.yml"
test -s "$local_repo/utils/pipeline_utils.py"
(
  cd -- "$local_repo"
  find env env_cfg task utils src -type f -print0 | sort -z | xargs -0 sha256sum
) > "$local_repo/source_sha256.txt"
mv -- "$local_repo/source_sha256.txt" "$local_repo/ready.sha256"
