# ICL012_insert_tubes

Native expert: `collection_tools/run_t12_bimanual.py`. Supported variants: clean, hard.

From the repository root, using the RoboDojo Python environment:

```bash
python src/tasks/ICL012_insert_tubes/collect.py --check
python src/tasks/ICL012_insert_tubes/collect.py --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL012_insert_tubes
```

`--dry-run` prints the exact native command. Pass task-specific options after `--`.
See the root installation guide for the pinned simulator, robot assets and configuration.
Fresh attempts run locally. Only episodes passing the native task's success checks enter the output episode directory; failed attempts and logs remain under `.attempts/` for debugging.

## Franka

The Clean and Hard entries use the recovered successful LJX delivery under `collection_tools/franka/native/`. The task's `collector.py` creates an isolated scene, runs the delivered controls, and independently validates the result.

Use the RoboDojo environment and shared Franka hardware to collect the registered sample from the repository root.

```bash
python scripts/collect.py --robot franka --task ICL012 --split clean --start-episode 0 --gpu 0 --timeout 1800 --output outputs/ICL012_clean
python scripts/collect.py --robot franka --task ICL012 --split hard --start-episode 0 --gpu 0 --timeout 1800 --output outputs/ICL012_hard
```

The original frozen inputs, source evidence and shared assets are restored from the task's NAS `task_reproduction.tar.gz` and `shared_assets.tar.gz`. The pinned archive hashes are in `native/configs/delivered_source.json`. Set `XICLBENCH_CACHE_ROOT` to a writable cache directory with sufficient space. An existing extracted bundle can be selected with `XICLBENCH_DELIVERY_BUNDLE_ROOT`; its task subdirectory must contain `reference/`.

The sample plans retain the 75 source bindings per split. Each accepted sample requires a fresh physical rollout, synchronized Parquet outputs and five decodable videos.

Registered-entry validation passed for Clean case 000 (1120 frames) and Hard case 000 (1128 frames). Both recordings passed independent task checks, seven Parquet streams and full decoding of all five videos.
