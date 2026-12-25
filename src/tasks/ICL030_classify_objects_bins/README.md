# ICL030_classify_objects_bins

## Franka

The Clean and Hard entries use the recovered successful LJX delivery under `collection_tools/franka/native/`. The task's `collector.py` creates an isolated scene, runs the delivered controls, and independently validates the result.

Use the RoboDojo environment and shared Franka hardware to collect the registered sample from the repository root.

```bash
python scripts/collect.py --robot franka --task ICL030 --split clean --start-episode 0 --gpu 0 --timeout 1800 --output outputs/ICL030_clean
python scripts/collect.py --robot franka --task ICL030 --split hard --start-episode 0 --gpu 0 --timeout 1800 --output outputs/ICL030_hard
```

The original frozen inputs, source evidence and shared assets are restored from the task's NAS `task_reproduction.tar.gz` and `shared_assets.tar.gz`. The pinned archive hashes are in `native/configs/delivered_source.json`. Set `XICLBENCH_CACHE_ROOT` to a writable cache directory with sufficient space. An existing extracted bundle can be selected with `XICLBENCH_DELIVERY_BUNDLE_ROOT`; its task subdirectory must contain `reference/`.

The sample plans retain the 75 source bindings per split. Each accepted sample requires a fresh physical rollout, synchronized Parquet outputs and five decodable videos.

Registered-entry validation passed for Clean case 000 (1362 frames) and Hard case 000 (1068 frames). Both recordings passed independent task checks, seven Parquet streams and full decoding of all five videos.
Classify objects by category and place them into the matching bins with strict placement checks.

This package contains the final task source, task-local assets, and a portable collection entry. It supports `clean` and `hard` through the repository launcher.

```bash
python scripts/collect.py --task ICL030_classify_objects_bins --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL030_classify_objects_bins/clean
python scripts/collect.py --task ICL030_classify_objects_bins --split hard --gpu 0 --seed 42 --batch-seed 42 --episodes 1 --output outputs/ICL030_classify_objects_bins/hard
```

The package does not include collected demonstrations, reports, caches, machine-specific runtime copies, or historical collection records. The native task implementation is under `native/`.

The packaged source includes the selected Clean and Hard contracts and the frozen task configuration.
