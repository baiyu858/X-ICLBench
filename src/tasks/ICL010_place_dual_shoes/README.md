# ICL010_place_dual_shoes

## Franka

See [the source inventory](../../../docs/franka-sources.md) for the selection policy.

- task `AutoDL archive icl010_random_xyyaw_gap8_10_150_20261113_v3/code` → `native` [local fallback].

Clean episode 000 was freshly collected on 196kn and passed task, Parquet
and five-camera video checks. Use the runtime and asset variables described in
[Franka collection](../../../docs/franka-integration.md) and run:

```sh
python scripts/collect.py --robot franka --task ICL010 --split clean -- \
  --config src/tasks/ICL010_place_dual_shoes/collection_tools/franka/configs/clean_episode_000.yml \
  --franka-config src/core/common/franka/franka_config/nas_collection.yml \
  --episode-id 0 --seed 1011132026 --table-style clean --gpu 0 --out /path/to/new-episode
```

The fixture preserves the delivered shoe poses, targets and model hashes.
The historical default scene and Hard were not verified by this run.
