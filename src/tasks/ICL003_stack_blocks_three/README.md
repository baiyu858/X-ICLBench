# ICL003_stack_blocks_three

Native expert: `collection_tools/run_expert.py`. Supported variants: clean, hard.

From the repository root, using the RoboDojo Python environment:

```bash
python src/tasks/ICL003_stack_blocks_three/collect.py --check
python src/tasks/ICL003_stack_blocks_three/collect.py --split hard --gpu 0 --seed 42 --episodes 1 --output outputs/ICL003_stack_blocks_three
```

`--dry-run` prints the exact native command. Pass task-specific options after `--`.
See the root installation guide for the pinned simulator, robot assets and configuration.
Fresh attempts run locally. Only episodes passing the native task's success checks enter the output episode directory; failed attempts and logs remain under `.attempts/` for debugging.

## Franka

See [the source inventory](../../../docs/franka-sources.md) for the selection policy.

- clean `sim_franka/ICL003_stack_blocks_three/clean/episode_000/code_snapshot.tar.gz` → `native`.
- hard `sim_franka/ICL003_stack_blocks_three/hard/episode001/code_snapshot.tar.gz` → `variants/hard`.

These are source candidates. Check local dependencies, assets, and launch paths before running collection or policy evaluation.

## Franka Hard sample

The registered Hard example is original case001. It passed a fresh395-frame
rollout with seven Parquet streams, five fully decoded videos and normal
process exit.

```bash
python scripts/collect.py --robot franka --task ICL003 --split hard --start-episode 1 --gpu 0
```

The recovered source assets and dependency manifest are under
`assets/hard_001/`. Geometry, object poses and table material attributes are
preserved. An outer transform matches the visual table to the shared physical
table. Three missing phone textures use the material's authored fallback values.
Original and imported hashes are recorded in the asset manifest.
