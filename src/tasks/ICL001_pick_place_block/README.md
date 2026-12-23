# ICL001_pick_place_block

Native expert: `collection_tools/run_p00_oracle.py`. Supported variants: clean, hard.

From the repository root, using the RoboDojo Python environment:

```bash
python src/tasks/ICL001_pick_place_block/collect.py --check
python src/tasks/ICL001_pick_place_block/collect.py --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL001_pick_place_block
```

`--dry-run` prints the exact native command. Pass task-specific options after `--`.
See the root installation guide for the pinned simulator, robot assets and configuration.
Fresh attempts run locally. Only episodes passing the native task's success checks enter the output episode directory; failed attempts and logs remain under `.attempts/` for debugging.

## Franka

See [the source inventory](../../../docs/franka-sources.md) for the selection policy.

- clean `sim_franka/ICL001_pick_place_block/clean/episode000/reproduction_code.tar.gz` → `native`.
- hard `sim_franka/ICL001_pick_place_block/hard/episode000/reproduction_code.tar.gz` → `variants/hard`.

The registered Franka Clean sample uses frozen episode 000 and the shared robot,
table, and cameras.

```bash
python scripts/collect.py --robot franka --task ICL001 --split clean --gpu 0
```
