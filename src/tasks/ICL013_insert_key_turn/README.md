# ICL013_insert_key_turn

Native expert: `collection_tools/run_expert.py`. Supported variants: clean, hard.

From the repository root, using the RoboDojo Python environment:

```bash
python src/tasks/ICL013_insert_key_turn/collect.py --check
python src/tasks/ICL013_insert_key_turn/collect.py --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL013_insert_key_turn
```

`--dry-run` prints the exact native command. Pass task-specific options after `--`.
See the root installation guide for the pinned simulator, robot assets and configuration.
Fresh attempts run locally. Only episodes passing the native task's success checks enter the output episode directory; failed attempts and logs remain under `.attempts/` for debugging.

## Franka

See [the source inventory](../../../docs/franka-sources.md) for the selection policy.

- delivery `sim_franka/ICL013_insert_key_turn/task_reproduction.tar.gz` → `native`.
- hard example `sim_franka/ICL013_insert_key_turn/hard/episode074/executed_motion_source` → `variants/hard_executed`.

These are source candidates. Check local dependencies, assets, and launch paths before running collection or policy evaluation.
