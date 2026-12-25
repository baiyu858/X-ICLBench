# ICL020_press_button_sequence

Native expert: `collection_tools/run_expert.py`. Supported variants: clean, hard.

From the repository root, using the RoboDojo Python environment:

```bash
python src/tasks/ICL020_press_button_sequence/collect.py --check
python src/tasks/ICL020_press_button_sequence/collect.py --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL020_press_button_sequence
```

`--dry-run` prints the exact native command. Pass task-specific options after `--`.
See the root installation guide for the pinned simulator, robot assets and configuration.
Fresh attempts run locally. Only episodes passing the native task's success checks enter the output episode directory; failed attempts and logs remain under `.attempts/` for debugging.

## Franka

See [the source inventory](../../../docs/franka-sources.md) for the selection policy.

- clean `sim_franka/ICL020_press_button_sequence/clean/episode000/task_code.zip` → `native`.
- hard `sim_franka/ICL020_press_button_sequence/hard/episode000/task_code.zip` → `variants/hard`.

These are source candidates. Check local dependencies, assets, and launch paths before running collection or policy evaluation.
