# ICL011_plug_in_charger

Native expert: `collection_tools/run_expert.py`. Supported variants: clean, hard.

From the repository root, using the RoboDojo Python environment:

```bash
python src/tasks/ICL011_plug_in_charger/collect.py --check
python src/tasks/ICL011_plug_in_charger/collect.py --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL011_plug_in_charger
```

`--dry-run` prints the exact native command. Pass task-specific options after `--`.
See the root installation guide for the pinned simulator, robot assets and configuration.
Fresh attempts run locally. Only episodes passing the native task's success checks enter the output episode directory; failed attempts and logs remain under `.attempts/` for debugging.

## Franka

Source: `sim_franka/ICL011_plug_in_charger/clean/episode000/task_code.zip`. See [the source inventory](../../../docs/franka-sources.md).

Original entry or launch helper: `embodiments/franka/native/launch_pilot.py`.

This import preserves task implementation for review. Dependencies, assets and paths may need adaptation before running collection or policy evaluation.
