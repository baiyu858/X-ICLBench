# ICL005_beat_block_hammer

Native expert: `collection_tools/run_expert.py`. Supported variants: clean, hard.

From the repository root, using the RoboDojo Python environment:

```bash
python src/tasks/ICL005_beat_block_hammer/collect.py --check
python src/tasks/ICL005_beat_block_hammer/collect.py --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL005_beat_block_hammer
```

`--dry-run` prints the exact native command. Pass task-specific options after `--`.
See the root installation guide for the pinned simulator, robot assets and configuration.
Fresh attempts run locally. Only episodes passing the native task's success checks enter the output episode directory; failed attempts and logs remain under `.attempts/` for debugging.

## Franka

Source: `review/source/workspace/franka_validation_kn/ICL005_beat_block_hammer`. See [the source inventory](../../../docs/franka-sources.md).

Original entry or launch helper: `embodiments/franka/native/run_icl005.py`.

This import preserves task implementation for review. Dependencies, assets and paths may need adaptation before running collection or policy evaluation.
