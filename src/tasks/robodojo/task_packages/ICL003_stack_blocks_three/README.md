# ICL003_stack_blocks_three

Native expert: `tools/run_expert.py`. Supported variants: clean, hard.

From the repository root, using the RoboDojo Python environment:

```bash
python src/tasks/robodojo/task_packages/ICL003_stack_blocks_three/collect.py --check
python src/tasks/robodojo/task_packages/ICL003_stack_blocks_three/collect.py --split hard --gpu 0 --seed 42 --episodes 1 --output outputs/ICL003_stack_blocks_three
```

`--dry-run` prints the exact native command. Pass task-specific options after `--`.
See the root installation guide for the pinned simulator, robot assets and configuration.
Fresh attempts run locally. Only episodes passing the native task's success checks enter the output episode directory; failed attempts and logs remain under `.attempts/` for debugging.
