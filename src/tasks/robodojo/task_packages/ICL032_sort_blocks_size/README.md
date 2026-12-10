# ICL032_sort_blocks_size

Native expert: `tools/collect_t32_experts.py`. Supported variants: clean, hard.

From the repository root, using the RoboDojo Python environment:

```bash
python src/tasks/robodojo/task_packages/ICL032_sort_blocks_size/collect.py --check
python src/tasks/robodojo/task_packages/ICL032_sort_blocks_size/collect.py --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL032_sort_blocks_size
```

`--dry-run` prints the exact native command. Pass task-specific options after `--`.
See the root installation guide for the pinned simulator, robot assets and configuration.
Fresh attempts run locally. Only episodes passing the native task's success checks enter the output episode directory; failed attempts and logs remain under `.attempts/` for debugging.
