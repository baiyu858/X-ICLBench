# ICL035_fill_pen_holder

Native expert: `collection_tools/run_t15_expert.py`. Supported variants: clean, hard.

From the repository root, using the RoboDojo Python environment:

```bash
python src/tasks/ICL035_fill_pen_holder/collect.py --check
python src/tasks/ICL035_fill_pen_holder/collect.py --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL035_fill_pen_holder
```

`--dry-run` prints the exact native command. Pass task-specific options after `--`.
See the root installation guide for the pinned simulator, robot assets and configuration.
Fresh attempts run locally. Only episodes passing the native task's success checks enter the output episode directory; failed attempts and logs remain under `.attempts/` for debugging.

## Franka

See [the source inventory](../../../docs/franka-sources.md) for the selection policy.

- task `AutoDL archive package035.zip` → `native` [local fallback]. NAS source-table revisions and shared assets are present, with no recoverable complete collection source found in the inspected artifacts.

These are source candidates. Check local dependencies, assets, and launch paths before running collection or policy evaluation.
