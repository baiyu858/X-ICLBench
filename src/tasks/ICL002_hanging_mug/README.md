# ICL002_hanging_mug

Native expert: `collection_tools/run_t02_expert.py`. Supported variants: clean, hard.

From the repository root, using the RoboDojo Python environment:

```bash
python src/tasks/ICL002_hanging_mug/collect.py --check
python src/tasks/ICL002_hanging_mug/collect.py --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL002_hanging_mug
```

`--dry-run` prints the exact native command. Pass task-specific options after `--`.
See the root installation guide for the pinned simulator, robot assets and configuration.
Fresh attempts run locally. Only episodes passing the native task's success checks enter the output episode directory; failed attempts and logs remain under `.attempts/` for debugging.

## Franka

See [the source inventory](../../../docs/franka-sources.md) for the selection policy.

- hard `sim_franka/ICL002_hanging_mug/hard/episode000/source_code.tar.gz` → `native`.
- clean `review/source/workspace/franka_validation_kn/native_tasks/icl002_hanging_mug_franka` → `variants/local_clean` [local fallback].

These are source candidates. Check local dependencies, assets, and launch paths before running collection or policy evaluation.
