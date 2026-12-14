# ICL032_sort_blocks_size

Native expert: `collection_tools/collect_t32_experts.py`. Supported variants: clean, hard.

From the repository root, using the RoboDojo Python environment:

```bash
python src/tasks/ICL032_sort_blocks_size/collect.py --check
python src/tasks/ICL032_sort_blocks_size/collect.py --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL032_sort_blocks_size
```

`--dry-run` prints the exact native command. Pass task-specific options after `--`.
See the root installation guide for the pinned simulator, robot assets and configuration.
Fresh attempts run locally. Only episodes passing the native task's success checks enter the output episode directory; failed attempts and logs remain under `.attempts/` for debugging.

## Franka

See [the source inventory](../../../docs/franka-sources.md) for the selection policy.

- task `AutoDL archive icl032_clean065_recollect_20261116/code` → `native` [local fallback]. The newest recovered Clean controller is a local snapshot; no matching NAS source archive was located for Clean or Hard.

These are source candidates. Check local dependencies, assets, and launch paths before running collection or policy evaluation.
