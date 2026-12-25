# ICL060_put_bottles_into_dustbin

Native expert: `collection_tools/run_expert.py`. Supported variants: clean, hard.

From the repository root, using the RoboDojo Python environment:

```bash
python src/tasks/ICL060_put_bottles_into_dustbin/collect.py --check
python src/tasks/ICL060_put_bottles_into_dustbin/collect.py --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL060_put_bottles_into_dustbin
```

`--dry-run` prints the exact native command. Pass task-specific options after `--`.
See the root installation guide for the pinned simulator, robot assets and configuration.
Fresh attempts run locally. Only episodes passing the native task's success checks enter the output episode directory; failed attempts and logs remain under `.attempts/` for debugging.

## Franka

See [the source inventory](../../../docs/franka-sources.md) for the selection policy.

- hard `sim_franka/ICL060_put_bottles_into_dustbin/hard/episode001/collector_executed.py` → `variants/hard`.
- clean `AutoDL archive icl060_franka_clean75_20261116/deploy.zip` → `native` [local fallback].

These are source candidates. Check local dependencies, assets, and launch paths before running collection or policy evaluation.
