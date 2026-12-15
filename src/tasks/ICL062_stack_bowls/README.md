# ICL062_stack_bowls

Native expert: `collection_tools/run_expert.py`. Supported variants: clean, hard.

From the repository root, using the RoboDojo Python environment:

```bash
python src/tasks/ICL062_stack_bowls/collect.py --check
python src/tasks/ICL062_stack_bowls/collect.py --split hard --gpu 0 --seed 42 --episodes 1 --output outputs/ICL062_stack_bowls
```

`--dry-run` prints the exact native command. Pass task-specific options after `--`.
See the root installation guide for the pinned simulator, robot assets and configuration.
Fresh attempts run locally. Only episodes passing the native task's success checks enter the output episode directory; failed attempts and logs remain under `.attempts/` for debugging.

## Franka

See [the source inventory](../../../docs/franka-sources.md) for the selection policy.

- clean `sim_franka/ICL062_stack_bowls/clean/session_000/source` → `native`.
- hard `sim_franka/ICL062_stack_bowls/hard/episode000/source` → `variants/hard`.

These are source candidates. Check local dependencies, assets, and launch paths before running collection or policy evaluation.
