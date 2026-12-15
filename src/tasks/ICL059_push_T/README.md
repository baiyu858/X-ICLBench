# ICL059_push_T

Native expert: `collection_tools/run_push_t_expert.py`. Supported variants: clean, hard.

From the repository root, using the RoboDojo Python environment:

```bash
python src/tasks/ICL059_push_T/collect.py --check
python src/tasks/ICL059_push_T/collect.py --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL059_push_T
```

`--dry-run` prints the exact native command. Pass task-specific options after `--`.
See the root installation guide for the pinned simulator, robot assets and configuration.
Fresh attempts run locally. Only episodes passing the native task's success checks enter the output episode directory; failed attempts and logs remain under `.attempts/` for debugging.

## Franka

See [the source inventory](../../../docs/franka-sources.md) for the selection policy.

- active `sim_franka/ICL059_push_T/_collection/reproducibility_v6.tar.gz` (`strict_nas_franka_v6_path_15mm_height20mm`) → `native`. Active NAS worker. Some accepted episodes retain older policy versions. Repository adapter resolves a relative reference layout and records the hardware manifest.

The repository adapter runs the NAS v6 worker with an explicit layout. The NAS v6 pilot passed CPU preflight on 196kn. Physical execution still needs validation.
