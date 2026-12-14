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

Source: `review/source/L20/ICL059_push_T/code`. See [the source inventory](../../../docs/franka-sources.md).

Original entry or launch helper: `embodiments/franka/native/run_icl059.py`.

The explicit-layout Clean pilot passed CPU preflight on 196kn using locally resolved hardware assets. A physical success run is still pending.
