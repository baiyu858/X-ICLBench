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

Clean case 000 uses the recovered placement controller, the X5 source layout and the shared Franka hardware. Use the RoboDojo environment to run the registered sample from the repository root.

```bash
python scripts/collect.py --robot franka --task ICL035 --split clean --start-episode 0 --gpu 0 --output outputs/ICL035_franka
```

The archive also contains source-table revisions for other scenes. See [the source inventory](../../../docs/franka-sources.md) for the selection policy.

Hard case 000 uses the same collector with the original Hard object layout,
table appearance, HDR lighting and six source distractors. Its frozen plan
prioritizes a 90-degree upright wrist yaw. The fresh rollout passed the original
insertion checks with 472 frames, seven Parquet streams and five fully decoded
videos.

```bash
python scripts/collect.py --robot franka --task ICL035 --split hard --gpu 0 --output outputs/ICL035_franka_hard
```
