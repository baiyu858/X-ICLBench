# ICL017_clamp_pick_place

## Franka

The registered Clean000 and Hard000 samples use the archived v39 small-wood and red-tongs controller with the shared Franka robot, table, cameras and stand. Hard000 preserves that accepted primary scene and freezes five visual-only distractors, table appearance and lighting from the public Hard sampler.

Run the selected split in the RoboDojo environment from the repository root.

```bash
python scripts/collect.py --robot franka --task ICL017 --split clean --start-episode 0 --gpu 0 --output outputs/ICL017_franka_clean
python scripts/collect.py --robot franka --task ICL017 --split hard --start-episode 0 --gpu 0 --output outputs/ICL017_franka_hard
```

The exporter writes seven synchronized Parquet streams and five videos. It records measured wrist-camera transforms and the actual simulator recording origin. Clean000 and Hard000 each passed a fresh1827-frame rollout and complete artifact verification.

See [the source inventory](../../../docs/franka-sources.md) for source selection.
