# Unscrew bottle cap

The registered Franka samples use frozen Clean case 000 and Hard case 000.
Both use the shared robot, table and cameras. Hard restores the recorded
table appearance, HDR lighting and distractors with asset hash checks.

```bash
python scripts/collect.py --robot franka --task ICL016 --split clean --gpu 0
python scripts/collect.py --robot franka --task ICL016 --split hard --gpu 0
```

Hard case 000 passed a fresh rollout with 636 synchronized frames, seven
Parquet streams and five fully decoded videos. Each split has one tested sample.
