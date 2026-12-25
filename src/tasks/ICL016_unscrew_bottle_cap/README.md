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
# ICL016_unscrew_bottle_cap

Grasp a bottle, unscrew its cap, and verify the final cap and bottle state.

This package contains the final task source, task-local assets, and a portable collection entry. It supports `clean` and `hard` through the repository launcher.

```bash
python scripts/collect.py --task ICL016_unscrew_bottle_cap --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL016_unscrew_bottle_cap/clean
python scripts/collect.py --task ICL016_unscrew_bottle_cap --split hard --gpu 0 --seed 42 --batch-seed 42 --episodes 1 --output outputs/ICL016_unscrew_bottle_cap/hard
```

The package does not include collected demonstrations, reports, caches, machine-specific runtime copies, or historical collection records. The native task implementation is under `native/`.

The native scene and replay validators are included beside the clean and hard collectors.
