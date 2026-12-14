# ICL024_wipe_marked_region

Wipe the marked cloth region with measured contact and complete coverage checks.

This package contains the final task source, task-local assets, and a portable collection entry. It supports `clean` and `hard` through the repository launcher.

```bash
python scripts/collect.py --task ICL024_wipe_marked_region --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL024_wipe_marked_region/clean
python scripts/collect.py --task ICL024_wipe_marked_region --split hard --gpu 0 --seed 42 --batch-seed 42 --episodes 1 --output outputs/ICL024_wipe_marked_region/hard
```

The package does not include collected demonstrations, reports, caches, machine-specific runtime copies, or historical collection records. The native task implementation is under `native/`.

Hard layout selection is controlled by the task profile and the selected slot.
