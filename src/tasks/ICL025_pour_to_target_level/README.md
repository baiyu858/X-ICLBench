# ICL025_pour_to_target_level

Pour liquid into the target cup and verify the final level, containment, and synchronized recording.

This package contains the final task source, task-local assets, and a portable collection entry. It supports `clean` and `hard` through the repository launcher.

```bash
python scripts/collect.py --task ICL025_pour_to_target_level --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL025_pour_to_target_level/clean
python scripts/collect.py --task ICL025_pour_to_target_level --split hard --gpu 0 --seed 42 --batch-seed 42 --episodes 1 --output outputs/ICL025_pour_to_target_level/hard
```

The package does not include collected demonstrations, reports, caches, machine-specific runtime copies, or historical collection records. The native task implementation is under `native/`.

The task-level episode entry preserves the target-level contract used by the final recordings.
