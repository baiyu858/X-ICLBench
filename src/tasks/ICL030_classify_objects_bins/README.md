# ICL030_classify_objects_bins

Classify objects by category and place them into the matching bins with strict placement checks.

This package contains the final task source, task-local assets, and a portable collection entry. It supports `clean` and `hard` through the repository launcher.

```bash
python scripts/collect.py --task ICL030_classify_objects_bins --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL030_classify_objects_bins/clean
python scripts/collect.py --task ICL030_classify_objects_bins --split hard --gpu 0 --seed 42 --batch-seed 42 --episodes 1 --output outputs/ICL030_classify_objects_bins/hard
```

The package does not include collected demonstrations, reports, caches, machine-specific runtime copies, or historical collection records. The native task implementation is under `native/`.

The packaged source includes the selected Clean and Hard contracts and the frozen task configuration.
