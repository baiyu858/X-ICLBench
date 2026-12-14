# ICL034_organize_box_compartments

Place the requested tools into their box compartments and return the articulated lid to its start state.

This package contains the final task source, task-local assets, and a portable collection entry. It supports `clean` and `hard` through the repository launcher.

```bash
python scripts/collect.py --task ICL034_organize_box_compartments --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL034_organize_box_compartments/clean
python scripts/collect.py --task ICL034_organize_box_compartments --split hard --gpu 0 --seed 42 --batch-seed 42 --episodes 1 --output outputs/ICL034_organize_box_compartments/hard
```

The package does not include collected demonstrations, reports, caches, machine-specific runtime copies, or historical collection records. The native task implementation is under `native/`.

The package includes the final tool appearance and hard scene source under stable task paths.
