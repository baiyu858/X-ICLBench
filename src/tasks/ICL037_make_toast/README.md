# ICL037_make_toast

Place bread in the toaster, actuate the lever, and verify the finished toast state.

This package contains the final task source, task-local assets, and a portable collection entry. It supports `clean` and `hard` through the repository launcher.

```bash
python scripts/collect.py --task ICL037_make_toast --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL037_make_toast/clean
python scripts/collect.py --task ICL037_make_toast --split hard --gpu 0 --seed 42 --batch-seed 42 --episodes 1 --output outputs/ICL037_make_toast/hard
```

The package does not include collected demonstrations, reports, caches, machine-specific runtime copies, or historical collection records. The native task implementation is under `native/`.

The episode entry is shared by clean and hard collection with slot-specific hard inputs.
