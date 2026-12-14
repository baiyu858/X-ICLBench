# ICL018_open_close_laptop

Open the laptop, close it with controlled contact, and verify hinge and return states.

This package contains the final task source, task-local assets, and a portable collection entry. It supports `clean` and `hard` through the repository launcher.

```bash
python scripts/collect.py --task ICL018_open_close_laptop --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL018_open_close_laptop/clean
python scripts/collect.py --task ICL018_open_close_laptop --split hard --gpu 0 --seed 42 --batch-seed 42 --episodes 1 --output outputs/ICL018_open_close_laptop/hard
```

The package does not include collected demonstrations, reports, caches, machine-specific runtime copies, or historical collection records. The native task implementation is under `native/`.

Clean and hard collectors consume the task-local layout and session metadata.
