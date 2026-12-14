# ICL022_sweep_blocks_into_dustpan

Sweep three blocks into the dustpan while preserving brush and pan contact evidence.

This package contains the final task source, task-local assets, and a portable collection entry. It supports `clean` and `hard` through the repository launcher.

```bash
python scripts/collect.py --task ICL022_sweep_blocks_into_dustpan --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL022_sweep_blocks_into_dustpan/clean
python scripts/collect.py --task ICL022_sweep_blocks_into_dustpan --split hard --gpu 0 --seed 42 --batch-seed 42 --episodes 1 --output outputs/ICL022_sweep_blocks_into_dustpan/hard
```

The package does not include collected demonstrations, reports, caches, machine-specific runtime copies, or historical collection records. The native task implementation is under `native/`.

The single-episode entry is used for reproducible local runs. Batch supervisors remain in native/tools.
