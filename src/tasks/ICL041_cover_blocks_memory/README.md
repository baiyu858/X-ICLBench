# ICL041_cover_blocks_memory

Remember the block order, uncover the matching cups, and validate the memory sequence.

This package contains the final task source, task-local assets, and a portable collection entry. It supports `clean` and `hard` through the repository launcher.

```bash
python scripts/collect.py --task ICL041_cover_blocks_memory --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL041_cover_blocks_memory/clean
python scripts/collect.py --task ICL041_cover_blocks_memory --split hard --gpu 0 --seed 42 --batch-seed 42 --episodes 1 --output outputs/ICL041_cover_blocks_memory/hard
```

The package does not include collected demonstrations, reports, caches, machine-specific runtime copies, or historical collection records. The native task implementation is under `native/`.

The final accelerated Clean path and Hard path use the same task-local expert and validation modules.
