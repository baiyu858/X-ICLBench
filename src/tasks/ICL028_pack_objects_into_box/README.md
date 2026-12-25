# ICL028_pack_objects_into_box

## Franka

See [the source inventory](../../../docs/franka-sources.md) for the selection policy.

- clean `sim_franka/ICL028_pack_objects_into_box/clean/episode000/code_snapshot.tar.gz` → `native`.
- hard `sim_franka/ICL028_pack_objects_into_box/hard/episode000/code_snapshot.tar.gz` → `variants/hard`.

These are source candidates. Check local dependencies, assets, and launch paths before running collection or policy evaluation.
Pick five colored objects and place them into the shallow box with strict geometric success checks.

This package contains the final task source, task-local assets, and a portable collection entry. It supports `clean` and `hard` through the repository launcher.

```bash
python scripts/collect.py --task ICL028_pack_objects_into_box --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL028_pack_objects_into_box/clean
python scripts/collect.py --task ICL028_pack_objects_into_box --split hard --gpu 0 --seed 42 --batch-seed 42 --episodes 1 --output outputs/ICL028_pack_objects_into_box/hard
```

The package does not include collected demonstrations, reports, caches, machine-specific runtime copies, or historical collection records. The native task implementation is under `native/`.

The package combines the final clean source with the final mixed-clutter hard source under neutral paths.
