# ICL007_dump_bin_bigbin

Dump and settle blocks into the target bin with native contact checks.

This package contains the final task source, task-local assets, and a portable collection entry. It supports `clean` and `hard` through the repository launcher.

```bash
python scripts/collect.py --task ICL007_dump_bin_bigbin --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL007_dump_bin_bigbin/clean
python scripts/collect.py --task ICL007_dump_bin_bigbin --split hard --gpu 0 --seed 42 --batch-seed 42 --episodes 1 --output outputs/ICL007_dump_bin_bigbin/hard
```

The package does not include collected demonstrations, reports, caches, machine-specific runtime copies, or historical collection records. The native task implementation is under `native/`.

The native collector uses the verified layout catalogs and writes accepted episodes under the selected output root.
