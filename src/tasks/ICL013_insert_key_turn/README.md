# ICL013_insert_key_turn

Native expert: `collection_tools/run_expert.py`. Supported variants: clean, hard.

From the repository root, using the RoboDojo Python environment:

```bash
python src/tasks/ICL013_insert_key_turn/collect.py --check
python src/tasks/ICL013_insert_key_turn/collect.py --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL013_insert_key_turn
```

`--dry-run` prints the exact native command. Pass task-specific options after `--`.
See the root installation guide for the pinned simulator, robot assets and configuration.
Fresh attempts run locally. Only episodes passing the native task's success checks enter the output episode directory; failed attempts and logs remain under `.attempts/` for debugging.

## Franka

The registered Clean000 and Hard000 samples use the localized LJX key-and-padlock controller in variants/ljx_clean with the shared Franka hardware. Hard000 restores the published source layout, primary models, table appearance, lighting and eleven distractors. Packaged plans pin the complete localized visual dependency graph.

```bash
python scripts/collect.py --robot franka --task ICL013 --split clean --start-episode 0 --gpu 0 --output outputs/ICL013_franka_clean
python scripts/collect.py --robot franka --task ICL013 --split hard --start-episode 0 --gpu 0 --output outputs/ICL013_franka_hard
```

Clean000 and Hard000 passed fresh1714-frame and1762-frame rollouts. Both examples passed independent task checks, seven synchronized Parquet streams and full decoding of five videos. Source-closure checks use a separate USD-only stage. The live scene uses the shared direct visual restorer, keeping existing physics views valid.

See [the source inventory](../../../docs/franka-sources.md) for provenance.
