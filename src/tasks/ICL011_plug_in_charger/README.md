# ICL011_plug_in_charger

Native expert: `collection_tools/run_expert.py`. Supported variants: clean, hard.

From the repository root, using the RoboDojo Python environment:

```bash
python src/tasks/ICL011_plug_in_charger/collect.py --check
python src/tasks/ICL011_plug_in_charger/collect.py --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL011_plug_in_charger
```

`--dry-run` prints the exact native command. Pass task-specific options after `--`.
See the root installation guide for the pinned simulator, robot assets and configuration.
Fresh attempts run locally. Only episodes passing the native task's success checks enter the output episode directory; failed attempts and logs remain under `.attempts/` for debugging.

## Franka

The registered Clean000 and Hard000 samples use the LJX physical insertion controller with the shared Franka hardware. Delivery Hard000 corresponds to source hard/episode002. Each selected source layout, primary model and Hard visual dependency is pinned in the packaged plan.

Install the task dependency in the RoboDojo environment, then run either registered split from the repository root.

```bash
python -m pip install -r src/tasks/ICL011_plug_in_charger/collection_tools/franka/requirements.txt
python scripts/collect.py --robot franka --task ICL011 --split clean --start-episode 0 --gpu 0 --output outputs/ICL011_franka_clean
python scripts/collect.py --robot franka --task ICL011 --split hard --start-episode 0 --gpu 0 --output outputs/ICL011_franka_hard
```

Clean000 and Hard000 passed fresh physical collection, seven synchronized Parquet streams and full decoding of five videos. Hard uses the charger-nearest arm as the first candidate and collision-checks pickup, reorientation and insertion.

See [the source inventory](../../../docs/franka-sources.md) for source selection.
