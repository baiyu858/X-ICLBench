# ICL057_play_Xylophone

Hard collection assets are bundled in `assets/collection_clutter/`. Reference layouts use the exact FS eggplant, potato and official peach models, including their original color, normal and metallic/roughness textures. The frozen train/eval selection uses its task-local catalog and retains the original asset IDs.

Native expert: `collection_tools/check_integration.py`. Supported variants: clean, hard.

From the repository root, using the RoboDojo Python environment:

```bash
python src/tasks/ICL057_play_Xylophone/collect.py --check
python src/tasks/ICL057_play_Xylophone/collect.py --split clean --gpu 0 --seed 42 --episodes 1 --output outputs/ICL057_play_Xylophone
```

`--dry-run` prints the exact native command. Pass task-specific options after `--`.
See the root installation guide for the pinned simulator, robot assets and configuration.
Fresh attempts run locally. Only episodes passing the native task's success checks enter the output episode directory; failed attempts and logs remain under `.attempts/` for debugging.

## Franka

Clean and Hard case 000 are registered in `configs/franka_collection.json`.
The controller and frozen inputs are under `collection_tools/franka`.

```bash
python scripts/collect.py --robot franka --task ICL057 --split clean --gpu 0
python scripts/collect.py --robot franka --task ICL057 --split hard --gpu 0
```

Hard case 000 physically executes the delivered joint-command schedule.
At each key it uses the measured mallet-head pose to refine contact through
continuous local IK. The eight ordered contacts, physical lift, tabletop release
and home return are checked against the new simulation. The collector records
fresh Parquet data and five camera videos through the ordinary capture path.

The 676-frame Hard rollout passed all seven Parquet streams and full decoding
of all five videos. The frozen scene uses the shared Franka hardware. Each
split has one tested sample. Source action and result hashes are recorded in
the compressed schedule and in each rollout report.
