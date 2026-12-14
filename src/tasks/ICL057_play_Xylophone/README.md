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

Source: `AutoDL archive package057_20261117.zip`. See [the source inventory](../../../docs/franka-sources.md).

Original entry or launch helper: `embodiments/franka/native/run_franka.py`.

This import preserves task implementation for review. Dependencies, assets and paths may need adaptation before running collection or policy evaluation.
