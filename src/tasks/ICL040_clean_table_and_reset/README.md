# ICL040_clean_table_and_reset

## Franka

The registered Clean000 and Hard000 samples use native/run_franka.py and the recovered physical reset-and-wipe controller with the shared Franka hardware. The task collects all eleven object placements, plate stacking, the cloth wipe and both arms returning home.

Hard000 preserves the accepted primary scene and freezes five visual-only distractors, table appearance and lighting from the public Hard sampler. The original measured cloth-contact and wipe-coverage checks remain active. Cloth pickup retains its contact-gated local particle-patch assistance.

```bash
python scripts/collect.py --robot franka --task ICL040 --split clean --start-episode 0 --gpu 0 --output outputs/ICL040_franka_clean
python scripts/collect.py --robot franka --task ICL040 --split hard --start-episode 0 --gpu 0 --output outputs/ICL040_franka_hard
```

The accepted Clean000 and Hard000 rollouts each contain1784 frames, seven synchronized Parquet streams and five fully decoded videos. The extra HDF5 debug trace has been removed. Its recording targets and measured observations continue to use the Parquet recorder.

See [the source inventory](../../../docs/franka-sources.md) for source selection.

## Reusing the blue rag

Keep `assets/sponge_blue.usda` together with `assets/rolled_blue_rag_diffuse.png`
for the static model. Both are the files from the recovered ICL040 source
backup. Clone with Git LFS to obtain the model and texture contents.

For a deformable cloth, use `collection_tools/franka/native/assisted_folded_cloth.py`
in an Isaac Sim stage. Its `spawn()` function builds the particle cloth and
reads the same texture. For the four-layer preset, see
`collection_tools/franka/native/configs/scene_025_parallel_folded_wipe.json`.
For a standalone copy, place the texture under `assets/` beside the script.

## Scene object assets

The included scene configurations use task-relative paths under `assets/`.
The scene's object models and accompanying textures are bundled here.
`assets/asset_manifest.json` records the original scene bindings and asset
hashes. The robot, room, lighting, and simulator still come from the configured
Franka and RoboDojo runtime.
