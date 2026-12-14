# Native X5 experts for camera aiming, shoe placement and table setting

These modules expose the native simulation entry points used for collecting
Clean and Hard episodes. Use a fresh output directory for each attempt.
They are staged separately from the public collection registry pending a
full Isaac Sim replay with the shared runtime and the external task assets.

Run the commands from the repository root with the RoboDojo Isaac Sim
Python interpreter. Prepare the native runtime as described in installation.md.
Set ROBODOJO_ROOT, ROBODOJO_ASSET_ROOT and ROBODOJO_ISAACLAB_ROOT for that
checkout. Set ROBODOJO_UTILS_SHIM to the directory containing the native
utils shim and ROBODOJO_CLUTTER_CATALOG to the unified distractor catalog.

```bash
export PYTHONPATH="$PWD/src:$ROBODOJO_ROOT:$PYTHONPATH"
camera=src/tasks/ICL009_focus_camera_object/collection_tools
shoes=src/tasks/ICL010_place_dual_shoes/collection_tools
table=src/tasks/ICL036_organize_table/collection_tools
```

## ICL009 · Focus the camera on the target

Provide the calibrated camera USD and target catalog via the asset overlay
and ICL009_TARGET_CATALOG. Set ICL009_RESOURCE_ROOT to the prepared
geometry directory containing profile.json, camera_stand_alignment.json,
stand_geometry.json, robot_collision_geometry.json, robot_collision_triangles.npz,
visual_grasp_patches.npz, motion_avoidance.npz, shutter_self_mesh_hulls.json,
self_mesh_allowed_pairs.json and icl009_clutter_pool_v3.json. Set
ICL009_SINGLE_PROFILE to the matching camera profile for a single-arm run.
The layout and metadata must describe the requested slot and split.

```bash
PYTHONPATH="$camera:$PYTHONPATH" python -m icl009_runtime.run_episode \
  --robodojo-root "$ROBODOJO_ROOT" --render-gpu 0 --seed 42 --split clean \
  --layout "$LAYOUT" --layout-metadata "$LAYOUT_METADATA" --layout-index 0 \
  --output-dir outputs/icl009/clean/episode000
```

Use `--split hard` with its matching layout and metadata for cluttered scenes.
The expert measures camera aim, shutter contact and return to the table.

## ICL010 · Place both shoes

Set ICL010_KANGNING_SOURCE to the shoe asset directory containing the pair
metadata, source meshes and texture. ICL010_KANGNING_EPISODE points to a
reference episode with layout.json and result.json for the box geometry.
The Kit portable root must be inside the shoe project directory.

```bash
export ROBODOJO_KIT_PORTABLE_ROOT="$PWD/$shoes/kit"
python "$shoes/pilot.py" --repo "$ROBODOJO_ROOT" --gpu 0 --seed 28 \
  --paired-clean --kangning-assets --video --output outputs/icl010/clean/episode000
python "$shoes/contract.py" outputs/icl010/clean/episode000
```

Use `--hard` in place of `--paired-clean` for Hard. The validator checks
the final poses and stability of each shoe relative to its assigned slot.

## ICL036 · Organize the table

Supply the plate, cup and bowl assets in the native asset overlay.
The serving sequence uses cup and bowl wall grasps and a plate rim grasp.
It checks placement before releasing each object and parks the idle arm.

```bash
python "$table/scene.py" --repo "$ROBODOJO_ROOT" --gpu 0 --seed 36 \
  --motion all --mixed-starts --output outputs/icl036/clean/episode000
```

Use `--hard-catalog "$ROBODOJO_CLUTTER_CATALOG"` in place of
`--mixed-starts` for Hard. The offline check in
`validate_episode.py` takes the run directory, split and seed and requires
ffprobe. It checks placement, grip slip, clearance, release order and camera timing.
