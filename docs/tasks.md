# Task collection interfaces

The registered tasks each expose `--split clean` and `--split hard` through the common launcher and their own `collect.py`. Use the `ICLxxx` ID or the full package name with the common launcher. Legacy `T` IDs are still accepted on the command line. The default commands generate fresh attempts from a seed.

| Task | Variants | Native episode entry |
| --- | --- | --- |
| ICL001_pick_place_block | clean, hard | `collection_tools/run_p00_oracle.py` |
| ICL002_hanging_mug | clean, hard | `collection_tools/run_t02_expert.py` |
| ICL003_stack_blocks_three | clean, hard | `collection_tools/run_expert.py` |
| ICL005_beat_block_hammer | clean, hard | `collection_tools/run_expert.py` |
| ICL011_plug_in_charger | clean, hard | `collection_tools/run_expert.py` |
| ICL012_insert_tubes | clean, hard | `collection_tools/run_t12_bimanual.py` |
| ICL013_insert_key_turn | clean, hard | `collection_tools/run_expert.py` |
| ICL014_fasten_screws | clean, hard | `collection_tools/run_t14_expert.py` |
| ICL015_build_tower_precision | clean, hard | `collection_tools/run_expert.py` |
| ICL020_press_button_sequence | clean, hard | `collection_tools/run_expert.py` |
| ICL032_sort_blocks_size | clean, hard | `collection_tools/collect_t32_experts.py` |
| ICL035_fill_pen_holder | clean, hard | `collection_tools/run_t15_expert.py` |
| ICL038_retrieve_use_return_tool | clean, hard | `collection_tools/run_expert.py` |
| ICL057_play_Xylophone | clean, hard | `collection_tools/check_integration.py` |
| ICL059_push_T | clean, hard | `collection_tools/run_push_t_expert.py` |
| ICL060_put_bottles_into_dustbin | clean, hard | `collection_tools/run_expert.py` |
| ICL062_stack_bowls | clean, hard | `collection_tools/run_expert.py` |
| ICL007_dump_bin_bigbin | clean, hard | `collection_tools/collect.py` |
| ICL016_unscrew_bottle_cap | clean, hard | `collection_tools/collect.py` |
| ICL018_open_close_laptop | clean, hard | `collection_tools/collect.py` |
| ICL022_sweep_blocks_into_dustpan | clean, hard | `collection_tools/collect.py` |
| ICL024_wipe_marked_region | clean, hard | `collection_tools/collect.py` |
| ICL025_pour_to_target_level | clean, hard | `collection_tools/collect.py` |
| ICL028_pack_objects_into_box | clean, hard | `collection_tools/collect.py` |
| ICL030_classify_objects_bins | clean, hard | `collection_tools/collect.py` |
| ICL034_organize_box_compartments | clean, hard | `collection_tools/collect.py` |
| ICL037_make_toast | clean, hard | `collection_tools/collect.py` |
| ICL041_cover_blocks_memory | clean, hard | `collection_tools/collect.py` |

Default collection generates a fresh initial scene from `--seed`. Hard
also uses the slot and `--batch-seed` to schedule lighting and select the
train/eval asset partition. A retry advances the attempt seed while retaining
the output slot. Task scene templates, geometry and asset catalogs are bundled
or supplied by the pinned RoboDojo runtime. Generated scene descriptions are
written to the attempt directory.

ICL001 installs a native scene template for its seeded sampler. ICL015 generates
the six tower pickup positions and replans the routes from those positions.
ICL060 Hard now uses its existing procedurally generated scene path in both
partitions, with static visual clutter and native clearance/visibility checks.
The previous dynamic-clutter scene certificates were tied to fixed layouts.

Both ICL014 variants use the fixed-bolt feedback expert and the `t14_fixed_bolt_insertion_depth_8mm_v1` contract. All three matching pairs must retain at least 8 mm measured insertion depth after release and parking, with XY error below 1 mm, axis tilt below 10 degrees, open grippers and robots at their origins. The controller pinches, turns and regrasps as needed and checks bolt stationarity and thread contact. Hard adds generated clutter, table appearance and lighting through the shared runtime.

The source definitions found for ICL004_put_object_cabinet, ICL019_open_microwave_store_close and ICL045_press_by_number_memory do not yet provide a complete qualified expert for their current task contract. They are excluded from the public collection registry until the complete expert is located or implemented and physically validated. Scene-only/partial scripts are not substituted for these collectors.

Each native result retains its physical success, camera/depth and trajectory checks. Changing a layout or asset can change feasibility; a seed or successful dry-run does not guarantee success on a different runtime or resource revision.

ICL057 samples train and eval clutter from its collection catalog under `assets/collection_clutter/`. ICL001's attempted physical regression with the available native environment failed the original scene-stability gate. Full physical reproduction has not yet been established for this candidate.

ICL017 keeps its existing Franka embodiment and adds the X5 RoboDojo task class in `src/tasks/ICL017_clamp_pick_place/x5/`. The current X5 source does not provide a portable repository collection entry, so it is not listed as an X5 collection target yet. Its source policy disables Hard collection and its asset manifest reports pending physics review. This code update does not claim an X5 physical regression or start a collection run.

## Selected implementations

Only the active implementation is packaged for each task. Older-numbered modules that remain imported by that implementation are dependencies, not alternative runnable versions.

| Task | Implementation selected |
| --- | --- |
| ICL001 | placement v3 collector's native oracle and current local dependencies |
| ICL002 | seeded single-mug poses and current-scene route replanning |
| ICL005 | repair_remaining15 v3 |
| ICL011 | latest single-lane repair expert, fast30 and bundled route hints |
| ICL012 | measured grasp and visible lift, v8 |
| ICL013 | bimanual insert/turn, v4 |
| ICL014 | local fixed-bolt feedback controller, adapted to measured depth >= 8 mm |
| ICL035 | current spatial expert and 0.75 motion timing |
| ICL020 | current physical expert; fresh planning entry |
| ICL032 | persistent collector v3 |
| ICL003 | native three-block scene with optional generated Hard clutter |
| ICL015 | direct handoff/home v65 |
| ICL038 | final8 v15 |
| ICL057 | native branch/stability v31 |
| ICL059 | route v8 and contact prediction v2 |
| ICL060 | latest FS source, including subsequent release-geometry and retry repairs |
| ICL062 | native bowl-stacking expert with fast motion profile |

ICL002's compact route hints contain task-space goals and matching task geometry. They contain no recorded trajectory or historical success result, and the native planner must solve every segment again. Scene templates, geometry calibration and asset certificates are execution inputs; collection queues, progress files and dataset inventories are excluded.
