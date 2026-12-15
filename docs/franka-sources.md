# Franka source inventory

Source selection follows the current Franka dataset on NAS. A recoverable
delivery archive or executed episode snapshot takes precedence over local
working copies. For a task or split without recoverable NAS code, the
latest coherent local snapshot found is recorded as a fallback.

Paths beginning with sim_franka are relative to the parent of the NAS
dataset. AutoDL entries refer to source trees in the evacuation backup.
When a row names a single episode, the artifact is evidence for that
episode only. Other accepted episodes may have used different revisions.
Separate Clean and Hard trees are retained when their selected snapshots
differ. Some delivery bundles provide code used across multiple cases, and
the nominal worker entry on NAS may have changed during collection.

Each embodiment's collection.json records source locations and the hashes
available for the retrieved snapshots. Imported code excludes dataset
video, media payloads, and transfer or cleanup tools where separable.
Native files can still require original assets and runtime packages.

| Task | Selection | Source scope and imported directory |
| --- | --- | --- |
| ICL001_pick_place_block | NAS-preferred source | clean `sim_franka/ICL001_pick_place_block/clean/episode000/reproduction_code.tar.gz` → `native`; hard `sim_franka/ICL001_pick_place_block/hard/episode000/reproduction_code.tar.gz` → `variants/hard` |
| ICL002_hanging_mug | NAS-preferred source | hard `sim_franka/ICL002_hanging_mug/hard/episode000/source_code.tar.gz` → `native`; clean `review/source/workspace/franka_validation_kn/native_tasks/icl002_hanging_mug_franka` → `variants/local_clean` [local fallback] |
| ICL003_stack_blocks_three | NAS-preferred source | clean `sim_franka/ICL003_stack_blocks_three/clean/episode_000/code_snapshot.tar.gz` → `native`; hard `sim_franka/ICL003_stack_blocks_three/hard/episode001/code_snapshot.tar.gz` → `variants/hard` |
| ICL005_beat_block_hammer | NAS-preferred source | clean `sim_franka/ICL005_beat_block_hammer/clean/episode_000/source_code.tar.gz` → `native`; hard `sim_franka/ICL005_beat_block_hammer/hard/episode_000/source_code.tar.gz` → `variants/hard` |
| ICL010_place_dual_shoes | Local fallback | task `AutoDL archive icl010_random_xyyaw_gap8_10_150_20261113_v3/code` → `native` [local fallback] |
| ICL011_plug_in_charger | NAS-preferred source | clean `sim_franka/ICL011_plug_in_charger/clean/episode000/task_code.zip` → `native`; hard `sim_franka/ICL011_plug_in_charger/hard/episode000/task_code.zip` → `variants/hard` |
| ICL012_insert_tubes | NAS-preferred source | delivery `sim_franka/ICL012_insert_tubes/task_reproduction.tar.gz` → `native` |
| ICL013_insert_key_turn | NAS-preferred source | delivery `sim_franka/ICL013_insert_key_turn/task_reproduction.tar.gz` → `native`; hard example `sim_franka/ICL013_insert_key_turn/hard/episode074/executed_motion_source` → `variants/hard_executed` |
| ICL014_fasten_screws | NAS-preferred source | clean `sim_franka/ICL014_fasten_screws/clean/episode000/source/code.tar.gz` → `native`; hard `sim_franka/ICL014_fasten_screws/hard/episode000/source/code.tar.gz` → `native` |
| ICL017_clamp_pick_place | Local fallback | task `AutoDL archive icl017_clean_public_wood_tong_yaw_v95_20261117/code_revision/native_tasks/icl017` → `native` [local fallback] |
| ICL020_press_button_sequence | NAS-preferred source | clean `sim_franka/ICL020_press_button_sequence/clean/episode000/task_code.zip` → `native`; hard `sim_franka/ICL020_press_button_sequence/hard/episode000/task_code.zip` → `variants/hard` |
| ICL028_pack_objects_into_box | NAS-preferred source | clean `sim_franka/ICL028_pack_objects_into_box/clean/episode000/code_snapshot.tar.gz` → `native`; hard `sim_franka/ICL028_pack_objects_into_box/hard/episode000/code_snapshot.tar.gz` → `variants/hard` |
| ICL030_classify_objects_bins | NAS-preferred source | delivery `sim_franka/ICL030_classify_objects_bins/task_reproduction.tar.gz` → `native` |
| ICL032_sort_blocks_size | Local fallback | task `AutoDL archive icl032_clean065_recollect_20261116/code` → `native` [local fallback] |
| ICL035_fill_pen_holder | Local fallback | task `AutoDL archive package035.zip` → `native` [local fallback] |
| ICL036_organize_table | Local fallback | task `workspace/ICL036_organize_table_v13_fixedanchors_50mm_20261115/runtime/workspace/franka_validation_kn/ICL036_organize_table_robodojo_v1` → `native` [local fallback] |
| ICL040_clean_table_and_reset | Local fallback | task `review/source/workspace/franka_validation_kn/ICL040_clean_table_and_reset` → `native` [local fallback]; local overlay `AutoDL archive icl040_firstframe47_random28_safe_v2_20261116/control` → `variants/local_controls` [local fallback] |
| ICL049_align_blocks | NAS-preferred source | hard `sim_franka/ICL049_align_blocks/ICL049_hard_reproduction.tar.gz` → `native`; clean `AutoDL archive package049.zip` → `variants/local_clean` [local fallback] |
| ICL050_arrange_largest_number | NAS-preferred source | hard `sim_franka/ICL050_arrange_largest_number/hard/episode000/code_snapshot.tar.gz` → `native`; clean `AutoDL archive package050.zip` → `variants/local_clean` [local fallback] |
| ICL053_put_object_cabinet | NAS-preferred source | delivery `sim_franka/ICL053_put_object_cabinet/task_reproduction.tar.gz` → `native` |
| ICL057_play_Xylophone | Local fallback | task `AutoDL archive icl057_franka_x5_20261117/code_bounded_repair_v1` → `native` [local fallback] |
| ICL059_push_T | NAS-preferred source; Clean CPU preflight passed | active `sim_franka/ICL059_push_T/_collection/reproducibility_v6.tar.gz` (`strict_nas_franka_v6_path_15mm_height20mm`) → `native` |
| ICL060_put_bottles_into_dustbin | NAS-preferred source | hard `sim_franka/ICL060_put_bottles_into_dustbin/hard/episode001/collector_executed.py` → `variants/hard`; clean `AutoDL archive icl060_franka_clean75_20261116/deploy.zip` → `native` [local fallback] |
| ICL061_solve_equation | NAS-preferred source | clean `sim_franka/ICL061_solve_equation/clean/episode_000/source` → `native`; hard `sim_franka/ICL061_solve_equation/hard/episode000/source` → `variants/hard` |
| ICL062_stack_bowls | NAS-preferred source | clean `sim_franka/ICL062_stack_bowls/clean/session_000/source` → `native`; hard `sim_franka/ICL062_stack_bowls/hard/episode000/source` → `variants/hard` |

For ICL059, NAS lists code_v6 as the active worker. The delivered sample
metadata contains additional policy revisions, so v6 is the selected active
reference and is not attributed to every published episode. The pilot
adapter loads the matching layout fixture and the NAS hardware config.
The resource manifest and collection profile hashes match Clean episode000.

ICL007, ICL016 and ICL018 have videos but their matching Franka implementations
have not been located in the reviewed sources. ICL036 has a migrated local
v13 source bundle; its current NAS task directory did not expose a delivered
code snapshot in the inspected scope.

## Collection readiness on 196kn

ICL003, ICL020 and ICL028 run their Clean sample through the shared
[Franka collector lifecycle](franka-integration.md#extending-the-franka-collector).
Their original task strategies and frozen inputs remain associated with the
same NAS sources. Class migration and CPU preflight verify the entry and input
preparation. A fresh accepted episode also requires a simulator run.

The Clean sample for each of the following tasks completed CPU preflight.
This verifies the selected entry and its checked inputs before physics starts.

| Task | Checked input | Collection entry |
| --- | --- | --- |
| ICL003 | NAS `clean/episode_000/source_correspondence.json`, frozen hardware YAML, and three RoboDojo blocks with matching SHA256 | `scripts/collect.py --robot franka --task ICL003 --split clean --franka-preflight` |
| ICL005 | NAS `clean/episode_000/layout.json` and `franka_config_input.yml`, with the repository's existing calibrated 200% hammer and RoboDojo block | Shared launcher with native `--layout`, `--franka-config`, `--out`, and `--preflight` flags after `--` |
| ICL020 | NAS `clean/episode000/source_correspondence.json`, frozen hardware YAML, and four task-local button USDZs with matching SHA256 | `scripts/collect.py --robot franka --task ICL020 --split clean --franka-preflight` |
| ICL028 | NAS Clean case 0, six recovered task-local USDs and the source scene profile matching the collection hashes. Task physics and instruction config are recovered from the ICL028 task workspace | `scripts/collect.py --robot franka --task ICL028 --split clean --franka-preflight` |
| ICL059 | Bundled explicit layout, its source fixture, shared hardware and task-local T models | Shared launcher with `--franka-layout` |
| ICL062 | NAS `clean/session_000/layout.json` and `franka_config_input.yml`. Three task-local bowls and their source USDZ match the NAS dependency hashes | Shared launcher with the native `--layout`, `--franka-config`, `--out`, and `--preflight` flags after `--` |

ICL020 GPU verification reached simulator startup. After supplying the
installed cuRobo version, it reached RoboDojo scene initialization and timed
out with zero recorded frames.

The Clean examples for ICL003, ICL020 and ICL028 contain one published case each.
The full Clean plans and the Hard scene dependencies remain separate inputs.

| Tasks | Next input needed for collection |
| --- | --- |
| ICL001, ICL002, ICL005 Hard, ICL010, ICL011, ICL012, ICL013, ICL017 | Resolve the packaged worker's runtime paths and verify its required layouts, configs and models. ICL002 Hard and ICL011–013 use resident or pilot workflows. |
| ICL014, ICL030, ICL049 Hard, ICL053 | NAS has separate shared-asset and reproduction archives. Restore their configs and assets into a task-local or configured root, then connect the worker and verify USD dependencies. |
| ICL028 Hard | The six primary models match the NAS hashes. The Hard plan and its source-dependent distractors, lighting, and table assets still need verification. |
| ICL032, ICL035, ICL036, ICL040, ICL049 Clean, ICL050, ICL057, ICL060, ICL061 | Connect the frozen input and asset paths for each registered split. Verify the selected worker produces a fresh expert episode. |
| ICL007, ICL016, ICL018 | Locate the original controller. The NAS output contains source-binding evidence for ICL007 and controller hashes for ICL016/018. The nine distinct controller and strategy hashes queried for ICL016/018 did not match the AutoDL migration index. |
