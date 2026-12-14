# Franka source inventory

The table records one source selection per task. Review paths are relative to
the preserved source review bundle, and sim_franka paths identify dataset
snapshots. AutoDL entries identify archived deployments. Some tasks also have
other historical versions.

The imported sources are candidates for code review. Files can still depend
on the original simulator, external assets or companion packages. Dataset
samples, video and storage archives are outside this import. For ICL059, the
preserved L20 version builds on the earlier Franka Push T implementation
and includes the follow-up work from its contributors.

| Task | Source | Native entry or helper | Integration status |
| --- | --- | --- | --- |
| ICL001_pick_place_block | `review/source/workspace/franka_validation_kn/ICL001_pick_place_block` | `native/run_icl001.py` | Source candidate |
| ICL002_hanging_mug | `review/source/workspace/franka_validation_kn/native_tasks/icl002_hanging_mug_franka` | `native/run_icl002.py` | Source candidate |
| ICL003_stack_blocks_three | `review/source/workspace/franka_validation_kn/ICL003_stack_blocks_three` | `native/run_icl003.py` | Source candidate |
| ICL005_beat_block_hammer | `review/source/workspace/franka_validation_kn/ICL005_beat_block_hammer` | `native/run_icl005.py` | Source candidate |
| ICL010_place_dual_shoes | `review/source/workspace/franka_validation_kn/native_tasks/icl010_public` | `native/run_icl010.py` | Source candidate |
| ICL011_plug_in_charger | `sim_franka/ICL011_plug_in_charger/clean/episode000/task_code.zip` | `native/launch_pilot.py` | Source candidate |
| ICL012_insert_tubes | `sim_franka/ICL012_insert_tubes/clean/episode072/source` | `native/run_case.py` | Source candidate |
| ICL013_insert_key_turn | `sim_franka/ICL013_insert_key_turn/clean/episode014/executed_motion_source` and `sim_franka/ICL013_insert_key_turn/task_reproduction.tar.gz` | — | Source candidate |
| ICL014_fasten_screws | `sim_franka/ICL014_fasten_screws/clean/episode000/source/code.tar.gz` | `native/launch_resident.py` | Source candidate |
| ICL017_clamp_pick_place | `review/source/kangning/ICL017_v39_small_wood_accepted_20261110/code/project/native_tasks/icl017` | `native/run_icl017_shared_red_tongs_natural_v39.py` | Source candidate |
| ICL020_press_button_sequence | `sim_franka/ICL020_press_button_sequence/clean/episode000/task_code.zip` | `native/code/run_franka.py` | Source candidate |
| ICL028_pack_objects_into_box | `sim_franka/ICL028_pack_objects_into_box/clean/episode000/code_snapshot.tar.gz` | `native/run_franka.py` | Source candidate |
| ICL030_classify_objects_bins | `sim_franka/ICL030_classify_objects_bins/clean/episode000/source` | `native/capture_command.py` | Source candidate |
| ICL032_sort_blocks_size | `review/source/workspace/franka_validation_kn/ICL032_sort_blocks_size` | `native/run_icl032.py` | Source candidate |
| ICL035_fill_pen_holder | `AutoDL archive package035.zip` | `native/run_franka.py` | Source candidate |
| ICL036_organize_table | `review/source/workspace/franka_validation_kn/ICL036_organize_table` | `native/collect_sorting_demo.py` | Source candidate |
| ICL040_clean_table_and_reset | `review/source/workspace/franka_validation_kn/ICL040_clean_table_and_reset` | `native/run_icl040_episode.py` | Source candidate |
| ICL049_align_blocks | `AutoDL archive package049.zip` | `native/run_franka.py` | Source candidate |
| ICL050_arrange_largest_number | `AutoDL archive package050.zip` | `native/run_franka.py` | Source candidate |
| ICL053_put_object_cabinet | `sim_franka/ICL053_put_object_cabinet/clean/episode002/source` | `native/initialize_pilot.py` | Source candidate |
| ICL057_play_Xylophone | `AutoDL archive package057_20261117.zip` | `native/run_franka.py` | Source candidate |
| ICL059_push_T | `review/source/L20/ICL059_push_T/code` | `native/run_icl059.py` | Clean preflight passed on 196kn; physics unverified |
| ICL060_put_bottles_into_dustbin | `AutoDL archive icl060_franka_clean75_20261116/deploy.zip` | `native/run_icl060_franka.py` | Source candidate |
| ICL061_solve_equation | `review/source/workspace/franka_validation_kn/ICL061` | `native/icl061_demo.py` | Source candidate |
| ICL062_stack_bowls | `review/source/workspace/franka_validation_kn/ICL062_stack_bowls` | `native/run_icl062.py` | Source candidate |

ICL007, ICL016 and ICL018 have videos but their matching Franka implementations
have not been located in the reviewed sources. ICL036 has source code, but its
current NAS task directory did not contain a video in the inspected snapshot.
