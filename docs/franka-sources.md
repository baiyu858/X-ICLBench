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

Each task's `configs/franka_collection.json` records source locations
and the hashes available for the retrieved snapshots. Imported code excludes dataset
video, media payloads, and transfer or cleanup tools where separable.
Native files can still require original assets and runtime packages.

| Task | Selection | Source scope and imported directory |
| --- | --- | --- |
| ICL001_pick_place_block | Validated Clean and Hard samples | Registered Clean000 and Hard000 use native/run_icl001.py with exact frozen layouts. Hard000 passed363 frames with the recovered source visual dependency graph. |
| ICL002_hanging_mug | Validated Clean and Hard samples | Both entries use variants/local_clean/run_icl002.py. Hard000 restores the successful published mug7 thin-collision wrapper, scaled handle geometry and nine frozen context props. Its655-frame output passed full artifact verification. |
| ICL003_stack_blocks_three | Validated Clean and Hard samples | Registered Hard001 uses StackBlocksCollector and the restored L20 table-replay assets. The395-frame fresh rollout passed complete artifact verification. Missing phone texture inputs use the recorded authored fallback material values. |
| ICL005_beat_block_hammer | Validated Clean and Hard samples | Hard004 uses native/run_icl005.py with its source layout and visual context. The delivered contact-gated hammer stabilization joint is retained. The fresh512-frame output passed full artifact verification. |
| ICL010_place_dual_shoes | Validated Clean and Hard samples | Hard018 uses native/run_franka.py and the source shoe assignment, targets and ten distractors. The818-frame fresh output passed synchronized storage and all five videos. |
| ICL011_plug_in_charger | Validated Clean and Hard samples | Both entries use variants/ljx_clean/run_franka.py. Delivery Hard000 maps to source hard/episode002. The707-frame output passed original collision, insertion and full artifact checks. Its task dependency is pinned in collection_tools/franka/requirements.txt. |
| ICL012_insert_tubes | Successful LJX delivery | The Clean and Hard entries select native/run_franka.py and the task collector class. Delivered motion code is under native. Frozen inputs and asset dependencies are restored from the pinned NAS reproduction and shared-asset archives. |
| ICL013_insert_key_turn | Validated LJX Clean and Hard samples | Both entries use variants/ljx_clean/run_franka.py. Hard000 restores the published source layout and eleven exact source visual assets with pinned transitive dependencies. The1762-frame physical rollout passed source readback, independent task checks and all artifact checks. |
| ICL014_fasten_screws | Successful LJX delivery | The Clean and Hard entries select native/run_franka.py and the task collector class. Delivered motion code is under native. Frozen inputs and asset dependencies are restored from the pinned NAS reproduction and shared-asset archives. |
| ICL016_unscrew_bottle_cap | Validated Clean and Hard samples | Registered Clean000 and Hard000 use native/run_franka.py with source geometry, lighting and asset hashes. Hard000 passed 636 fresh synchronized frames. |
| ICL017_clamp_pick_place | Validated v39 Clean and Hard scenes | The v39 small-wood and red-tongs controller uses the shared Franka hardware. Hard000 freezes public Hard augmentation around the accepted primary scene and passed1827 standard-format frames. The Clean export regression also passed1827 frames. |
| ICL018_open_close_laptop | Validated Clean and Hard samples | The recovered native L20 collision geometry and controller run Clean000 and Hard005. Fresh outputs passed497 and473 frames respectively. Source options and file hashes are recorded in the plans. |
| ICL020_press_button_sequence | Validated Clean and Hard samples | Registered Clean000 and Hard000 use ButtonSequenceCollector. Hard000 passed531 frames with mirrored left-arm vertical press orientation and measured ordered physical button events. |
| ICL028_pack_objects_into_box | Validated Clean and Hard samples | Registered Hard011 executes pinned source expert targets in live physics and measures five lifts and full final packing geometry. Its1763-frame output passed seven Parquet streams and five decoded videos. |
| ICL030_classify_objects_bins | Successful LJX delivery | The Clean and Hard entries select native/run_franka.py and the task collector class. Delivered motion code is under native. Frozen inputs and asset dependencies are restored from the pinned NAS reproduction and shared-asset archives. |
| ICL032_sort_blocks_size | Validated Clean and Hard samples | Hard000 uses native/run_x5_clean.py with its exact source layout, nine distractors, tablecloth and lighting. The1086-frame output passed full artifact verification. |
| ICL035_fill_pen_holder | Validated Clean and Hard samples | The recovered native controller runs frozen Clean000 and Hard000. Hard000 uses a 90-degree upright wrist yaw and passed 472 frames. |
| ICL040_clean_table_and_reset | Validated Clean and Hard samples | The recovered controller uses native/run_franka.py. Hard000 freezes public visual-only clutter around the accepted primary scene and passed1784 frames, eleven placements, stacking, wiping and home. Its contact thresholds are retained. |
| ICL049_align_blocks | Validated Clean and Hard samples | Both split entries use variants/local_clean/run_franka.py with separate frozen plans. Hard000 restores its source scene and passed 290 frames. |
| ICL050_arrange_largest_number | Validated Clean and Hard samples | Both split entries use variants/local_clean/run_franka.py. Hard000 uses grasp profile1 and the documented headphones-frame normalization and passed 817 frames. |
| ICL053_put_object_cabinet | Successful LJX delivery | The Clean and Hard entries select native/run_franka.py and the task collector class. Delivered motion code is under native. Frozen inputs and asset dependencies are restored from the pinned NAS reproduction and shared-asset archives. |
| ICL057_play_Xylophone | Validated Clean and Hard samples | The native Hard000 entry physically replays delivered joint commands with measured contact refinement and independent acceptance. The new rollout passed 676 frames. |
| ICL059_push_T | NAS-preferred source; Clean CPU preflight passed | active `sim_franka/ICL059_push_T/_collection/reproducibility_v6.tar.gz` (`strict_nas_franka_v6_path_15mm_height20mm`) → `native` |
| ICL060_put_bottles_into_dustbin | Validated Clean and Hard samples | Registered Hard001 restores all18 source dynamic clutter actors and replays the pinned successful source expert targets. Both released bottles and1000 fresh synchronized frames passed acceptance. |
| ICL061_solve_equation | NAS-preferred source | clean `sim_franka/ICL061_solve_equation/clean/episode_000/source` → `native`; hard `sim_franka/ICL061_solve_equation/hard/episode000/source` → `variants/hard` |
| ICL062_stack_bowls | NAS-preferred source | clean `sim_franka/ICL062_stack_bowls/clean/session_000/source` → `native`; hard `sim_franka/ICL062_stack_bowls/hard/episode000/source` → `variants/hard` |

For ICL057, the repository source catalog supplies the task-specific expert while
the L20 snapshot provides selected Franka launch and asset-resolution fixes.
The snapshot also contains collection supervision, NAS publishing, cleanup and
resource scripts; these remain outside the public task package. Hash matches in
Clean/Hard episode metadata establish per-file provenance only, not complete
source coverage or a fresh simulator validation.

For ICL059, NAS lists code_v6 as the active worker. The delivered sample
metadata contains additional policy revisions, so v6 is the selected active
reference and is not attributed to every published episode. The pilot
adapter loads the matching layout fixture and the NAS hardware config.
The resource manifest and collection profile hashes match Clean episode000.

The L20 comparisons used Python file hashes and NAS sample metadata. ICL016
and ICL018 have recoverable strategy source, but the complete executed worker
varies between samples. ICL007 has a candidate L20 worker; the inspected NAS
source bindings do not identify matching controller code. For ICL059, the current NAS delivery remains the selected reference.

## Delivered standalone collectors

ICL012, ICL014, ICL030 and ICL053 select the successful LJX delivery in
`collection_tools/franka/native`. Each task has one collector class and one
registered entry for Clean and Hard. The shared `DeliveredProjectCollector`
verifies and restores the pinned NAS archives, creates an isolated episode
workspace, relocates USD and material dependencies, and runs the original
physical controller and independent acceptance.

The source plans retain 75 bindings per split. Live acceptance is recorded
per tested sample; it does not establish that all 75 layouts were replayed.
ICL014's registered Clean and Hard examples are case 001. ICL030 Clean case 000 uses the
full measured motor schedule from its accepted delivery in a fresh physics
rollout; the other qualified schedules and online planner remain available
in the delivered implementation. ICL053 uses CPU physics for articulation
resets with the installed runtime, and GPU rendering and motion planning.

| Task | Clean case / frames | Hard case / frames |
| --- | --- | --- |
| ICL012 | 000 / 1120 | 000 / 1128 |
| ICL014 | 001 / 1873 | 001 / 1873 |
| ICL030 | 000 / 1362 | 000 / 1068 |
| ICL053 | 000 / 1100 | 000 / 1061 |

Each listed sample completed physical collection, independent task checks, seven Parquet streams and full decoding of five videos.

## Initial migration checks on 196kn

The following tables record the initial migration checks. The selected
collectors above supersede their earlier source-recovery blockers.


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
| ICL057 | Clean case 0 extracted from the L20 frozen plan, with the matching NAS hardware YAML and repository mallet/xylophone models | Shared launcher with native `--plan`, `--franka-config`, `--case`, `--out`, and `--preflight` flags after `--` |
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
| ICL032, ICL035, ICL040, ICL049 Clean, ICL050, ICL057, ICL060, ICL061 | Connect the frozen input and asset paths for each registered split. Verify the selected worker produces a fresh expert episode. |
| ICL007 | Match the L20 controller to the delivered data and recover the original inputs before registering a Franka worker. |
| ICL016, ICL018 | Adapt the recovered task implementation to the shared launcher with the frozen plan, source audit, and asset registry; run a fresh episode before declaring either split supported. |

## December 22 Hard follow-up

The registered Hard samples for ICL016, ICL018, ICL035, ICL049, ICL050 and
ICL057 passed new physical rollouts. Their frame counts are 636, 473, 472, 290,
817 and 676 respectively. Every sample passed seven Parquet streams and full
decoding of five videos.

ICL018 Hard uses original case005 with the recovered L20 laptop-link collision
bounds and the recorded successful grasp options. Its live hinge reached
98.85 degrees and returned closed. The updated Clean000 controller passed a fresh497-frame regression with all
seven Parquet streams and five videos verified.

The historical source-candidate and preflight notes above describe earlier
snapshots. Current split routes are in each task's configs/franka_collection.json.
That checkpoint recorded13 tested Hard samples.

## Latest acceptance scope

Each selected task is being checked with one fresh Clean and one fresh Hard rollout. The verified total is26 Clean and26 Hard samples. ICL017 Clean and Hard each passed1827 frames with standard-format export. ICL013 Hard000 passed1762 frames with its source visual dependency graph and independent checks.

## Current validated examples

Each listed split passed one fresh physical rollout, seven synchronized Parquet streams and full decoding of five videos.

| Task | Clean case / frames | Hard case / frames |
| --- | --- | --- |
| ICL001 | 000 / 367 | 000 / 363 |
| ICL002 | 000 / 702 | 000 / 655 |
| ICL003 | 000 / 426 | 001 / 395 |
| ICL005 | 000 / 469 | 004 / 512 |
| ICL010 | 000 / 810 | 018 / 818 |
| ICL011 | 000 / 602 | 000 / 707 |
| ICL012 | 000 / 1120 | 000 / 1128 |
| ICL013 | 000 / 1714 | 000 / 1762 |
| ICL014 | 001 / 1873 | 001 / 1873 |
| ICL016 | 000 / 636 | 000 / 636 |
| ICL017 | 000 / 1827 | 000 / 1827 |
| ICL018 | 000 / 497 | 005 / 473 |
| ICL020 | 000 / 479 | 000 / 531 |
| ICL028 | 000 / 1443 | 011 / 1763 |
| ICL030 | 000 / 1362 | 000 / 1068 |
| ICL032 | 000 / 1029 | 000 / 1086 |
| ICL035 | 000 / 470 | 000 / 472 |
| ICL040 | 000 / 1784 | 000 / 1784 |
| ICL049 | 000 / 290 | 000 / 290 |
| ICL050 | 000 / 817 | 000 / 817 |
| ICL053 | 000 / 1100 | 000 / 1061 |
| ICL057 | 005 / 617 | 000 / 676 |
| ICL059 | 000 / 1071 | 000 / 1125 |
| ICL060 | 000 / 791 | 001 / 1000 |
| ICL061 | 000 / 653 | 000 / 591 |
| ICL062 | 000 / 916 | 003 / 764 |
