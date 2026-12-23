# Code architecture

The collection launcher decides which episode to run and whether to keep its output.
Each task supplies its own scene, motion goals, action sequence, and success
checks. The shared components plan and execute the motions in simulation and record
the observations. A task can opt into a compatible implementation when it needs
different scene, launch, or recording behavior.

```text
scripts/collect.py or <task>/collect.py
  -> collection_pipeline/launcher.py      select task, split, seed, and output
  -> collection_pipeline/task_worker.py   load the task in an isolated process
  -> <task>/collection_tools/             generate the scene and choose actions
       -> core/common/                    plan, execute, and record in simulation
       -> task success checks             measure the outcome
  -> collection_pipeline/launcher.py      accept the episode or retry the slot
```

## Repository directories

| Location | Responsibility |
| --- | --- |
| `scripts/` | Public collection and setup commands. `setup_robodojo.py` fetches the pinned native stack. `prepare_runtime.py` applies the patches and prepares the robot and task configuration. |
| `src/collection_pipeline/` | Collection orchestration, resource resolution, and dependency checks. |
| `src/core/common/` | Shared cuRobo planning adapters, X5 arm control, scene construction, Hard appearance, camera capture, and trajectory and depth export. |
| `src/core/common/compatibility/` | Alternate shared implementations selected by tasks with specific launch, capture, or simulation requirements. |
| `src/core/robodojo_patches/` | Patch applied to the pinned RoboDojo checkout for planner, robot, scene, and capture support. |
| `src/tasks/` | Individual robot tasks, with their own executable experts, configuration, assets, and success checks. |
| `src/assets/shared/` | Shared objects, distractor catalogs, materials, textures, and table coverings. Official robot and scene assets come from RoboDojo. |
| `requirements/` | Python dependencies and the pinned versions for the native simulation stack. |
| `tests/` | CPU tests for entry points, retries, module selection, and resource paths. |

## Collection pipeline

| File in `src/collection_pipeline/` | Responsibility |
| --- | --- |
| `launcher.py` | Lists tasks, maps Clean and Hard to their native commands, sets seeds, and supervises retries and timeouts. It accepts an episode after the worker exits successfully and the saved result reports a valid task outcome. |
| `task_worker.py` | Configures one task and runs its native entry in a separate Python process, so each task loads the modules it selected. |
| `resource_paths.py` | Resolves the checkout, shared assets, installed RoboDojo assets, and temporary output locations. It also resolves legacy paths in frozen asset manifests. |
| `module_registry.py` | Loads the per-task module selection and resolves common imports to the implementation selected by the task. |
| `dependency_check.py` | Checks availability of Python dependencies, official assets, and native source files for `--check`. |
| `asset_overlay.py` | Creates an asset view for task-specific model replacements by referencing the official asset tree. |

## Inside a task package

| Location | Responsibility |
| --- | --- |
| `collect.py` | Public entry for this task using the common launcher. |
| `configs/collection.json` | X5 native entries and supported Clean and Hard splits. Both splits can use the same expert with different scene options. |
| `configs/franka_collection.json` | Franka worker, source provenance, and checked samples. Franka implementation paths resolve under `collection_tools/franka/`. |
| `configs/modules.json` | Implementations used by the task when it imports shared modules under `core.common`. |
| `collection_tools/` | Scene generation, grasp and motion goals, expert action order, and task or recording validation. |
| `assets/` | Task-specific models, calibration, and scene inputs. |
| `overrides/` | Implementations unique to this task. A task using shared implementations needs only its module selection. |

## Example episode

```bash
python scripts/collect.py --task ICL020 --split hard --seed 43 --dry-run
```

The dry run prints the native command. During collection, ICL020 generates the
four-button layout from the seed, selects motion goals for the ordered presses,
and checks that the buttons are pressed and released and the arms return home.
The shared cuRobo adapter plans trajectories to the selected goals. The
Hard scene adds sampled obstacles and appearance changes. The worker writes the
episode result and synchronized recordings, and failed attempts and logs go into
`.attempts/` under the output directory.

See [the task list](tasks.md) for entry points and [installation](installation.md)
for simulator and asset setup. Entry and dependency tests cover packaging.
Physical validation runs a complete episode and verifies the saved data.
