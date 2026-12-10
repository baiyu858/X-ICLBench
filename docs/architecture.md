# Code architecture

`src/core/common/` holds the common base used by task workers. It supplies
cuRobo planning adapters, X5 state/control, scene creation, camera capture,
trajectory/depth storage and general Hard-scene utilities.

```text
scripts/collect.py
  -> xiclbench.collection             task selection, retries and output admission
  -> xiclbench.worker                 one isolated task process
  -> task/tools/                      task-specific expert and action sequence
       -> core/common/                planning, control, simulation and capture
            -> RoboDojo / cuRobo / Isaac Sim
       -> task success predicates     measured task outcome
```

The task expert chooses goals, grasps, action order and feedback transitions.
The planning layer solves motions to those goals. Task-specific scene geometry,
contact exemptions, controllers and success conditions stay in the task package.
This extraction does not impose a new `BaseTask` interface on existing experts.

| Location | Responsibility |
| --- | --- |
| `src/core/common/` | Shared planning, control, scene and recording modules |
| `src/core/common/compat/<module>/<id>/` | One copy of an alternate implementation used by multiple tasks |
| `<task>/configs/modules.json` | Implementation selected for each module |
| `<task>/overrides/` | Module implementations unique to that task |
| `<task>/tools/` | Scene adapters, expert actions, local controllers and success checks |
| `<task>/assets/`, `<task>/configs/` | Task assets, calibration and scene templates |
| `src/assets/shared/` | Common asset library and complete texture dependencies |
| `src/xiclbench/` | Collection orchestration, resource paths and module selection |

Workers configure the selected task before importing `core.common`. The
package searches that task's selected compatibility and override directories,
then the shared defaults. Each worker runs one task, so imports such as
`core.common.native_curobo` resolve to the implementation in its manifest.

Compatibility directories preserve existing differences in scene teardown,
lighting, launch and data-writing behavior. They are selected dependencies,
not extra expert versions to choose manually. Identical modules are stored once;
implementations with different behavior are not automatically replaced by the
most common or newest version.

Frozen input manifests can still contain the previous logical
`<task>/runtime/shared_runtime/...` paths. The path resolver maps these to the
selected common module or shared asset root. Runtime source audits hash the
selected implementation. Task samplers use the seed and the native or configured scene template to generate poses.

After changing a shared implementation, verify every task that selects it.
Module-resolution tests and entry checks validate packaging; successful physical
collection remains a separate task-level requirement.
