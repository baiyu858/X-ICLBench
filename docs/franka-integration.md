# Franka expert collection

The shared launcher selects Franka with `--robot franka`. Each task keeps its
own controller and collection configuration under `embodiments/franka/`.
Task-local resources use `assets/`. Reusable Franka GPU, pose, capture, grasp
planning, and geometry utilities live in `src/core/common/franka/collection_tools/`.

From the repository root, inspect the selected worker and its inputs:

```sh
python scripts/collect.py --robot franka --list
python scripts/collect.py --robot franka --task ICL020 --split clean --check
python scripts/collect.py --robot franka --task ICL020 --split clean --franka-preflight --output /path/to/new-output
```

ICL003, ICL020 and ICL028 include a frozen Clean case 0 from the delivered NAS data.
Their expert workers also accept a compatible frozen plan via native arguments
after `--`. Use a hardware YAML with the SHA256 recorded in that plan.

```sh
python scripts/collect.py --robot franka --task ICL003 --split clean -- \
    --plan /path/to/plan.json --franka-config /path/to/franka.yml \
    --case 0 --gpu 0 --out /path/to/new-episode --preflight
```

ICL059 takes an explicit layout. The included sample points at the matching
source layout in the same task package.

```sh
layout=src/tasks/ICL059_push_T/embodiments/franka/native/configs/pilot_layout.json
python scripts/collect.py --robot franka --task ICL059 --split clean \
    --franka-layout "$layout" --franka-preflight --output /path/to/new-output
```

Use an Isaac Sim Python environment for actual execution. Set
`ROBODOJO_ROOT` to a compatible RoboDojo checkout and `ROBODOJO_TASK_ROOT`
to the companion package containing `shared_runtime`. Standard assets are
resolved under `ROBODOJO_ASSET_ROOT`, which defaults to `$ROBODOJO_ROOT/Assets`.
Set `XICLBENCH_FRANKA_ASSET_ROOT` to the directory containing
`d435_robotwin/robotwin_d435_with_mount.usdc` to relocate the archived wrist
camera reference. The ICL059 and ICL062 Clean workers use task-relative
paths under `assets/`. ICL062 resolves its archived bowl paths when loading
the layout, preserving the original layout bytes.

The shared hardware loader supports paths relative to the YAML file and
references using `${ROBODOJO_ASSET_ROOT}` or `${XICLBENCH_FRANKA_ASSET_ROOT}`.
It can also resolve known archived paths to the configured roots while
preserving the YAML hash. The pilot needs NumPy, PyYAML and OmegaConf for
preflight, plus the simulator, planner and recording dependencies for
physics. `--check` checks prerequisites and `--franka-preflight` prepares
one explicit layout without starting physics.
On 196kn, the installed cuRobo checkout can fail to derive its version from
Git. Use the installed distribution's version in the collection process if
that occurs:

```sh
export SETUPTOOLS_SCM_PRETEND_VERSION="$(python -c 'from importlib.metadata import version; print(version("nvidia-curobo"))')"
```

The included Push T layout and its matching source layout were checked in the
CPU preflight on 196kn with locally resolved hardware paths. Regular pilot
execution checks its native result for acceptance. Each pilot
takes one layout, uses the layout's own seed and keeps its output under
\`outputs/<task>/franka/<split>/\` unless \`--output\` is supplied.

See [the source inventory](franka-sources.md) for provenance and support.
The remaining source candidates can be inspected, with dependencies and
task-specific Linux paths to be resolved before connecting an entry.
The [source inventory](franka-sources.md) records which splits are imported or
preflight-tested and which inputs still need to be recovered.

## Source selection

Use the code attached to the current published Franka data or its delivery
bundle ahead of a working-tree copy. Record the artifact and scope for each
selection. When Clean and Hard snapshots materially differ, keep the
implementations in separate directories. When only an episode snapshot is
available, its scope is that sample, and other episodes may have used other
revisions. If no attributable NAS source is recoverable, use the latest
coherent local snapshot found and label it as a fallback.

## Design principles

- Keep one package per ICL task. Reuse the X5 task definition as the source of task semantics, object identity, Clean/Hard split meaning, and source layout where appropriate.
- Add robot-specific execution behind an explicit robot selector. Never silently run X5 code when a Franka implementation is requested but unavailable.
- Reuse task intent and layout data, not X5-specific kinematics, grasp transforms, joint limits, or motion commands. Convert layouts only through a documented frame mapping and record the source episode and source-layout hash.
- Preserve honest maturity labels. A code path that initializes, replays an old trajectory, or plans one motion is not yet a fresh-episode collector.

## Repository layout

\`\`\`text
src/
├── collection_pipeline/                 shared CLI with embodiment selection
├── core/common/franka/                  shared Franka configuration utilities
└── tasks/ICLxxx_task_name/
    ├── collect.py                       shared task entry, when provided
    ├── configs/collection.json          existing X5 configuration, when supplied
    ├── collection_tools/                current task logic and X5 entries
    ├── assets/                          task assets and source references
    └── embodiments/
        └── franka/
            ├── collection.json          source provenance, entry and pilot status
            └── native/                  embodiment-specific implementation
\`\`\`

The eventual task layout can also put X5-specific implementation in
\`embodiments/x5/\`. This change keeps the current X5 paths and configuration
so their existing entry points continue to work while the Franka backend
is introduced.

## Mapping an X5 task to Franka

For each episode, keep the source task, split and episode ID. Preserve a copy or immutable reference to the X5 source layout and its SHA256. A Franka adaptation record should state the coordinate frames, table and robot-base transforms, any permitted layout transformation, assets/model versions, and the resulting Franka layout hash. If the task requires the exact X5 object arrangement, verify object identities, scale, pose and target geometry after transformation. Do not claim exact correspondence where only task semantics match.

Task-specific Franka code should define the action sequence and success predicate using Franka reachability, contact and gripper behavior. Clean and Hard should reuse the source task's intended semantics, while documenting any Franka-specific feasibility constraints or exclusions.

## Episode metadata and validation

Each output episode should include at least:

- task ID, robot/backend and backend version;
- natural-language instruction and how it is scoped (task-level or episode-specific);
- source task, split, episode ID and source-layout SHA256;
- Franka layout hash, coordinate-frame convention, units and any adaptation;
- simulator/runtime and asset versions, random seed and collection command;
- camera names, image dimensions/rates, timestamps and depth scale where applicable;
- action/state schema, joint ordering, quaternion convention and gripper representation;
- task outcome, independent eligibility checks, validation result and failure reason.

Acceptance should validate task success separately from recording integrity. A saved video or a planner success alone is insufficient. Failed attempts may be retained in a development run directory, but should not be mixed into accepted episode exports.

## Incremental contribution and test gates

1. Land this design and agree on the robot-selection/config boundary.
2. Add a small shared Franka runtime and one pilot task with its own README and dependency check. Keep task-specific logic in that task package.
3. Verify the X5 command path is unchanged; test Franka `--check`, dry-run/config resolution, unsupported-combination errors, deterministic layout mapping, and output-schema alignment.
4. Run a fresh Franka episode from a seed, inspect task success and synchronized video/state/action output, then document the exact environment and result. Only after that should the task advertise fresh collection support.
5. Add more tasks in separate, reviewable contributions. Report Clean and Hard support independently and give actual accepted/attempted counts; do not infer completion from folder counts.

## Out of scope for the code contribution

Do not commit collected episode batches, videos, runtime caches, machine-specific absolute paths, credentials, server launch/supervision scripts, or unreviewed historical variants. Keep dataset delivery evidence separate from reusable task code. Include only assets that are necessary, redistributable, and small enough for the repository's asset policy; otherwise document the source and retrieval procedure.