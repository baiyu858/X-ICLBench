# Dual Franka integration proposal

The unified launcher accepts an embodiment selector. Running an existing
collection command without a robot option still selects X5. Franka source
packages are staged by task, with one explicit-layout Clean pilot for ICL059.
The presence of source files does not establish physics or dataset acceptance.

## Quick start

From the repository root:

\`\`\`sh
python scripts/collect.py --robot franka --list
python scripts/collect.py --robot franka --task ICL059 --split clean --check

layout=src/tasks/ICL059_push_T/embodiments/franka/native/configs/pilot_layout.json
python scripts/collect.py --robot franka --task ICL059 --split clean \
    --franka-layout "$layout" --dry-run
\`\`\`

Use an Isaac Sim Python environment for actual execution. Set
\`ROBODOJO_ROOT\` to the compatible RoboDojo checkout containing
\`Assets/Robots/franka\`, and \`ROBODOJO_TASK_ROOT\` to the checked-out companion
package containing \`shared_runtime\`. The pilot requires NumPy, PyYAML and OmegaConf
for preflight, plus the simulator, planner and recording dependencies for
physics. Use `--franka-config /path/to/franka.yml` with the same robot and
camera settings and locally installed USD paths if the archived hardware
config refers to a retired mount. \`--check\` checks prerequisite paths and Python packages.
\`--franka-preflight\` prepares one explicit layout without starting physics.
The included Push T layout and its matching source layout were checked in the
CPU preflight on 196kn with locally resolved hardware paths. Regular pilot
execution checks its native result for acceptance. Each pilot
takes one layout, uses the layout's own seed and keeps its output under
\`outputs/<task>/franka/<split>/\` unless \`--output\` is supplied.

See [the source inventory](franka-sources.md) for provenance and support.
The remaining source candidates can be inspected, with dependencies and
task-specific Linux paths to be resolved before connecting an entry.
An end-to-end benchmark needs an observation/action API, fixed evaluation
layouts, a scoring protocol and simulator validation. This source import does
not provide that complete evaluation suite.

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