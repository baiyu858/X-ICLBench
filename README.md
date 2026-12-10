# X-ICLBench

X-ICLBench provides native robot task experts, scene/layout configurations and local demonstration collection on RoboDojo, Isaac Sim and dual X5 arms.

This tree is a reproducibility candidate. Interface checks and local collector tests cover setup and execution control; full physical regression is required before treating it as a validated release.

## Install

Use Linux with an NVIDIA GPU and the RoboDojo Python environment. The pinned native source and setup steps are in [docs/installation.md](docs/installation.md). Custom scene assets in this repository use Git LFS.

```bash
git lfs pull
python scripts/setup_robodojo.py --native-submodules
# Install the pinned runtime and download official assets; see docs/installation.md.
python -m pip install -r requirements/collection.txt
python scripts/prepare_runtime.py
python scripts/collect.py --list
```

## Collect

```bash
python scripts/collect.py --task ICL002 --check
python scripts/collect.py --task ICL002 --split clean --gpu 0 --seed 42 \
    --episodes 1 --output outputs/ICL002
```

Each task also has its own entry:

```bash
python src/tasks/ICL002_hanging_mug/collect.py \
    --split hard --gpu 0 --episodes 1 --output outputs/ICL002-hard
```

Use `--seed` to generate task poses reproducibly. Hard collection also uses `--batch-seed` and the slot to choose its appearance schedule and asset partition. Generated scenes are saved with each attempt. Use `--dry-run` to inspect the native command. Additional native task options go after `--`. Outputs remain local; an episode is accepted only when its native result reports task success and passes its eligibility checks. Failed attempts and logs remain under the selected output directory for debugging. Existing episodes are never overwritten.

See [task interfaces](docs/tasks.md) for supported variants and required inputs. A successful dependency check or a diagnostic render does not establish successful task execution. Physical reproduction requires the complete runtime/assets and an actual collection run.

## Layout

```text
src/
├── collection_pipeline/              task launch, retry, and resource selection
├── assets/shared/                    common object assets and textures
├── core/
│   ├── common/                       shared planning, control, scenes and capture
│   │   └── compatibility/            shared compatibility implementations
│   └── robodojo_patches/             patches applied to the pinned simulator stack
└── tasks/
    └── <task>/
        ├── collect.py                 public collection entry
        ├── configs/collection.json    native entry and supported variants
        ├── configs/modules.json      selected shared modules
        ├── collection_tools/          task scene, actions, and success checks
        ├── assets/                   task geometry and calibration
        └── overrides/                task-specific module implementations
scripts/                              setup and collection launchers
requirements/                         Python dependencies
docs/                                 installation and usage
tests/                                local collector contract tests
```

Development queues, collection inventories, historical data receipts and source-review backups are excluded from the public tree.

Task workers import shared modules from `core.common`. A task's
`configs/modules.json` selects its implementations. Modules used by several tasks
live in `src/core/common/`, with compatibility variants in `common/compatibility/`.
Task-specific replacements live in `overrides/` beside the task's scene,
action sequence and success checks. See [the architecture guide](docs/architecture.md).

The [ROKAE and Wuji Hand 1 experiment](experiments/rokae_wuji/README.md)
documents the separate robot adapter, motion tests, and offline contact checks.
