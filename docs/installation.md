# Installation

Use the Python 3.11 environment for RoboDojo with Isaac Sim **5.1.0**. The native source is pinned to `2184bf8844ea9d205382c4aefa3a694311418251`.

1. Install Git LFS and fetch this repository's custom assets with `git lfs pull`.
2. Run `python scripts/setup_robodojo.py --native-submodules` to fetch the pinned RoboDojo, IsaacLab and cuRobo sources. Revisions are recorded in `requirements/runtime.json`; cuRobo uses the collection environment's `895c6517243f8cb091c73c018c8167192d39599a` from the `yuechen0614/curobo` fork.
3. In a Python 3.11 environment, run `bash third_party/RoboDojo/scripts/install.sh --from isaacsim`. Starting at this step preserves the source pins. The upstream full-install/submodules step uses `--remote` and would change those revisions. From the RoboDojo checkout, run `HF_REVISION=7289160159f99f9a65d3dc56921b053e14676326 bash scripts/init_assets.sh` to download official robot, scene, object and layout assets.
4. From X-ICLBench, use the same Python interpreter to run `python -m pip install -r requirements/collection.txt`, then `python scripts/prepare_runtime.py`. Preparation applies the native planner/camera fixes, installs the ICL001 task overlay and renders the robot planner configuration. Use a fresh pinned checkout if preparation detects incompatible local edits.
5. Run `python scripts/collect.py --task ICL002 --check`. Resolve every missing dependency before collection. Use `--dry-run` to inspect arguments without launching physics.

The default checkout layout is:

```text
X-ICLBench/third_party/RoboDojo/
├── Assets/Robots/x5/ARX.usd
├── Assets/Robots/x5/X5A.urdf
├── env/
├── env_cfg/
├── task/
└── third_party/
    ├── IsaacLab/
    └── curobo/
```

Set these variables when using an existing installation:

| Variable | Meaning |
| --- | --- |
| `ROBODOJO_ROOT` | Pinned native source checkout |
| `ROBODOJO_ASSET_ROOT` | Official `Assets` directory; link it at `ROBODOJO_ROOT/Assets` for native preparation |
| `ROBODOJO_ISAACLAB_ROOT` | IsaacLab source and rendering app definitions |
| `ROBODOJO_CUROBO_ROOT` | Native cuRobo source directory |
| `XICLBENCH_CACHE_ROOT` | Writable temporary/cache directory; defaults to the user's cache directory |
| `XICLBENCH_DATA_ROOT` | Optional external reference inputs requested explicitly by native task options |

Custom USDs use relative asset references. With a non-default native checkout, link it at `third_party/RoboDojo` as well so these references resolve consistently. Keep the source checkout, custom assets and native dependencies at compatible revisions.

The launcher uses the active Python interpreter. It does not require a particular username, Conda environment name, NAS server or upload credential. Download the complete official asset package, including object metadata, rooms and materials; the robot USD/URDF alone cannot initialize a task scene.

Task pools retain their selected object identities. Shared pools use the bundled unified material/rest-pose catalog; ICL057 retains its original FS collection selection and dependencies in its task directory. Resource paths and their file checksums are rebased for this portable package. Native geometric, motion, collision, recording and full-task success checks remain active on fresh episodes; a historical collection result is not an input to public collection.

`--check` validates dependency availability. A physical regression test must execute an episode and inspect the native `result.json`, RGB/depth recordings and trajectories. CPU tests can be run with `python -m unittest discover -s tests`.
