# ROKAE + Wuji Hand 1 adaptation

This experiment uses two ROKAE AR5-5_08 arms, each with a Wuji Hand 1, in
RoboDojo and Isaac Sim. It lives alongside the X5 collection system. The
experiment has separate entry points and its own controller and planning
models.

| Directory | Scope |
| --- | --- |
| `rokae_wuji_stage1/` | Robot import, RobotManager adapter, source-model and joint-order checks. |
| `rokae_wuji_stage2/` | Arm inverse kinematics, finger targets, and tracking checks. |
| `rokae_wuji_stage3/` | Fixed-hand cuRobo model, planner probe, and arm motion validation. |
| `rokae_wuji_stage3_5/` | Proximal finger colliders, contact sensor probes, and fixed-hand clearance regression. |
| `contact_feasibility/` | Stage 4D local contact IK, mesh checks, and static force feasibility. |

## Current status

Stages 1 and 2 passed their original simulator and control tests, including
54 responsive joints and 70 executed motion segments. Stage 3 executed 22 arm
motion segments with the fingers fixed in the Home configuration. Stage 3.5
added 10 proximal finger colliders. Its general tracking clearance gate and
complete regression remained open.

The exploratory Stage 4A–4C BODex work produced no candidate that passed its
complete geometry and force checks. Stage 4D found local single- and two-finger
contact poses. The fixed contact pair could not balance the 50 g box, and the
sliding-point experiment produced object penetration. Full finger closure,
stable grasping, lifting, and task-level collection remain unvalidated.

The bundle contains source, model inputs and one numerical seed for the
contact experiment. Environment directories, caches, historical run outputs
and intermediate BODex snapshots are kept with their original workspaces.

## Offline contact checks

Run this from the directory containing this README.

```bash
python -m pip install -r contact_feasibility/requirements.txt
bash contact_feasibility/run_offline.sh /tmp/wuji-contact-01
```

The output directory must be new. The script runs a mesh audit, the IK gradient
check, local IK, contact force feasibility, moving-contact diagnostics,
sampled self-clearance, and an object-overlap check. Reports and the plot are
written into the chosen output directory. The default checks moving fingers
using direct parent-child joint exclusions. To reproduce the earlier
fixed-hand diagnostic, run a second output with
`WUJI_CONTACT_PROFILE=fixed-hand-diagnostic`. That profile retains the earlier
fixed-hand exclusions for comparison. The outputs are offline diagnostics.

Use `WUJI_OFFLINE_PYTHON` to choose a prepared interpreter. The original
numerical runs used Python 3.10 and CPU execution with NumPy 1.26.4, SciPy
1.15.2, PyTorch 2.2.2, Coal 3.0.1 and trimesh 4.5.3. Coal can also be provided
by a compatible conda environment.

## Simulator setup and stage commands

Use the X-ICLBench [simulator setup](../../docs/installation.md) for RoboDojo,
Isaac Sim, IsaacLab and cuRobo. Use the simulator interpreter through
`WUJI_SIM_PYTHON` or activate it before running the scripts. Set
`ROBODOJO_ROOT` if the checkout is outside `third_party/RoboDojo`. Obtain the
HandsOn checkout at the pinned revision and install its simulation components
in that environment using its upstream instructions. Fetch the real mesh files
with Git LFS.

```bash
git clone https://github.com/TsinghuaC3I/HandsOn.git /path/to/HandsOn
git -C /path/to/HandsOn checkout c9598b53fc2a01355e74837de397bd7b2b1ab602
git -C /path/to/HandsOn lfs pull
export HANDSON_ROOT=/path/to/HandsOn
export ROBODOJO_ROOT=/path/to/RoboDojo

python prepare_planner_models.py --handson-root "$HANDSON_ROOT" --stage 3
python prepare_planner_models.py --handson-root "$HANDSON_ROOT" --stage 3_5
```

Each launcher runs in its own stage directory. Use an available GPU index in
place of `0` and retain the intermediate results for the downstream tests.

```bash
bash rokae_wuji_stage1/run.sh --mode minimal --gpu 0 --output runs/minimal
bash rokae_wuji_stage1/run.sh --mode robodojo --control-probe --gpu 0 \
    --minimal-result runs/minimal/result.json --output runs/robodojo
bash rokae_wuji_stage2/run.sh --suite smoke --gpu 0 --output runs/smoke
bash rokae_wuji_stage2/run.sh --suite full --gpu 0 \
    --smoke-result runs/smoke/result.json --output runs/full_01
bash rokae_wuji_stage3/run.sh probe_planner.py --gpu 0 --output runs/planner_probe
bash rokae_wuji_stage3/run.sh run_stage3.py --suite smoke --gpu 0 \
    --planner-probe-result runs/planner_probe/result.json --output runs/smoke
bash rokae_wuji_stage3/run.sh run_stage3.py --suite full --gpu 0 \
    --planner-probe-result runs/planner_probe/result.json \
    --smoke-result runs/smoke/result.json --output runs/full
bash rokae_wuji_stage3_5/run.sh run_stage3.py --suite contact --variant enhanced \
    --gpu 0 --output runs/contact_enhanced
bash rokae_wuji_stage3_5/run.sh run_stage3.py --suite regression --variant enhanced \
    --gpu 0 --output runs/regression
```

Use new output directories for retries. The fixed names `robodojo` and
`full_01` are the established inputs for the later stages. Simulator launches
retain the original resource guards and the original collision and tracking
thresholds.

The hand meshes in the offline package are derived from the pinned HandsOn
Wuji Hand 1 description. See the [upstream license notice](contact_feasibility/models/LICENSE.wuji-description).
