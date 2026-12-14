"""Isaac Sim free-motion check for the shared-runtime red-tongs derivative."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = Path("/autodl-fs/data/ouziyi/workspace/RoboDojo")
sys.path[:0] = [str(ROOT / "icl010"), str(ROOT), str(REPO)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, default=HERE / "assets/red_food_tongs_articulated.usda")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(args.out / "tmp")
    (args.out / "tmp").mkdir(exist_ok=True)

    from t04_launch import launch_app

    app = launch_app(REPO, args.gpu, args.out / "kit.log")
    print("[PROBE] app launched", flush=True)
    try:
        import numpy as np
        import omni.usd
        import isaaclab.sim as sim_utils
        from isaacsim.core.prims import SingleRigidPrim
        from pxr import Gf, UsdPhysics
        import transforms3d as t3d

        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1.0 / 300.0, device="cuda:0"))
        print("[PROBE] simulation context created", flush=True)
        stage = omni.usd.get_context().get_stage()
        table = sim_utils.CuboidCfg(size=(0.6, 0.6, 0.04), collision_props=sim_utils.CollisionPropertiesCfg())
        table.func("/World/Table", table, translation=(0.0, 0.0, -0.02))
        spawn = sim_utils.UsdFileCfg(usd_path=str(args.asset.resolve()))
        spawn.func("/World/Tongs", spawn, translation=(0.0, 0.0, 0.10))
        # Model the Franka holding the rear of the tongs in the air.
        UsdPhysics.RigidBodyAPI.Get(stage, "/World/Tongs/Hub").CreateKinematicEnabledAttr(True)
        print("[PROBE] tongs spawned", flush=True)
        bodies = {
            name: SingleRigidPrim(f"/World/Tongs/{name}", name=name)
            for name in ("Hub", "LeftRail", "RightRail")
        }
        sim.reset()
        print("[PROBE] simulation reset", flush=True)
        for body in bodies.values():
            body.initialize()

        tip_local = {
            "LeftRail": np.array([-0.01984, 0.1709, 0.0]),
            "RightRail": np.array([0.01984, 0.1709, 0.0]),
        }

        def sample(label: str, time_s: float) -> dict:
            def cpu_array(value):
                return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)

            tips = {}
            poses = {}
            for name, body in bodies.items():
                pos, quat = body.get_world_pose()
                pos, quat = np.asarray(cpu_array(pos), float), np.asarray(cpu_array(quat), float)
                poses[name] = {"position_m": pos.tolist(), "quaternion_wxyz": quat.tolist()}
                if name in tip_local:
                    tips[name] = pos + t3d.quaternions.quat2mat(quat) @ tip_local[name]
            center_gap = float(np.linalg.norm(tips["LeftRail"] - tips["RightRail"]))
            return {
                "label": label,
                "time_s": time_s,
                "jaw_center_gap_m": center_gap,
                "conservative_clear_aperture_m": max(0.0, center_gap - 0.011),
                "tip_positions_m": {key: value.tolist() for key, value in tips.items()},
                "body_poses": poses,
            }

        samples = [sample("initial", 0.0)]
        for step in range(1, 601):
            sim.step(render=False)
            if step in (150, 300, 600):
                samples.append(sample("spring_opening", step / 300.0))
                print("[PROBE] opened step", step, samples[-1]["jaw_center_gap_m"], flush=True)

        for name in ("LeftRailHinge", "RightRailHinge"):
            drive = UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath(f"/World/Tongs/{name}"), "angular")
            drive.GetTargetPositionAttr().Set(0.0)
        for step in range(1, 601):
            sim.step(render=False)
            if step in (150, 300, 600):
                samples.append(sample("target_zero_live_update", 2.0 + step / 300.0))
                print("[PROBE] close step", step, samples[-1]["jaw_center_gap_m"], flush=True)

        result = {
            "asset": str(args.asset.resolve()),
            "method": "Isaac Sim PhysX; hub held kinematically 0.10 m above tabletop; live spring-drive target test",
            "scope": "isolated tong actuation; no Franka contact or full pick-and-place in this probe",
            "samples": samples,
            "opened_at_least_14cm": samples[3]["conservative_clear_aperture_m"] >= 0.14,
            "closed_after_live_drive_target_update": samples[-1]["jaw_center_gap_m"] < samples[3]["jaw_center_gap_m"] - 0.02,
        }
        (args.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    finally:
        app.close()


if __name__ == "__main__":
    main()
