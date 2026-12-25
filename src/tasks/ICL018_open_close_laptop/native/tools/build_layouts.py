"""Build provisional native layouts from the reviewed human image measurements."""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NATIVE_FIXTURE = Path("/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo/task_packages/ICL019_open_microwave_store_close/layouts/clean/session_001.json")


def main():
    measurements = json.loads((ROOT / "reference/layout_candidates.json").read_text())
    assert len(measurements) == len({row["session"] for row in measurements}) == 75
    fixtures = json.loads(NATIVE_FIXTURE.read_text())
    destination = ROOT / "layouts/clean"
    destination.mkdir(parents=True, exist_ok=True)
    for row in measurements:
        if row["status"] != "candidate":
            raise ValueError(f"Missing lid annotation for {row['session']}")
        u, v = row["center_px"]
        # This reprojection assumes an overhead image and a 0.32 m lid width.
        # The scene probe checks framing before using these for collection.
        meters_per_pixel = .32 / row["long_side_px"]
        # The hinge is on the upper side of the measured major axis. For
        # nearly vertical layouts its left/right side is visible in the sweep.
        yaw = math.radians(-row["lid_axis_deg"])
        position = [(u - 640) * meters_per_pixel, (360 - v) * meters_per_pixel, .765]
        orientation = [math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)]
        laptop = {
            "category": "laptop", "category_idx": 0, "label": "laptop",
            "default_pos": position, "default_ori": orientation, "qpos": orientation,
            "scale": [1.] * 3,
            "xlim": [position[0]] * 2, "ylim": [position[1]] * 2, "zlim": [position[2]] * 2,
            "relative_plane": "Ground", "rotate_rand": False, "need_check_stable": False,
            "physics": {"type": "articulation", "friction": .65, "collision": True, "fixed_base": False},
            "visual": {"visible": True},
        }
        layout = {key: fixtures[key] for key in ("Room", "Table", "Ground", "Background", "Geometry")}
        layout["Articulation"] = {"laptop": [laptop]}
        layout["_icl018"] = dict(row, layout_status="pending_native_validation",
                                 projection="overhead_width_approximation", initial_hinge_deg=-5.,
                                 workflow="open_then_close")
        path = destination / (row["session"] + ".json")
        body = json.dumps(layout, indent=2) + "\n"
        path.write_text(body)
    digest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(destination.glob("session_*.json"))}
    (destination / "manifest.json").write_text(json.dumps(digest, indent=2) + "\n")


if __name__ == "__main__":
    main()
