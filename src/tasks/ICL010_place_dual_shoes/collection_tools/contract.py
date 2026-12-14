"""Independent pose and stability checks for the ICL010 pilot."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


# Geometry confirms asset 1 is the left shoe and asset 0 is the right shoe.
# Box -X is left when looking along the required shoe heading.
SHOES = {"shoe_b": (1, -1), "shoe_a": (0, 1)}
LEGACY_SLOTS = {"shoe_a": -1, "shoe_b": 1}
RELEASE_FLOOR_TOLERANCE = 0.005
RELEASE_TILT_LIMIT_DEG = 7
RELEASE_POSITION_DRIFT_M = 0.0015
RELEASE_ROTATION_DRIFT_DEG = 1.0
VALIDATION_HOLD_SECONDS = 0.50
# The pilot scales the box footprint to 1.16 x 1.18. These limits are
# conservative relative to the interior faces measured in its USD asset.
BOX_HALF_WIDTH = 0.094
BOX_HALF_LENGTH = 0.109
BOX_FLOOR = 0.004
SLOT_OFFSET = 0.046
# Both scanned shoes have their toe along model -X. The shared head camera
# retains world +X as screen-right, so its screen-left is world -X.
TOE_LOCAL = np.array([-1.0, 0.0, 0.0])
TOE_WORLD = np.array([-1.0, 0.0, 0.0])


def rotation(quaternion):
    return Rotation.from_quat(np.roll(quaternion, -1)).as_matrix()


def measure_shoe(box, shoe, corners, side, placement=None):
    placement = placement or {}
    box_position = np.asarray(box["position"])
    box_rotation = rotation(box["orientation"])
    shoe_rotation = rotation(shoe["orientation"])
    position = np.asarray(shoe["position"])
    vertices = (corners @ shoe_rotation.T + position - box_position) @ box_rotation
    toe = (shoe_rotation @ TOE_LOCAL)[:2]
    target = TOE_WORLD[:2]
    cross = toe[0] * target[1] - toe[1] * target[0]
    heading_error = np.degrees(np.arctan2(abs(cross), np.dot(toe, target)))
    return {
        "sole_in_slot": bool(
            np.all((vertices[:, 0] * side >= -0.002) & (abs(vertices[:, 0]) <= placement.get("half_width_m", BOX_HALF_WIDTH)))
            and np.all(abs(vertices[:, 1]) <= placement.get("half_length_m", BOX_HALF_LENGTH))
        ),
        "sole_gap_m": float(vertices[:, 2].min() - placement.get("floor_m", BOX_FLOOR)),
        "yaw_error_deg": float(heading_error),
        "tilt_deg": float(np.degrees(np.arccos(np.clip(shoe_rotation[2, 2], -1, 1)))),
        "settled": bool(
            np.linalg.norm(shoe["linear_velocity"]) <= 0.025
            and np.linalg.norm(shoe["angular_velocity"]) <= 0.22
        ),
    }


def seated_for_release(measurement):
    return (
        measurement["sole_in_slot"]
        and abs(measurement["sole_gap_m"]) <= RELEASE_FLOOR_TOLERANCE
        and measurement["yaw_error_deg"] <= 12
        and measurement["tilt_deg"] <= RELEASE_TILT_LIMIT_DEG
    )


def pose_drift(shoe_samples):
    positions = np.asarray([shoe["position"] for shoe in shoe_samples])
    rotations = Rotation.from_quat(
        np.roll([shoe["orientation"] for shoe in shoe_samples], -1, axis=1)
    )
    return {
        "position_m": float(np.linalg.norm(positions - positions[0], axis=1).max()),
        "rotation_deg": float(np.degrees((rotations * rotations[0].inv()).magnitude().max())),
    }


def stable_release_pose(drift):
    return (
        drift["position_m"] <= RELEASE_POSITION_DRIFT_M
        and drift["rotation_deg"] <= RELEASE_ROTATION_DRIFT_DEG
    )


def assess_frame(frame, corners, slots=LEGACY_SLOTS, placement=None):
    box = frame["objects"]["box"]
    box_rotation = rotation(box["orientation"])
    verdicts = {}
    for label, side in slots.items():
        measured = measure_shoe(box, frame["objects"][label], corners[label], side, placement)
        verdicts[label] = {
            "sole_in_slot": measured["sole_in_slot"],
            "sole_on_floor": abs(measured["sole_gap_m"]) <= 0.012,
            "yaw_error_deg": measured["yaw_error_deg"],
            "upright": measured["tilt_deg"] <= 12,
            "settled": measured["settled"],
        }
    passed = all(
        row["sole_in_slot"] and row["sole_on_floor"] and row["yaw_error_deg"] <= 12
        and row["upright"] and row["settled"] for row in verdicts.values()
    )
    box_settled = (
        np.linalg.norm(box["linear_velocity"]) <= 0.025
        and np.linalg.norm(box["angular_velocity"]) <= 0.22
    )
    return bool(passed and box_settled and box_rotation[2, 2] >= 0.98), verdicts


def validate(trace, geometry):
    corners = {label: np.asarray(geometry[label]) for label in SHOES}
    placement = geometry.get("placement", {})
    slots = placement.get("slots", LEGACY_SLOTS)
    if not trace or trace[-1]["phase"] != "released":
        return {"passed": False, "reason": "no released frames"}
    last_time = trace[-1]["time_s"]
    start = len(trace) - 1
    minimum = VALIDATION_HOLD_SECONDS - 1e-9
    # Include the first discrete sample at or before the interval boundary.
    # At 32 ms per sample, 16 frames cover 480 ms and 17 cover 512 ms.
    while (
        start > 0
        and last_time - trace[start]["time_s"] < minimum
        and trace[start - 1]["phase"] == "released"
    ):
        start -= 1
    window = trace[start:]
    results = [assess_frame(frame, corners, slots, placement) for frame in window]
    continuous = all(
        0 < last["time_s"] - first["time_s"] <= 0.08
        for first, last in zip(window, window[1:])
    )
    return {
        "passed": bool(
            continuous and last_time - window[0]["time_s"] >= minimum
            and all(passed for passed, _ in results)
        ),
        "samples": len(window),
        "final": results[-1][1],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--report", type=Path, help="Write a recheck report without replacing validation.json.")
    args = parser.parse_args()
    geometry = json.loads((args.run / "geometry.json").read_text())
    with (args.run / "trajectory.jsonl").open() as stream:
        report = validate([json.loads(line) for line in stream], geometry)
    destination = args.report if args.report is not None else args.run / "validation.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
