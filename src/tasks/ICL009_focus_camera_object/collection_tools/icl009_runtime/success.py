import math

import numpy as np
from scipy.spatial.transform import Rotation

from .catalog import (
    FINAL_STABLE_ACTIONS,
    GRIPPER_OPEN_THRESHOLD_M,
    HELD_STABLE_ACTIONS,
    HOME_POSITION_TOLERANCE_M,
    HOME_ROTATION_TOLERANCE_DEG,
)
from .geometry import aim_metrics


VERSION = "icl009_physical_toy_camera_held_aim_release_home_v2"


def object_center(state, target_catalog_entry):
    rotation = Rotation.from_quat(
        np.roll(np.asarray(state["quaternion_wxyz"], dtype=float), -1)
    ).as_matrix()
    return (
        np.asarray(state["position_m"], dtype=float)
        + rotation @ np.asarray(target_catalog_entry["center_local_m"], dtype=float)
    )


def evaluate_final(
    samples,
    camera_pose,
    target_center,
    parked,
    grippers_open,
    measured_lift_m,
    release_delay_actions,
):
    failures = []
    if measured_lift_m < 0.04:
        failures.append("Measured camera lift was below 0.04 m")
    if not grippers_open:
        failures.append("Both grippers were not open after release")
    if not parked:
        failures.append("Both arms did not return within 4 cm / 12 degrees")
    required = FINAL_STABLE_ACTIONS
    if len(samples) < required:
        failures.append(f"Need {required} final stable actions")
    records = []
    for sample in samples[-required:] if samples else []:
        camera_state = sample["toy_camera"]
        target_state = sample["target"]
        metrics = aim_metrics(
            camera_state["position_m"],
            camera_state["quaternion_wxyz"],
            np.asarray(target_state["center_world_m"], dtype=float),
        )
        stable = (
            camera_state["speed"] <= 0.01
            and camera_state["angular_speed"] <= 0.15
            and target_state["speed"] <= 0.01
            and target_state["angular_speed"] <= 0.15
        )
        records.append({**metrics, "objects_stable": stable})
    if len(records) != required or not all(
        record["objects_stable"] for record in records
    ):
        failures.append("Final object stability window failed")
    final_metrics = records[-1] if records else {}
    if release_delay_actions < 1:
        failures.append("No post-release observation was recorded")
    return {
        "success": not failures,
        "score": 100.0 if not failures else 0.0,
        "contract_version": VERSION,
        "failure_reasons": failures,
        "held_stable_actions_required": HELD_STABLE_ACTIONS,
        "final_stable_actions_required": FINAL_STABLE_ACTIONS,
        "final_stable_actions_observed": len(records),
        "final_aim": final_metrics,
        "camera_pose": camera_pose,
        "target_center": np.asarray(target_center, dtype=float).tolist(),
        "measured_camera_lift_m": float(measured_lift_m),
        "release_delay_actions": int(release_delay_actions),
        "parked": bool(parked),
        "grippers_open": bool(grippers_open),
    }


def arms_parked(episode):
    for arm in episode.arms:
        position = arm.robot.get_joint_positions()[arm.arm]
        if np.max(np.abs(position - episode.parking[arm.index])) > 0.07:
            return False
        pose_position, pose_rotation = arm.pose()
        home_position, home_rotation = arm.home_pose
        if (
            np.linalg.norm(pose_position - home_position)
            > HOME_POSITION_TOLERANCE_M
            or math.degrees(
                Rotation.from_matrix(pose_rotation @ home_rotation.T).magnitude()
            )
            > HOME_ROTATION_TOLERANCE_DEG
        ):
            return False
    return True


def grippers_open(episode):
    return all(
        min(arm.robot.get_joint_positions()[arm.grip]) >= GRIPPER_OPEN_THRESHOLD_M
        for arm in episode.arms
    )
