"""Validate a physical open-close recording and replay the saved X5 commands."""
import json
import math

import numpy as np

OPEN_DEG = 92.
CLOSED_DEG = 1.
INITIAL_CLOSED_DEG = 2.
BASE_DRIFT_M = .025
SETTLE_S = .4


def read_trace(path, dt):
    with path.open() as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) < 2:
        raise ValueError("Replay requires an initial sample and motor commands")
    for step, row in enumerate(rows):
        if row["step"] != step or not math.isclose(row["time_s"], step * dt, abs_tol=1e-9):
            raise ValueError(f"Missing or mistimed physics sample at step {step}")
    return rows


def physical_result(rows, dt):
    states = [row["objects"]["laptop"] for row in rows]
    angles = -np.rad2deg(np.asarray([state["joint_positions_rad"] for state in states]).reshape(-1))
    bases = np.asarray([state["position_m"] for state in states])
    positions = np.asarray([[robot["positions"] for robot in row["robots"]] for row in rows])
    if not all(np.isfinite(values).all() for values in (angles, bases, positions)):
        raise ValueError("Nonfinite measurements in physical trace")
    peak = int(np.argmax(angles))
    settle_steps = round(SETTLE_S / dt)
    max_drift = float(np.max(np.linalg.norm(bases - bases[0], axis=1)))
    arm_error = float(np.max(np.abs(positions[-1, :, :6] - positions[0, :, :6])))
    final_max = float(np.max(np.abs(angles[-settle_steps:])))
    checks = {
        "initial_closed": np.max(np.abs(angles[:round(.25 / dt) + 1])) <= INITIAL_CLOSED_DEG,
        "lid_opened": angles[peak] >= OPEN_DEG,
        "lid_closed_and_stayed_closed": len(angles) - peak > settle_steps
        and final_max <= CLOSED_DEG,
        "base_stayed_in_place": max_drift <= BASE_DRIFT_M,
        "arms_returned": arm_error <= .05,
        "grippers_released": np.min(positions[-1, :, 6:]) >= .039,
    }
    return {
        "passed": all(checks.values()),
        "checks": {name: bool(passed) for name, passed in checks.items()},
        "initial_hinge_deg": float(angles[0]),
        "peak_hinge_deg": float(angles[peak]),
        "peak_step": peak,
        "final_hinge_deg": float(angles[-1]),
        "maximum_settled_hinge_deg": final_max,
        "maximum_base_drift_m": max_drift,
        "final_arm_error_rad": arm_error,
    }


def replay(episode, rows):
    sides = ("left", "right")
    for row in rows[1:]:
        if tuple(robot["arm"] for robot in row["robots"]) != sides:
            raise ValueError("Replay recording must contain both X5 arms")
        for arm, robot in zip(episode.arms, row["robots"]):
            command = np.asarray(robot["joint_position_command"])
            if command.shape != (8,) or not np.isfinite(command).all() or robot["joint_names"] != arm.names:
                raise ValueError("Invalid recorded X5 joint command")
            fingers = command[arm.grip]
            if not np.allclose(fingers, fingers[0], atol=1e-7) or not 0. <= fingers[0] <= .0441:
                raise ValueError("Invalid recorded gripper command")
            arm.phase = robot["phase"]
            arm.command(command[arm.arm], float(fingers[0]))
        episode.step()


def fidelity(actual, source):
    if len(actual) != len(source):
        raise ValueError("Replay physics sample count changed")
    hinge_errors = []
    base_errors = []
    joint_errors = []
    for current, expected in zip(actual, source):
        state = current["objects"]["laptop"]
        reference = expected["objects"]["laptop"]
        hinge_errors.append(abs(math.degrees(state["joint_positions_rad"][0]
                                             - reference["joint_positions_rad"][0])))
        base_errors.append(np.linalg.norm(np.subtract(state["position_m"], reference["position_m"])))
        joint_errors.append(max(np.max(np.abs(np.subtract(a["positions"], b["positions"])))
                                for a, b in zip(current["robots"], expected["robots"])))
    errors = {
        "max_hinge_error_deg": float(max(hinge_errors)),
        "max_base_error_m": float(max(base_errors)),
        "max_robot_joint_error_rad": float(max(joint_errors)),
    }
    return {"passed": errors["max_hinge_error_deg"] <= 5.
            and errors["max_base_error_m"] <= .010
            and errors["max_robot_joint_error_rad"] <= .05, **errors}
