"""Time and execute official cuRobo paths for the laptop task."""
import numpy as np

from franka_retime import retime_path

# Initial pilot targets. The shared retimer lengthens a segment when a short
# request would exceed its joint speed, acceleration, or path fidelity bounds.
FREE_SECONDS = .8
RETURN_SECONDS = .8


class TrackingError(RuntimeError):
    def __init__(self, phase, peak_error, final_error):
        self.peak_error = peak_error
        self.final_error = final_error
        super().__init__(f"{phase}: servo tracking error {peak_error:.3f}/{final_error:.3f} rad")


def execute(episode, arm, path, grip, *, seconds, contact=False, final_tolerance=.05):
    dt = episode.physics_dt
    faster = getattr(episode.args, "faster_motion", False)
    limits = {}
    if faster:
        limits = {"velocity_limit": 1.65 if contact else 2.2,
                  "acceleration_limit": 24. if contact else 24.}
    timed = retime_path(path, seconds, dt, contact=contact, **limits)
    start = episode.step_count
    peak_error = 0.
    previous=timed[0].copy()
    for target in timed:
        arm.command(target, grip, velocity=(target-previous)/dt)
        previous=target.copy()
        episode.step()
        measured = arm.robot.get_joint_positions()[arm.arm]
        peak_error = max(peak_error, float(np.max(np.abs(measured - target))))
    arm.command(timed[-1],grip,velocity=np.zeros(7))
    for _ in range(round(.3 / dt)):
        measured = arm.robot.get_joint_positions()[arm.arm]
        if np.max(np.abs(measured - timed[-1])) <= .035:
            break
        episode.step()
    final_error = float(np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - timed[-1])))
    episode.result.setdefault("motion_segments", []).append({
        "phase": arm.phase,
        "requested_seconds": seconds,
        "physics_seconds": (episode.step_count - start) * dt,
        "peak_tracking_error_rad": peak_error,
        "final_tracking_error_rad": final_error,
    })
    if final_error > final_tolerance or peak_error > .16:
        raise TrackingError(arm.phase, peak_error, final_error)
