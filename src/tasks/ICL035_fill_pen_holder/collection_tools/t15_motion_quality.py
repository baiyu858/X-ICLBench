"""Compatibility entry for shared X5 route limits and trajectory checks."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from core.common import motion_quality as _quality
JOINT_SPEED = 4.0
EE_SPEED = 1.0
check_path = _quality.check_path

def bounded_robot(source, destination, *, joint_speed=JOINT_SPEED):
    return _quality.bounded_robot(source, destination, joint_speed=joint_speed)

def timed_path(path, kine, dt, minimum_steps, *, joint_speed=JOINT_SPEED, ee_speed=EE_SPEED):
    return _quality.timed_path(path, kine, dt, minimum_steps, joint_speed=joint_speed, ee_speed=ee_speed)

def audit_trajectory(directory, dt, bounds, *, joint_speed=JOINT_SPEED, ee_speed=EE_SPEED):
    return _quality.audit_trajectory(directory, dt, bounds, joint_speed=joint_speed, ee_speed=ee_speed)
