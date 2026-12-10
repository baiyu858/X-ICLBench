"""Feedback guard for transporting a physically grasped object.

RoboDojo's pinned cuRobo wrapper plans the robot against a table-only world
and does not expose an attached-object API.  This guard therefore verifies the
actual PhysX object during transport: the object must remain lifted and its
offset from the gripper centre must stay close to the offset measured after
the verified lift.
"""
from __future__ import annotations
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from dataclasses import dataclass
import math
from typing import Callable, Sequence

class TransportIntegrityError(RuntimeError):
    """Raised when a carried object is dropped or slips in the gripper."""

def _xyz(name: str, value: Sequence[float]) -> tuple[float, float, float]:
    if len(value) != 3:
        raise ValueError(f'{name} must contain three values')
    result = tuple((float(item) for item in value))
    if not all((math.isfinite(item) for item in result)):
        raise ValueError(f'{name} contains a non-finite value: {result!r}')
    return result

@dataclass(frozen=True)
class TransportSample:
    """One ground-truth target/gripper-centre observation."""
    target_xyz: tuple[float, float, float]
    gripper_center_xyz: tuple[float, float, float]

    @classmethod
    def from_values(cls, target_xyz: Sequence[float], gripper_center_xyz: Sequence[float]) -> 'TransportSample':
        return cls(target_xyz=_xyz('target_xyz', target_xyz), gripper_center_xyz=_xyz('gripper_center_xyz', gripper_center_xyz))

    @property
    def target_from_gripper_xyz(self) -> tuple[float, float, float]:
        return tuple((target - gripper for (target, gripper) in zip(self.target_xyz, self.gripper_center_xyz)))

@dataclass(frozen=True)
class TransportGuardReport:
    checks: int
    minimum_target_z_m: float
    minimum_observed_target_z_m: float
    maximum_offset_drift_m: float
    last_offset_drift_m: float

class TargetTransportGuard:
    """Periodically reject target drops and target-to-gripper slip."""

    def __init__(self, read_sample: Callable[[], TransportSample], *, baseline: TransportSample, minimum_target_z_m: float, maximum_offset_drift_m: float=0.04, check_every_steps: int=10) -> None:
        if check_every_steps < 1:
            raise ValueError('check_every_steps must be positive')
        if maximum_offset_drift_m <= 0.0:
            raise ValueError('maximum_offset_drift_m must be positive')
        self._read_sample = read_sample
        self._baseline_offset = baseline.target_from_gripper_xyz
        self.minimum_target_z_m = float(minimum_target_z_m)
        self.maximum_offset_drift_m = float(maximum_offset_drift_m)
        self.check_every_steps = int(check_every_steps)
        self._steps = 0
        self._checks = 0
        self._minimum_observed_z = float(baseline.target_xyz[2])
        self._maximum_observed_drift = 0.0
        self._last_drift = 0.0
        self._validate_sample(baseline)

    def on_step(self) -> None:
        """Simulation-step callback compatible with the execution adapter."""
        self._steps += 1
        if self._steps % self.check_every_steps == 0:
            self.check_now()

    def check_now(self) -> TransportSample:
        sample = self._read_sample()
        self._validate_sample(sample)
        return sample

    def report(self) -> TransportGuardReport:
        return TransportGuardReport(checks=self._checks, minimum_target_z_m=self.minimum_target_z_m, minimum_observed_target_z_m=self._minimum_observed_z, maximum_offset_drift_m=self._maximum_observed_drift, last_offset_drift_m=self._last_drift)

    def _validate_sample(self, sample: TransportSample) -> None:
        offset = sample.target_from_gripper_xyz
        drift = math.dist(offset, self._baseline_offset)
        self._checks += 1
        self._minimum_observed_z = min(self._minimum_observed_z, float(sample.target_xyz[2]))
        self._maximum_observed_drift = max(self._maximum_observed_drift, drift)
        self._last_drift = drift
        if sample.target_xyz[2] < self.minimum_target_z_m:
            raise TransportIntegrityError(f'Target dropped during transport (required_z={self.minimum_target_z_m:.4f}, actual_z={sample.target_xyz[2]:.4f}, target_xyz={[round(value, 6) for value in sample.target_xyz]}, gripper_center_xyz={[round(value, 6) for value in sample.gripper_center_xyz]}, offset_drift_m={drift:.4f})')
        if drift > self.maximum_offset_drift_m:
            raise TransportIntegrityError(f'Target slipped relative to the gripper during transport (maximum_offset_drift_m={self.maximum_offset_drift_m:.4f}, actual_offset_drift_m={drift:.4f})')
__all__ = ['TargetTransportGuard', 'TransportGuardReport', 'TransportIntegrityError', 'TransportSample']
