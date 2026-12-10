"""HandsOn's native Isaac Lab pose-DLS, wrapped with explicit solve status."""
from dataclasses import asdict, dataclass
import numpy as np
import torch

from .kinematics import pose_error, pose_matrix


@dataclass
class IKResult:
    side: str
    algorithm: str
    success: bool
    joint_target_rad: list
    target_pose_w: list
    predicted_pose_w: list
    position_error_m: float
    orientation_error_rad: float
    iterations: int
    failure_reason: str | None
    seed_rad: list
    first_jacobian_source: str

    def to_dict(self):
        return asdict(self)


class ROKAEIK:
    """Input: side, measured q[7], world palm xyz+wxyz. No state setters.

    Seeds are always explicit. No Haorui fallback, task nullspace assistance,
    velocity assistance, trained model, cuRobo or simulator mutation is used.
    The first linearization can use the current measured PhysX link Jacobian;
    subsequent iterations use independently verified MJCF FK/Jacobians.
    """
    def __init__(self, models, limits, config, position_margin_rad):
        from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
        self.models, self.limits, self.cfg = models, limits, config
        self.margin = position_margin_rad
        self.controllers = {s: DifferentialIKController(DifferentialIKControllerCfg(
            command_type='pose', use_relative_mode=False, ik_method='dls',
            ik_params={'lambda_val': config['lambda_val']}), num_envs=1, device='cpu') for s in models}

    def solve(self, side, current_arm_q, target_pose_w, base_pose_w=None, first_linearization=None):
        if side not in self.models:
            raise ValueError('side must be left or right')
        model = self.models[side]
        seed = np.asarray(current_arm_q, dtype=float)
        if seed.shape != (7,) or not np.isfinite(seed).all():
            raise ValueError('Current actual arm state must be finite and 7D')
        target = np.asarray(target_pose_w, dtype=float)
        pose_matrix(target)  # Reject malformed/non-unit quaternion commands.
        base = model.default_base_pose if base_pose_w is None else np.asarray(base_pose_w, dtype=float)
        target_b = model.to_base(target, base)
        q = seed.copy()
        lo, hi = self.limits[side][:, 0]+self.margin, self.limits[side][:, 1]-self.margin
        reason = None
        source = 'physx_link_origin' if first_linearization is not None else 'official_mjcf_chain'
        controller = self.controllers[side]
        controller.set_command(torch.tensor(target_b[None], dtype=torch.float64))
        iterations = 0
        if np.linalg.norm(target[:3]-base[:3]) > 1.5:
            reason = 'target_outside_conservative_arm_reach_bound'
        elif np.any(seed < lo) or np.any(seed > hi):
            reason = 'seed_outside_controller_position_bounds'
        else:
            for iteration in range(self.cfg['max_iterations']):
                actual, jac_w = model.evaluate(q, base)
                pe, re = pose_error(actual, target)
                if pe <= self.cfg['position_tolerance_m'] and re <= self.cfg['orientation_tolerance_rad']:
                    break
                if iteration == 0 and first_linearization is not None:
                    actual, jac_w = first_linearization
                actual_b = model.to_base(actual, base)
                jac_b = model.jacobian_to_base(jac_w, base)
                next_q = controller.compute(
                    torch.tensor(actual_b[None, :3], dtype=torch.float64),
                    torch.tensor(actual_b[None, 3:], dtype=torch.float64),
                    torch.tensor(jac_b[None], dtype=torch.float64),
                    torch.tensor(q[None], dtype=torch.float64))[0].numpy()
                delta = next_q-q
                if not np.isfinite(delta).all():
                    reason = 'nonfinite_dls_output'
                    break
                scale = max(1., np.max(np.abs(delta))/self.cfg['max_iteration_delta_rad'])
                delta /= scale
                old_cost = pe+.10*re
                accepted = False
                for backtrack in range(10):
                    candidate = np.clip(q+delta*(.5**backtrack), lo, hi)
                    candidate_pose, _ = model.evaluate(candidate, base)
                    cp, cr = pose_error(candidate_pose, target)
                    if cp+.10*cr < old_cost-1e-12:
                        q = candidate
                        accepted = True
                        break
                iterations = iteration+1
                if not accepted:
                    reason = 'dls_stalled_at_local_minimum_or_joint_bounds'
                    break
            else:
                reason = 'dls_iteration_budget_exhausted'
        predicted, _ = model.evaluate(q, base)
        pe, re = pose_error(predicted, target)
        success = pe <= self.cfg['position_tolerance_m'] and re <= self.cfg['orientation_tolerance_rad'] and reason is None
        return IKResult(side, 'isaaclab_pose_dls_lambda_0.04', success, q.tolist(), target.tolist(),
                        predicted.tolist(), pe, re, iterations, None if success else reason or 'tolerance_not_reached',
                        seed.tolist(), source)

    @staticmethod
    def physical_linearization(robot, palm_index, arm_indices, return_diagnostics=False):
        # HandsOn _cache_joint_targets/_end_effector_link_jacobian: fixed
        # articulations omit the root row. Return a clone; never rotate/mutate
        # the simulation Jacobian view in place.
        row = palm_index-int(bool(robot.is_fixed_base))
        jac = robot.root_physx_view.get_jacobians()[:, row, :, :][:, :, arm_indices]
        pose = robot.data.body_link_pose_w[0, palm_index].cpu().numpy().copy()
        com = robot.data.body_com_pose_w[0, palm_index, :3].cpu().numpy().copy()
        raw = jac[0].cpu().numpy().copy()
        # Sim 5.1's PhysX tensor Jacobian maps to the link COM velocity,
        # whereas the required palm TCP is the link origin. Shift the linear
        # part by omega x (p_link - p_com). Angular rows are unchanged.
        corrected = raw.copy()
        offset = pose[:3]-com
        corrected[:3] += np.cross(raw[3:].T, offset).T
        if return_diagnostics:
            return pose, corrected, {'raw_physx_jacobian_world': raw.tolist(),
                                     'palm_link_minus_com_world_m': offset.tolist(),
                                     'palm_com_position_world_m': com.tolist()}
        return pose, corrected
