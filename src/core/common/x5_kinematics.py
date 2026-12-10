"""CPU X5 FK/IK from the same URDF as the runtime robot; no CUDA planner."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

def solve_servo_increment(kine, position, rotation, relative, translation, target_rotation, seed, world_reflection, tool_reflection, max_joint_step=0.08):
    """Backtrack an object-space correction until IK preserves joint continuity.

    Recompute the lever-arm translation for each reduced rotation, so the held
    tube's tip follows the reduced correction rather than a clipped joint path.
    """
    delta = Rotation.from_matrix(target_rotation @ rotation.T).as_rotvec()
    last_error = None
    for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
        trial_rotation = Rotation.from_rotvec(delta * scale).as_matrix() @ rotation
        trial_position = position + translation * scale + rotation @ relative - trial_rotation @ relative
        try:
            q = kine.solve(world_reflection @ trial_position, world_reflection @ trial_rotation @ tool_reflection, seed, max_joint_step=max_joint_step)
        except RuntimeError as exc:
            last_error = str(exc)
            continue
        step = float(np.max(np.abs(q - seed)))
        if np.isfinite(q).all() and step <= max_joint_step:
            return (q, scale)
        last_error = f'joint delta {step:.6f} rad exceeds {max_joint_step:.6f}'
    raise RuntimeError(f'No continuous X5 servo increment after backtracking: {last_error}')

class X5Kinematics:

    def __init__(self, urdf, base_xyz, base_wxyz):
        joints = {j.attrib['name']: j for j in ET.parse(urdf).getroot().findall('joint')}
        self.origins = []
        self.axes = []
        self.bounds = []
        for i in range(1, 7):
            j = joints[f'joint{i}']
            o = j.find('origin')
            t = np.eye(4)
            t[:3, 3] = np.fromstring(o.attrib['xyz'], sep=' ')
            t[:3, :3] = Rotation.from_euler('xyz', np.fromstring(o.attrib['rpy'], sep=' ')).as_matrix()
            self.origins.append(t)
            self.axes.append(np.fromstring(j.find('axis').attrib['xyz'], sep=' '))
            limit = j.find('limit')
            self.bounds.append((max(-2 * np.pi, float(limit.attrib['lower'])), min(2 * np.pi, float(limit.attrib['upper']))))
        self.base = np.eye(4)
        self.base[:3, 3] = base_xyz
        (w, x, y, z) = base_wxyz
        self.base[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix()

    def fk(self, q):
        t = self.base.copy()
        for (o, axis, angle) in zip(self.origins, self.axes, q):
            r = np.eye(4)
            r[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
            t = t @ o @ r
        return t

    def nearest_equivalent(self, q, seed):
        """Choose each 2pi-equivalent angle nearest the seed within joint limits."""
        q = np.asarray(q, float).copy()
        for (i, (lower, upper)) in enumerate(self.bounds):
            first = int(np.ceil((lower - q[i]) / (2 * np.pi)))
            last = int(np.floor((upper - q[i]) / (2 * np.pi)))
            if first <= last:
                turns = int(np.clip(np.rint((seed[i] - q[i]) / (2 * np.pi)), first, last))
                q[i] += turns * 2 * np.pi
        return q

    def solve(self, position, rotation, seed, max_joint_step=None):
        seed = np.asarray(seed, float)

        def residual(q):
            t = self.fk(q)
            return np.r_[t[:3, 3] - position, 0.15 * Rotation.from_matrix(rotation @ t[:3, :3].T).as_rotvec()]
        rng = np.random.default_rng(0)
        seeds = [seed] + [seed + rng.normal(0, max_joint_step / 3, 6) for _ in range(2)] if max_joint_step is not None else [seed] + [rng.uniform(-2.5, 2.5, 6) for _ in range(12)]
        bounds = np.array(self.bounds).T
        if max_joint_step is not None:
            bounds[0] = np.maximum(bounds[0], seed - max_joint_step)
            bounds[1] = np.minimum(bounds[1], seed + max_joint_step)

        def objective(q):
            value = residual(q)
            return np.r_[value, 1e-05 * (q - seed)] if max_joint_step is not None else value
        best = None
        acceptable = []
        for start in seeds:
            result = least_squares(objective, np.clip(start, bounds[0] + 1e-06, bounds[1] - 1e-06), bounds=bounds, max_nfev=150, ftol=1e-10, xtol=1e-10, gtol=1e-10)
            error = float(np.linalg.norm(residual(result.x)))
            q = self.nearest_equivalent(result.x, seed)
            if best is None or error < best[0]:
                best = (error, q)
            step = float(np.max(np.abs(q - seed)))
            if error < 0.0005 and (max_joint_step is None or step <= max_joint_step):
                if start is seeds[0]:
                    return q
                acceptable.append((float(np.linalg.norm(q - seed)), q))
        if acceptable:
            return min(acceptable, key=lambda item: item[0])[1]
        if max_joint_step is not None:
            raise RuntimeError(f'No continuous X5 IK within {max_joint_step} rad; residual={best[0]:.6f}')
        raise RuntimeError(f'X5 IK failed at {np.asarray(position).tolist()}, residual={best[0]:.6f}')

def cartesian_joint_path(kine, position, rotation, target_position, target_rotation, seed, seconds=1.0, position_step=0.003, angle_step=0.025, max_joint_step=0.08):
    """Pre-solve a continuous path; subdivide before issuing any joint targets."""
    from scipy.spatial.transform import Slerp
    position = np.asarray(position, float)
    target_position = np.asarray(target_position, float)
    angle = float(np.linalg.norm(Rotation.from_matrix(target_rotation @ rotation.T).as_rotvec()))
    count = max(1, int(np.ceil(seconds * 60)), int(np.ceil(1.5 * np.linalg.norm(target_position - position) / position_step)), int(np.ceil(1.5 * angle / angle_step)))
    slerp = Slerp([0, 1], Rotation.from_matrix([rotation, target_rotation]))
    path = []
    q = np.asarray(seed, float).copy()
    previous = 0.0

    def advance(start, end, current, depth=0):
        p = position + (target_position - position) * end
        r = slerp(end).as_matrix()
        try:
            candidate = kine.solve(p, r, current, max_joint_step=max_joint_step)
            if not np.isfinite(candidate).all() or np.max(np.abs(candidate - current)) > max_joint_step + 1e-10:
                raise RuntimeError('IK joint increment violates continuity gate')
        except RuntimeError:
            if depth >= 8:
                raise RuntimeError('No continuous X5 Cartesian path after subdivision')
            middle = (start + end) / 2
            current = advance(start, middle, current, depth + 1)
            return advance(middle, end, current, depth + 1)
        path.append(candidate)
        return candidate
    for index in range(count):
        progress = (index + 1) / count
        progress = progress * progress * (3 - 2 * progress)
        q = advance(previous, progress, q)
        previous = progress
    return path

def retreat_clearance_height(position, rotation, tube_states, tube_length=0.15):
    """Lift the open fingers above the measured tubes rather than blindly 14 cm.

    This link6-frame envelope supplies an initial estimate. The runtime uses
    actual USD collision bounds to refine the lift and verifies clearance
    again before moving horizontally.
    """
    import itertools
    envelope = np.array(list(itertools.product((0.04, 0.21), (-0.09, 0.09), (-0.035, 0.035))))
    bottom = float(np.min((envelope @ rotation.T + position)[:, 2]))
    highest = max((float(state['tip'][2]) + tube_length * max(0.0, float(state['axis'][2])) + 0.011 for state in tube_states))
    return max(0.06, highest + 0.012 - bottom)
