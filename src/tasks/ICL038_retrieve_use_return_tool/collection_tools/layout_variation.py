"""Deterministic clean layouts and reflected policy poses; native physics stays world-frame."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import numpy as np
from scipy.spatial.transform import Rotation
PLAN = None
CABINET_XY_RANGE_M = np.array([0.02, 0.025])
BOARD_XY_RANGE_M = np.array([0.02, 0.025])
ERASER_XY_RANGE_M = np.array([0.01, 0.01])
S = np.diag([-1.0, 1.0, 1.0])
LINK_REFLECTION = np.diag([1.0, -1.0, 1.0])
TOOL_REFLECTION = np.diag([-1.0, 1.0, 1.0])

def configure(seed, variant='nominal', jitter=False):
    global PLAN
    rng = np.random.default_rng(int(seed))
    PLAN = dict(version=2, seed=int(seed), variant=variant, mirrored=variant == 'cabinet_right', cabinet_delta_xy_m=rng.uniform(-CABINET_XY_RANGE_M, CABINET_XY_RANGE_M).tolist() if jitter else [0.0, 0.0], board_delta_xy_m=rng.uniform(-BOARD_XY_RANGE_M, BOARD_XY_RANGE_M).tolist() if jitter else [0.0, 0.0], eraser_delta_xy_m=rng.uniform(-ERASER_XY_RANGE_M, ERASER_XY_RANGE_M).tolist() if jitter else [0.0, 0.0], variation_ranges_m=dict(cabinet_xy=CABINET_XY_RANGE_M.tolist(), board_xy=BOARD_XY_RANGE_M.tolist(), eraser_xy=ERASER_XY_RANGE_M.tolist()), jitter_enabled=bool(jitter), policy='v163 sequence; swap physical arm roles for mirrored layouts')
    return PLAN

def plan():
    return PLAN or dict(variant='nominal', mirrored=False, cabinet_delta_xy_m=[0.0, 0.0], board_delta_xy_m=[0.0, 0.0], eraser_delta_xy_m=[0.0, 0.0], jitter_enabled=False)

def point(value):
    return S @ np.asarray(value) if plan()['mirrored'] else np.asarray(value).copy()

class ArmView:

    def __init__(self, arm):
        object.__setattr__(self, 'arm_object', arm)

    def __getattr__(self, name):
        if name == 'kine':
            return KineView(self.arm_object.kine)
        return getattr(self.arm_object, name)

    def __setattr__(self, name, value):
        setattr(self.arm_object, name, value)

    def pose(self):
        (p, r) = self.arm_object.pose()
        return (S @ p, S @ r @ LINK_REFLECTION)

class KineView:

    def __init__(self, kine):
        self.actual = kine

    @property
    def base(self):
        m = self.actual.base.copy()
        m[:3, 3] = S @ m[:3, 3]
        m[:3, :3] = S @ m[:3, :3] @ LINK_REFLECTION
        return m

    def fk(self, q):
        m = self.actual.fk(q).copy()
        m[:3, 3] = S @ m[:3, 3]
        m[:3, :3] = S @ m[:3, :3] @ LINK_REFLECTION
        return m

    def __getattr__(self, name):
        return getattr(self.actual, name)

class BackendView:

    def __init__(self, policy):
        self.policy = policy

    def __getattr__(self, name):
        return getattr(self.policy.episode.motion.backend, name)

    def plan_pose(self, index, current, p, r, phase, carried=None):
        e = self.policy.episode
        return e.motion.backend.plan_pose(self.policy.index(index), current, S @ p, S @ r @ LINK_REFLECTION, phase, carried)

    def plan_joints(self, index, current, goal, phase):
        return self.policy.episode.motion.backend.plan_joints(self.policy.index(index), current, goal, phase)

class MotionView:

    def __init__(self, policy):
        self.policy = policy
        self.backend = BackendView(policy)

    @property
    def origin(self):
        return self.policy.episode.motion.origin[::-1]

    def __getattr__(self, name):
        return getattr(self.policy.episode.motion, name)

    def joints(self, index):
        return self.policy.episode.motion.joints(self.policy.index(index))

    def plan_pose(self, index, p, r, phase, carried=None):
        return self.policy.episode.motion.plan_pose(self.policy.index(index), S @ p, S @ r @ LINK_REFLECTION, phase, carried)

    def execute_pose(self, index, p, r, phase, path):
        return self.policy.episode.motion.execute_pose(self.policy.index(index), S @ p, S @ r @ LINK_REFLECTION, phase, path)

    def check_route(self, index, path, phase):
        return self.policy.episode.motion.check_route(self.policy.index(index), path, phase)

    def follow(self, index, path, phase):
        return self.policy.episode.motion.follow(self.policy.index(index), path, phase)

    def move_joints(self, index, goal, phase):
        return self.policy.episode.motion.move_joints(self.policy.index(index), goal, phase)

class InkView:

    def __init__(self, ink):
        self.actual = ink

    @property
    def segments(self):
        return self.actual.segments * np.array([-1.0, 1.0])

    def __getattr__(self, name):
        return getattr(self.actual, name)

class Policy:

    def __init__(self, episode):
        self.episode = episode
        self.mirrored = bool(episode.layout.get('layout_variation', {}).get('mirrored'))
        self.arms = [ArmView(a) for a in episode.arms[::-1]] if self.mirrored else episode.arms
        self.motion = MotionView(self) if self.mirrored else episode.motion
        self.ink = InkView(episode.ink) if self.mirrored else episode.ink
        self.layout = copy.deepcopy(episode.layout)
        if self.mirrored:
            for key in ('expert_cabinet_xy_m', 'board_center_xy', 'cabinet_position_m', 'eraser_initial_position_m', 'drawer_handle_closed_m'):
                if key in self.layout:
                    self.layout[key][0] *= -1

    def index(self, index):
        return 1 - index if self.mirrored else index

    def eraser_transform(self):
        (p, r) = self.episode.eraser_transform()
        return (S @ p, S @ r @ TOOL_REFLECTION) if self.mirrored else (p, r)

    def pose(self):
        (p, r) = self.eraser_transform()
        return (p, np.roll(Rotation.from_matrix(r).as_quat(), 1))

    def to_world_pose(self, p, r):
        return (S @ p, S @ r @ LINK_REFLECTION) if self.mirrored else (p, r)

    def local_held_offset(self):
        p = self.episode.held[0]
        return LINK_REFLECTION @ p if self.mirrored else p
