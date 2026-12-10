"""Fixed-inventory T32 resets; keep the USD stage and camera products alive."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from copy import deepcopy
import math
import time
POSE_KEYS = ('default_pos', 'default_ori', 'xlim', 'ylim', 'zlim')

def _objects(layout):
    objects = {}
    for (category, items) in layout.get('Rigid', {}).items():
        for item in items:
            label = item.get('label')
            if not label or label in objects:
                raise ValueError('T32 reset requires unique object labels')
            objects[label] = (category, item)
    return objects

def validate_layout(previous, incoming):
    (old, new) = (_objects(previous), _objects(incoming))
    if len(new) != 5 or old.keys() != new.keys():
        raise ValueError('T32 pose-only reset requires the same five blocks')
    if {k: v for (k, v) in previous.items() if k != 'Rigid'} != {k: v for (k, v) in incoming.items() if k != 'Rigid'}:
        raise ValueError('T32 reset cannot change fixtures')
    for (label, (category, item)) in new.items():
        (old_category, old_item) = old[label]
        if category != old_category or {k: v for (k, v) in item.items() if k not in POSE_KEYS} != {k: v for (k, v) in old_item.items() if k not in POSE_KEYS}:
            raise ValueError(f'T32 reset cannot change asset/scale/physics/material: {label}')
        for (key, size) in (('default_pos', 3), ('default_ori', 4)):
            values = item.get(key, ())
            if len(values) != size or not all((math.isfinite(float(v)) for v in values)):
                raise ValueError(f'Invalid {key}: {label}')
        if sum((float(v) ** 2 for v in item['default_ori'])) < 1e-12:
            raise ValueError(f'Zero quaternion: {label}')

def runtime_ids(env):
    capture = env.capture_manager
    return (id(env.sim), id(env.scene_manager.stage), id(env.camera_manager), id(capture), tuple((id(x) for x in capture.tiled_cameras)))

def reset_layout(env, previous, incoming, objects, seed):
    """Reset physics state in place, without env.reset()/stage reconstruction."""
    started = time.monotonic()
    validate_layout(previous, incoming)
    identity = runtime_ids(env)
    manager = env.scene_manager
    targets = _objects(incoming)
    current = _objects(manager.config['env0'])
    records = {x.get('label'): x for x in manager.layout_manager.get_layout_records(0, 'Rigid')}
    for label in targets:
        if label not in objects or label not in current or label not in records:
            raise RuntimeError(f'Live T32 inventory incomplete: {label}')
    env.update_seed([seed])
    env.robot_manager.reset()
    seen = set()
    for robot in env.robot_manager.robot_key:
        if id(robot) in seen:
            continue
        seen.add(id(robot))
        positions = robot.data.default_joint_pos.clone()
        velocities = robot.data.default_joint_vel.clone()
        velocities.zero_()
        robot.write_joint_state_to_sim(positions, velocities)
        robot.set_joint_position_target(positions)
        robot.set_joint_velocity_target(velocities)
        robot.reset()
    for (label, (_, source)) in targets.items():
        obj = objects[label]
        for target in (current[label][1], records[label], obj.instance_config):
            for key in POSE_KEYS:
                if key in source:
                    target[key] = deepcopy(source[key])
        obj.default_pos = list(source['default_pos'])
        obj.default_ori = list(source['default_ori'])
        obj.set_local_pose(translation=obj.default_pos, orientation=obj.default_ori)
        obj._apply_default_velocities()
    saved = deepcopy(manager.config['env0'])
    saved['Rigid'] = deepcopy(incoming['Rigid'])
    manager.layout_manager.set_saved_layout(0, saved)
    env.reward_manager.reset()
    env.success = [True] * env.num_envs
    env.end_flag = [False] * env.num_envs
    for name in ('episode_length_buf', 'reset_buf', 'reset_terminated', 'reset_time_outs'):
        buffer = getattr(env.sim, name, None)
        if hasattr(buffer, 'zero_'):
            buffer.zero_()
    if runtime_ids(env) != identity:
        raise RuntimeError('T32 reset replaced a scene/camera/physics handle')
    return {'mode': 'pose_only', 'scene_rebuilt': False, 'cameras_rebuilt': False, 'objects': sorted(targets), 'seconds': time.monotonic() - started}

class T32Session:
    """One app, environment and native planner for an entire batch."""

    def __init__(self):
        self.app = self.env = self.cfg = self.visuals = self.episode = None
        self.layout = None
        self.broken = False

    def close(self):
        try:
            if self.env is not None:
                close_persistent_cameras(self.env)
                self.env.close()
        finally:
            if self.app is not None:
                self.app.close(wait_for_replicator=False)
            self.app = self.env = self.episode = None

def close_persistent_cameras(env):
    owner = getattr(env, '_t32_third_person_owner', None)
    if owner is not None:
        from core.common.tiled_video_capture import RGBVideoRecorder
        RGBVideoRecorder._cleanup_third_person(owner)
        env._t32_third_person_owner = None

def recorder_type():
    from core.common.tiled_video_capture import RGBVideoRecorder

    class T32VideoRecorder(RGBVideoRecorder):

        def _setup_third_person_cameras(self):
            cached = getattr(self._task_env, '_t32_third_person_owner', None)
            if cached is not None:
                self._third_person = cached._third_person
            else:
                super()._setup_third_person_cameras()
                from types import SimpleNamespace
                self._task_env._t32_third_person_owner = SimpleNamespace(_third_person=self._third_person)
            self._keep_camera_products = True

        def _cleanup_third_person(self):
            if not getattr(self, '_keep_camera_products', False):
                super()._cleanup_third_person()
    return T32VideoRecorder
