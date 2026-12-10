"""Between-episode state reset preserving native cameras and Replicator handles."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from copy import deepcopy
from types import SimpleNamespace
import math
import numpy as np
POSE_KEYS = ('default_pos', 'default_ori', 'xlim', 'ylim', 'zlim')

def validate_layout(previous, incoming):
    if {k: v for (k, v) in previous.items() if k != 'Articulation'} != {k: v for (k, v) in incoming.items() if k != 'Articulation'}:
        raise ValueError('Replay reset cannot change fixtures')
    old = {i['label']: i for i in previous['Articulation']['SpringButton']}
    new = {i['label']: i for i in incoming['Articulation']['SpringButton']}
    if len(new) != 4 or old.keys() != new.keys():
        raise ValueError('Replay reset requires the same four buttons')
    for (label, item) in new.items():
        if {k: v for (k, v) in item.items() if k not in POSE_KEYS} != {k: v for (k, v) in old[label].items() if k not in POSE_KEYS}:
            raise ValueError(f'Replay reset cannot change button assets/physics: {label}')
        for (key, size) in (('default_pos', 3), ('default_ori', 4)):
            if len(item[key]) != size or not all((math.isfinite(float(x)) for x in item[key])):
                raise ValueError(f'Invalid {label} {key}')

def reset_layout(episode, incoming):
    import torch
    validate_layout(episode.layout, incoming)
    env = episode.native_env
    identity = (id(env.sim), id(env.camera_manager), id(env.capture_manager), id(episode.stage))
    manager = env.scene_manager.layout_manager
    records = {i['label']: i for i in manager.get_layout_records(0, 'Articulation')}
    current = {i['label']: i for i in env.scene_manager.config['env0']['Articulation']['SpringButton']}
    objects = {}
    for item in incoming['Articulation']['SpringButton']:
        label = item['label']
        name = manager.get_instance_name(env_idx=0, label=label)
        obj = manager.get_scene_object(env_idx=0, inst_name=name)
        if obj is None or label not in records or label not in current:
            raise RuntimeError(f'Missing live button {label}')
        objects[label] = obj
    env.update_seed([episode.args.seed])
    env.robot_manager.reset()
    seen = set()
    for robot in env.robot_manager.robot_key:
        if id(robot) in seen:
            continue
        seen.add(id(robot))
        q = robot.data.default_joint_pos.clone()
        v = robot.data.default_joint_vel.clone()
        v.zero_()
        robot.write_joint_state_to_sim(q, v)
        robot.set_joint_position_target(q)
        robot.set_joint_velocity_target(v)
        robot.reset()
    for item in incoming['Articulation']['SpringButton']:
        label = item['label']
        obj = objects[label]
        for record in (records[label], current[label], obj.instance_config):
            for key in POSE_KEYS:
                if key in item:
                    record[key] = deepcopy(item[key])
        obj.default_pos = list(item['default_pos'])
        obj.default_ori = list(item['default_ori'])
        obj.set_local_pose(translation=obj.default_pos, orientation=obj.default_ori)
        obj.set_current_joint_positions(obj.initial_joint_positions)
        obj.set_joint_velocities(torch.zeros(len(obj.dof_names), dtype=torch.float32))
        obj.reset_drive_targets()
        obj._apply_default_velocities()
    saved = deepcopy(env.scene_manager.config['env0'])
    saved['Articulation'] = deepcopy(incoming['Articulation'])
    manager.set_saved_layout(0, saved)
    env.success = [True] * env.num_envs
    env.end_flag = [False] * env.num_envs
    for name in ('episode_length_buf', 'reset_buf', 'reset_terminated', 'reset_time_outs'):
        value = getattr(env.sim, name, None)
        if hasattr(value, 'zero_'):
            value.zero_()
    for _ in range(80):
        env.sim_step(render=False)
    env.reward_manager.reset()
    if identity != (id(env.sim), id(env.camera_manager), id(env.capture_manager), id(episode.stage)):
        raise RuntimeError('Between-episode reset replaced a camera or physics handle')
    episode.layout = deepcopy(incoming)
    return dict(mode='between_episode_state_reset', scene_rebuilt=False, cameras_rebuilt=False)

def recorder_type():
    from core.common.tiled_video_capture import RGBVideoRecorder

    class Recorder(RGBVideoRecorder):

        def _setup_third_person_cameras(self):
            cached = getattr(self._task_env, '_t20_third_person_owner', None)
            if cached is None:
                super()._setup_third_person_cameras()
                self._task_env._t20_third_person_owner = SimpleNamespace(_third_person=self._third_person)
            else:
                self._third_person = cached._third_person
            self._keep_camera_products = True

        def _cleanup_third_person(self):
            if not getattr(self, '_keep_camera_products', False):
                super()._cleanup_third_person()
    return Recorder

def close_cameras(env):
    owner = getattr(env, '_t20_third_person_owner', None)
    if owner is not None:
        from core.common.tiled_video_capture import RGBVideoRecorder
        RGBVideoRecorder._cleanup_third_person(owner)
        env._t20_third_person_owner = None
