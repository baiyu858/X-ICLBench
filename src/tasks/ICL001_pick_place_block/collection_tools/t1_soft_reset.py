"""Reset a fixed T1 inventory without touching the USD stage or cameras."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from copy import deepcopy
import json
import math
import time
POSE_KEYS = ('default_pos', 'default_ori', 'xlim', 'ylim', 'zlim')

def _objects(layout):
    result = {}
    for (category, instances) in layout.get('Rigid', {}).items():
        for item in instances:
            label = item.get('label')
            if not label or label in result:
                raise ValueError(f'T1 soft reset requires unique object labels: {label!r}')
            result[label] = (category, item)
    return result

def validate_pose_only_layout(previous, incoming):
    """Reject any asset/fixture change before mutating the live environment."""
    (old, new) = (_objects(previous), _objects(incoming))
    if old.keys() != new.keys():
        raise ValueError('T1 soft reset cannot add or remove objects')
    for (label, (category, item)) in new.items():
        (old_category, old_item) = old[label]
        old_spec = {k: v for (k, v) in old_item.items() if k not in POSE_KEYS}
        new_spec = {k: v for (k, v) in item.items() if k not in POSE_KEYS}
        if category != old_category or old_spec != new_spec:
            raise ValueError(f'T1 soft reset cannot change asset/physics/appearance: {label}')
        for (key, size) in (('default_pos', 3), ('default_ori', 4)):
            values = item.get(key, ())
            if len(values) != size or not all((math.isfinite(float(x)) for x in values)):
                raise ValueError(f'Invalid {key} for {label}')
        if sum((float(x) ** 2 for x in item['default_ori'])) < 1e-12:
            raise ValueError(f'Zero quaternion for {label}')
    if {k: v for (k, v) in previous.items() if k != 'Rigid'} != {k: v for (k, v) in incoming.items() if k != 'Rigid'}:
        raise ValueError('T1 soft reset cannot change fixtures or scene composition')

def reset_fixed_layout(task_env, layout, *, seed, runtime_rigid):
    """Keep physics/render handles, teleport existing bodies and clear state."""
    from core.common.official_environment import complete_native_fixture_layout
    from scene_helpers.pick_place_t12_scene import adapt_layout
    started = time.monotonic()
    manager = task_env.scene_manager
    layout_manager = manager.layout_manager
    incoming = complete_native_fixture_layout(adapt_layout(layout), layout_manager.scene_config)
    validate_pose_only_layout(task_env._t1_source_layout, incoming)
    current = manager.config['env0']
    (old_objects, new_objects) = (_objects(current), _objects(incoming))
    if old_objects.keys() != new_objects.keys():
        raise RuntimeError('Live T1 inventory differs from the fixed layout')
    capture = task_env.capture_manager
    identities = (id(task_env.sim), id(task_env.camera_manager), id(capture), tuple((id(x) for x in capture.tiled_cameras)))
    task_env.update_seed([seed])
    task_env.robot_manager.reset()
    seen = set()
    for robot in task_env.robot_manager.robot_key:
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
    records = {item.get('label'): item for item in layout_manager.get_layout_records(0, 'Rigid')}
    for (label, (_, source)) in new_objects.items():
        (_, item) = old_objects[label]
        obj = runtime_rigid(manager, item)
        for target in (item, records[label], obj.instance_config):
            for key in POSE_KEYS:
                if key in source:
                    target[key] = deepcopy(source[key])
        obj.default_pos = list(source['default_pos'])
        obj.default_ori = list(source['default_ori'])
        obj.set_local_pose(translation=obj.default_pos, orientation=obj.default_ori)
        obj._apply_default_velocities()
    layout_manager.set_saved_layout(0, incoming)
    task_env._t1_source_layout = deepcopy(incoming)
    task_env.reward_manager.reset()
    task_env.success = [True] * task_env.num_envs
    task_env.end_flag = [False] * task_env.num_envs
    sim = task_env.sim
    for name in ('episode_length_buf', 'reset_buf', 'reset_terminated', 'reset_time_outs'):
        buffer = getattr(sim, name, None)
        if hasattr(buffer, 'zero_'):
            buffer.zero_()
    assert identities == (id(task_env.sim), id(task_env.camera_manager), id(capture), tuple((id(x) for x in capture.tiled_cameras)))
    report = {'mode': 'pose_only', 'objects': sorted(new_objects), 'scene_rebuilt': False, 'cameras_rebuilt': False, 'seconds': time.monotonic() - started}
    task_env._t1_soft_reset_report = report
    print('[T1 SOFT RESET] ' + json.dumps(report), flush=True)
    return current
