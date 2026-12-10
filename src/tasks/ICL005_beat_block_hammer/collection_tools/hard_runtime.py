"""T05 adapter for the shared Hard contract, separate from visual reconstruction."""
from __future__ import annotations
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import hashlib
import copy
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]

def frame_aligned_states(samples):
    """Derive Cartesian deltas between actual consecutive RGB-frame states."""
    from scipy.spatial.transform import Rotation
    if not samples or [r['frame'] for r in samples] != list(range(len(samples))):
        raise ValueError('Hard state snapshots must cover every RGB frame exactly once')
    rows = copy.deepcopy(samples)
    previous = {}
    last_time = -1.0
    for row in rows:
        if not np.isfinite(row['time_s']) or row['time_s'] < last_time:
            raise ValueError('Hard capture timestamps must be finite and monotonic')
        last_time = row['time_s']
        if {r['arm'] for r in row['robots']} != {'left', 'right'} or len(row['robots']) != 2:
            raise ValueError('Hard capture must include both arms')
        for robot in row['robots']:
            pose = np.asarray(robot['ee_pose_world_xyz_wxyz'], dtype=float)
            joints = np.asarray(robot['positions'], dtype=float)
            if pose.shape != (7,) or joints.shape != (8,) or (not np.isfinite(pose).all()) or (not np.isfinite(joints).all()) or (not np.isclose(np.linalg.norm(pose[3:]), 1.0, atol=1e-05)):
                raise ValueError('Invalid Hard captured joint/Cartesian state')
            prior = previous.get(robot['arm'])
            xyz = np.zeros(3) if prior is None else pose[:3] - prior[:3]
            rotation = np.zeros(3) if prior is None else (Rotation.from_quat(np.roll(pose[3:], -1)) * Rotation.from_quat(np.roll(prior[3:], -1)).inv()).as_rotvec()
            robot['ee_delta_world_xyz_rotvec'] = dict(translation_m=xyz.tolist(), rotation_rad=rotation.tolist(), reference='previous captured RGB frame; first is zero')
            previous[robot['arm']] = pose
    return rows

def validate_expert_layout(layout):
    if layout.get('schema_version', '').startswith('t05_hard_first_frame'):
        raise ValueError('This is a static Hard first-frame reconstruction, not an executable T05 layout: scaled visual assets, unresolved strike target and disabled physics require a separate physical adapter. --hard uses the shared Hard appearance contract; supply an executable task scene with --layout-file.')
    required = {'task', 'seed', 'hammer', 'block', 'manipulation', 'randomization'}
    missing = required - layout.keys()
    if layout.get('task') != 'ICL005_beat_block_hammer' or missing:
        raise ValueError('Expected a high-level T05 expert layout; missing keys: ' + ', '.join(sorted(missing)))
    return layout

def hard_placement(layout, table):
    """Reserve the central/front arm workspace plus all task-object footprints.

    Distractors are visual only. Actual table bounds are verified again by the
    shared USD application; no object poses are moved to make clutter fit.
    """
    from .manipulation_geometry import hammer_collision_vertices
    from scipy.spatial.transform import Rotation
    center = np.asarray(table['default_pos'], dtype=float)
    size = np.asarray(table['scale'], dtype=float)
    if center.shape != (3,) or size.shape != (3,) or (not np.isfinite([center, size]).all()) or np.any(size <= 0):
        raise ValueError('Invalid native table configuration')
    if not np.allclose(table.get('default_ori', [1.0, 0.0, 0.0, 0.0]), [1.0, 0.0, 0.0, 0.0]):
        raise ValueError('T05 Hard requires the standard axis-aligned table')
    (low, high) = (center[:2] - size[:2] / 2, center[:2] + size[:2] / 2)
    tabletop = float(center[2] + size[2] / 2)
    if not np.isclose(tabletop, layout.get('table_z', 0.765), atol=0.001):
        raise ValueError('Task layout and native tabletop height differ')
    regions = [[-0.58, float(low[1]), 0.58, 0.2]]
    for name in ('hammer', 'block'):
        obj = layout[name]
        rotation = Rotation.from_quat(np.roll(obj['orientation_wxyz'], -1)).as_matrix() if 'orientation_wxyz' in obj else Rotation.from_euler('z', obj.get('yaw_deg', 0.0), degrees=True).as_matrix()
        if name == 'hammer':
            vertices = hammer_collision_vertices()
        else:
            from itertools import product
            vertices = np.array(list(product(*[(-v / 2, v / 2) for v in obj['extents_m']])))
        xy = (vertices @ rotation.T)[:, :2] + obj['initial_xy']
        regions.append([*xy.min(0) - 0.08, *xy.max(0) + 0.08])
    if 'place_xy' in layout['manipulation']:
        xy = np.asarray(layout['manipulation']['place_xy'])
        regions.append([*xy - 0.24, *xy + 0.24])
    return dict(table_bounds_xy=[*low, *high], tabletop_z=tabletop, protected_regions=regions)

def save_hard_schedule(output, batch_seed):
    from core.common.hard_lighting import build_hard_lighting_schedule
    plan = build_hard_lighting_schedule(batch_seed)
    path = Path(output) / 'hard_batch_plan.json'
    if path.exists():
        if _public_loads(path.read_text()) != plan:
            raise ValueError('Frozen Hard batch plan differs from requested batch seed/policy')
    else:
        with path.open('x') as stream:
            json.dump(plan, stream, indent=2)
            stream.write('\n')
    return plan

def validate_hard_artifacts(output, result):
    """An applied scene must match its frozen slot before any success is reported."""
    from core.common.hard_scene import POLICY_VERSION
    from core.common.hard_lighting import hard_lighting_assignment
    output = Path(output)
    for name in ('hard_scene.json', 'hard_scene_overrides.usda', 'distractor_catalog.json', 'hard_batch_plan.json'):
        if not (output / name).is_file() or (output / name).stat().st_size == 0:
            raise ValueError('Missing Hard artifact: ' + name)
    plan = _public_loads((output / 'hard_scene.json').read_text())
    from .hard_visuals import MIN_COVERAGE
    if not 9 <= len(plan.get('distractors', [])) <= 11:
        raise ValueError('Hard requires 9–11 distractors')
    if plan.get('visual_layout', {}).get('projected_bbox_union_fraction', 0) < MIN_COVERAGE:
        raise ValueError('Hard clutter projected coverage is too sparse')
    expected = hard_lighting_assignment(result['episode_index'], result['batch_seed'])
    if plan.get('status') != 'applied' or plan.get('split') != 'hard' or plan.get('policy_version') != POLICY_VERSION or (plan.get('seed') != result['seed']) or (plan.get('lighting_generalization') != expected):
        raise ValueError('Applied Hard scene does not match requested seed/slot/policy')
    if hashlib.sha256((output / 'hard_scene_overrides.usda').read_bytes()).hexdigest() != plan.get('overrides_sha256'):
        raise ValueError('Hard USD override hash mismatch')
    if hashlib.sha256((output / 'distractor_catalog.json').read_bytes()).hexdigest() != plan.get('catalog', {}).get('sha256'):
        raise ValueError('Hard distractor catalog hash mismatch')
    texture = plan['table'].get('texture_file')
    if texture:
        path = output / texture
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != plan.get('applied_table', {}).get('texture_sha256'):
            raise ValueError('Hard table texture missing or hash mismatch')
    if plan.get('config', {}).get('clutter_pool_sha256'):
        from dataclasses import asdict
        from core.common.clutter_selection import clutter_config_for_episode
        config = clutter_config_for_episode(output / 'hard_clutter_pool.json', result['episode_index'], catalog_path=_public_path('${ROBODOJO_CLUTTER_CATALOG}'))
        expected_config = _public_loads(json.dumps(asdict(config)))
        actual_config = dict(plan['config'])
        for value in (expected_config, actual_config):
            value['catalog_path'] = str(Path(value['catalog_path']).resolve())
        if expected_config != actual_config:
            raise ValueError('Applied Hard clutter config differs from frozen task pool')
    if result.get('success'):
        audit = result.get('hard_motion_audit', {})
        if not audit.get('checked_paths') or audit.get('minimum_clearance_m') is None or (not np.isfinite(audit['minimum_clearance_m'])) or (audit['minimum_clearance_m'] < 0.04):
            raise ValueError('Hard success requires full arm path clearance evidence')
        lights = plan.get('lighting', [])
        color = expected['color_rgb'] if expected['enabled'] else [1.0, 1.0, 1.0]
        if plan.get('lighting_profile') != 'icl053_dome1000_preserve_room_v3' or len(lights) != 1 or lights[0].get('actual_intensity') != 1000.0 or (lights[0].get('actual_exposure_ev') != 0.0) or (not np.allclose(lights[0].get('actual_color_rgb', []), color)):
            raise ValueError('Hard dome lighting readback does not match the shared profile')
    save_hard_schedule(output, result['batch_seed'])
    return dict(passed=True, policy_version=POLICY_VERSION, episode_index=result['episode_index'], batch_seed=result['batch_seed'], lighting_color=expected['color_name'], table_style=plan['table']['style'], distractor_count=len(plan['distractors']))

def validate_hard_state_alignment(output, frame_count):
    """Require the three state tables to share the RGB/depth frame index/time."""
    import pyarrow.parquet as pq
    output = Path(output)
    frames = [_public_loads(line) for line in (output / 'video_frames.jsonl').read_text().splitlines()]
    if len(frames) != frame_count or [r['frame'] for r in frames] != list(range(frame_count)):
        raise ValueError('Hard video frame index is incomplete')
    timestamps = np.asarray([r['time_s'] for r in frames])
    for name in ('joint.parquet', 'ee_pose.parquet', 'ee_delta.parquet'):
        table = pq.read_table(output / name, columns=['frame_idx', 'timestamp']).to_pydict()
        if table['frame_idx'] != list(range(frame_count)) or not np.allclose(table['timestamp'], timestamps, atol=1e-09, rtol=0):
            raise ValueError('Hard state/RGB frame mismatch: ' + name)
    return dict(passed=True, frames=frame_count, reference='video_frames.jsonl', initial_state='captured at step 0', deltas='between consecutive captured states')
