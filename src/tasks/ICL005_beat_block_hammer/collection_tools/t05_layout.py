"""Deterministic T05 layout generation and official RoboDojo conversion."""
from __future__ import annotations
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import random
from pathlib import Path
from .t05_assets import HAMMER_EXTENTS_M, HAMMER_VARIANT_DIR, HAMMER_SCALE
ROOT = Path(__file__).resolve().parents[1]
TABLE_Z = 0.765
BLOCK_COLOR_RGB = (0.035, 0.26, 0.015)

def head_cradle_layout(seed, *, route_screen):
    """Support the original hammer on its head edge and handle butt."""
    import hashlib
    import json
    import numpy as np
    from scipy.spatial.transform import Rotation
    from scipy.optimize import brentq
    design = ROOT / 'assets/variants/hammer_head_u_cradle'
    report = _public_loads((design / 'validation.json').read_text())
    hammer_asset = HAMMER_VARIANT_DIR / 'object.usdz'
    from .strike_contract import verify_face_asset
    verify_face_asset()
    layout = copy.deepcopy(report['layouts'][0])
    layout['hammer']['extents_m'] = list(HAMMER_EXTENTS_M)
    layout['hammer']['scale_from_original'] = HAMMER_SCALE
    layout['seed'] = seed
    rng = random.Random(seed)
    offset = [rng.uniform(0.025, 0.055), rng.uniform(0.055, 0.085)]
    for name in ('hammer', 'block'):
        layout[name]['initial_xy'] = [v + d for (v, d) in zip(layout[name]['initial_xy'], offset)]
    base_rotation = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])
    from .manipulation_geometry import hammer_collision_vertices, GRASP_LOCAL_M
    local_vertices = hammer_collision_vertices()
    head = local_vertices[:, 1] > 0.025
    butt = local_vertices[:, 1] < -0.06

    def rotation_at(angle):
        return Rotation.from_euler('x', angle, degrees=True).as_matrix() @ base_rotation

    def support_gap(angle):
        z = (local_vertices @ rotation_at(angle).T)[:, 2]
        return float(z[head].min() - z[butt].min())
    inclination = float(brentq(support_gap, 0.0, 45.0))
    hammer_rotation = rotation_at(inclination)
    minimum_z = float((local_vertices @ hammer_rotation.T)[:, 2].min())
    layout['hammer']['initial_z'] = TABLE_Z - minimum_z
    layout['hammer']['orientation_wxyz'] = np.roll(Rotation.from_matrix(hammer_rotation).as_quat(), 1).tolist()
    layout.pop('rack', None)
    layout['manipulation'].update(grasp_style='top', grip_angle_deg=0.0, lift_height_m=0.2, grasp_local_m=GRASP_LOCAL_M.tolist(), place_xy=[0.4, -0.1], place_yaw_deg=0.0, place_yaw_offset_deg=-30.0, place_orientation_wxyz=list(layout['hammer']['orientation_wxyz']))
    layout['manipulation'].update(mode='head_cradle', policy='original hammer head edge and handle butt rest directly on table; top-pinch handle, lift and rotate before striking')
    support_z = (local_vertices @ hammer_rotation.T)[:, 2] + layout['hammer']['initial_z']
    layout['randomization'] = dict(version=8, translation_m=offset, placement_policy='preserve supported inclination; rotate table yaw -30 deg to avoid joint6 lower stop', support_mode='table_head_edge_and_handle_butt', handle_inclination_deg=inclination, head_clearance_m=float(support_z[head].min() - TABLE_Z), butt_clearance_m=float(support_z[butt].min() - TABLE_Z), initial_strike_face_world=hammer_rotation[:, 0].tolist(), native_route_preflight_required=True)
    layout['reachability'] = route_screen(layout)
    if not layout['reachability']['passed']:
        raise RuntimeError(f"Head cradle endpoint screen failed: {layout['reachability']}")
    layout['manipulation']['grip_angle_deg'] = layout['reachability']['grip_angle_deg']
    return layout
upright_rack_layout = head_cradle_layout

def sample_layout(seed: int, *, route_screen=None, max_attempts=32) -> dict:
    """Sample a paired layout in the right arm's workspace, with bounded yaw.

    Runtime collection must supply the official-URDF reachability screen.
    Rejected proposals are resampled before launching the simulator.
    """
    import math
    rng = random.Random(seed)
    rejected = []
    for attempt in range(max_attempts):
        (hx, hy) = (rng.uniform(0.18, 0.23), rng.uniform(-0.255, -0.235))
        yaw = rng.uniform(-8.0, 8.0)
        a = math.radians(yaw)
        along = (-math.sin(a), math.cos(a))
        across = (math.cos(a), math.sin(a))
        spacing = rng.uniform(0.185, 0.205) + (HAMMER_EXTENTS_M[1] - 0.20644) / 2
        lateral = rng.uniform(-0.012, 0.012)
        (bx, by) = (hx + along[0] * spacing + across[0] * lateral, hy + along[1] * spacing + across[1] * lateral)
        block_yaw = rng.uniform(-6.0, 6.0)
        layout = {'task': 'ICL005_beat_block_hammer', 'seed': seed, 'asset_root': str(ROOT / 'assets'), 'table_z': TABLE_Z, 'hammer': {'name': 'hammer', 'category': 'hammer', 'category_idx': 0, 'initial_xy': [hx, hy], 'yaw_deg': yaw, 'extents_m': list(HAMMER_EXTENTS_M)}, 'block': {'name': 'block', 'category': 'block', 'category_idx': 1, 'initial_xy': [bx, by], 'yaw_deg': block_yaw, 'extents_m': [0.0966, 0.0504, 0.014]}, 'manipulation': {'arm_index': 1, 'grasp_local_m': [0.0, -0.025, 0.0], 'strike_heading_world_deg': 90.0 + yaw, 'lift_height_m': 0.18, 'policy': 'handle toward robot; block beyond head; lift then reorient before transfer'}, 'randomization': {'version': 2, 'proposal_index': attempt, 'pair_spacing_m': spacing, 'lateral_offset_m': lateral, 'native_route_preflight_required': True}}
        if route_screen is None:
            layout['reachability'] = {'passed': False, 'reason': 'screen not supplied; do not collect this proposal'}
            return layout
        check = route_screen(layout)
        if check['passed']:
            layout['reachability'] = check
            layout['manipulation']['grip_angle_deg'] = check['grip_angle_deg']
            layout['randomization']['rejected_proposals'] = rejected
            return layout
        rejected.append(check)
    raise RuntimeError(f'No reachable T05 paired layout after {max_attempts} proposals: {rejected[-1:]}')

def official_layout(layout: dict, scene_config: dict) -> dict:
    """Include native fixtures: saved-layout loading does not add missing ones."""
    if 'Table' not in scene_config:
        raise ValueError("T05 requires the official scene's Table configuration")
    scene = {key: copy.deepcopy(scene_config[key]) for key in ('Room', 'Table', 'Ground', 'Light', 'Background') if key in scene_config}
    if 'Background' in scene:
        background = scene['Background']
        if 'category_name' not in background:
            background['category_name'] = background['default']
    rigid = {}
    for item in (layout['hammer'], layout['block']):
        (x, y) = item['initial_xy']
        z = item.get('initial_z', TABLE_Z + item['extents_m'][2] / 2)
        import math
        angle = math.radians(item.get('yaw_deg', 0.0))
        orientation = item.get('orientation_wxyz', [math.cos(angle / 2), 0.0, 0.0, math.sin(angle / 2)])
        rigid.setdefault(item['category'], []).append({'category': item['category'], 'category_idx': item['category_idx'], 'group': None, 'xlim': [x, x], 'ylim': [y, y], 'zlim': None, 'qpos': orientation, 'rotate_deg': 0, 'rotate_rand': False, 'relative_plane': 'Table', 'place_tag': None, 'margin': 0.005, 'check_mode': 'bbox', 'need_check_stable': True, 'label': item['name'], 'default_pos': [x, y, z], 'default_ori': orientation, 'scale': [1, 1, 1], 'physics': {'mass': 0.12 if item['name'] == 'hammer' else 0.2, 'friction': 0.3, 'type': 'rigid'}, 'visual': {} if item['name'] == 'hammer' else {'color': list(BLOCK_COLOR_RGB)}})
    result = {**scene, 'Rigid': rigid, 'ProhibitedArea': []}
    if 'rack' in layout:
        rack = layout['rack']
        result['Geometry'] = {'t05_hammer_rack': [dict(category='t05_hammer_rack', category_idx=0, label='hammer_rack', default_pos=rack['origin_m'], default_ori=[1.0, 0.0, 0.0, 0.0], scale=[1.0, 1.0, 1.0], physics=dict(type='geometry', collision=False, static_friction=0.6, dynamic_friction=0.5, restitution=0.0), visual={})]}
    return result
