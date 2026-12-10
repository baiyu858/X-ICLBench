"""Official build_tower fixtures, six packaged assets, shared Clean table/cameras."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
from contextlib import contextmanager
import copy, json, sys, hashlib
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1]))
from core.common.official_environment import CLEAN_TABLE_COLOR_RGB
from core.common.official_scene import DEFAULT_SCENE_PROFILE
from core.common.camera_profile import OFFICIAL_TABLETOP_HEIGHT_M
def prepare_episode(seed, repo, output, *, geometry_policy='approved_fixed_v1', forward_workspace=True):
    rng = np.random.default_rng(seed)
    objects = _public_loads((ROOT / 'configs/pieces.json').read_text())
    for obj in objects:
        obj['position_xyz_m'][:2] = (np.asarray(obj['position_xyz_m'][:2]) + rng.uniform(-.006, .006, 2)).tolist()
    data = {'objects': objects, 'table_surface_z_m': OFFICIAL_TABLETOP_HEIGHT_M}
    template = ROOT / 'assets/official_layout_template.json'
    if not template.exists():
        from core.common.asset_paths import asset_root
        source = asset_root(repo) / 'Eval_Layout/RoboDojo/arx_x5/0/build_tower_15.json'
        template.write_text(source.read_text())
    layout = _public_loads(template.read_text())
    layout['Rigid'] = {}
    layout['Table']['color'] = list(CLEAN_TABLE_COLOR_RGB)
    assets = {}
    positions = {}
    dimensions = {}
    if geometry_policy != 'approved_fixed_v1':
        raise ValueError('Collection must use one fixed approved geometry per piece')
    from geometry_contract import fixed_geometry
    for obj in data['objects']:
        assert abs(data['table_surface_z_m'] - OFFICIAL_TABLETOP_HEIGHT_M) < 1e-09, 'Layout must already use official tabletop coordinates'
        (pos, dims, scale) = fixed_geometry(obj, OFFICIAL_TABLETOP_HEIGHT_M)
        name = obj['id']
        dimensions[name] = dims.tolist()
        asset = (ROOT / obj['asset']).resolve(strict=True)
        assets[name] = str(asset)
        positions[name] = pos.tolist()
        inst = dict(category='cube', category_idx=0, group=None, label=name, default_pos=pos.tolist(), default_ori=obj['orientation_wxyz'], scale=scale, relative_plane='Table', rotate_rand=False, rotate_deg=0, xlim=[float(pos[0])] * 2, ylim=[float(pos[1])] * 2, zlim=[float(pos[2])] * 2, need_check_stable=False, check_mode='bbox', margin=0.001, physics={'type': 'rigid', 'mass': 0.04, 'static_friction': 0.6, 'dynamic_friction': 0.6, 'restitution': 0.0}, visual={})
        layout['Rigid'].setdefault('cube', []).append(inst)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    meta = {'task': 'ICL015_build_tower_precision', 'official_environment_task': 'build_tower', 'seed': seed, 'assets': assets, 'requested_positions_m': positions, 'object_dimensions_m': dimensions, 'geometry_policy': geometry_policy, 'geometry_dimensions_measured_from_real': False, 'vertical_placement': 'fixed asset bottom rests on official tabletop', 'shared_table_color_rgb': list(CLEAN_TABLE_COLOR_RGB), 'table_surface_z_m': OFFICIAL_TABLETOP_HEIGHT_M, 'expert_data_eligible': False, 'official_reward_for_eight_blocks_used': False, 'scene_profile': DEFAULT_SCENE_PROFILE.metadata(seed)}
    if forward_workspace:
        import yaml
        preset = yaml.safe_load((Path(repo) / 'env_cfg/arx_x5.yml').read_text())
        robot_config = Path(repo) / 'env_cfg/robot' / (preset['config']['robot'] + '.yml')
        robots = yaml.safe_load(robot_config.read_text())['robots']
        meta['arch_donor_base_position_m'] = robots[0]['default_root_pos']
        meta['arch_receiver_base_position_m'] = robots[1]['default_root_pos']
        meta['arch_donor_robot_config'] = str(robot_config)
        meta['arch_donor_robot_config_sha256'] = hashlib.sha256(robot_config.read_bytes()).hexdigest()
        from forward_workspace import apply_forward_workspace
        (layout, meta) = apply_forward_workspace(layout, meta)
        (output / 'forward_workspace.json').write_text(json.dumps(meta['forward_workspace'], indent=2) + '\n')
    (output / 'layout.json').write_text(json.dumps(layout, indent=2) + '\n')
    (output / 'scene_metadata.json').write_text(json.dumps(meta, indent=2) + '\n')
    return (layout, meta)

@contextmanager
def local_asset_loading(assets):
    from env.scene_manager.scene_manager import SceneManager
    original = SceneManager.create_scene_object
    loaded = []

    def create(manager, env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale):
        label = inst_cfg.get('label')
        if label in assets:
            asset_to_spawn = assets[label]
            inst_cfg['usd_path'] = asset_to_spawn
            loaded.append({'label': label, 'path': asset_to_spawn, 'prim_path': prim_path})
        return original(manager, env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale)
    SceneManager.create_scene_object = create
    try:
        yield loaded
    finally:
        SceneManager.create_scene_object = original
