"""Official fixtures and loader with exactly the three approved bowl variants."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
LABELS = ('bowl0', 'bowl1', 'bowl2')

def payload_envelope(asset):
    """Hull support vertices give exact rotated mesh extrema, unlike a box."""
    from pxr import Usd, UsdGeom
    from scipy.spatial import ConvexHull
    stage = Usd.Stage.Open(str(asset))
    prim = stage.GetPrimAtPath('/Bowl/collision/model')
    mesh = UsdGeom.Mesh(prim)
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    transform = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    points = (np.c_[points, np.ones(len(points))] @ transform)[:, :3]
    return points[ConvexHull(points).vertices]

def prepare_episode(repo, seed, output, *, stack_check=False, layout_episode=0, layout_file=None, synthetic_layout=False, allow_layout_review=False):
    from core.common.asset_paths import asset_root
    from core.common.official_scene import DEFAULT_SCENE_PROFILE
    if layout_file is not None:
        from tasks.ICL062_stack_bowls.collection_tools.layout_assets import load_layout
        (layout, assets, metadata) = load_layout(layout_episode, layout_file=layout_file, allow_review=allow_layout_review)
        metadata.update(source_task='RoboDojo/stack_bowls', official_fixtures_preserved=True, approved_dimensions_m=[0.15, 0.15, 0.06], scene_profile=DEFAULT_SCENE_PROFILE.metadata(seed), diagnostic_stack_check=False, asset_sha256={k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for (k, v) in assets.items()})
        for (name, value) in [('source_layout.json', _public_loads(Path(metadata['source_layout']).read_text())), ('layout.json', layout), ('scene_metadata.json', metadata)]:
            (Path(output) / name).write_text(json.dumps(value, indent=2) + '\n')
        return (layout, metadata)
    source = asset_root(repo) / 'Eval_Layout/RoboDojo/arx_x5/0/stack_bowls_0.json'
    layout = _public_loads(source.read_text())
    original = copy.deepcopy(layout)
    rng = np.random.default_rng(seed)
    xy = np.array([[-0.21, -0.1], [0.0, -0.1], [0.21, -0.1]])
    xy += rng.uniform(-0.008, 0.008, xy.shape)
    if stack_check:
        xy[:] = [0, -0.04]
    bowls = []
    assets = {}
    for (i, color) in enumerate(('pink', 'blue', 'green')):
        (x, y) = map(float, xy[i])
        assets[LABELS[i]] = str((ROOT / f'assets/usd/bowl_{color}.usda').resolve(strict=True))
        bowls.append(dict(category='bowl', category_idx=7, label=LABELS[i], group=None, xlim=[x, x], ylim=[y, y], zlim=None, qpos=[1, 0, 0, 0], rotate_deg=0, rotate_rand=False, relative_plane='Table', place_tag=None, margin=0.01, check_mode='bbox', need_check_stable=True, default_pos=[x, y, 0.7951 + (0.07 * i if stack_check else 0)], default_ori=[1, 0, 0, 0], scale=[1, 1, 1], visual={}, physics=dict(type='rigid', mass=0.35, friction=0.25, static_friction=0.25, dynamic_friction=0.25, restitution=0)))
    layout['Rigid'] = {'bowl': bowls}
    metadata = dict(source_task='RoboDojo/stack_bowls', source_layout=str(source), source_layout_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), assets=assets, asset_sha256={k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for (k, v) in assets.items()}, layout_policy='seeded_synthetic_three_bowl_workspace_not_real_pose_reconstruction', official_fixtures_preserved=True, approved_dimensions_m=[0.15, 0.15, 0.06], scene_profile=DEFAULT_SCENE_PROFILE.metadata(seed), diagnostic_stack_check=stack_check)
    for (name, value) in [('source_layout.json', original), ('layout.json', layout), ('scene_metadata.json', metadata)]:
        (Path(output) / name).write_text(json.dumps(value, indent=2) + '\n')
    return (layout, metadata)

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
            loaded.append(dict(label=label, path=asset_to_spawn, prim_path=prim_path))
        return original(manager, env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale)
    SceneManager.create_scene_object = create
    try:
        yield loaded
    finally:
        SceneManager.create_scene_object = original
