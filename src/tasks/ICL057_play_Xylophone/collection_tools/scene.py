"""Official saved layout and fixtures, with scoped local asset substitution."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from contextlib import contextmanager
from pathlib import Path
import hashlib, json
ROOT = Path(__file__).resolve().parents[1]

def prepare(output, layout_file=None, *, seed=0):
    from core.common.asset_paths import asset_root
    repo = Path(_public_path('${ROBODOJO_ROOT}'))
    generated = layout_file is None
    if generated:
        layout_file = asset_root(repo) / 'Eval_Layout/RoboDojo/arx_x5/0/play_Xylophone_0.json'
    source = Path(layout_file)
    layout = _public_loads(source.read_text())
    if generated:
        from core.common.seeded_scene import perturb_xy
        perturb_xy(layout, seed, ('mallet',), radius=0.004)
    if 'ReferenceClutter' in layout:
        from .hard_reference_runtime import validate_layout
        validate_layout(layout)
    assets = {name: str(ROOT / f'assets/objects/{name}/00000/object.usdz') for name in ['mallet', 'xylophone']}
    if 'mallet' not in layout['Rigid'] or set(layout['Rigid']) - {'mallet', 'mallet_stand'}:
        raise ValueError('Expected mallet with optional official support stand')
    if 'xylophone' not in layout['Geometry']:
        raise ValueError('Missing official xylophone')
    metadata = dict(source_task='play_Xylophone', source_layout=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), official_fixtures_preserved=True, object_poses_modified=generated, generated_seed=seed if generated else None, assets=assets, asset_sha256={k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for (k, v) in assets.items()})
    if 'ReferenceClutter' in layout:
        metadata.update(reference_clutter_loader='tools.hard_reference_runtime.create_reference_scene', reference_clutter_count=len(layout['ReferenceClutter']['objects']), object_poses_modified=True)
    for (name, value) in [('source_layout.json', layout), ('layout.json', layout), ('scene_metadata.json', metadata)]:
        (output / name).write_text(json.dumps(value, indent=2) + '\n')
    return (layout, metadata)

@contextmanager
def local_assets(assets):
    from env.scene_manager.scene_manager import SceneManager
    original = SceneManager.create_scene_object
    loaded = []

    def create(manager, env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale):
        label = inst_cfg.get('label')
        if label in assets:
            asset_to_spawn = str(Path(assets[label]).resolve(strict=True))
            inst_cfg['usd_path'] = asset_to_spawn
            loaded.append(dict(label=label, path=asset_to_spawn, prim_path=prim_path))
        return original(manager, env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale)
    SceneManager.create_scene_object = create
    try:
        yield loaded
    finally:
        SceneManager.create_scene_object = original
