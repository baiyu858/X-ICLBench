"""Versioned Hard scene sampling/application, independent of task controllers.

Call after every native reset and before recording. Cameras, task layouts,
physics, robot control and capture formats remain owned by their shared APIs.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from core.common.distractor_assets import DEFAULT_CATALOG, asset_allowed_in_split, load_distractor_catalog
from core.common.hard_lighting import ICL053_LIGHTING_POLICY, hard_lighting_assignment, planned_lighting, validate_planned_lighting
from core.common.table_appearance import HARD_TABLE_STYLES, sample_table_appearance
POLICY_VERSION = 'shared_hard_scene_v5_icl053_room_lighting'
HARD_ROOT = '/World/SharedHardDistractors'

def _range(value, name, *, minimum=None, integer=False):
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f'{name}: expected [min,max]')
    if any((isinstance(v, bool) or not isinstance(v, (int, float)) or (not math.isfinite(v)) for v in value)):
        raise ValueError(f'{name}: expected finite numbers')
    if value[0] > value[1] or (minimum is not None and value[0] < minimum):
        raise ValueError(f'{name}: invalid limits')
    if integer and any((type(v) is not int for v in value)):
        raise ValueError(f'{name}: expected integers')
    return tuple(value)

@dataclass(frozen=True)
class HardSceneConfig:
    table_styles: tuple = HARD_TABLE_STYLES
    light_intensity_scale: tuple = (1.0, 1.0)
    light_exposure_ev: tuple = (0.0, 0.0)
    light_rotation_jitter_deg: float = 0.0
    distractor_count: tuple = (2, 5)
    distractor_scale: tuple = (0.8, 1.2)
    distractor_tags: tuple = ()
    distractor_asset_ids: tuple = ()
    clutter_split: str = ''
    clutter_pool_sha256: str = ''
    clearance_m: float = 0.04
    max_placement_attempts: int = 300
    catalog_path: str = str(DEFAULT_CATALOG)

    def __post_init__(self):
        if not isinstance(self.table_styles, (tuple, list)) or not self.table_styles or any((s not in HARD_TABLE_STYLES for s in self.table_styles)) or (len(set(self.table_styles)) != len(self.table_styles)):
            raise ValueError('Hard table styles must be a unique nonempty subset of the shared six')
        object.__setattr__(self, 'table_styles', tuple(self.table_styles))
        if tuple(self.light_intensity_scale) != (1.0, 1.0) or tuple(self.light_exposure_ev) != (0.0, 0.0) or self.light_rotation_jitter_deg != 0.0:
            raise ValueError('Hard lighting parameters are fixed by shared_runtime.hard_lighting')
        for (name, minimum, integer) in (('light_intensity_scale', 0.01, False), ('light_exposure_ev', None, False), ('distractor_count', 0, True), ('distractor_scale', 0.01, False)):
            object.__setattr__(self, name, _range(getattr(self, name), name, minimum=minimum, integer=integer))
        for name in ('clearance_m', 'light_rotation_jitter_deg'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or (not math.isfinite(value)) or (value < 0):
                raise ValueError(f'{name} must be finite and nonnegative')
        if type(self.max_placement_attempts) is not int or self.max_placement_attempts < 1:
            raise ValueError('max_placement_attempts must be positive')
        if not isinstance(self.distractor_tags, (tuple, list)) or any((not isinstance(t, str) or not t for t in self.distractor_tags)):
            raise ValueError('distractor_tags must be strings')
        object.__setattr__(self, 'distractor_tags', tuple(self.distractor_tags))
        if not isinstance(self.distractor_asset_ids, (tuple, list)) or any((not isinstance(v, str) or not v for v in self.distractor_asset_ids)) or len(set(self.distractor_asset_ids)) != len(self.distractor_asset_ids):
            raise ValueError('distractor_asset_ids must be unique nonempty strings')
        object.__setattr__(self, 'distractor_asset_ids', tuple(self.distractor_asset_ids))
        if self.clutter_split not in ('', 'train', 'eval'):
            raise ValueError('clutter_split must be train or eval')
        if not isinstance(self.catalog_path, str) or not self.catalog_path:
            raise ValueError('catalog_path must be a nonempty string')

def _rng(seed, stream):
    digest = hashlib.sha256(f'shared_hard_scene_v1:{seed}:{stream}'.encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], 'little'))

def _box(value):
    box = np.asarray(value, dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all() or box[0] >= box[2] or (box[1] >= box[3]):
        raise ValueError('Expected world XY box [xmin,ymin,xmax,ymax]')
    return box.tolist()

def sample_hard_scene(seed, *, episode_index, batch_seed=0, table_bounds_xy, tabletop_z, protected_regions, light_paths, config=HardSceneConfig()):
    """CPU-only complete plan. Required regions include task goals and arm swept space.

    Regions are world XY AABBs extending through the full distractor height.
    This is geometric exclusion, not an IK or camera-occlusion guarantee.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError('Hard seed must be a nonnegative integer')
    if not isinstance(config, HardSceneConfig):
        raise ValueError('Expected HardSceneConfig')
    lighting_assignment = hard_lighting_assignment(episode_index, batch_seed)
    if config.clutter_split:
        from core.common.clutter_selection import episode_split
        if config.clutter_split != episode_split(episode_index):
            raise ValueError('clutter_split does not match the train50/eval25 episode slot')
    bounds = _box(table_bounds_xy)
    if isinstance(tabletop_z, bool) or not isinstance(tabletop_z, (int, float)) or (not math.isfinite(tabletop_z)):
        raise ValueError('tabletop_z must be finite world height in metres')
    regions = [_box(box) for box in protected_regions]
    if config.distractor_count[1] and (not regions):
        raise ValueError('Clutter requires explicit task/robot protected_regions')
    if not isinstance(light_paths, (tuple, list)) or not light_paths or any((not isinstance(p, str) or not p.startswith('/') for p in light_paths)) or (len(set(light_paths)) != len(light_paths)):
        raise ValueError('Supply nonempty unique native USD light paths')
    table_rng = _rng(seed, 'table')
    style = str(table_rng.choice(config.table_styles))
    appearance = sample_table_appearance(seed, {'styles': [style]})
    lights = [planned_lighting(lighting_assignment)]
    rng = _rng(seed, 'distractors')
    catalog = load_distractor_catalog(config.catalog_path) if config.distractor_count[1] else None
    if config.distractor_asset_ids and catalog is not None:
        unknown = set(config.distractor_asset_ids) - {a['id'] for a in catalog['assets']}
        if unknown:
            raise ValueError(f'Unknown distractor_asset_ids: {sorted(unknown)}')
    eligible = [] if catalog is None else [a for a in catalog['assets'] if (not config.distractor_tags or set(config.distractor_tags).issubset(a.get('tags', []))) and (not config.distractor_asset_ids or a['id'] in config.distractor_asset_ids) and (not config.clutter_split or asset_allowed_in_split(a, config.clutter_split))]
    count = int(rng.integers(config.distractor_count[0], config.distractor_count[1] + 1))
    if len(eligible) < count:
        raise ValueError(f'Catalog has {len(eligible)} eligible assets; requested {count}; no fallback')
    placed = []
    for index in rng.choice(len(eligible), count, replace=False):
        asset = eligible[int(index)]
        scale = float(rng.uniform(*config.distractor_scale))
        size = np.asarray(asset['size_m']) * scale
        radius = float(np.linalg.norm(size[:2]) / 2)
        margin = radius + config.clearance_m
        (low, high) = (np.asarray(bounds[:2]) + margin, np.asarray(bounds[2:]) - margin)
        if np.any(low >= high):
            raise ValueError(f"{asset['id']}: too large for placement region")
        for _ in range(config.max_placement_attempts):
            center = rng.uniform(low, high)
            blocked = any((np.linalg.norm(center - np.clip(center, box[:2], box[2:])) <= margin for box in regions))
            blocked |= any((np.linalg.norm(center - np.asarray(p['position_xyz_m'][:2])) <= radius + p['footprint_radius_m'] + config.clearance_m for p in placed))
            if not blocked:
                break
        else:
            raise ValueError(f"No nonoverlapping location for {asset['id']}; episode rejected")
        placed.append(dict(asset=asset, scale=scale, size_m=size.tolist(), position_xyz_m=[*center.tolist(), float(tabletop_z)], yaw_deg=float(rng.uniform(-180, 180)), footprint_radius_m=radius))
    plan = dict(policy_version=POLICY_VERSION, seed=seed, split='hard', status='planned', config=asdict(config), table=appearance, lighting=lights, lighting_profile=ICL053_LIGHTING_POLICY, lighting_generalization=lighting_assignment, distractors=placed, catalog=None if catalog is None else {k: catalog[k] for k in ('path', 'sha256', 'schema_version')}, placement=dict(table_bounds_xy=bounds, tabletop_z=tabletop_z, protected_regions=regions), perturbations=['table_appearance', 'visual_distractors'] + (['rgb_lighting'] if lighting_assignment['enabled'] else []), distractor_physics='visual_only_no_collisions', capture_contract='shared five RGB + joint/ee_pose/ee_delta + uint16-mm depth Parquet')
    plan['plan_sha256'] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    return plan

def clear_hard_scene(env):
    """Remove the owned USD override layer, restoring native lights/materials/geometry."""
    state = getattr(env, '_shared_hard_layer', None)
    if state is not None:
        (stage, layer) = state
        session = stage.GetSessionLayer()
        session.subLayerPaths = [p for p in session.subLayerPaths if p != layer.identifier]
        del env._shared_hard_layer

def detach_hard_scene_layer(env):
    """Detach the owned layer while its native USD Stage is still valid."""
    state = getattr(env, '_shared_hard_layer', None)
    if state is not None:
        session = state[0].GetSessionLayer()
        identifier = state[1].identifier
        session.subLayerPaths = [path for path in session.subLayerPaths if path != identifier]
        del env._shared_hard_layer

def close_hard_environment(env):
    """Detach the owned layer, then close a native environment when needed."""
    detach_hard_scene_layer(env)
    env.close()

def apply_hard_scene(env, output_dir, seed, *, episode_index, batch_seed=0, table_bounds_xy, tabletop_z, protected_regions, config=HardSceneConfig(), scene_sampler=None, preserve_failed_layer=False, reuse_visual_layer=False):
    """After reset: sample -> author an owned layer -> verify -> save applied manifest.

    Reapplication clears the old layer first, so lighting never compounds.
    Failure removes all new USD overrides and never reports an applied episode.
    With preserve_failed_layer=True, the caller must destroy the native physics
    environment after rejection; overrides remain until that teardown to avoid
    invalidating live tensor views during layer removal.
    reuse_visual_layer=True replaces only visual clutter in the same owned
    layer; the caller must verify physics health after any rejected proposal.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdShade
    from core.common.distractor_assets import file_sha256
    from core.common.hard_scene_usd import spawn_distractor, verify_table_region
    from core.common.table_appearance import apply_table_appearance
    output = Path(output_dir).resolve()
    manifest = output / 'hard_scene.json'
    if manifest.exists():
        raise FileExistsError(f'Use a new episode directory: {manifest}')
    reusable = getattr(env, '_shared_hard_layer', None) if reuse_visual_layer else None
    if not reusable:
        clear_hard_scene(env)
    stage = env.scene_manager.stage
    if reusable and reusable[0] != stage:
        raise ValueError('Visual candidate layer belongs to another USD stage')
    if UsdGeom.GetStageUpAxis(stage) != 'Z' or not math.isclose(UsdGeom.GetStageMetersPerUnit(stage), 1.0):
        raise ValueError('Hard scene requires the native Z-up metre stage')
    tables = env.scene_manager._tables
    if not tables or tables[0] is None:
        raise ValueError('Hard scene requires a native table')
    table_path = tables[0].prim_path
    verify_table_region(stage, table_path, table_bounds_xy, tabletop_z)
    light_paths = [str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI) and float(UsdLux.LightAPI(p).GetIntensityAttr().Get() or 0.0) > 0 and (not str(p.GetPath()).startswith(HARD_ROOT + '/'))]
    if reusable:
        light_paths = list(env._shared_hard_native_light_paths)
    elif reuse_visual_layer:
        env._shared_hard_native_light_paths = tuple(light_paths)
    sampler = sample_hard_scene if scene_sampler is None else scene_sampler
    plan = sampler(seed, episode_index=episode_index, batch_seed=batch_seed, table_bounds_xy=table_bounds_xy, tabletop_z=tabletop_z, protected_regions=protected_regions, light_paths=light_paths, config=config)
    lighting_assignment = validate_planned_lighting(plan, episode_index, batch_seed)
    output.mkdir(parents=True, exist_ok=True)
    if reusable:
        layer = reusable[1]
    else:
        if stage.GetPrimAtPath(HARD_ROOT):
            raise ValueError(f'Reserved Hard prim namespace already exists: {HARD_ROOT}')
        layer = Sdf.Layer.CreateAnonymous('shared_hard_scene.usda')
        session = stage.GetSessionLayer()
        session.subLayerPaths.insert(0, layer.identifier)
        env._shared_hard_layer = (stage, layer)
    try:
        with Usd.EditContext(stage, layer):
            if reusable:
                stage.RemovePrim(HARD_ROOT)
            plan['applied_table'] = apply_table_appearance(stage, table_path, plan['table'], output)
            table_material = table_path + '/Ego2SimTableAppearance'
            geometry_count = 0
            for prim in Usd.PrimRange(stage.GetPrimAtPath(table_path)):
                if prim.IsA(UsdGeom.Gprim):
                    (material, _) = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
                    if not material or str(material.GetPath()) != table_material:
                        raise ValueError(f'Hard tabletop material did not bind to {prim.GetPath()}')
                    geometry_count += 1
            if not geometry_count:
                raise ValueError('Native table has no renderable geometry')
            plan['applied_table']['verified_geometry_count'] = geometry_count
            if plan['table']['texture_file']:
                plan['applied_table']['texture_sha256'] = file_sha256(output / plan['table']['texture_file'])
            from core.common.hard_lighting import apply_icl053_lighting
            plan['lighting'] = [apply_icl053_lighting(stage, lighting_assignment, light_paths)]
            UsdGeom.Xform.Define(stage, HARD_ROOT)
            for (index, item) in enumerate(plan['distractors']):
                item['prim_path'] = f'{HARD_ROOT}/item_{index:03d}'
                spawn_distractor(stage, item)
        layer_file = output / 'hard_scene_overrides.usda'
        if not layer.Export(str(layer_file)):
            raise RuntimeError('Cannot export Hard scene override layer')
        if plan['catalog'] is not None:
            catalog_bytes = Path(plan['catalog']['path']).read_bytes()
            if hashlib.sha256(catalog_bytes).hexdigest() != plan['catalog']['sha256']:
                raise ValueError('Distractor catalog changed during scene application')
            snapshot = output / 'distractor_catalog.json'
            snapshot.write_bytes(catalog_bytes)
            plan['catalog']['snapshot_file'] = snapshot.name
        plan.update(status='applied', overrides_file=layer_file.name, overrides_sha256=hashlib.sha256(layer_file.read_bytes()).hexdigest())
        temporary = manifest.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(plan, indent=2) + '\n')
        temporary.replace(manifest)
        return plan
    except BaseException:
        if not preserve_failed_layer:
            clear_hard_scene(env)
        raise

def reset_hard_official_scene(env, layout, seed, output_dir, *, episode_index, batch_seed=0, table_bounds_xy, tabletop_z, protected_regions, config=HardSceneConfig()):
    """Standard per-episode reset for an environment created via official_scene."""
    from core.common.official_scene import reset_official_scene
    clear_hard_scene(env)
    visuals = reset_official_scene(env, layout, seed, profile=env._official_scene_profile)
    plan = apply_hard_scene(env, output_dir, seed, episode_index=episode_index, batch_seed=batch_seed, table_bounds_xy=table_bounds_xy, tabletop_z=tabletop_z, protected_regions=protected_regions, config=config)
    return _hard_visual_metadata(visuals, plan)

def _hard_visual_metadata(visuals, plan):
    visuals.update(hard_scene=plan, dataset_split='hard', table_appearance=plan['table'], color_rgb=plan['table']['base_color_rgb'] if plan['table']['kind'] == 'solid' else None)
    interface = visuals.get('scene_interface')
    if interface is not None:
        visuals['scene_interface'] = {**interface, 'base_color_policy': interface.get('color_policy'), 'color_policy': POLICY_VERSION, 'table_color_rgb': visuals['color_rgb'], 'table_color_source': 'shared_runtime.table_appearance', 'dataset_split': 'hard'}
    return visuals

def create_hard_official_scene(repo, task_name, gpu, seed, app, layout, output_dir, *, episode_index, batch_seed=0, table_bounds_xy, tabletop_z, protected_regions, config=HardSceneConfig(), **scene_options):
    """Create through the native shared scene, then apply one complete Hard plan."""
    from core.common.official_scene import create_official_scene
    scene_options.setdefault('capture_depth', True)
    (env, cfg, visuals) = create_official_scene(repo, task_name, gpu, seed, app, layout, **scene_options)
    try:
        plan = apply_hard_scene(env, output_dir, seed, episode_index=episode_index, batch_seed=batch_seed, table_bounds_xy=table_bounds_xy, tabletop_z=tabletop_z, protected_regions=protected_regions, config=config)
    except BaseException:
        env.close()
        raise
    return (env, cfg, _hard_visual_metadata(visuals, plan))

def main():
    """Offline sampling/audit entrypoint; never labels a plan as a rendered episode."""
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--episode-index', type=int, required=True, help='Stable output slot, 0 through 74')
    parser.add_argument('--batch-seed', type=int, default=0)
    parser.add_argument('--table-bounds', type=float, nargs=4, required=True)
    parser.add_argument('--tabletop-z', type=float, required=True)
    parser.add_argument('--protected-region', type=float, nargs=4, action='append', required=True)
    parser.add_argument('--light-path', action='append', required=True)
    parser.add_argument('--catalog', type=str, default=str(DEFAULT_CATALOG))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = sample_hard_scene(args.seed, episode_index=args.episode_index, batch_seed=args.batch_seed, table_bounds_xy=args.table_bounds, tabletop_z=args.tabletop_z, protected_regions=args.protected_region, light_paths=args.light_path, config=HardSceneConfig(catalog_path=args.catalog))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        stream.write(json.dumps(plan, indent=2) + '\n')
    print(f"Offline Hard plan only: {args.output}; table={plan['table']['style']}; distractors={len(plan['distractors'])}; no rendering or collection performed")
if __name__ == '__main__':
    main()
