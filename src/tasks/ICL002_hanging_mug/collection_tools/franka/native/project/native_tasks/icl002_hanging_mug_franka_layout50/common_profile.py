"""Apply the shared Franka capture clock and light profile to ICL002."""
import math
import hashlib
from pathlib import Path


def capture_clock(bundle):
    common = bundle['common']
    profile = bundle['collection_profile']
    dt = float(profile['physics_dt_s'])
    fps = int(profile['fps'])
    if not math.isclose(float(common['physics']['dt_s']), dt, abs_tol=1e-12):
        raise ValueError('Shared hardware and collection profile physics clocks differ')
    if int(common['cameras']['fps']) != fps:
        raise ValueError('Shared hardware and collection profile camera rates differ')
    if list(profile['resolution']) != [640, 480] or dt != .004 or fps != 30:
        raise ValueError('ICL002 requires the shared 250 Hz / five-camera 30 FPS profile')
    return dt, fps


def select_execution_arm(scene, common, requested):
    mug_xy = scene['objects']['mug0']['pos'][:2]
    distances = {side: math.hypot(mug_xy[0] - base['base_pos'][0],
                                 mug_xy[1] - base['base_pos'][1])
                 for side, base in common['robot']['arms'].items()}
    selected = min(distances, key=distances.get)
    planned = scene.get('collection_plan', {}).get('side', selected)
    if requested != selected or planned != selected:
        raise ValueError(f'Execution side mismatch: nearest={selected}, CLI={requested}, plan={planned}')
    return selected, {'method': 'nearest_base_xy', 'selected': selected,
                      'distances_m': distances, 'requested': requested, 'planned': planned}


def task_asset_identity(spec):
    path = Path(spec['usd']).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = spec.get('expected_source_sha256')
    if expected is not None and digest != expected:
        raise ValueError(f'Task asset differs from paired X5 source: {path}')
    return {'source_usdz': str(path), 'source_sha256': digest,
            'category_idx': int(spec['category_idx'])}


def validate_x5_pairing(scene, common):
    pairing = scene.get('x5_pairing')
    if not pairing:
        return None
    if scene['collection_plan']['common_sha256'] != common['_sha256']:
        raise ValueError('Common hardware changed since paired plan creation; regenerate the plan')
    adapted = bool(pairing.get('layout_adapted'))
    if adapted and not pairing.get('adaptation_history'):
        raise ValueError('Layout adaptation requires a recorded original failure and change history')
    if not adapted:
        for name, expected in pairing['original_objects'].items():
            actual = scene['objects'][name]
            for key in ('category_idx', 'pos', 'quat', 'scale'):
                if actual.get(key) != expected[key]:
                    raise ValueError(f'Original X5 layout changed: {name}.{key}')
    return {'source_episode': pairing['source_episode'], 'layout_adapted': adapted,
            'original_layout_verified': not adapted, 'original_objects': pairing['original_objects']}


def resolve_task_asset(path, t02_package, scene_directory):
    source = Path(path)
    if not source.is_absolute():
        source = Path(scene_directory) / source
    if source.is_file():
        return source.resolve()
    marker = '/T02_hanging_mug/'
    raw = str(source)
    if marker in raw:
        candidate = Path(t02_package) / raw.split(marker, 1)[1]
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError(f'ICL002 task asset unavailable: {source}')


def apply_lighting(stage, sim_utils, asset_root, scene, profile):
    """Color the effective source RectLight and background from one profile preset."""
    from pxr import Gf, Usd, UsdLux

    requested = scene.get('collection_plan', {}).get('light', 'white')
    color_name = requested if requested in profile['lighting']['colors'] else 'white'
    rgb = [float(v) for v in profile['lighting']['colors'][color_name]]
    preset = scene['lights']['presets'][int(scene['lights']['active'])]
    background_cfg = profile['lighting']['lights']['background']
    background_path = background_cfg['prim_path']
    dome = sim_utils.DomeLightCfg(
        intensity=float(background_cfg['intensity']), color=tuple(rgb),
        texture_file=str(asset_root / preset['texture']) if preset.get('texture') else None)
    dome.func(background_path, dome)
    dome_prim = stage.GetPrimAtPath(background_path)
    background = {
        'path': background_path, 'type': 'DomeLight',
        'color_rgb': list(dome_prim.GetAttribute('inputs:color').Get()),
        'intensity': float(dome_prim.GetAttribute('inputs:intensity').Get()),
        'exposure': (dome_prim.GetAttribute('inputs:exposure').Get()
                     if dome_prim.HasAttribute('inputs:exposure') else None),
    }
    expected_room = float(profile['lighting']['lights']['room_rect']['intensity'])
    rooms = []
    room_root = '/World/Room'
    for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
        prim_path = str(prim.GetPath())
        if not prim.IsA(UsdLux.RectLight) or not prim_path.startswith(room_root + '/'):
            continue
        color_attr = prim.GetAttribute('inputs:color')
        color_attr.Set(Gf.Vec3f(*rgb))
        intensity_attr = prim.GetAttribute('inputs:intensity')
        source_intensity = float(intensity_attr.Get())
        intensity_attr.Set(expected_room)
        intensity = float(intensity_attr.Get())
        rooms.append({
            'path': prim_path, 'type': 'RectLight',
            'color_rgb': list(color_attr.Get()), 'intensity': intensity,
            'source_intensity': source_intensity,
            'exposure': (prim.GetAttribute('inputs:exposure').Get()
                         if prim.HasAttribute('inputs:exposure') else None),
        })
        if not math.isclose(intensity, expected_room, rel_tol=1e-5, abs_tol=1e-3):
            raise RuntimeError(f'Source room RectLight intensity {intensity} differs from shared {expected_room}')
    if not rooms:
        raise RuntimeError('No effective source-room RectLight found')
    if not math.isclose(background['intensity'], float(background_cfg['intensity']), abs_tol=1e-3):
        raise RuntimeError('Background intensity differs from shared profile')
    if any(not math.isclose(actual, wanted, abs_tol=1e-5)
           for lamp in [background, *rooms] for actual, wanted in zip(lamp['color_rgb'], rgb)):
        raise RuntimeError('Light color readback differs from shared profile')
    return {'source': 'franka_collection_profile_input.yml', 'preset': color_name,
            'background': background, 'room_rect_lights': rooms,
            'exposure_override': None}
