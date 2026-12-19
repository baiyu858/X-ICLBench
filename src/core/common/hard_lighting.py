"""Fixed quotas for each 75-episode Hard batch; retries keep their slot."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import hashlib
import json
import numpy as np
LIGHTING_POLICY_VERSION = 'hard75_rgb_half_v1'
HARD_BATCH_SIZE = 75
HARD_LIT_COUNT = 38
RGB_LIGHT_COLORS = {'red': (1.0, 0.0, 0.0), 'green': (0.0, 1.0, 0.0), 'blue': (0.0, 0.0, 1.0)}
HARD_LIGHT_COLORS = {**RGB_LIGHT_COLORS, 'yellow': (1.0, 1.0, 0.0)}
COLOR_LIGHT_PATH = '/World/SharedHardColorLight'

def build_hard_lighting_schedule(batch_seed=0, *, palette=None):
    if type(batch_seed) is not int or batch_seed < 0:
        raise ValueError('batch_seed must be a nonnegative integer')
    names = tuple(RGB_LIGHT_COLORS) if palette is None else tuple(palette)
    if not names or len(set(names)) != len(names) or any((n not in HARD_LIGHT_COLORS for n in names)):
        raise ValueError('Lighting palette must contain unique supported color names')
    version = LIGHTING_POLICY_VERSION if palette is None else 'hard75_' + ''.join((n[0] for n in names)) + '_half_v1'
    digest = hashlib.sha256(f'{version}:{batch_seed}'.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:16], 'little'))
    lit_count = HARD_LIT_COUNT
    colors = ['native'] * (HARD_BATCH_SIZE - lit_count)
    colors += [names[i % len(names)] for i in range(lit_count)]
    rng.shuffle(colors)
    assignments = [dict(episode_index=index, enabled=color != 'native', color_name=color, color_rgb=list(HARD_LIGHT_COLORS[color]) if color != 'native' else None) for (index, color) in enumerate(colors)]
    result = dict(policy_version=version, batch_seed=batch_seed, total_episodes=HARD_BATCH_SIZE, generalized_episodes=lit_count, native_episodes=HARD_BATCH_SIZE - lit_count, color_counts={name: colors.count(name) for name in names}, assignments=assignments)
    result['schedule_sha256'] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    return result

def hard_lighting_assignment(episode_index, batch_seed=0, *, palette=None):
    if type(episode_index) is not int or not 0 <= episode_index < HARD_BATCH_SIZE:
        raise ValueError('episode_index must be a stable accepted-data slot in [0,74]')
    schedule = build_hard_lighting_schedule(batch_seed, palette=palette)
    return dict(schedule['assignments'][episode_index], batch_seed=batch_seed, policy_version=schedule['policy_version'], schedule_sha256=schedule['schedule_sha256'])

def build_partitioned_hard_lighting_schedule(partitions, batch_seed=0, palette=('yellow', 'blue', 'red', 'green')):
    """Balance native/colored lighting within each explicit dataset partition."""
    if type(batch_seed) is not int or batch_seed < 0:
        raise ValueError('batch_seed must be nonnegative')
    if not isinstance(partitions, dict) or not partitions or any((not isinstance(k, str) or not k or type(v) is not int or (v < 1) for (k, v) in partitions.items())):
        raise ValueError('Partitions must map names to positive integer counts')
    palette = tuple(palette)
    if not palette or len(set(palette)) != len(palette) or any((c not in HARD_LIGHT_COLORS for c in palette)):
        raise ValueError('Invalid lighting palette')
    version = 'partitioned_hard_rgb_half_v1'
    assignments = []
    groups = {}
    colored_offset = 0
    for (name, count) in partitions.items():
        lit = (count + 1) // 2
        colors = ['native'] * (count - lit) + [palette[(colored_offset + i) % len(palette)] for i in range(lit)]
        digest = hashlib.sha256(f'{version}:{batch_seed}:{name}:{count}'.encode()).digest()
        np.random.default_rng(int.from_bytes(digest[:16], 'little')).shuffle(colors)
        for (index, color) in enumerate(colors):
            assignments.append(dict(episode_index=len(assignments), partition=name, partition_index=index, enabled=color != 'native', color_name=color, color_rgb=list(HARD_LIGHT_COLORS[color]) if color != 'native' else None, batch_seed=batch_seed, policy_version=version))
        groups[name] = dict(total=count, native=count - lit, colored=lit, color_counts={c: colors.count(c) for c in palette})
        colored_offset += lit
    result = dict(policy_version=version, batch_seed=batch_seed, partitions=groups, assignments=assignments)
    result['schedule_sha256'] = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    for a in assignments:
        a['schedule_sha256'] = result['schedule_sha256']
    return result

def sample_colored_fill_light(assignment, seed):
    """Compatibility entry: all new Hard plans use the latest ICL053 dome."""
    if type(seed) is not int or seed < 0:
        raise ValueError('Light seed must be a nonnegative integer')
    if assignment['enabled']:
        name = assignment['color_name']
        if name not in HARD_LIGHT_COLORS or list(assignment['color_rgb']) != list(HARD_LIGHT_COLORS[name]):
            raise ValueError('Lighting color name and RGB disagree')
    return dict(assignment, seed=seed, prim_path=ICL053_DOME_PATH, application='icl053_hdr_dome', native_lights_modified=True, lighting_profile=ICL053_LIGHTING_POLICY, intensity=ICL053_INTENSITY, exposure_ev=ICL053_EXPOSURE_EV, texture=ICL053_TEXTURE, enable_color_temperature=ICL053_ENABLE_COLOR_TEMPERATURE)

def apply_colored_fill_light(stage, plan):
    """Compatibility entry for tasks that previously added a directional fill."""
    from pxr import UsdLux
    native = [str(prim.GetPath()) for prim in stage.Traverse() if prim.HasAPI(UsdLux.LightAPI) and str(prim.GetPath()) not in (ICL053_DOME_PATH, COLOR_LIGHT_PATH)]
    return apply_icl053_lighting(stage, plan, native)
ICL053_LIGHTING_POLICY = 'icl053_dome1000_preserve_room_v3'
ICL053_DOME_PATH = '/World/SharedHardICL053Light'
ICL053_INTENSITY = 1000.0
ICL053_EXPOSURE_EV = 0.0
ICL053_TEXTURE = 'Background/brown_photostudio_02_4k.hdr'
ICL053_ENABLE_COLOR_TEMPERATURE = False

def planned_lighting(assignment):
    color = assignment['color_rgb'] if assignment['enabled'] else [1.0, 1.0, 1.0]
    return dict(prim_path=ICL053_DOME_PATH, type='dome', policy_version=ICL053_LIGHTING_POLICY,
                intensity=ICL053_INTENSITY, exposure_ev=ICL053_EXPOSURE_EV,
                texture=ICL053_TEXTURE, color_name=assignment['color_name'], color_rgb=list(color))

def validate_planned_lighting(plan, episode_index, batch_seed):
    assignment = hard_lighting_assignment(episode_index, batch_seed)
    if (plan['lighting_generalization'] != assignment or
            plan['lighting'] != [planned_lighting(assignment)]):
        raise ValueError('Hard scene samplers must use the shared lighting plan')
    return assignment


def resolve_icl053_texture():
    import os
    from pathlib import Path
    root = os.environ.get('ASSETS_PATH') or os.environ.get('ROBODOJO_ASSET_ROOT')
    if not root:
        from env import global_configs
        root = global_configs.ASSETS_PATH
    texture = (Path(root).expanduser() / ICL053_TEXTURE).resolve()
    if not texture.is_file():
        raise FileNotFoundError(f'ICL053 lighting HDR not found: {texture}')
    return texture

def apply_icl053_lighting(stage, assignment, native_light_paths):
    """Match ICL053's HDR dome; author only inside the caller's owned layer."""
    from pxr import UsdGeom, UsdLux, Gf, Sdf
    expected_color = HARD_LIGHT_COLORS.get(assignment['color_name']) if assignment['enabled'] else None
    if (assignment['enabled'] and (expected_color is None or list(assignment['color_rgb']) != list(expected_color))
            or not assignment['enabled'] and assignment['color_name'] != 'native'):
        raise ValueError('Lighting color must match a shared palette entry')
    texture = resolve_icl053_texture()
    if stage.GetPrimAtPath(COLOR_LIGHT_PATH):
        stage.RemovePrim(COLOR_LIGHT_PATH)
        if stage.GetPrimAtPath(COLOR_LIGHT_PATH):
            UsdLux.LightAPI(stage.GetPrimAtPath(COLOR_LIGHT_PATH)).CreateIntensityAttr(0.0)
    native_light_paths = sorted(set(native_light_paths) | {str(prim.GetPath()) for prim in stage.Traverse() if prim.IsA(UsdLux.DomeLight) and str(prim.GetPath()) != ICL053_DOME_PATH})
    disabled = []
    preserved = []
    for path in native_light_paths:
        prim = stage.GetPrimAtPath(path)
        if not prim or path == ICL053_DOME_PATH:
            continue
        light = UsdLux.LightAPI(prim)
        if not prim.IsA(UsdLux.DomeLight):
            preserved.append(dict(prim_path=path, type=prim.GetTypeName(), intensity=float(light.GetIntensityAttr().Get() or 0.0), exposure_ev=float(light.GetExposureAttr().Get() or 0.0), color_rgb=list(light.GetColorAttr().Get())))
            continue
        disabled.append(dict(prim_path=path, base_intensity=float(light.GetIntensityAttr().Get() or 0.0), base_active=bool(prim.IsActive())))
        light.CreateIntensityAttr(0.0)
        if prim.IsA(UsdLux.DomeLight):
            prim.SetActive(False)
    dome = UsdLux.DomeLight.Define(stage, ICL053_DOME_PATH)
    dome.GetPrim().SetActive(True)
    UsdGeom.Xformable(dome.GetPrim()).MakeMatrixXform().Set(Gf.Matrix4d(1.0))
    color = assignment['color_rgb'] if assignment['enabled'] else [1.0, 1.0, 1.0]
    dome.CreateIntensityAttr(ICL053_INTENSITY)
    dome.CreateExposureAttr(ICL053_EXPOSURE_EV)
    dome.CreateColorAttr(Gf.Vec3f(*color))
    dome.CreateEnableColorTemperatureAttr(ICL053_ENABLE_COLOR_TEMPERATURE)
    dome.CreateTextureFileAttr(Sdf.AssetPath(str(texture)))
    record = dict(prim_path=ICL053_DOME_PATH, type='dome', policy_version=ICL053_LIGHTING_POLICY, color_name=assignment.get('color_name', 'native'), color_rgb=list(color), actual_intensity=float(dome.GetIntensityAttr().Get()), actual_exposure_ev=float(dome.GetExposureAttr().Get()), actual_color_rgb=list(dome.GetColorAttr().Get()), actual_enable_color_temperature=bool(dome.GetEnableColorTemperatureAttr().Get()), texture=str(texture), texture_sha256=hashlib.sha256(texture.read_bytes()).hexdigest(), disabled_native_lights=disabled, preserved_native_lights=preserved)
    if (record['actual_intensity'] != ICL053_INTENSITY
            or record['actual_exposure_ev'] != ICL053_EXPOSURE_EV
            or record['actual_color_rgb'] != list(color)
            or record['actual_enable_color_temperature'] != ICL053_ENABLE_COLOR_TEMPERATURE
            or dome.GetTextureFileAttr().Get().path != str(texture)
            or not dome.GetPrim().IsActive()):
        raise RuntimeError('ICL053 lighting readback failed')
    return record
