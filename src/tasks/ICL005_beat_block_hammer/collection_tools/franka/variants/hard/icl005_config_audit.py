"""Audit source-owned geometry and configured Franka sensors without changing them."""
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def subset_equal(expected, actual):
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(k in actual and subset_equal(v, actual[k]) for k, v in expected.items())
    if isinstance(expected, (list, tuple)):
        return len(expected) == len(actual) and all(subset_equal(a, b) for a, b in zip(expected, actual))
    if isinstance(expected, (float, int)):
        return bool(np.isclose(expected, actual, atol=1e-8, rtol=1e-8))
    return expected == actual


def static_audit(out, common, layout):
    root = Path(__file__).resolve().parents[1]
    source = root / 'source/x5' / layout['icl005_layout']['source_episode']
    original = json.loads((source / 'official_layout.json').read_text())
    raw = yaml.safe_load((out / 'franka_config_input.yml').read_text())
    checks = {
        'exact_hardware_input': digest(out / 'franka_config_input.yml') == common['_sha256'],
        'franka_robot_matches_shared_input': subset_equal({k:v for k,v in raw['robot'].items() if k!='usd_path'}, common['robot']),
        'five_camera_settings_match_shared_input': subset_equal(raw['cameras'], common['cameras']),
        'stand_matches_shared_input': subset_equal(raw['camera_stand'], common['camera_stand']),
        'physics_matches_shared_input': subset_equal(raw['physics'], common['physics']),
        'source_table_exact': original['Table'] == layout['Table'],
        'source_task_objects_exact': original['Rigid'] == layout['Rigid'],
        'effective_table_snapshot_matches_source': np.allclose(common['table']['size_m'], original['Table']['scale']) and np.allclose(common['table']['center_m'], original['Table']['default_pos']),
    }
    overlay=common.get('_wrist_visual_overlay')
    checks['robot_asset_matches_configured_visual_composition'] = (
        overlay['source'] == raw['robot']['usd_path'] and digest(overlay['source']) == overlay['source_sha256']
        and common['robot']['usd_path'] == overlay['output'] and overlay['physics_modified'] is False
        and overlay['sensor_pose_modified'] is False
    ) if overlay else Path(common['robot']['usd_path']).resolve() == Path(raw['robot']['usd_path']).resolve()
    for key in ('Room', 'Ground', 'Background', 'Light'):
        checks['source_' + key + '_preserved'] = original.get(key) == layout.get(key)
    checks = {k: bool(v) for k, v in checks.items()}
    report = dict(passed=all(checks.values()), checks=checks, source_episode=layout['icl005_layout']['source_episode'],
                  source_layout=str(source / 'official_layout.json'), source_layout_sha256=digest(source / 'official_layout.json'),
                  shared_config=common['_source'], shared_config_sha256=common['_sha256'],
                  table_rule='User explicit override: exact per-source X5 Table; shared Franka/stand/cameras/clock unchanged',
                  shared_default_table=raw['table'], effective_source_table=layout['Table'])
    (out / 'config_conformance.json').write_text(json.dumps(report, indent=2) + '\n')
    if not report['passed']:
        raise ValueError('Source/hardware conformance failed: ' + str(checks))
    return report


def runtime_audit(out, env, common, layout, modalities):
    from pxr import Gf, Usd, UsdGeom
    from icl005_synchronization import pose_matrix

    stage = env.scene_manager.stage
    checks = {}
    records = {}

    # Read all active lights after every scene switch, including Hard -> Clean.
    # Clean's native room/background are the SAME authored assets as hard007;
    # use that source's explicit preserved-room records only after proving the
    # original Room and Background configurations equal this source's values.
    from icl005_lighting_audit import snapshot
    lighting = snapshot(env, out)
    records['lighting'] = lighting
    source_root = Path(__file__).resolve().parents[1] / 'source/x5'
    source_dir = source_root / layout['icl005_layout']['source_episode']
    active_lights = {v['path']: v for v in lighting['lights']
                     if v['active'] and v.get('visibility') != 'invisible' and (v.get('intensity') or 0) > 0}
    if layout['icl005_layout']['source_episode'].startswith('clean/'):
        from pxr import UsdShade
        original = json.loads((source_dir/'official_layout.json').read_text())
        reference_layout = json.loads((source_root/'hard/episode007/official_layout.json').read_text())
        reference = json.loads((source_root/'hard/episode007/hard_scene.json').read_text())['lighting'][0]
        checks['clean_room_reference_matches_source'] = all(original.get(k) == reference_layout.get(k) for k in ('Room','Background','Light'))
        expected_paths = {'/World/background'} | {v['prim_path'] for v in reference['preserved_native_lights']}
        checks['clean_exact_active_light_set'] = set(active_lights) == expected_paths
        background = active_lights.get('/World/background', {})
        checks['clean_source_background'] = (background.get('type') == 'DomeLight'
            and np.allclose(background.get('color_rgb', [0,0,0]), [1,1,1])
            and np.isclose(background.get('intensity', -1), original['Background']['intensity'])
            and np.isclose(background.get('exposure', -1), 0))
        texture = background.get('inputs:texture:file')
        checks['clean_source_hdr'] = bool(texture and Path(texture).name == original['Background']['default']
            and digest(texture) == reference['texture_sha256'])
        for expected in reference['preserved_native_lights']:
            actual = active_lights.get(expected['prim_path'], {})
            checks['clean_preserved_room_light'] = (actual.get('type') == expected['type']
                and np.allclose(actual.get('color_rgb',[0,0,0]), expected['color_rgb'])
                and np.isclose(actual.get('intensity',-1), expected['intensity'])
                and np.isclose(actual.get('exposure',-1), expected['exposure_ev']))
        source_result = json.loads((source_dir/'result.json').read_text())
        expected_color = source_result['visual_overrides']['color_rgb']
        table_prim = stage.GetPrimAtPath(env.scene_manager._tables[0].prim_path)
        material = UsdShade.MaterialBindingAPI(table_prim).ComputeBoundMaterial()[0]
        shader = material.ComputeSurfaceSource()[0]
        color = shader.GetInput('diffuseColor').Get()
        checks['clean_actual_bound_table_color_matches_source'] = color is not None and np.allclose(color, expected_color, atol=1e-6)
        records['clean_source_visuals'] = dict(actual_color=list(color) if color is not None else None,
            expected_color=expected_color, room_reference_source='hard/episode007',
            room_reference_sha256=digest(source_root/'hard/episode007/hard_scene.json'))
    else:
        source_hard = json.loads((source_dir/'hard_scene.json').read_text())['lighting'][0]
        expected_paths = {source_hard['prim_path']} | {v['prim_path'] for v in source_hard['preserved_native_lights']}
        checks['hard_exact_active_light_set'] = set(active_lights) == expected_paths

    def world(prim):
        return np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T

    table = env.scene_manager._tables[0]
    prim = stage.GetPrimAtPath(table.prim_path)
    transform = Gf.Transform(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    actual_table = dict(prim_path=table.prim_path, center=list(transform.GetTranslation()), scale=list(transform.GetScale()),
                        world_matrix=world(prim).tolist())
    expected_matrix = pose_matrix(layout['Table']['default_pos'] + layout['Table']['default_ori'])
    expected_matrix[:3, :3] = expected_matrix[:3, :3] @ np.diag(layout['Table']['scale'])
    checks['actual_table_geometry_matches_source'] = np.allclose(world(prim), expected_matrix, atol=2e-6, rtol=0)
    records['table'] = actual_table
    records['robots'] = {}
    for index, side in enumerate(('left', 'right')):
        path = f'/World/envs/env_0/robot{index}'
        actual = world(stage.GetPrimAtPath(path))
        spec = common['robot']['arms'][side]
        expected = pose_matrix(spec['base_pos'] + spec['base_quat_wxyz'])
        checks[side + '_actual_robot_base_matches_config'] = np.allclose(actual, expected, atol=2e-5, rtol=0)
        records['robots'][side] = dict(prim_path=path, actual_matrix=actual.tolist(), expected_matrix=expected.tolist())
    records['cameras'] = {}
    for name, path in modalities.camera_paths.items():
        prim = stage.GetPrimAtPath(path)
        camera = UsdGeom.Camera(prim)
        if name == 'cam_head':
            spec = common['cameras']['head']
            actual = world(prim)
        elif 'wrist' in name:
            spec = common['cameras']['wrist']
            actual = np.asarray(modalities.mounts[name][1])
        else:
            spec = common['cameras']['front'][name]
            actual = world(prim)
        expected = pose_matrix(spec['pos'] + spec['quat_wxyz'])
        optical = dict(focal_length_mm=camera.GetFocalLengthAttr().Get(),
                       horizontal_aperture_mm=camera.GetHorizontalApertureAttr().Get(),
                       vertical_aperture_mm=camera.GetVerticalApertureAttr().Get(),
                       clipping_range_m=list(camera.GetClippingRangeAttr().Get()))
        checks[name + '_pose_matches_config'] = np.allclose(actual, expected, atol=2e-5, rtol=0)
        checks[name + '_optics_match_config'] = all(np.allclose(optical[k], spec[k], atol=2e-5, rtol=0) for k in optical)
        names = list(env.camera_manager.camera_names[0])
        sensor = env.camera_manager.cameras[0][names.index(name)]
        resolution = list(sensor.get_resolution())
        checks[name + '_resolution_matches_config'] = resolution == spec['resolution']
        records['cameras'][name] = dict(prim_path=path, optics=optical, resolution=resolution,
                                       actual_matrix=actual.tolist(), expected_matrix=expected.tolist())
    checks['exactly_five_cameras'] = len(records['cameras']) == 5
    checks['actual_physics_dt_matches_config'] = abs(float(env.dt) - common['physics']['dt_s']) < 1e-10
    checks = {k: bool(v) for k, v in checks.items()}
    report = dict(passed=all(checks.values()), checks=checks, records=records, physics_dt_s=float(env.dt))
    (out / 'runtime_config_readback.json').write_text(json.dumps(report, indent=2) + '\n')
    if not report['passed']:
        raise ValueError('Actual scene config differs: ' + str({k: v for k, v in checks.items() if not v}))
    return report
