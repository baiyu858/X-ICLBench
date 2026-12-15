"""Read back the retained sample scene without advancing its physics clock."""
import hashlib
import json
import numpy as np
from pathlib import Path
from pxr import Usd, UsdGeom
from franka_config import load_task_bundle

env = collect._RESIDENT['env']
stage = env.scene_manager.stage
common = load_task_bundle()['common']
active = json.loads((B / 'reports/active_sample.json').read_text())
out = B / 'attempts' / active['attempt']
row = json.loads((out / 'result.json').read_text())['plan_case']
source = json.loads(Path(row['source_hard_scene']).read_text())
names = list(env.camera_manager.camera_names[0])
cameras = {}
for name, camera in zip(names, env.camera_manager.cameras[0]):
    if name == 'cam_head': expected = common['cameras']['head']
    elif 'wrist' in name: expected = common['cameras']['wrist']
    else: expected = common['cameras']['front'][name]
    prim = stage.GetPrimAtPath(camera.prim_path)
    values = {k:float(prim.GetAttribute(k).Get()) for k in ['focalLength','horizontalAperture','verticalAperture']}
    for key, field in [('focalLength','focal_length_mm'),('horizontalAperture','horizontal_aperture_mm'),('verticalAperture','vertical_aperture_mm')]:
        assert abs(values[key] - expected[field]) < 2e-5, (name,key,values[key],expected[field])
    values['clipping_range_m'] = list(prim.GetAttribute('clippingRange').Get())
    assert np.allclose(values['clipping_range_m'],expected['clipping_range_m'],atol=1e-6)
    values['resolution'] = list(camera.get_resolution())
    assert values['resolution'] == [640,480]
    values['prim_path'] = str(prim.GetPath())
    values['camera_to_world'] = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T.tolist()
    if 'wrist' not in name: assert np.allclose(np.asarray(values['camera_to_world'])[:3,3],expected['pos'],atol=1e-6)
    cameras[name] = values
assert len(cameras) == 5
room = str(env.scene_manager._rooms[0].prim_path)
preserved = []
for light in source['lighting']:
    for item in light.get('preserved_native_lights',[]):
        suffix = item['prim_path'].split('/simple_room/',1)[1]
        path = room + '/simple_room/' + suffix
        prim = stage.GetPrimAtPath(path); assert prim and prim.IsActive(),path
        actual = {k:prim.GetAttribute('inputs:'+k).Get() for k in ['intensity','exposure','color']}
        assert abs(actual['intensity']-item['intensity']) < 1e-5
        assert abs(actual['exposure']-item['exposure_ev']) < 1e-5
        assert np.allclose(actual['color'],item['color_rgb'])
        actual['color'] = list(actual['color']); preserved.append(dict(path=path,**actual))
result = dict(passed=True,source_episode=row['source_episode'],cameras=cameras,
              preserved_room_lights=preserved,active_scenes=1,physics_step=int(env.sim.sim.current_time_step_index))
(out / 'sensor_scene_readback.json').write_text(json.dumps(result,indent=2))
