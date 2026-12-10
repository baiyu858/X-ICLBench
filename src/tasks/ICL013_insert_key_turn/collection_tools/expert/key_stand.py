"""Task-local plastic, static open groove; the key remains a free rigid body."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import numpy as np
from scipy.spatial.transform import Rotation
STAND_VERSION = 'plastic_open_key_groove_v2'

def supported_key_layout(layout, vertices):
    """Derive a recorded reset layout without changing human source layouts."""
    from core.common.camera_stand import ensure_camera_stand
    result = ensure_camera_stand(layout)
    key = next((item for group in result['Rigid'].values() for item in group if item.get('label') == 'key'))
    vertices = np.asarray(vertices, dtype=float)
    (low, high) = (vertices.min(axis=0), vertices.max(axis=0))
    if not np.isfinite(vertices).all() or np.any(high <= low):
        raise ValueError('Key support requires a finite nondegenerate local hull')
    table = result['Table']
    table_z = float(table['default_pos'][2] + table['scale'][2] / 2)
    original = copy.deepcopy(key)
    q = np.asarray(key['default_ori'])
    x = Rotation.from_quat(np.roll(q, -1)).as_matrix()[:, 0]
    yaw = float(np.arctan2(x[1], x[0])) if np.linalg.norm(x[:2]) > 1e-06 else 0.0
    r = Rotation.from_euler('z', yaw)
    quat = np.roll(r.as_quat(), 1).tolist()
    position = [float(value) for value in (*key['default_pos'][:2], table_z + 0.0065 - low[2])]
    for name in ('default_ori', 'qpos'):
        key[name] = quat.copy()
    key['default_pos'] = position
    for (i, name) in enumerate(('xlim', 'ylim', 'zlim')):
        key[name] = [position[i]] * 2
    (key['rotate_rand'], key['rotate_deg']) = (False, 0)
    key['need_check_stable'] = False
    meta = dict(version=STAND_VERSION, source_key_pose=dict(position_m=original['default_pos'], quaternion_wxyz=original['default_ori']), position_m=[*position[:2], table_z], quaternion_wxyz=quat, key_position_m=position, key_quaternion_wxyz=quat, table_z_m=table_z, local_low_m=low.tolist(), local_high_m=high.tolist(), floor_height_m=0.006, groove_depth_m=0.008, clearance_per_side_m=0.0006, key_is_dynamic=True, pose_override='reset_only_upright_key; original XY retained')
    return (result, meta)

def stand_boxes(meta):
    (low, high) = (np.array(meta['local_low_m']), np.array(meta['local_high_m']))
    inner = high[:2] - low[:2] + 0.0012
    center = (high[:2] + low[:2]) / 2
    wall = 0.005
    boxes = [('floor', [0, 0, 0.003], [max(0.07, inner[0] + 0.02), max(0.06, inner[1] + 0.02), 0.006])]
    for axis in range(2):
        for sign in (-1, 1):
            c = [*center, 0.01]
            c[axis] += sign * (inner[axis] + wall) / 2
            size = [inner[0] + 2 * wall, inner[1] + 2 * wall, 0.008]
            size[axis] = wall
            boxes.append((f'wall_{axis}_{sign + 1}', c, size))
    return boxes

def author_key_stand(stage, meta, root='/World/T13KeyStand'):
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade
    frame = UsdGeom.Xform.Define(stage, root)
    frame.AddTranslateOp().Set(Gf.Vec3d(*meta['position_m']))
    q = meta['quaternion_wxyz']
    frame.AddOrientOp().Set(Gf.Quatf(q[0], Gf.Vec3f(*q[1:])))
    frame.GetPrim().CreateAttribute('t13:standVersion', Sdf.ValueTypeNames.String).Set(STAND_VERSION)
    from .appearance import srgb_to_linear
    plastic_rgb = Gf.Vec3f(*srgb_to_linear((0.62, 0.73, 0.77)))
    material = UsdShade.Material.Define(stage, root + '/Looks/MattePlastic')
    shader = UsdShade.Shader.Define(stage, str(material.GetPath()) + '/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    for (name, kind, value) in [('diffuseColor', Sdf.ValueTypeNames.Color3f, plastic_rgb), ('opacity', Sdf.ValueTypeNames.Float, 1.0), ('roughness', Sdf.ValueTypeNames.Float, 0.58), ('ior', Sdf.ValueTypeNames.Float, 1.49), ('metallic', Sdf.ValueTypeNames.Float, 0.0)]:
        shader.CreateInput(name, kind).Set(value)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    paths = []
    for (name, center, size) in stand_boxes(meta):
        cube = UsdGeom.Cube.Define(stage, root + '/' + name)
        cube.CreateSizeAttr(1.0)
        cube.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
        cube.AddScaleOp().Set(Gf.Vec3d(*map(float, size)))
        cube.CreateDisplayColorAttr([plastic_rgb])
        cube.CreateDisplayOpacityAttr([1.0])
        UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        cube.GetPrim().CreateAttribute('physxCollision:contactOffset', Sdf.ValueTypeNames.Float).Set(0.0002)
        cube.GetPrim().CreateAttribute('physxCollision:restOffset', Sdf.ValueTypeNames.Float).Set(0.0)
        paths.append(str(cube.GetPath()))
    return paths
