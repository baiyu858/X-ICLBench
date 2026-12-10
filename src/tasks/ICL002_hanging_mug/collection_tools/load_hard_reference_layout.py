"""Read and instantiate T02 real-reference Hard layouts without seed resampling.

This module does not start Isaac Sim, execute actions, or change task rewards.
Call apply_layout only after the caller owns a live USD stage.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse
from copy import deepcopy
import json
from pathlib import Path
import numpy as np

def target_mug_category(obj):
    """Resolve an explicit official mug category without guessing other IDs as 4."""
    category = obj.get('category_idx')
    directory = Path(obj.get('asset_path', '')).parent.name
    path_category = int(directory) if directory.isdigit() else None
    if category is not None:
        category = int(category)
        if path_category is not None and category != path_category:
            raise ValueError('Mug category does not match its asset path')
        return category
    if path_category is not None:
        return path_category
    aliases = {'mug_wide_pink_handle': 8, 'mug_printed_cylinder': 4}
    if obj.get('asset_id') not in aliases:
        raise ValueError('Unknown Hard mug category: ' + str(obj.get('asset_id')))
    return aliases[obj['asset_id']]

def load_layout(path):
    path = Path(path).resolve()
    data = _public_loads(path.read_text())
    root = path.parent.parent
    if data.get('schema_version') != 't02_real_hard_layout_v1':
        raise ValueError('Unsupported T02 real Hard layout schema')
    if data.get('units') != 'metres' or data.get('quaternion_order') != 'wxyz':
        raise ValueError('Expected metre units and wxyz quaternions')
    if data.get('segmentation_warnings') or len(data['objects']) != data['expected_object_count']:
        raise ValueError('Incomplete observed asset inventory; inspect segmentation warnings')
    names = set()
    for item in data['objects']:
        if item['instance_id'] in names:
            raise ValueError('Duplicate scene instance name')
        names.add(item['instance_id'])
        p = np.asarray(item['position_m'])
        q = np.asarray(item['quaternion_wxyz'])
        s = np.asarray(item['scale_xyz'])
        if p.shape != (3,) or q.shape != (4,) or s.shape != (3,):
            raise ValueError('Invalid pose dimensions')
        if not all((np.isfinite(v).all() for v in [p, q, s])) or np.any(s <= 0) or abs(np.linalg.norm(q) - 1) > 1e-05:
            raise ValueError(f"Invalid metric pose for {item['instance_id']}")
        asset = (root / item['asset_path']).resolve()
        if not asset.is_file():
            raise FileNotFoundError(asset)
    matrix = np.asarray(data['camera']['camera_to_sim_world'])
    inverse = np.asarray(data['coordinate_frame']['sim_world_to_camera'])
    if matrix.shape != (4, 4) or not np.allclose(matrix @ inverse, np.eye(4), atol=1e-07):
        raise ValueError('Camera/world transforms do not invert')
    texture = data.get('table', {}).get('texture_path')
    if texture and (not Path(texture).is_absolute()):
        data['table']['texture_path'] = str((root / texture).resolve())
    return (data, root)

def apply_layout(stage, path, parent='/World/RealHardLayout', roles=('target', 'fixture', 'distractor'), include_cloth=True, table_path='/World/Table', include_lighting=True):
    """Attach world-frame instances under an identity parent; never delete old objects.

    With an existing native TaskEnv, initialize its mug/rack from
    native_task_layout(), then call roles=('distractor',) to avoid duplicates.
    The caller must check measured post-settle poses and planning collisions.
    """
    from pxr import Usd, UsdGeom, UsdPhysics, Gf
    from scipy.spatial.transform import Rotation
    (data, root) = load_layout(path)
    if stage.GetPrimAtPath(parent):
        raise ValueError(f'Layout parent already exists: {parent}')
    UsdGeom.Xform.Define(stage, parent)
    created = {}
    for item in data['objects']:
        if item['role'] not in roles:
            continue
        prim = UsdGeom.Xform.Define(stage, parent + '/' + item['instance_id']).GetPrim()
        prim.GetReferences().AddReference(str((root / item['asset_path']).resolve()))
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat(np.roll(item['quaternion_wxyz'], -1)).as_matrix() @ np.diag(item['scale_xyz'])
        matrix[:3, 3] = item['position_m']
        UsdGeom.Xformable(prim).AddTransformOp().Set(Gf.Matrix4d(*matrix.T.ravel()))
        if item['role'] in ('target', 'fixture'):
            for child in Usd.PrimRange(prim):
                if child.IsA(UsdGeom.Mesh) and '/collision' in str(child.GetPath()):
                    UsdPhysics.CollisionAPI.Apply(child)
            if item['role'] == 'target':
                UsdPhysics.RigidBodyAPI.Apply(prim).CreateRigidBodyEnabledAttr(True)
                UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(0.25)
        created[item['instance_id']] = str(prim.GetPath())
    if include_cloth:
        if data['table'].get('appearance_interface') == 'shared_runtime.table_appearance.apply_table_appearance':
            from core.common.table_appearance import sample_table_appearance, apply_table_appearance
            appearance = sample_table_appearance(0, {'styles': [data['table']['style']]})
            apply_table_appearance(stage, table_path, appearance, root, texture_path=data['table']['texture_path'])
        else:
            prim = UsdGeom.Xform.Define(stage, parent + '/ReferenceCloth').GetPrim()
            prim.GetReferences().AddReference(str((root / data['table']['asset_path']).resolve()))
    if include_lighting and 'lighting_generalization' in data:
        from core.common.hard_lighting import apply_colored_fill_light
        apply_colored_fill_light(stage, data['lighting_generalization'])
    return dict(session=data['session'], prim_paths=created, task_goal=data['task_goal'], camera=data['camera'], validation=data['validation'])

def native_task_layout(path, template):
    """Create the standard RoboDojo JSON for task assets; append clutter separately."""
    (data, _) = load_layout(path)
    base = deepcopy(_public_loads(Path(template).read_text()))
    category = target_mug_category(next((o for o in data['objects'] if o['instance_id'] == 'mug0')))
    mug = deepcopy(next((m for m in base['Rigid']['mug'] if m['category_idx'] == category), base['Rigid']['mug'][0]))
    rack = deepcopy(base['Geometry']['cup_holder'][0])
    for (label, item) in [('mug0', mug), ('cup_holder', rack)]:
        pose = next((o for o in data['objects'] if o['instance_id'] == label))
        item.update(label=label, category_idx=target_mug_category(pose) if label == 'mug0' else 0, default_pos=pose['position_m'], default_ori=pose['quaternion_wxyz'], scale=pose['scale_xyz'], qpos=pose['quaternion_wxyz'], rotate_rand=False, rotate_deg=0, xlim=[pose['position_m'][0]] * 2, ylim=[pose['position_m'][1]] * 2)
    base['Rigid'] = {'mug': [mug]}
    base['Geometry']['cup_holder'] = [rack]
    return base

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('layout', type=Path)
    p.add_argument('--native-template', type=Path)
    p.add_argument('--native-output', type=Path)
    args = p.parse_args()
    (data, _) = load_layout(args.layout)
    if args.native_output:
        if args.native_template is None:
            p.error('--native-output requires --native-template')
        args.native_output.write_text(json.dumps(native_task_layout(args.layout, args.native_template), indent=2) + '\n')
    print(json.dumps(dict(session=data['session'], objects=len(data['objects']), schema=data['schema_version'], source=data['source']['video'], planning_ready=data['validation']['planning_ready'])))
if __name__ == '__main__':
    main()
