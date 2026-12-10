"""Task-local visual color overrides shared by T11 Hard capture and preview."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
TASK_COLOR_FACTOR = 0.16

def task_appearance_identity():
    import hashlib
    from pathlib import Path
    return dict(policy='t11_darker_task_diffuse_v1', factor=TASK_COLOR_FACTOR, implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

def darken_task_materials(env, factor=TASK_COLOR_FACTOR):
    from pxr import Usd, UsdGeom, UsdShade, Gf, Sdf
    stage = env.scene_manager.stage
    color_changes = []
    if factor != 1.0:
        seen = set()
        for obj in env.scene_manager.get_objects(env_ids=[0], object_type='rigid').values():
            if obj.instance_config.get('label') not in ('charger', 'socket'):
                continue
            for prim in Usd.PrimRange(stage.GetPrimAtPath(obj.prim_path)):
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                mat = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
                if not mat or str(mat.GetPath()) in seen:
                    continue
                seen.add(str(mat.GetPath()))
                for child in Usd.PrimRange(mat.GetPrim()):
                    if not child.IsA(UsdShade.Shader):
                        continue
                    shader = UsdShade.Shader(child)
                    for name in ('diffuseColor', 'diffuse_color_constant', 'base_color_factor'):
                        inp = shader.GetInput(name)
                        if not inp:
                            continue
                        connection = inp.GetConnectedSource()
                        if connection:
                            texture = UsdShade.Shader(connection[0].GetPrim())
                            if texture.GetIdAttr().Get() != 'UsdUVTexture':
                                raise RuntimeError('Unsupported diffuse texture graph: ' + str(child.GetPath()))
                            scale = texture.GetInput('scale')
                            previous = scale.Get() if scale and scale.Get() is not None else (1.0, 1.0, 1.0, 1.0)
                            value = [float(v) * factor for v in previous[:3]] + [float(previous[3])]
                            texture.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*value))
                        else:
                            previous = inp.Get()
                            if previous is None:
                                continue
                            value = [float(v) * factor for v in previous]
                            inp.Set(Gf.Vec3f(*value))
                        color_changes.append(dict(object=obj.instance_config['label'], shader=str(child.GetPath()), input=name, factor=factor))
        if not color_changes:
            raise RuntimeError('No task diffuse materials were modified')
    return dict(**{**task_appearance_identity(), 'factor': factor}, changes=color_changes)
