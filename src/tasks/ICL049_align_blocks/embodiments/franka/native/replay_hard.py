"""Replay each source cloth, clutter and exact source illumination."""
from pathlib import Path
import copy,hashlib,json,sys

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def replay_hard(env,row,out):
    from pxr import Gf,Usd,UsdGeom,UsdLux,UsdPhysics
    from source_table_appearance import apply_table_appearance,write_table_texture
    from shared_runtime.hard_scene_usd import spawn_distractor
    from franka_config import load_task_bundle
    stage=env.scene_manager.stage;source=row['hard_scene'];plan=copy.deepcopy(source)
    # Keep every authored material's texture path immutable for the entire
    # resident lifetime, including old unbound RTX material networks.
    texture=None
    if plan['table'].get('texture_file'):
        import shutil
        texture=Path(__file__).resolve().parents[1]/'runtime/scene_state/textures'/(row['source_name']+'.png')
        write_table_texture(texture,plan['table'])
        shutil.copy2(texture,out/plan['table']['texture_file'])
    table=env.scene_manager._tables[0];applied=apply_table_appearance(stage,table.prim_path,plan['table'],out,texture_path=texture,material_key=row['source_name'])
    # Cloth, texture seed and pattern scale are taken from this exact source row.
    expected=source.get('applied_table',{}).get('texture_sha256')
    actual=sha(out/plan['table']['texture_file']) if plan['table'].get('texture_file') else None
    if expected:assert actual==expected,'Source cloth texture differs'
    if actual:applied['texture_sha256']=actual
    original_light=copy.deepcopy(plan.get('lighting_generalization',{}))
    lighting=apply_exact_source_lighting(env,source,out)
    pool=getattr(env,'_icl049_clutter_pool',{})
    for path in pool.values():UsdGeom.Imageable(stage.GetPrimAtPath(path)).MakeInvisible()
    for item in plan.get('distractors',[]):
        asset=item['asset'];p=Path(asset['resolved_path']);assert p.is_file() and sha(p)==asset['sha256'],str(p)
        for module in asset.get('runtime_shader_modules',{}).values():
            p=Path(module['path'].replace('/root/autodl-tmp/ouziyi/isaac51/',sys.prefix+'/'))
            assert p.is_file() and sha(p)==module['sha256'];module['path']=str(p)
        key=asset['sha256'];path='/World/ICL049ClutterPool/a_'+key[:24]
        item['source_prim_path']=item['prim_path'];item['prim_path']=path
        if key in pool:
            root=stage.GetPrimAtPath(path);assert root
            ops=UsdGeom.Xformable(root).GetOrderedXformOps()
            for op in ops:
                if op.GetOpType()==UsdGeom.XformOp.TypeTranslate:op.Set(Gf.Vec3d(*item['position_xyz_m']))
                elif op.GetOpType()==UsdGeom.XformOp.TypeRotateZ:op.Set(item['yaw_deg'])
                elif op.GetOpType()==UsdGeom.XformOp.TypeScale:op.Set(Gf.Vec3f(*([item['scale']]*3)))
            UsdGeom.Imageable(root).MakeVisible()
            from shared_runtime.hard_scene_usd import world_bounds,exact_visible_bounds
            bounds_fn=exact_visible_bounds if (asset.get('exact_support_geometry') or asset.get('runtime_bounds_method')=='certified_mesh_vertices') else world_bounds
            lo,hi=bounds_fn(stage,path);item['actual_bounds_world_m']=[lo.tolist(),hi.tolist()]
            assert abs(lo[2]-item['position_xyz_m'][2])<.003
        else:
            spawn_distractor(stage,item);pool[key]=path
    env._icl049_clutter_pool=pool
    reference=[]
    extension=row['layout'].get('ReferenceClutter')
    if extension:
        for item in extension['objects']:
            p=Path(item['usd_path']);assert p.is_file() and sha(p)==item['asset_sha256']
            root=UsdGeom.Xform.Define(stage,'/World/FrankaReferenceClutter/'+item['name'])
            root.AddTranslateOp().Set(Gf.Vec3d(*item['position_xyz_m']));q=item['quaternion_wxyz']
            root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(q[0],Gf.Vec3d(*q[1:])))
            root.AddScaleOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*item['scale_xyz']))
            asset=stage.DefinePrim(str(root.GetPath())+'/Asset','Xform');assert asset.GetReferences().AddReference(str(p))
            for prim in Usd.PrimRange(asset):
                assert not prim.IsA(UsdGeom.Camera) and not prim.HasAPI(UsdLux.LightAPI)
                if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Set(False)
                if prim.HasAPI(UsdPhysics.CollisionAPI):UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)
            reference.append(copy.deepcopy(item))
    plan.update(source_lighting_generalization=original_light,franka_lighting_applied=lighting,applied_table=applied,reference_clutter_replayed=reference)
    (out/'hard_scene.json').write_text(json.dumps(plan,indent=2)+'\n')
    return {'source_cloth_replayed':True,'source_clutter_replayed':True,'distractors':len(plan.get('distractors',[])),'reference_clutter_count':len(reference),'table_style':plan['table']['style'],'lighting':lighting}


def apply_shared_lighting(env,color_name,out):
    from pxr import Gf,UsdGeom,UsdLux
    from franka_config import load_task_bundle
    profile=load_task_bundle()['collection_profile']['lighting'];color=profile['colors'][color_name]
    stage=env.scene_manager.stage;lights=profile['lights'];background=stage.GetPrimAtPath(lights['background']['prim_path'])
    assert background and background.HasAPI(UsdLux.LightAPI),'Missing common background light'
    rooms=[p for p in stage.Traverse() if p.IsA(UsdLux.RectLight) and '/Rooms/' in str(p.GetPath())]
    assert len(rooms)==1,'Expected exactly one native room RectLight'
    roles=[('room_rect',rooms[0]),('background',background)];allowed={str(p.GetPath()) for _,p in roles}
    unexpected=[str(p.GetPath()) for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI) and str(p.GetPath()) not in allowed and float(UsdLux.LightAPI(p).GetIntensityAttr().Get() or 0)>0]
    assert not unexpected,'Unaccounted active scene lights: '+str(unexpected)
    records=[];cache=UsdGeom.XformCache()
    for role,prim in roles:
        api=UsdLux.LightAPI(prim);api.CreateIntensityAttr(float(lights[role]['intensity']));api.CreateColorAttr(Gf.Vec3f(*color));api.CreateEnableColorTemperatureAttr(False)
        actual=list(api.GetColorAttr().Get());intensity=float(api.GetIntensityAttr().Get())
        assert intensity==float(lights[role]['intensity']) and all(abs(a-b)<1e-6 for a,b in zip(actual,color))
        records.append({'role':role,'prim_path':str(prim.GetPath()),'type':prim.GetTypeName(),'intensity':intensity,'color_rgb':actual,'exposure_ev':float(api.GetExposureAttr().Get() or 0.),'enable_color_temperature':bool(api.GetEnableColorTemperatureAttr().Get()),'world_transform':[list(r) for r in cache.GetLocalToWorldTransform(prim)]})
    report={'preset':color_name,'common_profile':'collection_profile.yml.lighting','lights':records,'room_geometry_preserved':True,'exposure_overridden':False,'passed':True}
    (out/'lighting_used.json').write_text(json.dumps(report,indent=2)+'\n');return report


def apply_exact_source_lighting(env,source,out):
    from pxr import Gf,Sdf,UsdGeom,UsdLux
    stage=env.scene_manager.stage;records=[]
    for lamp in source['lighting']:
        for old in lamp.get('disabled_native_lights',[]):
            prim=stage.GetPrimAtPath(old['prim_path']);assert prim
            UsdLux.LightAPI(prim).GetIntensityAttr().Set(0.)
        for old in lamp.get('preserved_native_lights',[]):
            candidates=[p for p in stage.Traverse() if p.IsA(UsdLux.RectLight) and '/Rooms/' in str(p.GetPath())]
            assert len(candidates)==1
            api=UsdLux.LightAPI(candidates[0]);api.GetIntensityAttr().Set(old['intensity']);api.GetExposureAttr().Set(old['exposure_ev']);api.GetColorAttr().Set(Gf.Vec3f(*old['color_rgb']))
        p=UsdLux.DomeLight.Define(stage,lamp['prim_path']);p.GetIntensityAttr().Set(lamp['actual_intensity']);p.GetExposureAttr().Set(lamp['actual_exposure_ev']);p.GetColorAttr().Set(Gf.Vec3f(*lamp['actual_color_rgb']));p.GetEnableColorTemperatureAttr().Set(lamp['actual_enable_color_temperature'])
        texture=Path(__file__).resolve().parents[1]/'assets/shared/runtime_base/Background'/Path(lamp['texture']).name
        assert sha(texture)==lamp['texture_sha256']
        p.GetTextureFileAttr().Set(Sdf.AssetPath(str(texture)))
        records.append(dict(source=lamp,local_texture=str(texture),actual_color=list(p.GetColorAttr().Get()),actual_intensity=p.GetIntensityAttr().Get()))
    result={'source_preserved':True,'lights':records,'passed':True}
    (out/'lighting_used.json').write_text(json.dumps(result,indent=2));return result
