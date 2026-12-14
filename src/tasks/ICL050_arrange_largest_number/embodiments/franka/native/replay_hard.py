"""Replay source cloth and clutter with the current shared Franka lighting colors."""
from pathlib import Path
import copy,hashlib,json,sys

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def replay_hard(env,row,out):
    from pxr import Gf,Usd,UsdGeom,UsdLux,UsdPhysics
    from shared_runtime.table_appearance import apply_table_appearance
    from shared_runtime.hard_scene_usd import spawn_distractor
    from franka_config import load_task_bundle
    stage=env.scene_manager.stage;source=row['hard_scene'];plan=copy.deepcopy(source)
    table=env.scene_manager._tables[0];applied=apply_table_appearance(stage,table.prim_path,plan['table'],out)
    # Cloth, texture seed and pattern scale are taken from this exact source row.
    expected=source.get('applied_table',{}).get('texture_sha256')
    actual=sha(out/plan['table']['texture_file']) if plan['table'].get('texture_file') else None
    if expected:assert actual==expected,'Source cloth texture differs'
    if actual:applied['texture_sha256']=actual
    colors=load_task_bundle()['collection_profile']['lighting']['colors'];light=plan['lighting_generalization']
    original_light=copy.deepcopy(light);name=light.get('color_name')
    if name in colors:light['color_rgb']=colors[name]
    lighting=apply_shared_lighting(env,name if light.get('enabled') else 'white',out)
    for item in plan.get('distractors',[]):
        asset=item['asset'];p=Path(asset['resolved_path']);assert p.is_file() and sha(p)==asset['sha256'],str(p)
        for module in asset.get('runtime_shader_modules',{}).values():
            p=Path(module['path'].replace('/root/autodl-tmp/ouziyi/isaac51/',sys.prefix+'/'))
            assert p.is_file() and sha(p)==module['sha256'];module['path']=str(p)
        spawn_distractor(stage,item)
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
