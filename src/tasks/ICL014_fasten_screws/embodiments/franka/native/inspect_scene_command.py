common['table'].update(size_m=layout['Table']['scale'],center_m=layout['Table']['default_pos'])
c.common=common
from pxr import UsdLux,UsdGeom
actual={'table':layout['Table'],'table_authority':'source experiment exactly, per latest user correction','object_initial':{label:{'position':c.pose(label)[0].tolist(),'rotation':c.pose(label)[1].tolist()} for label in c.bounds},'robot_bases':{s:list(ro.entity_origin_pose) for s,ro in robots.items()},'lights':[],'data_disk_free_bytes':os.statvfs('/root/autodl-tmp').f_bavail*os.statvfs('/root/autodl-tmp').f_frsize}
for p in stage.Traverse():
 if p.HasAPI(UsdLux.LightAPI):
  light=UsdLux.LightAPI(p);actual['lights'].append({'path':str(p.GetPath()),'type':p.GetTypeName(),'intensity':light.GetIntensityAttr().Get(),'exposure':light.GetExposureAttr().Get(),'color':list(light.GetColorAttr().Get())})
table=env.scene_manager._tables[0];bb=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(stage.GetPrimAtPath(table.prim_path)).ComputeAlignedRange();actual['table_world_bounds']=[list(bb.GetMin()),list(bb.GetMax())]
for kind in ['Rigid','Geometry']:
 for category,instances in layout.get(kind,{}).items():
  for inst in instances:
   if inst['label'] in c.bounds:assert np.linalg.norm(c.pose(inst['label'])[0]-inst['default_pos'])<.002
(RUNTIME/'pre_capture_scene.json').write_text(json.dumps(actual,indent=2))
print('SOURCE_SCENE_CHECK',json.dumps(actual),flush=True)
