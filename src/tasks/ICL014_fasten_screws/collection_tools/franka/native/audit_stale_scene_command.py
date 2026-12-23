assert not c.capture
active={str(o.usd_prim_path) for o in geometry.values()};parents=['/World/envs/env_0/geometry/factory_bolt','/World/envs/env_0/geometry/camera_stand']
rows=[]
for path in parents:
 prim=stage.GetPrimAtPath(path)
 if prim:
  for child in prim.GetChildren():rows.append({'path':str(child.GetPath()),'active':str(child.GetPath()) in active,'valid':child.IsValid(),'colliders':sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(child))})
(RUNTIME/'stale_scene_audit.json').write_text(json.dumps({'active':sorted(active),'objects':rows,'scene_manager_geometry':list(sm.get_objects(env_ids=[0],object_type='geometry'))},indent=2))
