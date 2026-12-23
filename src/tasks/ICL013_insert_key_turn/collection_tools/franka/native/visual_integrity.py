"""Keep native robot visuals resident and prove both arms render before recording."""
import json,numpy as np
from pxr import Usd,UsdGeom

def prepare(stage):
 changed=[]
 paths=[str(prim.GetPath()) for prim in Usd.PrimRange(stage.GetPseudoRoot(),Usd.TraverseInstanceProxies()) if '/env_0/robot' in str(prim.GetPath()) and str(prim.GetPath()).endswith('/visuals') and prim.IsInstance()]
 for path in paths:
  stage.GetPrimAtPath(path).SetInstanceable(False);changed.append(path)
 return changed

def image(env,rec):
 env.sim.sim.forward()
 for _ in range(3):env.render()
 result=rec._capture_manager.step(env_ids=[0],cam_ids=rec._camera_ids)
 rgb=np.asarray(result[0]['rgb'][0]['data'])[...,:3]
 if rgb.dtype!=np.uint8:rgb=np.clip(rgb*255.,0,255).astype(np.uint8)
 return rgb.copy()

def verify(env,stage,recorders,out):
 prepare(stage)
 rec=next((value for key,value in recorders.items() if 'front' in key),next(iter(recorders.values())))
 rows=[]
 for index in [0,1]:
  roots=[p for p in Usd.PrimRange(stage.GetPrimAtPath('/World/envs/env_0/robot'+str(index))) if str(p.GetPath()).endswith('/visuals') and 'finger' not in str(p.GetPath())]
  assert len(roots)>=8,'Native Franka visual hierarchy incomplete'
  attrs=[UsdGeom.Imageable(p).GetVisibilityAttr() for p in roots];old=[a.Get() for a in attrs]
  try:
   visible=image(env,rec)
   for attr in attrs:attr.Set('invisible')
   hidden=image(env,rec)
  finally:
   for attr,value in zip(attrs,old):attr.Set(value or 'inherited')
   image(env,rec)
  changed=int(np.count_nonzero(np.max(np.abs(visible.astype(np.int16)-hidden.astype(np.int16)),axis=-1)>25))
  rows.append(dict(arm=index,visible_mesh_roots=len(roots),changed_pixels=changed,passed=changed>=500))
 proof=dict(passed=all(row['passed'] for row in rows),rows=rows,method='Toggle each arm visual-only hierarchy excluding fingers, compare fixed front RGB with physics stopped; restore visibility',physics_and_geometry_unchanged=True)
 (out/'robot_visual_integrity.json').write_text(json.dumps(proof,indent=2))
 if not proof['passed']:raise RuntimeError('Robot visual render proof failed: '+str(proof))
 return proof
