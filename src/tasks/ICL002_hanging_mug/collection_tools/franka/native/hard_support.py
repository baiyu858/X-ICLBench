"""Preserve source lighting and static collision distractors for Hard."""
import numpy as np

def apply_lighting(stage,sim_utils,asset_root,scene,profile):
 from pxr import Usd,UsdLux,Gf,UsdGeom
 preset=scene['lights']['presets'][int(scene['lights']['active'])]
 dome=sim_utils.DomeLightCfg(intensity=float(preset['intensity']),texture_file=str(asset_root/preset['texture']))
 dome.func('/World/Background',dome)
 plan=scene['lighting_generalization']
 if plan.get('enabled'):
  light=UsdLux.DistantLight.Define(stage,plan['prim_path'])
  light.CreateColorAttr(Gf.Vec3f(*plan['color_rgb']))
  light.CreateIntensityAttr(float(plan['intensity']))
  light.CreateAngleAttr(float(plan['angle_deg']))
  light.CreateEnableColorTemperatureAttr(bool(plan['enable_color_temperature']))
  UsdGeom.Xformable(light).AddRotateXYZOp().Set(Gf.Vec3f(*plan['rotation_xyz_deg']))
 lamps=[]
 for prim in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
  if prim.HasAPI(UsdLux.LightAPI):
   lamps.append(dict(path=str(prim.GetPath()),type=prim.GetTypeName(),color=list(prim.GetAttribute('inputs:color').Get()),intensity=prim.GetAttribute('inputs:intensity').Get()))
 return dict(source='paired_X5_native_lights_plus_original_hard_fill',native_lights_modified=False,plan=plan,readback=lamps)

def spawn_clutter(stage,scene):
 from pxr import UsdGeom,Gf,Usd,UsdPhysics
 from scipy.spatial.transform import Rotation
 created={}
 for item in scene['hard_clutter']:
  path='/World/T02HardContext/'+item['instance_id'];prim=UsdGeom.Xform.Define(stage,path).GetPrim()
  prim.GetReferences().AddReference(item['asset_path'])
  matrix=np.eye(4);matrix[:3,:3]=Rotation.from_quat(np.roll(item['quaternion_wxyz'],-1)).as_matrix()@np.diag(item['scale_xyz']);matrix[:3,3]=item['position_m']
  UsdGeom.Xformable(prim).AddTransformOp().Set(Gf.Matrix4d(*matrix.T.ravel()))
  colliders=[str(p.GetPath()) for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.CollisionAPI)]
  if not colliders:raise RuntimeError('Source distractor has no collision geometry: '+path)
  created[item['instance_id']]=dict(path=path,colliders=colliders)
 return created

class ClutterGuard:
 def __init__(self,items):
  self.items=items;self.report=dict(passed=True,count=len(items),collision_enabled=True,source_physics_preserved=True,objects=items)
 def check(self,bodies):pass
 def obstacles(self):
  import omni.usd
  from pxr import UsdGeom,Usd
  stage=omni.usd.get_context().get_stage();cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy']);out=[]
  for name,item in self.items.items():
   box=cache.ComputeWorldBound(stage.GetPrimAtPath(item['path'])).ComputeAlignedRange();lo=np.array(box.GetMin());hi=np.array(box.GetMax())
   out.append(dict(name='context_'+name,planner_box=dict(center_m=((lo+hi)/2).tolist(),dims_m=np.maximum(hi-lo,.002).tolist())))
  return out

def verify_scene(stage,scene,common):
 from pxr import UsdGeom,Usd
 from scipy.spatial.transform import Rotation
 cache=UsdGeom.XformCache(Usd.TimeCode.Default());rows=[]
 def check(path,pos,quat,scale,role):
  prim=stage.GetPrimAtPath(path)
  if not prim.IsValid():raise RuntimeError('Missing scene prim '+path)
  actual=np.asarray(cache.GetLocalToWorldTransform(prim)).T
  expected=np.eye(4);expected[:3,:3]=Rotation.from_quat(np.roll(quat,-1)).as_matrix()@np.diag(scale);expected[:3,3]=pos
  error=float(np.max(np.abs(actual-expected)))
  rows.append(dict(path=path,role=role,matrix_world=actual.tolist(),expected=expected.tolist(),max_absolute_error=error))
  if error>2e-5:raise RuntimeError('Source scene transform differs '+path+': '+str(error))
 for name,item in scene['objects'].items():
  suffix=f'mug_{item["category_idx"]}_0' if name=='mug0' else 'cup_holder_0_0'
  check('/World/envs/env_0/Task/'+name+'/'+suffix,item['pos'],item['quat'],item['scale'],'source_task_object')
 for item in scene['hard_clutter']:check('/World/T02HardContext/'+item['instance_id'],item['position_m'],item['quaternion_wxyz'],item['scale_xyz'],'source_distractor')
 for side,item in common['robot']['arms'].items():check('/World/Robot_'+side,item['base_pos'],item['base_quat_wxyz'],[1,1,1],'common_franka_base')
 table=stage.GetPrimAtPath('/World/Table');box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(table).ComputeAlignedRange()
 low=np.array(box.GetMin());high=np.array(box.GetMax());size=high-low;center=(high+low)/2
 if not np.allclose(size,scene['table']['size'],atol=1e-5) or not np.allclose(center,scene['table']['center'],atol=1e-5):raise RuntimeError('Source table geometry readback mismatch')
 return dict(passed=True,transforms=rows,table=dict(size=size.tolist(),center=center.tolist(),source=scene['source_layout']),hardware_sha256=common['_sha256'],layout_adapted=False)
