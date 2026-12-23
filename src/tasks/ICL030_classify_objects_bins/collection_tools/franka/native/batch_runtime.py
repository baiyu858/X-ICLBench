"""Same-topology source switching; no stage/robot/camera reconstruction."""
import copy,hashlib,json,os,time
import numpy as np
from scipy.spatial.transform import Rotation
from source_io import read_json

def rebind_physics(c):
 import torch
 assert not c.capture
 started=time.perf_counter();stage_identity=id(c.stage);robot_identity={k:id(v) for k,v in c.robots.items()};products=[str(x) for x in c.env.capture_manager.tiled_render_products]
 c.body_observer=None
 c.env.sim.sim.reset()
 # A broad USD resync may clear PLAY callbacks; reinitialize the existing articulation objects explicitly.
 for asset in c.rm.robot_key:
  asset._invalidate_initialize_callback(None);asset._initialize_callback(None)
 import builtins
 if builtins.ISAACLAB_CALLBACK_EXCEPTION is not None:
  error=builtins.ISAACLAB_CALLBACK_EXCEPTION;builtins.ISAACLAB_CALLBACK_EXCEPTION=None;raise error
 for obj in c.rigid.values():obj.initialize()
 # Establish a real physics boundary before reusing CUDA tensor observations.
 c.env.sim.sim.step(render=False);torch.cuda.synchronize();c.env.sim.scene.update(dt=.004);c.env.sim.sim.forward()
 for robot in c.robots.values():assert np.isfinite(np.asarray(c.rm.get_joint(robot)[0])).all()
 from batched_observation import install
 c.body_observer_qualified=install(c)
 receipt={'worker_pid':os.getpid(),'same_stage':id(c.stage)==stage_identity,'same_robot_objects':robot_identity=={k:id(v) for k,v in c.robots.items()},'same_camera_products':products==[str(x) for x in c.env.capture_manager.tiled_render_products],'wall_s':time.perf_counter()-started,'policy':'Rebind native views after visual layer recomposition; current stage/scene, robots, planners and render products retained'}
 (c.TASK/'reports/last_physics_view_rebind.json').write_text(json.dumps(receipt,indent=2));return receipt

def reset(c):
 import torch
 from franka_config import apply_native_home
 assert not c.capture
 c.held=None
 if getattr(c,'body_observer',None) is not None:c.body_observer.invalidate()
 apply_native_home(c.env,c.common,['left','right'])
 for side in c.robots:c.targets[side]=c.home[side].copy();c.grips[side]=.04
 for kind in ['Geometry','Rigid']:
  for group in c.layout.get(kind,{}).values():
   for spec in group:
    label=spec['label']
    if label not in c.objects:continue
    obj=c.objects[label];obj.set_world_pose(torch.tensor(spec['default_pos'],dtype=torch.float32),torch.tensor(spec['default_ori'],dtype=torch.float32))
    if kind=='Rigid':obj.set_linear_velocity(torch.zeros(3));obj.set_angular_velocity(torch.zeros(3))
 c.env.sim.scene.write_data_to_sim();c.env.sim.sim.forward();c.env.sim.scene.update(dt=.004)
 c.frames=0;c.step=0;c.report={};c.diagnostic_rows=[];c.diagnostic_samples=[]
 if hasattr(c,'out'):del c.out
 c.tick('source_reset_settle',18)
 c.frames=0;c.step=0

def select_case(c,case,adjustments=None):
 assert not c.capture and case.split('/')[0] in ('clean','hard')
 began=time.perf_counter();effective=json.loads((c.TASK/'inputs/franka'/case/'effective_scene.json').read_text())
 assert hashlib.sha256(__import__('pathlib').Path(effective['original_layout']).read_bytes()).hexdigest()==effective['original_layout_sha256']
 layout=copy.deepcopy(effective['effective_layout']);adaptations=copy.deepcopy(effective.get('semantic_preserving_adjustments',[]))
 for change in adjustments or []:
  for group in layout['Rigid'].values():
   for inst in group:
    if inst['label']!=change['object']:continue
    before=copy.deepcopy(inst);q=np.asarray(inst['default_ori']);delta=float(change.get('yaw_delta_rad',0));rot=Rotation.from_euler('z',delta)*Rotation.from_quat(q[[1,2,3,0]]);inst['default_ori']=rot.as_quat()[[3,0,1,2]].tolist();inst['qpos']=inst['default_ori']
    offset=np.asarray(change.get('position_delta_m',[0,0,0]),float);assert np.linalg.norm(offset)<=.050001 and abs(offset[2])<1e-9;inst['default_pos']=(np.asarray(inst['default_pos'])+offset).tolist();adaptations.append(dict(change,original_pose={'position':before['default_pos'],'quaternion_wxyz':before['default_ori']},effective_pose={'position':inst['default_pos'],'quaternion_wxyz':inst['default_ori']},authority='workflow minor pose adjustment after diagnosed failures; task semantics unchanged'))
 for kind in ['Rigid','Geometry']:
  for group in layout.get(kind,{}).values():
   for inst in group:
    label=inst['label'];assert label in c.objects,(case,label)
    previous=next(i for g in c.layout[kind].values() for i in g if i['label']==label)
    for key in ['category','category_idx','scale']:assert inst[key]==previous[key],(case,label,key,'topology changed')
 assert layout['Table']==c.layout['Table']
 effective['effective_layout']=layout;effective['semantic_preserving_adjustments']=adaptations
 c.layout=layout;c.effective=effective;c.manifest=read_json(effective['original_manifest']);c.models={m['label']:m for m in c.manifest['objects']};c.bounds={k:(np.asarray(m['low_m']),np.asarray(m['high_m'])) for k,m in c.models.items()}
 session=c.stage.GetSessionLayer();old=getattr(c,'hard_layer_path',None)
 paths=[p for p in session.subLayerPaths if p!=old]
 c.hard_layer_path=effective.get('runtime_hard_overrides')
 if c.hard_layer_path:paths.insert(0,c.hard_layer_path)
 composition_changed=list(session.subLayerPaths)!=paths
 if composition_changed:session.subLayerPaths=paths
 if c.hard_layer_path:
  from pxr import Usd,UsdPhysics
  root=c.stage.GetPrimAtPath('/World/SharedHardDistractors');assert root.IsValid()
  assert effective['hard_scene']['distractor_physics']=='visual_only_no_collisions'
  for prim in Usd.PrimRange(root):
   if prim.HasAPI(UsdPhysics.CollisionAPI):UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
   if prim.HasAPI(UsdPhysics.RigidBodyAPI):UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
 physics_rebind=rebind_physics(c) if composition_changed else None
 reset(c)
 errors=[]
 for kind in ['Rigid','Geometry']:
  for group in layout.get(kind,{}).values():
   for inst in group:
    if inst['label'] in c.objects:errors.append({'label':inst['label'],'error_m':float(np.linalg.norm(c.pose(inst['label'])[0]-inst['default_pos']))})
 assert max(e['error_m'] for e in errors)<.025,errors
 c.switch_receipt={'case':case,'pid':os.getpid(),'same_stage':True,'active_scenes':1,'reused':['robots','all10coreobjects','planners','fivecamera_renderproducts','cached_assets'],'wall_s':time.perf_counter()-began,'source_position_errors':errors,'hard_layer':c.hard_layer_path,'physics_view_rebind':physics_rebind,'adjustments':adaptations}
 (c.RUNTIME/'actual_scene.json').write_text(json.dumps({'source_episode':effective['source_episode'],'initial_objects':c.state(),'source_layout':layout,'switch':c.switch_receipt},indent=2))
 return c.switch_receipt
