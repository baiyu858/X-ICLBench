"""Reuse robots, planners, cameras and stage; only source scene state changes."""
import copy,json,os,time,hashlib,types
from pathlib import Path
import numpy as np
from pxr import Usd,UsdGeom,UsdShade,UsdPhysics,Gf,Sdf
def load(path,name):
 m=types.ModuleType(name);m.__file__=str(path);m.__source__=path.read_text();exec(compile(m.__source__,str(path),'exec'),m.__dict__);return m
def run(g,case,out):
 T=g['TASK'];start=time.monotonic();
 try:
  for robot in g['robots'].values():g['rm'].get_joint(robot)
 except (AttributeError,RuntimeError):
  g['env'].sim.sim.reset()

 import sys
 sys.modules['acceptance_policy']=load(T/'code/acceptance_policy.py','acceptance_policy')
 sys.modules['contact_kinematics']=load(T/'code/contact_kinematics.py','contact_kinematics')
 sys.modules['grasp_route']=load(T/'code/grasp_route.py','grasp_route')
 sys.modules['socket_transfer']=load(T/'code/socket_transfer.py','socket_transfer')
 sys.modules['park_helper']=load(T/'code/park_helper.py','park_helper')
 effective=json.loads((T/'inputs/franka'/case/'effective_scene.json').read_text())
 from franka_config import load_task_bundle
 bundle=load_task_bundle(config_path=Path(os.environ['FRANKA_CONFIG']))
 assert bundle['common']['_sha256']==effective['hardware_config_sha256']
 original=T/'source/x5'/case/'source_layout.json'
 assert hashlib.sha256(original.read_bytes()).hexdigest()==effective['source_layout_sha256']
 assert effective['effective_layout']['Table']==g['layout']['Table'],'Table topology change requires explicit switch'
 for name,b in effective['asset_bindings'].items():
  assert b['runtime_path']==g['effective']['asset_bindings'][name]['runtime_path'],'Task asset topology changed'
 if case.startswith('hard/'):
  hard=load(T/'code/hard_scene_runtime.py','icl011_hard');hard.select(g,effective)
 elif g.get('active_hard_layer'):
  session=g['stage'].GetSessionLayer();old=g['active_hard_layer']
  if old.identifier in session.subLayerPaths:session.subLayerPaths.remove(old.identifier)
  g['active_hard_layer']=None
  g['env'].sim.sim.reset()
 g.update(selected_case=case,effective=effective,layout=copy.deepcopy(effective['effective_layout']),bundle=bundle,common=bundle['common'],r=bundle['common']['robot'])
 controls=load(T/'code/pilot_control.py','icl011_controls');strategy=load(T/'code/task_strategy.py','icl011_strategy')
 from tasks.ICL011_plug_in_charger.collection_tools.expert.physics import configure_compound_body
 with Usd.EditContext(g['stage'],g['stage'].GetRootLayer()):
  g['physics_result']['after_official_reset']={name:configure_compound_body(g['stage'],o.prim_path) for name,o in g['rigid'].items()}
 for o in g['rigid'].values():o.initialize()
 c=controls.PilotControl(g);g['c']=c
 boundary=load(T/'code/planner_boundary.py','icl011_boundary');boundary.install(c);c.reset()
 import torch
 c.env.sim_step(render=False);torch.cuda.synchronize()
 for name,o in c.rigid.items():
  enabled=[str(p.GetPath()) for p in Usd.PrimRange(c.stage.GetPrimAtPath(o.prim_path)) if p.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get() is not False]
  assert len(enabled)==1,enabled
 table=c.env.scene_manager._tables[0];prim=c.stage.GetPrimAtPath(table.prim_path);tf=UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
 pos=list(tf.ExtractTranslation());quat=Gf.Transform(tf).GetRotation().GetQuat();q=[float(quat.GetReal())]+list(quat.GetImaginary())
 assert np.allclose(pos,c.layout['Table']['default_pos'],atol=1e-6)
 assert np.allclose(np.asarray(table.get_local_scale()),c.layout['Table']['scale'],atol=1e-6)
 assert np.allclose(q,c.layout['Table']['default_ori'],atol=1e-6)
 actual=json.loads((g['RUNTIME']/'actual_scene.json').read_text());actual['source_case']=case;actual['table'].update(original_source=effective['source_layout']['Table'],position=pos,quaternion_wxyz=q)
 mat=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0];inputs={}
 for p in Usd.PrimRange(mat.GetPrim()):
  for a in p.GetAttributes():
   if a.GetName().startswith('inputs:'):
    v=a.Get();inputs[str(a.GetPath())]=list(v) if isinstance(v,(Gf.Vec3f,Gf.Vec3d,Gf.Vec4f)) else str(v)
 actual['table'].update(bound_material=str(mat.GetPath()),material_inputs=inputs)
 (g['RUNTIME']/'actual_scene.json').write_text(json.dumps(actual,indent=2))
 switch_s=time.monotonic()-start;c.begin_recording(out)
 import zipfile
 with zipfile.ZipFile(c.out/'task_code.zip','x',compression=zipfile.ZIP_DEFLATED) as archive:
  if case.startswith('hard/'):archive.writestr('hard_scene_runtime.py',hard.__source__)
  for name,module in [('pilot_control',controls),('task_strategy',strategy),('acceptance_policy',sys.modules['acceptance_policy']),('grasp_route',sys.modules['grasp_route']),('planner_boundary',boundary),('contact_kinematics',sys.modules['contact_kinematics']),('socket_transfer',sys.modules['socket_transfer']),('park_helper',sys.modules['park_helper'])]:archive.writestr(name+'.py',module.__source__)
 c.report['scene_switch']={'wall_s':switch_s,'pid':os.getpid(),'active_scenes':1,'source_episode':case}
 c.report['episode_id']=int(effective['output_relpath'].rsplit('episode',1)[1]);c.save()
 try:
  if case.startswith('hard/'):
   (c.out/'hard_scene_effective.json').write_text(json.dumps(g['hard_plan'],indent=2));(c.out/'hard_stage_readback.json').write_text(json.dumps(g['hard_stage_report'],indent=2));g['active_hard_layer'].Export(str(c.out/'hard_scene_overrides.usda'))
   c.hard_guard=hard.MeshGuard(c,g['hard_plan'])
  evaluation=strategy.run_task(c)
  if hasattr(c,'hard_guard'):
   evaluation['checks']['hard_visual_mesh_clearance']=c.hard_guard.report['passed'];evaluation['passed']=all(evaluation['checks'].values());c.report['hard_motion_clearance']=c.hard_guard.report
  c.finish_recording(evaluation=evaluation)
 except BaseException:
  import traceback
  primary_error=traceback.format_exc();(c.out/'primary_error.txt').write_text(primary_error)
  try:c.finish_recording(error=primary_error)
  except BaseException as finalize_error:
   c.report.update(status='failed',error=primary_error,finalization_error=repr(finalize_error),accepted=False);c.save()
  raise
 (c.out/'final_physics_readback.json').write_text(json.dumps({'enabled_body_paths':{name:[str(p.GetPath()) for p in Usd.PrimRange(c.stage.GetPrimAtPath(o.prim_path)) if p.HasAPI(UsdPhysics.RigidBodyAPI) and UsdPhysics.RigidBodyAPI(p).GetRigidBodyEnabledAttr().Get() is not False] for name,o in c.rigid.items()}},indent=2))
 assert evaluation['passed'],evaluation
