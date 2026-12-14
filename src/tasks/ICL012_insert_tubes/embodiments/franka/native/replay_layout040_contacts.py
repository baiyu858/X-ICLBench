"""Replay original motor commands and inspect physical contacts, without media."""
import importlib.util,json,time
import numpy as np
from pxr import PhysxSchema,UsdPhysics,PhysicsSchemaTools
from omni.physx import get_physx_simulation_interface
import carb
contact_settings=carb.settings.get_settings()
previous_contact_processing=contact_settings.get('/physics/disableContactProcessing')
contact_settings.set_bool('/physics/disableContactProcessing',False)
spec=importlib.util.spec_from_file_location('icl012_control',TASK/'code/control.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
c=module.Control(globals());c.reset('clean/episode_040')
apis=[];contacts={};contact_phase='setup';callback_count=0
for prim in c.stage.Traverse():
 if prim.HasAPI(UsdPhysics.RigidBodyAPI):
  existed=prim.HasAPI(PhysxSchema.PhysxContactReportAPI);api=PhysxSchema.PhysxContactReportAPI.Apply(prim);old=api.GetThresholdAttr().Get();api.CreateThresholdAttr().Set(0.)
  apis.append((prim,existed,old))
def contact_event(headers,data):
 global callback_count
 callback_count+=1
 for h in headers:
  if not h.num_contact_data:continue
  paths=tuple(str(PhysicsSchemaTools.intToSdfPath(getattr(h,k))) for k in ['actor0','actor1','collider0','collider1'])
  key=(c.frames,)+paths;points=[];impulse=0.
  for index in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
   point=data[index];impulse+=float(np.linalg.norm(point.impulse))
   if len(points)<3:points.append({'position':list(point.position),'normal':list(point.normal),'separation':float(point.separation)})
  if key not in contacts or impulse>contacts[key]['impulse_norm_sum']:
   contacts[key]={'frame':c.frames,'phase':contact_phase,'paths':paths,'impulse_norm_sum':impulse,'points':points}
sub=get_physx_simulation_interface().subscribe_contact_report_events(contact_event)
history=[]
try:
 # Let USD change notifications reach PhysX before assigning the source again.
 source=TASK/'attempts/clean_episode_040_20261119T110840Z/task_trace.jsonl'
 rows=[json.loads(line) for line in source.read_text().splitlines()]
 # Adding/removing reporter APIs reparses live actors once. Do not replay
 # against the actors' USD construction defaults instead of source040.
 c.env.render()
 initial_errors={}
 for reset_index in range(3):
  c.reset('clean/episode_040');c.env.sim.sim.forward();c.env.render();c.tick('diagnostic_pose_readback',1)
  initial_errors={label:float(np.linalg.norm(c.pose(label)[0]-np.asarray(rows[0]['tubes'][label]['tip']))) for label in c.rigid}
  print('CONTACT_REPLAY_INITIAL',reset_index,initial_errors,flush=True)
  if max(initial_errors.values())<.003:break
 assert max(initial_errors.values())<.003,initial_errors
 c.frames=0;c.step=0
 print('CONTACT_REPLAY_START',len(apis),flush=True)
 for row in rows:
  contact_phase=row['phase'];c.targets={s:np.asarray(q) for s,q in row['joint_targets_rad'].items()};c.grips=dict(row['gripper_target_m']);c.tick(contact_phase)
  if c.frames%5==0 or c.frames==len(rows):
   c.env.sim.sim.forward();c.env.render()
   history.append({'frame':c.frames,'phase':contact_phase,'tubes':{k:c.state(k) for k in c.rigid},'joints':{s:c.rm.get_joint(ro)[0].tolist() for s,ro in c.robots.items()}})
 for extra in range(30):
  contact_phase='diagnostic_extended_descend_settle';c.tick(contact_phase)
  if c.frames%5==0:c.env.sim.sim.forward();c.env.render()
  history.append({'frame':c.frames,'phase':contact_phase,'tubes':{k:c.state(k) for k in c.rigid},'joints':{side:c.rm.get_joint(ro)[0].tolist() for side,ro in c.robots.items()},'hands':{side:c.hand(side)[0].tolist() for side in c.robots},'joint_errors_rad':{side:float(np.max(np.abs(c.rm.get_joint(ro)[0]-c.targets[side]))) for side,ro in c.robots.items()}})
 finally_row={'reporter_count':len(apis),'callback_count':callback_count,'initial_errors_m':initial_errors,'history':history,'contacts':list(contacts.values()),'holes': [h.tolist() for h in c.holes]}
 (TASK/'reports/layout040_contact_replay.json').write_text(json.dumps(finally_row,indent=2))
 print('CONTACT_REPLAY_DONE',len(contacts),callback_count,flush=True)
finally:
 contact_settings.set_bool('/physics/disableContactProcessing',bool(previous_contact_processing))
 sub=None
 for prim,existed,old in apis:
  if existed:
   attr=PhysxSchema.PhysxContactReportAPI(prim).GetThresholdAttr()
   if old is None:attr.Clear()
   else:attr.Set(old)
  else:prim.RemoveAPI(PhysxSchema.PhysxContactReportAPI)
