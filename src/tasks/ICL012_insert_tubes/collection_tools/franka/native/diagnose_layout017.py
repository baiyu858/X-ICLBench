"""Bounded motor-only insertion posture probes; no delivery or recording."""
import importlib.util,inspect,json,time
import numpy as np
from scipy.spatial.transform import Rotation

def reload_local(name):
 spec=importlib.util.spec_from_file_location('icl012_'+name,TASK/'code'/f'{name}.py')
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

from pxr import PhysxSchema,UsdPhysics,PhysicsSchemaTools
from omni.physx import get_physx_simulation_interface
controller=reload_local('control');strategy=reload_local('strategy');probe_results=[]
contact_apis=[]
for prim in stage.Traverse():
 if prim.HasAPI(UsdPhysics.RigidBodyAPI):
  existed=prim.HasAPI(PhysxSchema.PhysxContactReportAPI)
  api=PhysxSchema.PhysxContactReportAPI.Apply(prim);old=api.GetThresholdAttr().Get();api.CreateThresholdAttr().Set(0.)
  contact_apis.append((prim,existed,old))
contact_phase='setup';contact_rows={}
def on_contact(headers,data):
 if not contact_phase.startswith('tube1_insert'):return
 for h in headers:
  if not h.num_contact_data:continue
  paths=tuple(str(PhysicsSchemaTools.intToSdfPath(getattr(h,name))) for name in ['actor0','actor1','collider0','collider1'])
  key=(c.frames,)+paths
  impulse=0.;points=[]
  for index in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
   point=data[index];impulse+=float(np.linalg.norm(point.impulse))
   if len(points)<3:points.append({'position':list(point.position),'normal':list(point.normal),'separation':float(point.separation)})
  old=contact_rows.get(key)
  if old is None or impulse>old['impulse_norm_sum']:
   contact_rows[key]={'frame':c.frames,'paths':paths,'impulse_norm_sum':impulse,'points':points}
subscription=get_physx_simulation_interface().subscribe_contact_report_events(on_contact)
for preferred in [270,240,330]:
 c=controller.Control(globals());c.reset('clean/episode_017');history=[];contact_rows={};started=time.monotonic()
 original_tick=c.tick
 def diagnostic_tick(phase,n=1):
  global contact_phase
  contact_phase=phase
  for _ in range(n):
   original_tick(phase,1)
   if c.frames%5==0:
    history.append({'frame':c.frames,'phase':phase,'tubes':{k:c.state(k) for k in c.rigid},'joints':{s:c.rm.get_joint(ro)[0].tolist() for s,ro in c.robots.items()},'targets':{s:q.tolist() for s,q in c.targets.items()}})
 c.tick=diagnostic_tick
 source=inspect.getsource(strategy.run).replace('enumerate([4,5,0])','enumerate([4,5])').replace('if i<2:','if i<1:').replace('preferred=[105,270,60][i]',f'preferred=[105,{preferred},60][i]')
 namespace={'np':np,'Rotation':Rotation,'prepare_pickup':strategy.prepare_pickup};exec(source,namespace)
 row={'preferred_deg':preferred}
 try:
  c.tick('initial',6);namespace['run'](c);row['status']='two_insertions_completed'
 except Exception as exc:
  row.update(status='rejected',error=repr(exc))
  if getattr(c,'poisoned',None):raise
 row.update(report=c.report,frames=c.frames,wall_s=time.monotonic()-started,history=history,contacts=list(contact_rows.values()))
 probe_results.append(row)
 (TASK/'reports/layout017_insertion_diagnosis.json').write_text(json.dumps(probe_results,indent=2))
 print('INSERTION_PROBE',json.dumps({k:v for k,v in row.items() if k not in ('history','report','contacts')}),flush=True)
 if row['status']=='two_insertions_completed':break
subscription=None
for prim,existed,old in contact_apis:
 if existed:PhysxSchema.PhysxContactReportAPI(prim).GetThresholdAttr().Set(old)
 else:prim.RemoveAPI(PhysxSchema.PhysxContactReportAPI)
print('INSERTION_DIAG_DONE',flush=True)
