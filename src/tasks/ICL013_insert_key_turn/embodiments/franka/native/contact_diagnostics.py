"""Task-local real PhysX contact reporting; does not change collisions or dynamics."""
import json,time,math
import numpy as np
import carb
from pxr import PhysxSchema,PhysicsSchemaTools,UsdPhysics,Usd
from omni.physx import get_physx_simulation_interface
class ContactProbe:
 def __init__(self,g):
  carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
  self.tensor_views=[];self.tensor_rows={};self.g=g;self.rows={};self.samples=[];self.errors=[];self.path_cache={};self.started=time.time();self.armed=[];self.unarmed=[];self.sides={}
  for side,robot in g['robots'].items():
   index=g['rm'].robot_list.index(robot);prefix='/World/envs/env_0/robot'+str(index)+'/'
   for prim in Usd.PrimRange(g['stage'].GetPseudoRoot(),Usd.TraverseInstanceProxies()):
    if prim.HasAPI(UsdPhysics.RigidBodyAPI) and str(prim.GetPath()).startswith(prefix):self.sides[str(prim.GetPath())]=side
  paths=set(self.sides)|{str(obj.prim_path) for obj in g['rigid'].values()}
  for path in paths:
   p=g['stage'].GetPrimAtPath(path)
   if not p or p.IsInstanceProxy():self.unarmed.append(path);continue
   api=PhysxSchema.PhysxContactReportAPI.Apply(p);api.CreateThresholdAttr().Set(0.);self.armed.append(path)
  self.sub=get_physx_simulation_interface().subscribe_contact_report_events(self.callback)
 def path(self,value):
  if value not in self.path_cache:self.path_cache[value]=str(PhysicsSchemaTools.intToSdfPath(value))
  return self.path_cache[value]
 def kind(self,a,b):
  sa=self.sides.get(a);sb=self.sides.get(b);ctrl=self.g.get('control');assignment=ctrl.assignment if ctrl else {}
  if sa and sb:return 'inter_arm' if sa!=sb else 'same_arm'
  if sa or sb:
   side=sa or sb;obj=b if sa else a
   if '/T13Padlock' in obj:return 'key_arm_to_padlock' if side==assignment.get('key') else 'lock_arm_to_padlock'
   if obj==str(self.g['rigid']['key'].prim_path):return 'lock_arm_to_key' if side==assignment.get('slot') else 'key_arm_to_key'
   return 'arm_to_environment'
  return 'other'
 def callback(self,headers,data):
  try:
   ctrl=self.g.get('control');phase=ctrl.phase if ctrl else 'reset';step=int(self.g['env'].sim.sim.current_time_step_index)
   for h in headers:
    if not h.num_contact_data:continue
    a,b=self.path(h.actor0),self.path(h.actor1);kind=self.kind(a,b)
    if kind=='other':continue
    contacts=data[h.contact_data_offset:h.contact_data_offset+h.num_contact_data]
    impulse=max(math.sqrt(sum(float(v)**2 for v in c.impulse)) for c in contacts);sep=min(float(c.separation) for c in contacts)
    key=(phase,a,b);r=self.rows.setdefault(key,dict(phase=phase,actor0=a,actor1=b,kind=kind,count=0,max_impulse_Ns=0.,min_separation_m=1.,first_step=step,last_step=step))
    r['count']+=1;r['last_step']=step;r['max_impulse_Ns']=max(r['max_impulse_Ns'],impulse);r['min_separation_m']=min(r['min_separation_m'],sep)
    if kind in ['same_arm','inter_arm','key_arm_to_padlock','lock_arm_to_key'] and impulse>1e-6 and len(self.samples)<3000:
     if r['count']==1 or step-r.get('last_sample_step',-100)>25:
      r['last_sample_step']=step;self.samples.append(dict(phase=phase,step=step,actor0=a,actor1=b,collider0=self.path(h.collider0),collider1=self.path(h.collider1),kind=kind,impulse_Ns=impulse,separation_m=sep,positions=[list(c.position) for c in contacts]))
  except Exception as exc:
   if len(self.errors)<10:self.errors.append(repr(exc))
 def initialize_tensor_views(self):
  from isaacsim.core.simulation_manager import SimulationManager
  simview=SimulationManager.get_physics_sim_view()
  self.filters=['/World/envs/env_0/robot0/*','/World/envs/env_0/robot1/*']+[str(self.g['rigid'][k].prim_path) for k in ['slot','lock_core','shackle','key']]
  for body in self.sides:
   if body.rsplit('/',1)[-1] in ['panda_hand','panda_leftfinger','panda_rightfinger']:
    view=simview.create_rigid_contact_view(body,filter_patterns=self.filters,max_contact_data_count=256)
    self.tensor_views.append((body,view))
 def sample(self):
  ctrl=self.g['control'];step=int(self.g['env'].sim.sim.current_time_step_index)
  for body,view in self.tensor_views:
   values=view.get_contact_force_matrix(dt=.004).detach().cpu().numpy().reshape(-1,3)
   for i,vector in enumerate(values):
    force=float(np.linalg.norm(vector))
    if force<.001:continue
    other=self.filters[i];side=self.sides[body];kind='inter_arm' if i in [0,1] and side!=['left','right'][i] else ('key_arm_to_padlock' if i in [2,3,4] and side==ctrl.assignment['key'] else ('lock_arm_to_key' if i==5 and side==ctrl.assignment['slot'] else 'expected_or_environment'))
    key=(ctrl.phase,body,other);row=self.tensor_rows.setdefault(key,dict(phase=ctrl.phase,body=body,other=other,kind=kind,count=0,max_force_N=0.,first_step=step,last_step=step));row['count']+=1;row['last_step']=step;row['max_force_N']=max(row['max_force_N'],force)
 def report(self):return dict(tensor_view_count=len(self.tensor_views),tensor_rows=list(self.tensor_rows.values()),started=self.started,armed=self.armed,unarmed=self.unarmed,errors=self.errors,rows=list(self.rows.values()),samples=self.samples)
def arm(g):
 old=g.get('contact_probe')
 if old:old.sub=None
 g['contact_probe']=ContactProbe(g)
