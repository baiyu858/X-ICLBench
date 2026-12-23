"""Read-only PhysX tensor view: one transform and velocity read for seven actors."""
import time,json
import numpy as np
from scipy.spatial.transform import Rotation

def array(value):
 if hasattr(value,'detach'):return value.detach().cpu().numpy()
 if hasattr(value,'numpy'):return value.numpy()
 return np.asarray(value)
class BodyObserver:
 def __init__(self,c):
  from isaacsim.core.simulation_manager import SimulationManager
  self.c=c;self.paths={o.prim_path:label for label,o in c.rigid.items()};self.view=SimulationManager.get_physics_sim_view().create_rigid_body_view(list(self.paths));assert self.view.count==len(self.paths)
  self.labels=[self.paths[path] for path in self.view.prim_paths];self.invalidate()
 def invalidate(self):self.stamp=None;self.static={}
 def refresh(self):
  stamp=int(self.c.env.sim.sim.current_time_step_index)
  if self.stamp==stamp:return
  poses=array(self.view.get_transforms()).copy();vel=array(self.view.get_velocities()).copy();self.dynamic={}
  for i,label in enumerate(self.labels):
   self.dynamic[label]={'position_m':poses[i,:3].tolist(),'quaternion_wxyz':poses[i,[6,3,4,5]].tolist(),'linear_velocity_mps':vel[i,:3].tolist(),'angular_velocity_radps':vel[i,3:].tolist()}
  if not self.static:
   for label,obj in self.c.objects.items():
    if label in self.c.rigid:continue
    p,q=obj.get_world_pose();self.static[label]={'position_m':array(p).tolist(),'quaternion_wxyz':array(q).tolist(),'linear_velocity_mps':[0.]*3,'angular_velocity_radps':[0.]*3}
  self.stamp=stamp
 def state(self):self.refresh();return {**self.dynamic,**self.static}
 def pose(self,label):
  state=self.state()[label];q=state['quaternion_wxyz'];return np.asarray(state['position_m']),Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).as_matrix()

def install(c):
 assert not c.capture
 old=getattr(c,'body_observer',None);c.body_observer=None
 native=c.state();observer=BodyObserver(c);batch=observer.state();errors={}
 for label in c.rigid:
  errors[label]={key:float(np.max(np.abs(np.asarray(native[label][key])-batch[label][key]))) for key in ['position_m','linear_velocity_mps','angular_velocity_radps']}
  qa=np.asarray(native[label]['quaternion_wxyz']);qb=np.asarray(batch[label]['quaternion_wxyz']);errors[label]['quaternion_sign_invariant']=float(min(np.linalg.norm(qa-qb),np.linalg.norm(qa+qb)))
 assert max(v for e in errors.values() for v in e.values())<1e-5,errors
 t=time.perf_counter()
 for _ in range(20):c.state()
 native_s=time.perf_counter()-t;t=time.perf_counter()
 for _ in range(20):observer.stamp=None;observer.state()
 batch_s=time.perf_counter()-t;passed=batch_s<native_s*.9
 if passed:c.body_observer=observer
 report={'passed':passed,'native20reads_s':native_s,'batched20reads_s':batch_s,'errors':errors,'actors':len(observer.labels),'policy':'Read-only view of existing actors; same native simulation tick, no actor creation or physics changes','worker_pid':__import__('os').getpid()};(c.TASK/'reports/batched_observation_probe.json').write_text(json.dumps(report,indent=2));print('BATCHED_OBSERVATION_PROBE',json.dumps(report),flush=True);return report
