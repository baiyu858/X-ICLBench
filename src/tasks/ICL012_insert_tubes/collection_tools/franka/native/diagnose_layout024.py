import sys,importlib,importlib.util,inspect,json,time
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(TASK/'code'));importlib.invalidate_caches()
def reload_file(name):
 spec=importlib.util.spec_from_file_location('icl012_'+name,TASK/'code'/f'{name}.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
controller=reload_file('control');strategy=reload_file('strategy');rows=[]
for offset,roll in [(.09,-1.),(.06,1.),(.06,-1.)]:
 c=controller.Control(globals());c.reset('clean/episode_024');before={k:c.pose(k)[0].copy() for k in c.rigid};history=[]
 text=inspect.getsource(strategy.prepare_pickup).replace('for roll in ([-1.,1.] if crowded_pickup else [1.,-1.]):',f'for roll in [{roll!r}]:').replace('.11 if crowded_pickup else .09',repr(offset))
 namespace={'np':np,'Rotation':Rotation};exec(text,namespace);prep=namespace['prepare_pickup'];saved_tick=c.tick
 def measured_tick(phase,n=1):
  for _ in range(n):
   saved_tick(phase,1)
   q=c.rm.get_joint(c.robots['right'])[0];hp,hR=c.hand('right')
   history.append({'frame':c.frames,'phase':phase,'joints':q.tolist(),'target':c.targets['right'].tolist(),'hand':hp.tolist(),'tubes':{k:c.pose(k)[0].tolist() for k in c.rigid}})
 c.tick=measured_tick;row={'offset_m':offset,'roll':roll}
 try:
  info=prep(c,'right','tube1');row['contact']=info['contact'].tolist();row['down_joint_target']=info['down']['position'][-1].tolist()
  c.path('right',info['path'],'diagnostic_approach',duration=.4,speed=2.)
  c.linear('right',info['contact'],info['R'],'diagnostic_descend',duration=.55,plan_override=info['down'])
  c.grips['right']=0.;c.tick('diagnostic_grasp',9)
  c.linear('right',info['contact']+np.array([0,0,.17]),info['R'],'diagnostic_lift',duration=.65,plan_override=info['up'])
  row['lift_m']=float(c.pose('tube1')[0][2]-before['tube1'][2]);row['status']='lifted' if row['lift_m']>.06 else 'rejected_grasp'
 except Exception as e:
  row['status']='rejected';row['error']=repr(e)
  if getattr(c,'poisoned',None):raise
 q=c.rm.get_joint(c.robots['right'])[0];hp,hR=c.hand('right');row['joint_error_rad']=(c.targets['right']-q).tolist();row['hand']=hp.tolist();row['tube_displacement_m']={k:(c.pose(k)[0]-v).tolist() for k,v in before.items()};row['history']=history
 if 'contact' in row:row['contact_error_m']=(hp+hR@np.array([0,0,c.r['tcp_offset_m']])-row['contact']).tolist()
 rows.append(row)
 print('PICKUP_PROBE',json.dumps({k:v for k,v in row.items() if k!='history'}),flush=True)
 (TASK/'reports/layout024_pickup_diagnosis.json').write_text(json.dumps(rows,indent=2))
 if row['status']=='lifted':break
print('PICKUP_DIAG_DONE',flush=True)
