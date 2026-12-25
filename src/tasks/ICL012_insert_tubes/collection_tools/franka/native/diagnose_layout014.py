import sys,importlib,importlib.util,inspect,json,time
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(TASK/'code'));importlib.invalidate_caches()
def reload_file(name):
 spec=importlib.util.spec_from_file_location('icl012_'+name,TASK/'code'/f'{name}.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
controller=reload_file('control');strategy=reload_file('strategy');rows=[]
for offset,roll in [(.09,1.),(.09,-1.),(.11,1.),(.11,-1.)]:
 c=controller.Control(globals());c.reset('clean/episode_014');before={k:c.pose(k)[0].copy() for k in c.rigid};history=[]
 text=inspect.getsource(strategy.prepare_pickup).replace('for roll in [1.,-1.]:',f'for roll in [{roll!r}]:').replace('np.array([0.,.09,0.])',f'np.array([0.,{offset!r},0.])')
 namespace={'np':np,'Rotation':Rotation};exec(text,namespace);prep=namespace['prepare_pickup'];saved_tick=c.tick
 def measured_tick(phase,n=1):
  for _ in range(n):
   saved_tick(phase,1)
   q=c.rm.get_joint(c.robots['left'])[0];hp,hR=c.hand('left')
   history.append({'frame':c.frames,'phase':phase,'joints':q.tolist(),'target':c.targets['left'].tolist(),'hand':hp.tolist(),'tubes':{k:c.pose(k)[0].tolist() for k in c.rigid}})
 c.tick=measured_tick;row={'offset_m':offset,'roll':roll}
 try:
  info=prep(c,'left','tube0');row['contact']=info['contact'].tolist();row['down_joint_target']=info['down']['position'][-1].tolist()
  c.path('left',info['path'],'diagnostic_approach',duration=.4,speed=2.)
  c.linear('left',info['contact'],info['R'],'diagnostic_descend',duration=.55,plan_override=info['down'])
  row['status']='reached'
 except Exception as e:
  row['status']='rejected';row['error']=repr(e)
  if getattr(c,'poisoned',None):raise
 q=c.rm.get_joint(c.robots['left'])[0];hp,hR=c.hand('left');row['joint_error_rad']=(c.targets['left']-q).tolist();row['hand']=hp.tolist();row['tube_displacement_m']={k:(c.pose(k)[0]-v).tolist() for k,v in before.items()};row['history']=history
 if 'contact' in row:row['contact_error_m']=(hp+hR@np.array([0,0,c.r['tcp_offset_m']])-row['contact']).tolist()
 rows.append(row)
 print('PICKUP_PROBE',json.dumps({k:v for k,v in row.items() if k!='history'}),flush=True)
(TASK/'reports/layout014_pickup_diagnosis.json').write_text(json.dumps(rows,indent=2));print('PICKUP_DIAG_DONE',flush=True)
