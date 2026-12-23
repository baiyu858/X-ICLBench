import importlib,json,numpy as np
import sys;sys.path.insert(0,str(TASK/"code"));importlib.invalidate_caches()
import table_clearance;importlib.reload(table_clearance)
guard=table_clearance.NativeLink6TableClearance(c)
source=[json.loads(x) for x in (TASK/'attempts/clean_episode_017_20261119T061033Z/task_trace.jsonl').read_text().splitlines()]
probes=json.loads((TASK/'reports/layout017_insertion_diagnosis.json').read_text());success=probes[-1]
for kind,rows in [('original',source),('successful_probe',success['history'])]:
 values=[]
 for row in rows:
  if row['phase'].startswith('tube1_insert'):
   q=row['joint_targets_rad']['right'] if kind=='original' else row['targets']['right']
   values.append(guard.minimum('right',[q]))
 print('NATIVE_TABLE_CLEARANCE',kind,min(values),flush=True)
for side,robot in c.robots.items():
 T=guard.link_pose(side,c.rm.get_joint(robot)[0]);actual=np.asarray(c.rm.get_link_pose(robot,link_name='panda_link6',is_relative=False)[0]);print('NATIVE_FK_POSITION_ERROR',side,float(np.linalg.norm(T[:3,3]-actual[:3])),flush=True)
