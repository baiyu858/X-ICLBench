"""Select a collision-checked wrist yaw in free air; preserve original scene poses."""
import numpy as np
from scipy.spatial.transform import Rotation

def prepare(c,i,tool):
 nut,bolt='nut'+str(i),'bolt'+str(i);side='left' if c.pose(bolt)[0][0]<0 else 'right'
 metric=c.metric(i)
 if metric['depth_m']>-.004:raise RuntimeError('Air reorientation requires nut clear of bolt by4mm')
 hp,hr=c.hand(side);np_,nr=c.pose(nut);bp,br=c.pose(bolt);rel=hr.T@(np_-hp);seed=np.asarray(c.rm.get_joint(c.robots[side])[0]);base=np.asarray(c.robots[side].entity_origin_pose);planner=c.rm.planner[c.robots[side].robot_name]
 entry_z=c.box(bolt)[1][2]-c.bounds[nut][0][2]-.002;deep_z=c.box(bolt)[1][2]-c.bounds[nut][0][2]-.0085;failures=[]
 for angle in (15,-15,30,-30,45,-45,60,-60,90,-90):
  rotation=Rotation.from_rotvec([0,0,np.radians(angle)]).as_matrix()@tool;above=np.r_[bp[:2],np_[2]]-rotation@rel;quat=Rotation.from_matrix(rotation).as_quat()
  path=planner.plan_path(seed,np.r_[above,quat[3],quat[:3]].tolist(),c.robots[side].entity_origin_pose)
  if path['status']!='Success':failures.append({'yaw':angle,'phase':'air_pose'});continue
  q=np.asarray(path['position'])[-1];prepared=[];entry=np.r_[bp[:2],entry_z]-rotation@rel;n=max(1,int(np.ceil(np.linalg.norm(entry-above)/.008)));goals=[above+(entry-above)*k/n for k in range(1,n+1)]
  try:
   for goal in goals:
    qnext=c.fk.solve(q,goal,rotation,base);segment=planner.plan_joint(q,qnext)
    if segment['status']!='Success':raise RuntimeError('Collision-rejected entry continuation')
    prepared.append(segment);q=np.asarray(segment['position'])[-1]
   # Check installation-depth reachability too; execute only real threaded entry.
   deep=np.r_[bp[:2],deep_z]-rotation@rel;qd=c.fk.solve(q,deep,rotation,base);check=planner.plan_joint(q,qd)
   if check['status']!='Success':raise RuntimeError('Collision-rejected installation-depth posture')
  except RuntimeError as exc:failures.append({'yaw':angle,'phase':'entry_or_depth','reason':str(exc)});continue
  return {'side':side,'yaw_degrees':angle,'rotation':rotation,'air_path':path,'entry_paths':prepared,'entry_nut_goal':np.r_[bp[:2],entry_z],'seed':seed,'rejected_candidates':failures}
 raise RuntimeError('No fully collision-checked air-yaw entry candidate: '+str(failures))
def execute(c,i,choice):
 side=choice['side'];assert np.max(np.abs(np.asarray(c.rm.get_joint(c.robots[side])[0])-choice['seed']))<1e-4
 c.run_path(side,choice['air_path'],f'nut{i}_air_reorient')
 for path in choice['entry_paths']:c.run_path(side,path,f'nut{i}_thread_entry_recovered',duration=.15,settle=False)
 c.report.setdefault('air_entry_recovery',[]).append({'nut':i,'yaw_degrees':choice['yaw_degrees'],'rejected_candidates':choice['rejected_candidates'],'scene_pose_edits':0});c.save()
 return choice['rotation']
