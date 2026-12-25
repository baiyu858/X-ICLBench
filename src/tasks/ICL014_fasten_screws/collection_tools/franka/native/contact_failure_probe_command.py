assert not c.capture
from scipy.spatial.transform import Rotation
side='left' if c.pose('bolt0')[0][0]<0 else 'right';seed=np.asarray(rm.get_joint(robots[side])[0]);hp,hr=c.hand(side);base=np.asarray(robots[side].entity_origin_pose);tool=np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]])
planner=rm.planner[robots[side].robot_name];saved_report=copy.deepcopy(c.report);tests=[]
for dz in (0,-.006,-.012):
 goal=hp+[0,0,dz];row={'dz':dz,'goal':goal.tolist()}
 try:
  q=c.fk.solve(seed,goal,tool,base);row['local_ik_q']=q.tolist();row['local_ik_delta']=float(np.max(np.abs(q-seed)));p=planner.plan_joint(seed,q);row['joint_status']=p['status'];row['joint_diagnostics']=str(p.get('diagnostics'))[:2000]
 except Exception as exc:row['local_error']=str(exc)
 quat=Rotation.from_matrix(tool).as_quat();p=planner.plan_path(seed,np.r_[goal,quat[3],quat[:3]].tolist(),robots[side].entity_origin_pose);row['global_status']=p['status'];row['global_diagnostics']=str(p.get('diagnostics'))[:1000]
 if p['status']=='Success':
  points=np.asarray(p['position']);q=points[-1];pos,rot=c.fk.fk(q,base);row.update(global_delta=float(np.max(np.abs(points-seed))),global_position_error=float(np.linalg.norm(pos-goal)),global_rotation_error=float(Rotation.from_matrix(rot@tool.T).magnitude()))
 tests.append(row)
fp,fr=c.fk.fk(seed,base);report={'side':side,'seed':seed.tolist(),'hand':hp.tolist(),'hand_rotation':hr.tolist(),'FK_measured_error':float(np.linalg.norm(fp-hp)),'nut':c.metric(0),'tests':tests};(RUNTIME/'contact_failure_clean002.json').write_text(json.dumps(report,indent=2));c.report=saved_report
print('CONTACT_FAILURE_PROBE',json.dumps(report),flush=True)
