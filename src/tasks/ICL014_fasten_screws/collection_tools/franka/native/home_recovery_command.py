assert not c.capture
out=TASK/'runtime/diagnosis_home_recovery';out.mkdir(exist_ok=False);c.out=out;c.report={'diagnosis':True,'before_pairs':[c.metric(i) for i in range(3)]};c.diagnostic_mode=True;c.diagnostic_trace=(out/'trajectory.jsonl').open('x')
s='left' if c.pose('bolt0')[0][0]<0 else 'right';planner=rm.planner[robots[s].robot_name];base=np.asarray(robots[s].entity_origin_pose);home_p,home_r=c.fk.fk(c.home[s],base)
try:
 c.move(s,home_p,home_r,'recovery_home_pose',tcp=False)
 c.run_path(s,planner.plan_joint(rm.get_joint(robots[s])[0],c.home[s]),'recovery_home_joint')
 c.report['after_pairs']=[c.metric(i) for i in range(3)];c.report['home_error']=float(np.max(np.abs(rm.get_joint(robots[s])[0]-c.home[s])))
except BaseException as exc:c.report['error']=repr(exc);raise
finally:c.diagnostic_mode=False;c.diagnostic_trace.close();c.save()
