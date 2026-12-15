import hotload,traceback
contact=hotload.load('contact_kinematics',TASK/'code/contact_kinematics.py');c.__class__=hotload.load('controls',TASK/'code/controls.py').Control;c.fk.__class__=contact.ContactKinematics
assert c.report['status']=='diagnostic_failed' and all(c.metric(i)['depth_m']>=.008 and c.metric(i)['xy_m']<.003 and c.metric(i)['axis_deg']<15 for i in range(3))
assert c.hand('left')[0][2]>.96
c.report['physical_clock_limit_s']=100;c.report['last_error_before_home']=c.report.pop('error');c.report['status']='diagnostic_resumed';c.diagnostic_mode=True;c.diagnostic_trace=(c.out/'task_trace.jsonl').open('a',buffering=131072)
try:
 for side in c.robots:
  c.grips[side]=.04;c.run_path(side,c.rm.planner[c.robots[side].robot_name].plan_joint(c.rm.get_joint(c.robots[side])[0],c.home[side]),'both_arms_home_'+side)
 c.tick('final_stable',60);c.report.update(status='diagnostic_physics_passed',frames=c.frames,physical_duration_s=c.frames/30,final_pairs=[c.metric(i) for i in range(3)],active_ik_constants=str(c.fk.solve.__code__.co_consts))
except BaseException as exc:c.report.update(status='diagnostic_failed',frames=c.frames,physical_duration_s=c.frames/30,error=repr(exc),traceback=traceback.format_exc());traceback.print_exc()
finally:c.diagnostic_mode=False;c.diagnostic_trace.close();c.save()
print('HOME_DIAGNOSTIC_RESULT',c.report['status'],c.frames,flush=True)
