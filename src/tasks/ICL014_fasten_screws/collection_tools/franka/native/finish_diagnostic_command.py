import importlib,importlib.util,traceback
import controls,contact_kinematics
c.__class__=importlib.reload(controls).Control;c.fk.__class__=importlib.reload(contact_kinematics).ContactKinematics
spec=importlib.util.spec_from_file_location('icl014_strategy',TASK/'code/strategy.py');strategy=importlib.util.module_from_spec(spec);spec.loader.exec_module(strategy)
assert c.report['status']=='diagnostic_failed' and c.frames==2400
archive=c.out/'final_resume_source';archive.mkdir()
for f in (TASK/'code').glob('*.py'):(archive/f.name).write_bytes(f.read_bytes())
c.report['diagnostic_limit_s']=100;c.report['formal_video_limit_s']=80;c.report['last_resume_error']=c.report.pop('error');c.report['status']='diagnostic_resumed';c.diagnostic_mode=True;c.diagnostic_trace=(c.out/'task_trace.jsonl').open('a',buffering=131072)
try:
 strategy.finish_pair(c,2,c.hand('left')[1])
 for side in c.robots:
  c.grips[side]=.04;c.run_path(side,c.rm.planner[c.robots[side].robot_name].plan_joint(c.rm.get_joint(c.robots[side])[0],c.home[side]),'both_arms_home_'+side)
 c.tick('final_stable',60);c.report.update(status='diagnostic_physics_passed',frames=c.frames,physical_duration_s=c.frames/30)
except BaseException as exc:c.report.update(status='diagnostic_failed',frames=c.frames,physical_duration_s=c.frames/30,error=repr(exc),traceback=traceback.format_exc());traceback.print_exc()
finally:c.diagnostic_mode=False;c.diagnostic_trace.close();c.save()
print('FINAL_DIAGNOSTIC_RESULT',c.report['status'],c.frames,flush=True)
