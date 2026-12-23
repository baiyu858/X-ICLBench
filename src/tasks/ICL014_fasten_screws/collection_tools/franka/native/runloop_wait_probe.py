"""Measure application-loop waiting without changing recorded simulation timing."""
import json,time,statistics,numpy as np

def configure(c):
 import carb
 settings=carb.settings.get_settings();key='/app/runLoops/main/rateLimitEnabled';report_path=c.RUNTIME/'runloop_wait_probe.json'
 if report_path.exists():
  report=json.loads(report_path.read_text())
  if report.get('enabled'):settings.set_bool(key,False)
  return report
 original=settings.get(key);report={'enabled':False,'original_rate_limit_enabled':original,'configured_wall_frequency':settings.get('/app/runLoops/main/rateLimitFrequency'),'physics_hz':250,'capture_fps':30,'posthoc_video_changes':False}
 if original is not True:
  report['reason']='Main-loop limiter is already disabled or not explicitly enabled';report_path.write_text(json.dumps(report,indent=2));return report
 def state():
  values=[]
  for name in ('nut0','nut1','nut2'):
   p,r=c.pose(name);values.extend(p);values.extend(r.reshape(-1))
  for side,robot in c.robots.items():values.extend(np.asarray(c.rm.get_joint(robot)[0]))
  return np.array(values)
 before_step=int(c.env.sim.sim.current_time_step_index);before=state();samples={'original':[],'unlimited':[]}
 try:
  for iteration in range(8):
   for label in (('original','unlimited') if iteration%2==0 else ('unlimited','original')):
    settings.set_bool(key,label=='original');began=time.perf_counter();c.env.render();c.env.capture_manager.step(env_ids=[0],cam_ids=list(range(5)));samples[label].append(time.perf_counter()-began)
  after_step=int(c.env.sim.sim.current_time_step_index);after=state();same_steps=after_step==before_step;same_state=np.array_equal(before,after);baseline=statistics.median(samples['original'][1:]);candidate=statistics.median(samples['unlimited'][1:]);gain=baseline-candidate
  report.update(enabled=same_steps and same_state and candidate<baseline*.98 and gain>.002,physics_step_before=before_step,physics_step_after=after_step,physical_state_exactly_equal=bool(same_state),baseline_render_read_median_s=baseline,candidate_render_read_median_s=candidate,samples_s=samples)
 except Exception as exc:
  report.update(enabled=False,reason=repr(exc))
  if any(word in str(exc).lower() for word in ('cuda context','physx abort','physx internal cuda')):
   settings.set_bool(key,original);(c.RUNTIME/'POISONED').write_text(repr(exc));raise
 settings.set_bool(key,False if report['enabled'] else original);report_path.write_text(json.dumps(report,indent=2));print('RUNLOOP_WAIT_PROBE',json.dumps(report),flush=True);return report
