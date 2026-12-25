import importlib.util,json,time,sys,numpy as np
sys.path.insert(0,str(TASK/'code'))
def load_local(name):
 spec=importlib.util.spec_from_file_location('icl012_'+name,TASK/'code'/f'{name}.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
for helper_name in ('table_clearance','pickup_clearance','self_clearance','third_insertion'):sys.modules[helper_name]=load_local(helper_name)
controller=load_local('control067_depth_candidate');strategy=load_local('strategy')
class MotorProbe(controller.Control):
 def tick(self,phase,n=1):
  for _ in range(n):
   super().tick(phase,1)
   if hasattr(self,'motor_rows'):self.motor_rows.append({'phase':phase,'tubes':{k:self.state(k) for k in self.rigid}})
c=MotorProbe(globals());expected=json.loads(next((TASK/'attempts').glob('clean_episode_067_*/task_trace.jsonl')).open().readline())
for reset_attempt in range(3):
 c.reset('clean/episode_067');c.env.sim.sim.forward();c.env.render();c.tick('diagnostic_readback',1)
 errors={k:float(np.linalg.norm(c.pose(k)[0]-np.asarray(expected['tubes'][k]['tip']))) for k in c.rigid}
 if max(errors.values())<.003:break
assert max(errors.values())<.003,errors
c.frames=0;c.step=0;c.motor_rows=[];started=time.monotonic();error=None
try:
 c.tick('initial',6);strategy.run(c)
except Exception as exc:error=repr(exc)
metrics={};checks={};last=c.motor_rows[-61:]
checks['completed']=error is None and len(c.report.get('assignments',[]))==3
checks['duration']=c.frames<1200
checks['stability_frames']=len(last)==61 and all(x['phase']=='final_stability' for x in last)
for assignment in c.report.get('assignments',[]):
 label=assignment['tube'];states=[x['tubes'][label] for x in last];tips=np.asarray([x['tip'] for x in states]);axes=np.asarray([x['axis'] for x in states]);hole=c.holes[assignment['hole']];depth=hole[2]-tips[:,2];tilt=np.degrees(np.arccos(np.clip(axes[:,2],-1,1)));cross=tips[:,:2]+axes[:,:2]*(depth/np.maximum(axes[:,2],1e-8))[:,None]
 metrics[label]={'min_depth_m':float(depth.min()),'max_tilt_deg':float(tilt.max()),'max_hole_error_m':float(np.linalg.norm(cross-hole[:2],axis=1).max()),'drift_m':float(np.linalg.norm(np.ptp(tips,axis=0)))}
 checks[label]=bool(np.all(depth>.045) and np.all(depth<.075) and np.all(tilt<30) and metrics[label]['max_hole_error_m']<.012 and metrics[label]['drift_m']<.003 and max(x['speed'] for x in states)<.02 and max(x['angular_speed'] for x in states)<.2)
checks['home']=all(np.max(np.abs(c.rm.get_joint(c.robots[side])[0]-c.home[side]))<.025 for side in c.robots)
report={'source':'clean/episode_067','passed':all(checks.values()),'checks':checks,'metrics':metrics,'error':error,'initial_errors_m':errors,'frames':c.frames,'duration_s':c.frames/30,'wall_s':time.monotonic()-started,'report':c.report,'motor_only':True,'pose_commands_after_motion_start':0}
(TASK/'reports/layout067_depth_margin_probe.json').write_text(json.dumps(report,indent=2));print('DEPTH_PROBE_DONE',json.dumps(report),flush=True)
