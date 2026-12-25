"""One serial, rendered motor qualification, without recording media."""
import importlib.util,json,time,sys,numpy as np
sys.path.insert(0,str(TASK/'code'))
request=json.loads((TASK/'runtime/repair_probe_request.json').read_text())
probe_case=request['case'];probe_name=request['name'];assert probe_name.replace('_','').isalnum()
def load_local(name):
 spec=importlib.util.spec_from_file_location('icl012_'+name,TASK/'code'/f'{name}.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
for helper_name in ('table_clearance','pickup_clearance','self_clearance','third_insertion'):sys.modules[helper_name]=load_local(helper_name)
controller=load_local('control');strategy=load_local('strategy')
class MotorProbe(controller.Control):
 def tick(self,phase,n=1):
  for _ in range(n):
   if getattr(self,'enforce_budget',False) and self.frames>=1199:raise RuntimeError('Motor qualification exceeded strict recording budget')
   super().tick(phase,1)
   self.env.sim.sim.forward();self.env.render()
   if hasattr(self,'motor_rows'):self.motor_rows.append({'phase':phase,'tubes':{k:self.state(k) for k in self.rigid}})
c=MotorProbe(globals());c.repair_policy=request['policy']
failure_index=TASK/'reports/failures'/probe_case.replace('/','__');original=json.loads(failure_index.read_text());original_result=json.loads((__import__('pathlib').Path(original['attempt'])/'result.json').read_text());anchor=original_result['initial_tubes']['tube1']['tip']
for reset_attempt in range(3):
 try:c.reset(probe_case)
 except RuntimeError as exc:
  if 'Source initial state not qualified' not in str(exc):raise
  if reset_attempt<2:continue
  out=TASK/'reports/repair_probes'/probe_case.replace('/','_');out.mkdir(parents=True,exist_ok=True);(out/(probe_name+'.json')).write_text(json.dumps({'source':probe_case,'name':probe_name,'policy':request['policy'],'passed':False,'error':repr(exc),'frames':0,'duration_s':0,'checks':{'initial_state':False},'metrics':{},'report':c.report,'initial_state_qualification':c.initial_state_qualification},indent=2));raise
 c.env.sim.sim.forward();c.env.render()
 anchor_error=float(np.linalg.norm(c.pose('tube1')[0]-np.asarray(anchor)))
 if anchor_error<.015:break
assert anchor_error<.015,{'source_readback_anchor_error_m':anchor_error}
# Formal begin() warms five recorders; each warmup advances one physics tick.
for _ in range(5):c.env.sim_step(render=True);c.env.render()
c.frames=0;c.step=0;c.motor_rows=[];c.enforce_budget=True;initial_states={k:c.state(k) for k in c.rigid};started=time.monotonic();error=None
try:
 c.tick('initial',6);strategy.run(c)
except Exception as exc:
 error=repr(exc)
 if getattr(c,'poisoned',None):raise
metrics={};checks={};last=c.motor_rows[-61:]
checks['completed']=error is None and len(c.report.get('assignments',[]))==3
checks['duration']=c.frames<1200
checks['stability_frames']=len(last)==61 and all(x['phase']=='final_stability' for x in last)
for assignment in c.report.get('assignments',[]):
 label=assignment['tube'];states=[x['tubes'][label] for x in last];tips=np.asarray([x['tip'] for x in states]);axes=np.asarray([x['axis'] for x in states]);hole=c.holes[assignment['hole']];depth=hole[2]-tips[:,2];tilt=np.degrees(np.arccos(np.clip(axes[:,2],-1,1)));cross=tips[:,:2]+axes[:,:2]*(depth/np.maximum(axes[:,2],1e-8))[:,None]
 metrics[label]={'min_depth_m':float(depth.min()),'max_tilt_deg':float(tilt.max()),'max_hole_error_m':float(np.linalg.norm(cross-hole[:2],axis=1).max()),'drift_m':float(np.linalg.norm(np.ptp(tips,axis=0)))}
 checks[label]=bool(np.all(depth>.045) and np.all(depth<.075) and np.all(tilt<30) and metrics[label]['max_hole_error_m']<.012 and metrics[label]['drift_m']<.003 and max(x['speed'] for x in states)<.02 and max(x['angular_speed'] for x in states)<.2)
checks['home']=all(np.max(np.abs(c.rm.get_joint(c.robots[side])[0]-c.home[side]))<.025 for side in c.robots)
report={'source':probe_case,'name':probe_name,'policy':request['policy'],'passed':all(checks.values()),'checks':checks,'metrics':metrics,'error':error,'source_anchor_error_m':anchor_error,'initial_states':initial_states,'final_states':{k:c.state(k) for k in c.rigid},'final_rows':c.motor_rows[-30:],'frames':c.frames,'duration_s':c.frames/30,'wall_s':time.monotonic()-started,'report':c.report,'motor_only':True,'pose_commands_after_motion_start':0,'rendered_every_frame':True,'pre_capture_settle_frames':c.pre_capture_settle_frames}
report['holes_world_m']=[x.tolist() for x in c.holes]
report['code_sha256']={name:__import__('hashlib').sha256((TASK/'code'/name).read_bytes()).hexdigest() for name in ('strategy.py','control.py','pickup_clearance.py','self_clearance.py','table_clearance.py','third_insertion.py','probe_source_repair.py')}
out=TASK/'reports/repair_probes'/probe_case.replace('/','_');out.mkdir(parents=True,exist_ok=True);(out/(probe_name+'.json')).write_text(json.dumps(report,indent=2))
print('REPAIR_PROBE_DONE',json.dumps({k:v for k,v in report.items() if k not in ('report','initial_states','final_states','final_rows')}),flush=True)
