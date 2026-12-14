import importlib,importlib.util,traceback,hashlib
import controls
c.__class__=importlib.reload(controls).Control
spec=importlib.util.spec_from_file_location('icl014_strategy',TASK/'code/strategy.py');strategy=importlib.util.module_from_spec(spec);spec.loader.exec_module(strategy)
assert c.report['status']=='diagnostic_failed' and 'Insufficient verified rotation range nut1' in c.report['error']
assert c.metric(1)['xy_m']<.001 and c.metric(1)['axis_deg']<10
archive=c.out/'contact_resume_source';archive.mkdir()
for f in (TASK/'code').glob('*.py'):(archive/f.name).write_bytes(f.read_bytes())
c.report['contact_resume_error']=c.report.pop('error');c.report['status']='diagnostic_resumed';c.diagnostic_mode=True;c.diagnostic_trace=(c.out/'task_trace.jsonl').open('a',buffering=131072)
try:
 strategy.finish_pair(c,1,c.hand('left')[1]);strategy.run(c,start_index=2);c.report.update(status='diagnostic_physics_passed',frames=c.frames,physical_duration_s=c.frames/30)
except BaseException as exc:c.report.update(status='diagnostic_failed',frames=c.frames,physical_duration_s=c.frames/30,error=repr(exc),traceback=traceback.format_exc());traceback.print_exc()
finally:c.diagnostic_mode=False;c.diagnostic_trace.close();c.save()
print('CONTACT_RESUMED_RESULT',c.report['status'],c.frames,flush=True)
