import importlib.util,traceback
spec=importlib.util.spec_from_file_location('icl014_strategy',TASK/'code/strategy.py');strategy=importlib.util.module_from_spec(spec);spec.loader.exec_module(strategy)
assert c.report['status']=='diagnostic_failed' and 'Pregrasp rotation path rejected nut1' in c.report['error']
c.report['resumed_from_error']=c.report.pop('error');c.report['status']='diagnostic_resumed';c.diagnostic_mode=True;c.diagnostic_trace=(c.out/'task_trace.jsonl').open('a',buffering=131072)
try:
 strategy.finish_pair(c,1,np.array([[0.,1.,0.],[1.,0.,0.],[0.,0.,-1.]]));strategy.run(c,start_index=2);c.report.update(status='diagnostic_physics_passed',frames=c.frames,physical_duration_s=c.frames/30)
except BaseException as exc:c.report.update(status='diagnostic_failed',frames=c.frames,physical_duration_s=c.frames/30,error=repr(exc),traceback=traceback.format_exc());traceback.print_exc()
finally:c.diagnostic_mode=False;c.diagnostic_trace.close();c.save()
print('RESUMED_DIAGNOSTIC_RESULT',c.report['status'],c.frames,flush=True)
