import importlib.util,json,time,numpy as np
import sys
sys.path.insert(0,str(TASK/'code'));importlib.invalidate_caches()
spec=importlib.util.spec_from_file_location('self_clearance',TASK/'code/self_clearance.py');native_self_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(native_self_module);sys.modules['self_clearance']=native_self_module
def load_local(name):
 spec=importlib.util.spec_from_file_location('icl012_'+name,TASK/'code'/f'{name}.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
for helper_name in ('table_clearance','pickup_clearance','self_clearance','third_insertion'):sys.modules[helper_name]=load_local(helper_name)
controller=load_local('control');strategy=load_local('strategy040_order_candidate');c=controller.Control(globals());c.reset('clean/episode_040');c.env.sim.sim.forward();c.env.render();c.tick('diagnostic_reset_readback',1)
rows=json.loads((TASK/'attempts/clean_episode_040_20261119T110840Z/task_trace.jsonl').open().readline());errors={label:float(np.linalg.norm(c.pose(label)[0]-np.asarray(rows['tubes'][label]['tip']))) for label in c.rigid};assert max(errors.values())<.003,errors
c.frames=0;c.step=0;started=time.monotonic();error=None
try:strategy.run(c)
except Exception as exc:
 error=repr(exc)
 if getattr(c,'poisoned',None):raise
report={'source':'clean/episode_040','probe':'native neighbor collision checks plus tube2/tube1/tube0 physical order','initial_errors_m':errors,'error':error,'report':c.report,'tubes':{k:c.state(k) for k in c.rigid},'frames':c.frames,'simulation_duration_s':c.frames/30,'wall_s':time.monotonic()-started}
(TASK/'reports/layout040_reordered_probe.json').write_text(json.dumps(report,indent=2));print('ROLL_PROBE_DONE',json.dumps(report),flush=True)
