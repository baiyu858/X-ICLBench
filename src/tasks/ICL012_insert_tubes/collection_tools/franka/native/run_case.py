from pathlib import Path
import importlib.util,time,json,traceback,sys
sys.path.insert(0,str(TASK/'code'));importlib.invalidate_caches()
sys.modules.pop('scene_adapter',None)
request=json.loads((TASK/'runtime/selected_case.json').read_text())
selected_case=request['case']
initialization_started=time.monotonic();reused_environment='env' in globals()
if 'env' not in globals():exec(compile((TASK/'code/initialize.py').read_text(),str(TASK/'code/initialize.py'),'exec'),globals())
def load(name):
 spec=importlib.util.spec_from_file_location('icl012_'+name,TASK/'code'/f'{name}.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
initialization_s=time.monotonic()-initialization_started
for helper_name in ('table_clearance','pickup_clearance','self_clearance','third_insertion'):
 sys.modules[helper_name]=load(helper_name)
controller=load('control');strategy=load('strategy')
switch_started=time.monotonic()
c=controller.Control(globals());c.repair_policy=strategy.SOURCE_REPAIRS.get(selected_case,{});c.reset(selected_case);switch_s=time.monotonic()-switch_started
attempt=selected_case.replace('/','_')+'_'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())
capture_setup_started=time.monotonic();c.begin(attempt);capture_setup_s=time.monotonic()-capture_setup_started;error=None;motion_started=time.monotonic()
import cProfile
profile_flag=TASK/'runtime/PROFILE_NEXT'
profiler=cProfile.Profile() if profile_flag.exists() else None
if profiler:
 profile_flag.unlink();profiler.enable()
try:
 c.tick('initial',6);strategy.run(c)
except BaseException as e:
 error={'error':repr(e),'traceback':traceback.format_exc()};print(error['traceback'],flush=True)
finally:
 if profiler:
  profiler.disable();profile_dir=TASK/'reports/performance';profile_dir.mkdir(exist_ok=True)
  profiler.dump_stats(str(profile_dir/(attempt+'.pstats')))
 motion_s=time.monotonic()-motion_started;close_started=time.monotonic();c.finish(error)
 c.report['phase_wall_s']={'initialization_or_reuse_s':initialization_s,'reused_environment':reused_environment,'scene_switch_s':switch_s,'capture_setup_s':capture_setup_s,'planning_physics_capture_s':motion_s,'encoding_storage_close_s':time.monotonic()-close_started};c.save()
print('ATTEMPT_DONE',str(c.out),c.report['status'],c.report['video_duration_s'],flush=True)
if error:raise RuntimeError(error['error'])
