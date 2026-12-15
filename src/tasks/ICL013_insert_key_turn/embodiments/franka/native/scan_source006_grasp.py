from batch_common import *
import hashlib,runpy
atomic(R/'controller.json',dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],launched_at=time.time()))
reserve(existing=identity())
results=[]
for x,z,angle in [(.028,.041,20.),(.028,.041,25.),(.028,.041,30.)]:
 d=json.load(open(T/'configs/motion_recipe.json'));d['slot_grasp_by_source']['clean/episode006'].update(offset_local_m=[x,0,z],wrist_back_tilt_deg=angle);d['status']='candidate';atomic(T/'configs/motion_recipe.json',d)
 state=json.load(open(T/'reports/batch_progress.json'));state.pop('error',None);state.update(stage='finite_lock_grasp_diagnostic',source='clean/episode006',updated_at=time.time(),candidate=[x,z,angle]);atomic(T/'reports/batch_progress.json',state)
 atomic(R/'next_source.json',dict(source='clean/episode006'))
 for name in ['switch_source.py','probe_source006_grasp.py']:
  p=T/'code/repairs'/name;r=execute('maintenance',script=name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),timeout=1200)
  if r['status']!='ok':raise RuntimeError(r)
 result=json.load(open(R/'source006_grasp_probe.json'));results.append(result);atomic(T/'reports/source006_grasp_scan.json',results);print(result,flush=True)
 if result['passed']:break
else:raise RuntimeError('Finite grasp candidates exhausted; inspect evidence')
runpy.run_path(str(T/'code/run_batch.py'),run_name='__main__')
