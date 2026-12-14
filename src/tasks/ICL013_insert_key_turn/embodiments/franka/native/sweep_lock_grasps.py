"""Finite geometry-guided lock-only sweep; reuse one resident and reset source each time."""
from batch_common import *
import hashlib
atomic(R/'controller.json',dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],launched_at=time.time()))
def stage(name,**kw):
 d=json.load(open(T/'reports/batch_progress.json'));d.pop('error',None);d.update(stage=name,updated_at=time.time(),controller_pid=os.getpid(),controller_start_ticks=Path('/proc/self/stat').read_text().split()[21],**kw);atomic(T/'reports/batch_progress.json',d)
base=json.load(open(T/'configs/motion_recipe.json'));results=[]
for index,(x,z,tilt) in enumerate([(.025,.041,20.),(.028,.041,20.),(.025,.042,20.),(.028,.040,20.),(.025,.040,15.),(.020,.038,10.)]):
 reserve(existing=identity());recipe=dict(base,version='robust_body_grip_sweep_v7_'+str(index),slot_grip_offset_local_m=[x,0,z],lock_wrist_back_tilt_deg=tilt,status='candidate');atomic(T/'configs/motion_recipe.json',recipe);atomic(R/'next_source.json',dict(source='clean/episode003'));stage('qualifying_lock_grasp',grasp_sweep_index=index)
 for name in ['switch_source.py','probe_lock_grasp_only.py']:
  p=T/'code/repairs'/name;receipt=execute('maintenance',script=name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),timeout=1200)
  if name=='switch_source.py' and receipt['status']!='ok':raise RuntimeError(receipt)
 result_path=Path(json.load(open(R/'last_lock_probe.json'))['result']);proof=json.load(open(result_path));contacts=json.load(open(result_path.parent/'contacts.json'))
 # Only a stable held-body pose without sustained gripping of the rotary core qualifies.
 core=max([row['max_force_N'] for row in contacts.get('tensor_rows',[]) if row['other'].endswith('/core') and row['phase'].startswith(('hold_slot','position_lock','diagnostic_lock'))]+[0.])
 row=dict(recipe=recipe,passed=proof['passed'],error=proof.get('error'),core_force_N=core,result=str(result_path));results.append(row);atomic(T/'reports/lock_grasp_sweep.json',dict(results=results));print(json.dumps(row),flush=True)
 if proof['passed'] and core<.5:
  # Repeat the exact reset/pick/transport once to reject marginal one-off edge grasps.
  for repeat_name in ['switch_source.py','probe_lock_grasp_only.py']:
   repeat_script=T/'code/repairs'/repeat_name;repeat_receipt=execute('maintenance',script=repeat_name,sha256=hashlib.sha256(repeat_script.read_bytes()).hexdigest(),timeout=1200)
   if repeat_name=='switch_source.py' and repeat_receipt['status']!='ok':raise RuntimeError(repeat_receipt)
  repeat_path=Path(json.load(open(R/'last_lock_probe.json'))['result']);repeat_proof=json.load(open(repeat_path));repeat_contacts=json.load(open(repeat_path.parent/'contacts.json'));repeat_core=max([r['max_force_N'] for r in repeat_contacts.get('tensor_rows',[]) if r['other'].endswith('/core') and r['phase'].startswith(('hold_slot','position_lock','diagnostic_lock'))]+[0.]);row.update(repeat_result=str(repeat_path),repeat_passed=repeat_proof['passed'],repeat_core_N=repeat_core);atomic(T/'reports/lock_grasp_sweep.json',dict(results=results))
  if not repeat_proof['passed'] or repeat_core>=.5:continue
  stage('lock_grasp_probe_passed',selected_grasp=recipe);atomic(T/'reports/selected_lock_grasp.json',row);break
else:stage('paused_on_error',error='Finite lock grasp sweep exhausted; inspect physical evidence')
