from batch_common import *
import hashlib,runpy
atomic(R/'controller.json',dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],launched_at=time.time()))
case=json.load(open(T/'reports/batch_progress.json'))['source'];assert case=='clean/episode010';reserve(existing=identity());results=[]
for shift,angle in [(0.,30.),(0.,35.),(.02,25.),(.04,25.),(.06,25.)]:
 recipe=json.load(open(T/'configs/motion_recipe.json'));recipe.setdefault('slot_grasp_by_source',{})[case]=dict(offset_local_m=[.028,0,.041],wrist_back_tilt_deg=angle,reason='Finite actual grasp/transport clearance scan after measured palm contact');recipe['status']='candidate';atomic(T/'configs/motion_recipe.json',recipe)
 path=T/'configs/layout_adjustments.json';adjust=json.load(open(path))
 if shift:adjust[case]=dict(padlock_translation_m=[0,shift,0],reason='Repeated measured palm contact; finite smallest-shift physical grasp/clearance scan',authority='User-approved small object adjustment after repeated failures; 流程_ICL013.txt rule7')
 else:adjust.pop(case,None)
 atomic(path,adjust)
 progress=json.load(open(T/'reports/batch_progress.json'));progress.pop('error',None);progress.update(stage='finite_lock_clearance_diagnostic',source=case,updated_at=time.time(),candidate=dict(shift_y_m=shift,wrist_deg=angle));atomic(T/'reports/batch_progress.json',progress);atomic(R/'next_source.json',dict(source=case))
 for name in ['switch_source.py','probe_lock_hold_clearance.py']:
  p=T/'code/repairs'/name;r=execute('maintenance',script=name,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),timeout=1200);assert r['status']=='ok',r
 result=json.load(open(R/'last_lock_hold_clearance.json'));result.update(shift_y_m=shift,wrist_deg=angle);results.append(result);atomic(T/'reports'/('lock_clearance_scan_'+case.replace('/','_')+'.json'),results);print(json.dumps(result),flush=True)
 if result['passed']:break
else:raise RuntimeError('Finite lock clearance candidates exhausted; inspect physical evidence')
runpy.run_path(str(T/'code/run_batch.py'),run_name='__main__')
