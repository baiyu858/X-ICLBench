"""Serial, recoverable capture -> independent acceptance -> NAS hash -> local cleanup."""
import os,sys,json,time,uuid,fcntl,shutil,subprocess,hashlib,zipfile,traceback
from pathlib import Path
T=Path(__file__).resolve().parents[1];R=T/'runtime';sys.path[:0]=[str(T/'code'),'/autodl-fs/data/kangning']
from resource_guard import atomic,reserve,identity
from publish_nas import inventory
from output_cleanup_guard import exclusive_output_leases
lock=(R/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def state(stage,**extra):
 p=T/'reports/batch_progress.json';d=json.loads(p.read_text()) if p.exists() else {}
 d.update(stage=stage,updated_at=time.time(),controller_pid=os.getpid(),controller_start_ticks=identity(os.getpid()),**extra)
 atomic(p,d);print(json.dumps(dict(stage=stage,**extra)),flush=True)
def sync_index():
 rows=[]
 for p in sorted((T/'reports/nas_uploads').glob('*.json')):
  d=json.loads(p.read_text())
  if d.get('status')=='verified':rows.append({k:d.get(k) for k in ['source_episode','split','episode','nas_path','manifest_id','total_bytes','verified_unix','local_cleanup']})
 atomic(T/'reports/delivered_index.json',dict(task=T.name,entries=rows))
 state('progress_updated',remote_verified=len(rows),local_cleaned=sum(bool(r.get('local_cleanup',{}).get('completed')) for r in rows))
 return {r['source_episode']:r for r in rows}
def row_for(case):
 p=T/('plan.json' if (T/'plan.json').exists() else 'inputs/plan_refresh_partial.json')
 return next((r for r in json.loads(p.read_text())['rows'] if r['case_id']==case),None)
def worker():
 w=json.loads((R/'worker.json').read_text());assert identity(w['pid'])==w['start_ticks'],'Resident identity lost; diagnose before restart'
 return w
def wait_command(cmd):
 while True:
  w=worker()
  if w['status']=='ready' and w.get('last_result',{}).get('command_id')==cmd['id']:return w['last_result']
  if time.time()-cmd['created_at']>2100:raise RuntimeError('Resident command no progress within bounded deadline; preserve current attempt')
  time.sleep(10)
def freeze_code(a):
 bundle=T/'source/task_code.zip'
 if not bundle.exists():
  with zipfile.ZipFile(bundle,'x',zipfile.ZIP_DEFLATED) as z:
   for p in sorted((T/'code').glob('*')):
    if p.is_file():z.write(p,'code/'+p.name)
  atomic(T/'source/task_code_manifest.json',dict(sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (T/'code').glob('*') if p.is_file()}))
 shutil.copy2(bundle,a/'task_code.zip');shutil.copy2(T/'source/task_code_manifest.json',a/'task_code_manifest.json')
def closed_output(a):
 # Kit's first log remains open for the whole resident lifetime; move it into runtime.
 p=a/'kit.log'
 if p.exists():p.rename(R/('kit_'+a.name+'.log'))
 warm=a/'warmup_video'
 if warm.exists():
  with exclusive_output_leases((warm,)):shutil.rmtree(warm)
def main():
 done=sync_index()
 for case in range(150):
  while (row:=row_for(case)) is None:
   state('waiting_source_refresh',case_id=case);time.sleep(30)
  source=row['source_episode'];split=row['split'];name=f"episode{row['episode_id']:03d}";dest=T/split/name
  if source in done and done[source].get('local_cleanup',{}).get('completed'):continue
  audit=json.loads((T/'reports/existing_delivery_audit.json').read_text())
  prior=next((r for r in audit['rows'] if r['case_id']==case),None)
  while prior is None:
   state('waiting_existing_source_mapping_audit',case_id=case);time.sleep(30)
   audit=json.loads((T/'reports/existing_delivery_audit.json').read_text());prior=next((r for r in audit['rows'] if r['case_id']==case),None)
  assert prior['source_mapping_verified'] and prior['reusable'] is False
  inputdir=T/'inputs/franka'/split/name;inputdir.mkdir(parents=True,exist_ok=True);atomic(inputdir/'input.json',row)
  candidates=[]
  for p in (T/'attempts').glob('*/source_correspondence.json'):
   r=json.loads(p.read_text())
   if r['source_episode']==source:candidates.append(p.parent)
  current=worker()
  if current['status']=='running' and current['command']['case_id']==case:
   cmd=current['command'];a=Path(cmd['out']);state('resuming_active_command',source=source,attempt=str(a));outcome=wait_command(cmd)
  else:
   completed=[a for a in candidates if json.loads((a/'result.json').read_text()).get('status')=='completed']
   if completed:
    assert len(completed)==1;a=completed[0];outcome=dict(status='ok')
   else:
    while True:
     try:reserve();break
     except RuntimeError as e:
      if 'RESOURCE_WAIT' not in str(e):raise
      state('waiting_resources',source=source,reason=str(e));time.sleep(45)
    assert worker()['status']=='ready'
    a=T/'attempts'/(split+'_'+name+'_'+uuid.uuid4().hex[:8]);cmd=dict(id=uuid.uuid4().hex,case_id=case,out=str(a),created_at=time.time())
    state('collecting',source=source,attempt=str(a));atomic(R/'command.json',cmd);outcome=wait_command(cmd)
  if outcome['status']!='ok':raise RuntimeError('Diagnose failed source before retry: '+str(a)+' '+str(outcome))
  state('validating',source=source,attempt=str(a))
  with (T/'logs'/f'{split}_{name}_validation.log').open('a') as log:
   p=subprocess.run(['bash',str(T/'code/activate_run.sh'),str(T/'code/validate_episode.py'),str(a)],stdout=log,stderr=subprocess.STDOUT,timeout=900)
  assert p.returncode==0,'Independent validation failed: '+str(a)
  closed_output(a);freeze_code(a)
  if case==0 and not (T/'reports/pilot_visual_review.json').exists():
   state('waiting_first_sample_visual_diagnostic',source=source,attempt=str(a))
   while not (T/'reports/pilot_visual_review.json').exists():time.sleep(5)
   assert json.loads((T/'reports/pilot_visual_review.json').read_text())['passed']
   review=json.loads((a/'validation.json').read_text());review['visual_review']='AI_inspected_sample_frames';atomic(a/'validation.json',review)
  if not dest.exists():
   dest.mkdir(parents=True)
   for p in a.rglob('*'):
    q=dest/p.relative_to(a)
    if p.is_dir():q.mkdir(exist_ok=True)
    else:os.link(p,q)
  state('uploading_and_verifying',source=source)
  with (T/'logs'/f'{split}_{name}_publish.log').open('a') as log:
   p=subprocess.run([sys.executable,str(T/'code/publish_nas.py'),split,str(row['episode_id'])],stdout=log,stderr=subprocess.STDOUT,timeout=7500)
  assert p.returncode==0,'NAS failure: retain local payload and diagnose publication'
  receipt_path=T/'reports/nas_uploads'/f'{split}_{name}.json';receipt=json.loads(receipt_path.read_text());assert receipt['published_reverified'] and receipt['status']=='verified'
  state('verified_cleaning',source=source)
  with exclusive_output_leases((dest,a),expected_inventory=receipt['manifest'],inventory_root=dest) as guard:
   shutil.rmtree(dest);shutil.rmtree(a)
  receipt['local_cleanup']=dict(completed=True,time=time.time(),reference_guard=guard);atomic(receipt_path,receipt)
  done=sync_index()
  if case==0:atomic(T/'reports/pilot_delivered.json',dict(source=source,nas_path=receipt['nas_path'],duration_s=review['measured_franka_videos']['video.mp4']['duration'],source_duration_s=row['source_video_duration_s'],limit_s=row['duration_limit_s'],verified=True,time=time.time()))
 state('all_150_remote_verified',remote_verified=len(done))
if __name__=='__main__':
 try:main()
 except BaseException as e:
  state('recoverable_diagnostic_hold',error=repr(e),traceback=traceback.format_exc());raise
