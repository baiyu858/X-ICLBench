"""Single serial hard collection -> validation -> NAS verification -> cleanup."""
from pathlib import Path
import fcntl,hashlib,json,os,shutil,signal,subprocess,sys,time,traceback
T=Path(__file__).resolve().parents[1];PY='/root/autodl-fs/ouziyi/isaac51/bin/python'
sys.path.insert(0,str(T/'code'));from run_franka import atomic
lock=(T/'runtime/batch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def read(p):return json.loads(Path(p).read_text())
def resources():
 d={}
 for key,p in [('system','/'),('data','/root/autodl-tmp'),('fs','/root/autodl-fs')]:
  s=os.statvfs(p);d[key]={'free_bytes':s.f_bavail*s.f_frsize,'free_inodes':s.f_favail}
 return d
def update(stage,name=None,**kw):
 r=read(T/'reports/batch_progress.json')
 if stage!='needs_recovery':r.pop('error',None);r.pop('traceback',None)
 r.update(state=stage,current_source=name,next_source=('hard/'+name if name else None),last_update=time.time(),controller_pid=os.getpid(),resources=resources(),**kw);atomic(T/'reports/batch_progress.json',r);print(json.dumps({'stage':stage,'source':name,**kw}),flush=True)
def check_worker():
 w=read(T/'runtime/worker.json');pid=w['pid'];assert Path(f'/proc/{pid}').exists(),'Resident missing';assert Path(f'/proc/{pid}/stat').read_text().split()[21]==w['start_ticks'],'Resident identity changed';return w
def command(code,name):
 w=check_worker();assert w['status']=='ready',w
 p=T/'runtime/command.py';assert not p.exists();tmp=p.with_suffix('.tmp');tmp.write_text(code);tmp.replace(p)
 began=time.monotonic();seen=False
 while True:
  time.sleep(.5);w=check_worker()
  if w['status']=='executing':seen=True
  if w['status']=='ready' and not p.exists() and (seen or w['time']>time.time()-2):
   assert w['last_result']['status']=='ok',w;return
  if time.monotonic()-began>1800:raise RuntimeError('Resident operation deadline '+name)
def run(cmd,log,timeout=1800):
 with (T/'logs'/log).open('w') as f:
  process=subprocess.Popen(cmd,cwd=T,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
  try:code=process.wait(timeout=timeout)
  except subprocess.TimeoutExpired:
   os.killpg(process.pid,signal.SIGTERM)
   try:process.wait(timeout=10)
   except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
   raise RuntimeError('Transport operation deadline '+log)
 if code:raise RuntimeError(f'Command failed ({code}): {log}\n'+(T/'logs'/log).read_text()[-5000:])
def publish_with_reconnect(p,name):
 attempt=0
 while True:
  attempt+=1
  try:
   run([sys.executable,str(T/'code/publish_sample.py'),str(p)],name+'_publish.log',480)
   return
  except RuntimeError as exc:
   msg=str(exc)
   transport=any(s in msg for s in ['Transport operation deadline','Connection timed out','Connection reset','Broken pipe','timed out','returncode=255','rsync error:','Connection closed','unexplained error'])
   if not transport:raise
   event={'source':name,'time':time.time(),'attempt':attempt,'error':msg[-3000:],'preserved_accepted_attempt':str(p)}
   with (T/'reports/transport_retries.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
   update('waiting_transport',name,transport_attempt=attempt)
   # Probe a fresh, pinned connection without modifying the shared tunnel.
   from publish_sample import sink_config
   c=sink_config();args=['ssh','-F','/dev/null','-T','-p',str(c['port']),'-i',c['identity_file'],'-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','HostKeyAlias='+c['host_key_alias'],'-o','ConnectTimeout=8','-o','ServerAliveInterval=5','-o','ServerAliveCountMax=1','-o','ControlMaster=no','-o','ControlPath=none',c['host'],'true']
   while True:
    try:
     q=subprocess.run(args,capture_output=True,timeout=15)
     if q.returncode==0:break
    except subprocess.TimeoutExpired:pass
    update('waiting_transport',name,transport_attempt=attempt);time.sleep(20)
   update('uploading',name,transport_attempt=attempt)
def retain_and_clean(p,receipt):
 proof=read(receipt);assert proof['status']=='verified' and proof['final_directory_sha256_reverified'];assert read(p/'writers_closed.json')['all_managed_writers_closed'];assert check_worker()['status']=='ready'
 for rel,info in proof['manifest'].items():
  f=p/rel;assert f.stat().st_size==info['size'] and hashlib.sha256(f.read_bytes()).hexdigest()==info['sha256'],rel
 name=proof['episode'];audit=T/'reports/episodes'/name;audit.mkdir(parents=True,exist_ok=True)
 for fn in ['result.json','validation.json','storage_validation.json','source_correspondence.json','scene_readback.json','hardware_dependency_readback.json','video_alignment.json','object_trace.jsonl','review_sheet.jpg','writers_closed.json']:
  shutil.copy2(p/fn,audit/fn)
 # Keep current scene's input references outside the removable attempt.
 state=T/'runtime/scene_state/current';state.mkdir(parents=True,exist_ok=True)
 for fn in ['layout.json','source_correspondence.json','native_config_used.yml','franka_curobo.yml','camera_stand_used.json','hard_scene.json','lighting_used.json','table_texture.png']:
  if (p/fn).exists():shutil.copy2(p/fn,state/fn)
  elif (state/fn).exists():(state/fn).unlink()
 # Texture used by the live stage remains valid until the next source switch.
 command("""import resident_collect
c=run_franka.ACTIVE_CONTEXT
c.out=TASK/'runtime/scene_state/current'
resident_collect.ACTIVE_CONTEXT=c
""",name+' retain scene input')
 for q in Path(f"/proc/{check_worker()['pid']}/fd").iterdir():
  try:assert not os.readlink(q).startswith(str(p)+'/')
  except OSError:pass
 released=sum(f.stat().st_size for f in p.rglob('*') if f.is_file());shutil.rmtree(p);proof.update(local_cleanup={'completed':True,'bytes_released':released,'time':time.time(),'audit':str(audit)},user_sample_acceptance='accepted');atomic(receipt,proof)
 v=read(audit/'validation.json');index=read(T/'reports/delivered_index.json');index['episodes']=[x for x in index['episodes'] if x['delivery_episode']!=name];index['episodes'].append({'split':'hard','source_episode':proof['source_episode'],'delivery_episode':name,'nas_path':proof['nas_path'],'frames':v['frames'],'duration_s':v['duration_s'],'strict_lt24':True,'automated_acceptance':True,'remote_sha256_verified':True,'remote_final_reverified':True,'local_full_media_cleaned':True,'receipt':str(receipt.relative_to(T)),'manifest_id':proof['manifest_id']});index['episodes'].sort(key=lambda x:x['delivery_episode']);atomic(T/'reports/delivered_index.json',index)
 return len(index['episodes'])
try:
 rows=[r for r in read(T/'plan.json')['rows'] if r['split']=='hard'];assert len(rows)==75
 for row in rows[1:]:
  name=row['source_name'];receipt=T/'reports/nas_uploads'/('hard_'+name+'.json')
  if receipt.exists() and read(receipt).get('local_cleanup',{}).get('completed'):continue
  if receipt.exists() and read(receipt)['status']=='verified':
   update('cleaning',name);count=retain_and_clean(Path(read(receipt)['local_path']),receipt);update('running',name,automatically_verified_and_uploaded_hard=count,last_completed=name);continue
  res=resources()
  if res['data']['free_bytes']<5.4*2**30:
   from task_resources import prune_inactive
   prune_inactive();res=resources()
  assert res['system']['free_bytes']>4*2**30 and res['data']['free_bytes']>5*2**30 and res['fs']['free_inodes']>=5000,('Resource admission',res)
  attempts=sorted((T/'attempts').glob('hard_'+name+'_try*'));p=attempts[-1] if attempts else T/'attempts'/('hard_'+name+'_try01')
  if (p/'result.json').exists() and read(p/'result.json')['status']=='failed':
   authorization=read(T/'runtime/retry_authorizations.json').get(name)
   assert authorization and authorization['diagnosed_and_fixed'],('Unresolved failure',name)
   p=T/'attempts'/('hard_'+name+'_try%02d'%authorization['next_attempt'])
  started=time.monotonic();update('collecting',name)
  if not (p/'result.json').exists():
   command("""import sys,importlib
sys.path.insert(0,str(TASK/'code'));importlib.invalidate_caches()
import resident_collect
importlib.reload(resident_collect)
import audit_active_scene
importlib.reload(audit_active_scene)
import task_strategy
importlib.reload(task_strategy)
row=next(r for r in json.loads((TASK/'plan.json').read_text())['rows'] if r['split']=='hard' and r['source_name']==%r)
overrides=TASK/'runtime/control_overrides.json'
if overrides.exists():row['control_override']=json.loads(overrides.read_text()).get(row['source_name'],{})
code=resident_collect.collect(run_franka.ACTIVE_CONTEXT,TASK/%r,row)
if hasattr(resident_collect,'ACTIVE_CONTEXT'):run_franka.ACTIVE_CONTEXT=resident_collect.ACTIVE_CONTEXT
assert code==0,{k:resident_collect.LAST_REPORT.get(k) for k in ['status','error','frames','contacts','independent_checks']}
"""%(name,str(p.relative_to(T))),name)
  assert read(p/'result.json')['status']=='completed',read(p/'result.json')
  timing={'collection_s':time.monotonic()-started};update('validating',name)
  tick=time.monotonic()
  frozen=(p/'validation.json').exists() and read(p/'result.json').get('accepted') and (p/'provenance_snapshot.tar.gz').exists()
  if not frozen:
   run([PY,str(T/'code/validate_sample.py'),str(p)],name+'_validation.log');run([PY,str(T/'code/prepare_episode.py'),str(p)],name+'_prepare.log')
  timing['validation_freeze_s']=time.monotonic()-tick
  update('uploading',name);tick=time.monotonic();publish_with_reconnect(p,name);timing['upload_verify_s']=time.monotonic()-tick
  update('cleaning',name);count=retain_and_clean(p,receipt);timing['closed_cycle_s']=time.monotonic()-started;atomic(T/'reports/episodes'/name/'timing.json',timing)
  update('running',name,automatically_verified_and_uploaded_hard=count,last_completed=name,last_cycle_timing_s=timing)
 update('completed',None,automatically_verified_and_uploaded_hard=75)
except BaseException as exc:
 traceback.print_exc();update('needs_recovery',locals().get('name'),error=repr(exc),traceback=traceback.format_exc());sys.exit(1)
