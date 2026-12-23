from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import json, hashlib, os, sys, subprocess, time, signal, fcntl, uuid, threading
R=Path(__file__).resolve().parent
sys.path.insert(0,'/autodl-fs/data/kangning')
import failure_retention as retention
S=json.loads((R/'settings.json').read_text());M=json.loads((R/'plan/manifest.json').read_text())
ROWS={(r['split'],r['episode_id']):r for r in M['entries']}
GUARD=threading.Lock();ACTIVE={};STOP=threading.Event()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return retention.read(p)
def atomic(p,d):retention.atomic(p,d)
def counts():
 return {k:len(list((R/'episodes').glob(k+'_*'))) for k in ['clean','hard']}
def status(state,**extra):
 with GUARD:atomic(R/'control/status.json',dict(updated=time.time(),pid=os.getpid(),state=state,target=S['quotas'],accepted=counts(),active=dict(ACTIVE),**extra))
def register():
 reg=retention.REGISTRY;lock=reg.with_suffix('.register.lock')
 with lock.open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);d=read(reg)
  batch=dict(task='017',root=str(R),adapter='jobs',jobs='jobs',head_video='video.mp4',id_regex='(clean|hard)_[0-9]{3}_v[0-9]+_[0-9a-f]{8}',log_suffixes=['.log'],head_mapping_source='shared_runtime.multi_camera_capture.CAMERA_FILES: cam_head=video.mp4')
  found=[b for b in d['batches'] if b['root']==str(R)]
  if found:assert found==[batch], 'Registry drift'
  else:d['batches'].append(batch);atomic(reg,d)
def resources(gpu):
 try:free=int(subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
 except Exception:return False
 mem=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))/1024**2
 fs=os.statvfs(R);disk=fs.f_bavail*fs.f_frsize/1024**3;root=os.statvfs('/');rootfree=root.f_bavail*root.f_frsize/1024**3
 return fs.f_favail>=S['min_fs_free_inodes'] and free>=S['min_gpu_free_mib'] and mem>=S['min_host_available_gib'] and disk>=S['min_fs_free_gib'] and rootfree>=S['min_root_free_gib']
def terminal(job,journal,accepted):
 job.update(state='accepted' if accepted else 'failed',finished=time.time());atomic(journal,job);retention.ensure_service()
def collect(kind,i,gpu,pilot=False):
 slot=f'{kind}_{i:03d}';link=R/'episodes'/slot
 if link.is_symlink():return True
 row=ROWS[(kind,i)]
 for attempt in range(S['max_attempts_per_slot']):
  if STOP.is_set():return False
  while not resources(gpu):
   if STOP.is_set():return False
   status('waiting_for_resources',phase='pilot' if pilot else 'formal');time.sleep(15)
  assert sha(S['franka_config'])==S['franka_sha256'],'Common hardware configuration changed'
  assert sha(row['config'])==row['config_sha256'],'Frozen task layout changed'
  assert sha(S['runner'])==M['runner_sha256'],'Runner changed'
  ident=f'{slot}_v{attempt}_{uuid.uuid4().hex[:8]}';out=R/'attempts'/ident;journal=R/'jobs'/(ident+'.json');log=R/'logs'/(ident+'.log')
  job=dict(id=ident,episode_id=i,split=kind,gpu=gpu,host='seeta-2gpu',state='prepared',output=str(out),started=time.time(),plan_sha256=row['config_sha256'])
  atomic(journal,job);retention.ensure_service()
  args=[S['python'],'-u',S['runner'],'--config',row['config'],'--out',str(out),'--episode-id',str(i),'--seed',str(row['seed']),'--gpu',str(gpu),'--asset-root',S['asset_root'],'--franka-config',S['franka_config']]
  if kind=='hard':args+=['--hard','--batch-seed','17']
  env=os.environ.copy();cache=R/'runtime_cache'/f'gpu{gpu}';cache.mkdir(parents=True,exist_ok=True)
  for var,folder in [('CUDA_CACHE_PATH','cuda'),('TORCH_EXTENSIONS_DIR','torch'),('TRITON_CACHE_DIR','triton')]:
   path=cache/folder;path.mkdir(exist_ok=True);env[var]=str(path)
  with log.open('w') as stream:
   process=subprocess.Popen(args,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,env=env)
   job.update(state='running');atomic(journal,job)
   with GUARD:ACTIVE[slot]=dict(pid=process.pid,gpu=gpu,output=str(out),phase='pilot' if pilot else 'formal')
   status('pilot_running' if pilot else 'formal_running')
   started=time.monotonic();ready_at=None;forced=False
   while process.poll() is None:
    ready=read(out/'shutdown_ready.json')
    if ready.get('all_managed_writers_closed') and ready.get('report_saved'):
     ready_at=ready_at or time.monotonic()
     if time.monotonic()-ready_at>90:
      os.killpg(process.pid,signal.SIGTERM);break
    if STOP.is_set() or time.monotonic()-started>S['attempt_timeout_s']:
     forced=True;os.killpg(process.pid,signal.SIGTERM);break
    time.sleep(3)
   try:process.wait(timeout=25)
   except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
  result=read(out/'result.json');ready=read(out/'shutdown_ready.json')
  atomic(R/'control'/(ident+'_worker_exit.json'),dict(checked=time.time(),returncode=process.returncode,forced=forced,result_status=result.get('status'),error=result.get('error'),tracking_failure=result.get('tracking_failure'),accepted=result.get('accepted'),shutdown_ready=ready,log_tail=log.read_text(errors='replace')[-12000:]))
  passed=((result.get('first_finger_contact') or {}).get('physical_two_finger_contact') is True and (result.get('first_finger_contact') or {}).get('two_finger_contact_confirmed') is True and not forced and result.get('accepted') is True and ready.get('all_managed_writers_closed') is True and all(result.get(k,{}).get('passed') is True for k in ['tool_stability','tool_naturalness','data_validation','camera_validation','duration_validation','storage_validation','validation','episode_bundle']))
  if passed:
   # Independently confirm the retained, synchronized head stream is present.
   assert (out/'video.mp4').stat().st_size>1024
   import cv2
   video=cv2.VideoCapture(str(out/'video.mp4'));fps=video.get(cv2.CAP_PROP_FPS);decoded=0
   while True:
    ok,_=video.read()
    if not ok:break
    decoded+=1
   video.release()
   passed=(abs(fps-S['capture_fps'])<1e-6 and decoded>0 and decoded==result['timing']['capture_count'])
   if not passed:terminal(job,journal,False);return False
   assert list(out.glob('**/*.parquet')), 'Accepted episode has no Parquet data'
   link.symlink_to(out,target_is_directory=True)
  terminal(job,journal,passed)
  with GUARD:ACTIVE.pop(slot,None)
  status('pilot_running' if pilot else 'formal_running')
  if passed:return True
  # The failed attempt is explicitly terminal and all child writers have exited.
  time.sleep(6);retention.ensure_service()
 return False
def main():
 for d in ['control','attempts','jobs','logs','episodes']: (R/d).mkdir(exist_ok=True)
 lock=(R/'control/collector.lock').open('a')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise SystemExit('Collector already running')
 assert sha(R/'settings.json')==M['settings_sha256']
 # Verify executable snapshot before any new job.
 for relative,digest in read(R/'code_provenance.json').items():
  assert sha(R/'code'/relative)==digest,relative
 for name,digest in read(R/'storage_code_provenance.json').items():
  assert sha(Path(S['runner']).parent/name)==digest,('Storage module changed',name)
 register();atomic(R/'control/collector_pid.json',dict(pid=os.getpid(),started=time.time()));status('pilot_starting')
 for pair_number,pair in enumerate([S['pilot_order'][:2],S['pilot_order'][2:]]):
  if pair_number:
   while not (R/'control/offline_validation.json').exists():
    status('waiting_offline_hard_validation');time.sleep(10)
   assert not read(R/'control/offline_validation.json')['errors']
  with ThreadPoolExecutor(max_workers=2) as pool:
   results=[pool.submit(collect,kind,i,gpu,True) for gpu,(kind,i) in enumerate(pair)]
   passed=[f.result() for f in results]
  if not all(passed):
   status('stopped_pilot_gate',reason='Representative physical demonstration did not pass; formal expansion withheld');return
 atomic(R/'control/pilot_gate.json',dict(passed=True,slots=S['pilot_order'],checked=time.time()))
 status('formal_running')
 def worker(gpu):
  failed=[]
  sequence=[(k,i) for k in ['clean','hard'] for i in range(75)]
  for number,(kind,i) in enumerate(sequence):
   if number%2!=gpu:continue
   if not collect(kind,i,gpu):failed.append([kind,i])
  return failed
 with ThreadPoolExecutor(max_workers=2) as pool:
  failures=sum([f.result() for f in [pool.submit(worker,0),pool.submit(worker,1)]],[])
 status('complete' if not failures and counts()==S['quotas'] else 'incomplete_requires_layout_review',failed_slots=failures)
if __name__=='__main__':
 try:main()
 except BaseException as exc:
  STOP.set();status('stopped_exception',reason=str(exc));raise
