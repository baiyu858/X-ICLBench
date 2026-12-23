"""Single missing-source pilot. Stop at review, never dispatch batch implicitly."""
import argparse,fcntl,json,os,re,signal,subprocess,time,traceback,uuid
from pathlib import Path
from sample_admission import C,P,T,save,gate,allocated
from gpu_accounting import valid_pid
parser=argparse.ArgumentParser(__doc__)
parser.add_argument('--attempt',required=True)
parser.add_argument('--reuse',action='store_true')
args=parser.parse_args()
assert re.fullmatch(r'hard_007_sample[0-9]{2}',args.attempt)
assert not (P/'attempts'/args.attempt).exists(),'Never overwrite a prior attempt'
class ExistingWorker:
 def __init__(self,record):self.pid=record['pid'];self.record=record
 def poll(self):return None if valid_pid(self.record,T)==self.pid else 0
 @property
 def returncode(self):return self.poll()
lock=(T/'runtime/controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
controller=dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],started=time.time(),source='hard/episode007',attempt=args.attempt,scope='one_fresh_physical_sample',fresh_collection_required=True)
save(T/'runtime/controller.json',controller)
with (C/'maintenance.lock').open('a') as ownership_lock:
 fcntl.flock(ownership_lock,fcntl.LOCK_EX)
 owner=json.loads((T/'reports/owner.json').read_text())
 assert json.loads((C/'claims/ICL005/owner.json').read_text())['claim_id']==owner['claim_id']
 owner.update(pid=os.getpid(),start_ticks=controller['start_ticks'],controller_pid=os.getpid(),status='single_sample_supervised',updated_unix=time.time(),automatic_restart_allowed=True,resume_authorization='2026-11-26 user: rerun sample until qualified')
 save(T/'reports/owner.json',owner);save(C/'claims/ICL005/owner.json',owner)
stop=T/'runtime/user_stop.json'
if stop.exists():
 prior=json.loads(stop.read_text());prior.update(superseded_unix=time.time(),automatic_restart_allowed=True,resume_authorization=owner['resume_authorization']);save(stop,prior)
def status(phase,**kw):
 d=dict(phase=phase,updated=time.time(),controller=controller,**kw);save(T/'runtime/bootstrap_status.json',d);print(json.dumps(d),flush=True)
 progress_path=T/'reports/batch_progress.json'
 if progress_path.exists():
  progress=json.loads(progress_path.read_text());progress.update(phase=phase,updated=d['updated'],current_new_sample='hard/episode007');save(progress_path,progress)
child=None;paused=False
try:
 source_proof=json.loads((T/'reports/retry_source_current.json').read_text())
 assert source_proof['passed'] and source_proof['source']=='hard/episode007' and time.time()-source_proof['verified_unix']<3600,'Reread current NAS pilot source before retry'
 assert json.loads((T/'reports/current_nas_metadata_sha256.json').read_text())['passed']
 assert json.loads((T/'reports/current_source_binding.json').read_text())['passed']
 assert json.loads((T/'reports/local_asset_verification.json').read_text())['passed']
 from nas_read import NASRead
 with NASRead('/') as nas:
  assert not any(e['name']=='episode_007' for e in nas.list('/nas/ouziyi/datasets/sim_franka/ICL005_beat_block_hammer/hard',1000)['entries']),'Sample already exists: audit and reuse, never recollect'
 existing=json.loads((T/'runtime/worker.json').read_text()) if (T/'runtime/worker.json').exists() else {}
 if valid_pid(existing,T) is not None:
  assert args.reuse and existing.get('state')=='ready','Healthy resident must be reused; busy/poisoned worker requires diagnosis'
  reservation=json.loads((T/'reports/resource_reservation.json').read_text())
  assert reservation['status']=='active' and reservation['claim_id']==owner['claim_id']
  assert any(p['pid']==existing['pid'] and str(p['start_ticks'])==str(existing['start_ticks']) for p in reservation['processes'])
  child=ExistingWorker(existing)
 else:assert not args.reuse,'No healthy resident to reuse'
 while True:
  proof=gate()
  if proof['passed']:
   proof=gate(renew=True) if child is not None else gate(reserve=True)
   if proof['passed']:break
  status('resource_wait',gate=proof);time.sleep(30)
 P.mkdir(parents=True,exist_ok=True)
 for name in ['attempts']:
  target=P/name;target.mkdir(exist_ok=True);p=T/name
  if p.exists() and not p.is_symlink():assert not any(p.iterdir());p.rmdir()
  if not p.exists():p.symlink_to(target,target_is_directory=True)
 d=json.loads((T/'reports/resource_reservation.json').read_text());rp=C/'resources/reservations'/(d['reservation_id']+'.json')
 if child is None:
  with (T/'logs/resident.log').open('a') as log:child=subprocess.Popen(['bash',str(T/'code/start.sh')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,ICL005_GPU='0'))
 worker_ticks=Path(f'/proc/{child.pid}/stat').read_text().split()[21]
 with (C/'resources/admission.lock').open('a') as resource_lock:
  fcntl.flock(resource_lock,fcntl.LOCK_EX)
  assert json.loads((C/'claims/ICL005/owner.json').read_text())['claim_id']==owner['claim_id']
  d.update(status='active',worker_pid=child.pid,processes=[dict(pid=child.pid,start_ticks=worker_ticks)]);save(rp,d);save(T/'reports/resource_reservation.json',d)
 def worker_state():
  try:w=json.loads((T/'runtime/worker.json').read_text())
  except (FileNotFoundError,json.JSONDecodeError):return {}
  return w if w.get('pid')==child.pid and str(w.get('start_ticks'))==worker_ticks else {}
 peak=dict(controller=controller,worker_pid=child.pid,observations=0,gpu_peak_observed_mib=0,pool_peak_observed_bytes=0)
 dispatched=False;job=None;attempt=args.attempt;pipeline=None;pipeline_phase=None
 status('resident_starting',worker_pid=child.pid,reused=args.reuse)
 while child.poll() is None:
  st=os.statvfs('/');system_free=st.f_bavail*st.f_frsize;pool=allocated('/root/icl_runtime_pool');v=os.statvfs('/root/autodl-tmp');data_free=v.f_bavail*v.f_frsize
  # Stop own process group before it can write through the protected floor.
  gpu_free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
  w=worker_state()
  # Once collection has closed its files, validation/publication may release
  # storage without new capture. Do not deadlock that recovery behind admission.
  post_collection=dispatched and w.get('state')=='ready'
  live_gate=gate(renew=True)
  peak.update(observations=peak['observations']+1,updated_unix=time.time(),gpu_peak_observed_mib=max(peak['gpu_peak_observed_mib'],live_gate['gpu_actual_mib']),pool_peak_observed_bytes=max(peak['pool_peak_observed_bytes'],live_gate['own_pool_allocated_bytes']))
  save(T/'reports'/('resource_peak_'+attempt+'.json'),peak)
  if not live_gate['passed'] and not post_collection:
   if not paused:os.killpg(child.pid,signal.SIGSTOP);paused=True
   status('resource_paused',worker_pid=child.pid,gate=live_gate,system_free=system_free,pool_bytes=pool,data_free=data_free,gpu_free_mib=gpu_free);time.sleep(30);continue
  if paused:os.killpg(child.pid,signal.SIGCONT);paused=False
  w=worker_state()
  if w.get('state')=='poisoned':status('analysis_required',error='GPU context poisoned',worker=w);break
  if w.get('state')=='ready' and not dispatched:
   # The worker retains its lock and scene across future authorized pilot runs.
   job=dict(op='collect',case='hard:007',attempt=attempt,token=w['token'],request_id=uuid.uuid4().hex)
   save(T/'runtime/request.json',job);dispatched=True;status('collecting',source='hard/episode007',attempt=str(P/'attempts'/attempt),worker_pid=child.pid)
  if dispatched:
   try:receipt=json.loads((T/'runtime/receipt.json').read_text())
   except (FileNotFoundError,json.JSONDecodeError):receipt={}
   if receipt.get('request_id')==job['request_id']:
    if pipeline is None:
     save(T/'reports/sample_collection_receipt.json',receipt)
     save(T/'reports/attempts'/attempt/'collection_receipt.json',receipt)
     result_path=P/'attempts'/attempt/'result.json'
     result=json.loads(result_path.read_text()) if result_path.exists() else {}
     if receipt.get('status')!='ok' or not result.get('accepted'):
      status('analysis_required',receipt=receipt,result=result,attempt=str(result_path.parent));break
     assert result.get('resident_pid')==receipt['pid'],'Fresh result must match this live worker'
     assert result_path.stat().st_mtime>=controller['started'],'Prior attempt cannot satisfy the fresh sample'
     command=['bash','-c','source "$1"; exec "$ROBODOJO_PYTHON" "$2" "$3" hard/episode007','ICL005',str(T/'runtime/activate.sh'),str(T/'code/validate_independent.py'),str(result_path.parent)]
     with (T/'logs/sample_validation.log').open('a') as log:pipeline=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
     pipeline_phase='validation';status('validating_sample',attempt=str(result_path.parent),worker_pid=child.pid)
    elif pipeline.poll() is not None:
     if pipeline.returncode:
      status('analysis_required',stage=pipeline_phase,returncode=pipeline.returncode,attempt=str(P/'attempts'/attempt));break
     if pipeline_phase=='validation':
      # Retain this newly generated head stream for the user's sample review.
      # It is a hard link, not a NAS download, and remains in the pool budget.
      source=P/'attempts'/attempt
      validation=json.loads((source/'independent_validation.json').read_text());assert validation['passed']
      save(T/'reports/new_sample_independent_validation.json',validation)
      preview=P/'review/fresh_hard_episode007';preview.mkdir(parents=True,exist_ok=True)
      head=preview/'video.mp4'
      if head.exists():assert os.stat(head).st_ino==os.stat(source/'video.mp4').st_ino,'Conflicting preview must be investigated'
      else:os.link(source/'video.mp4',head)
      save(T/'reports/new_sample_origin.json',dict(kind='new_physical_simulation',source='hard/episode007',controller=controller,collection_receipt=receipt,local_attempt=str(source),preview=str(head),validated_unix=time.time()))
      with (T/'logs/sample_publication.log').open('a') as log:pipeline=subprocess.Popen(['/root/miniconda3/bin/python',str(T/'code/publish_one.py'),str(P/'attempts'/attempt),'hard/episode007'],stdout=log,stderr=subprocess.STDOUT)
      pipeline_phase='publication';status('publishing_sample')
     else:
      publication=json.loads((T/'reports/nas_uploads/hard_episode_007.json').read_text());assert publication['status']=='remote_verified'
      sample=dict(kind='new_physical_simulation',source='hard/episode007',source_number=7,output='hard/episode_007',status='awaiting_user_review',head_video=str(P/'review/fresh_hard_episode007/video.mp4'),nas=publication['proof']['destination'],duration_record=publication['duration_record'],collection_receipt=str(T/'reports/sample_collection_receipt.json'),origin_proof=str(T/'reports/new_sample_origin.json'),independent_report=str(T/'reports/new_sample_independent_validation.json'),publication_receipt=str(T/'reports/nas_uploads/hard_episode_007.json'),updated=time.time())
      save(T/'reports/sample_review.json',sample)
      progress=json.loads((T/'reports/batch_progress.json').read_text());progress.update(sample=sample,newly_collected=1);save(T/'reports/batch_progress.json',progress)
      status('awaiting_user_sample_acceptance',source='hard/episode007',receipt=str(T/'reports/nas_uploads/hard_episode_007.json'),worker_pid=child.pid);break

  # gate(renew=True) renews both mounts under the shared atomic lock.
  time.sleep(5)
 if child.poll() is not None:status('analysis_required',error='resident exited',returncode=child.returncode)
except BaseException:
 status('analysis_required',traceback=traceback.format_exc());raise
