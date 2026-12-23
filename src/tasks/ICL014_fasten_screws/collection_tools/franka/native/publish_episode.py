"""Task-local publisher derived from reviewed ICL053 atomic publisher."""
import hashlib,json,os,shlex,subprocess,time,fcntl,sys
from pathlib import Path
B=Path(__file__).resolve().parents[1]
PUBLISHER_SOURCE_BYTES=Path(__file__).read_bytes()
PUBLISHER_SHA256=hashlib.sha256(PUBLISHER_SOURCE_BYTES).hexdigest()
# Reuse inventory and remote no-overwrite/fsync implementation without executing its CLI.
ns={'__name__':'publisher_library'}
ATOMIC_LIBRARY_SOURCE_BYTES=(B/'code/atomic_publish_library.py').read_bytes()
ATOMIC_LIBRARY_SHA256=hashlib.sha256(ATOMIC_LIBRARY_SOURCE_BYTES).hexdigest()
source=ATOMIC_LIBRARY_SOURCE_BYTES.decode()
exec(compile(source,'reviewed_atomic_publisher','exec'),ns)
from remote_read import CMD
SSH=['ssh','-F','/dev/null','-T','-p','2222','-i','/root/.ssh/id_ed25519_196_transfer','-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=8','-o','ServerAliveInterval=30','-o','ServerAliveCountMax=6','-o','HostKeyAlias=zyserver-nas']
HOST='ouziyi@127.0.0.1'
mux_root=Path('/root/autodl-tmp/ljx-f/icl014_transport');mux_root.mkdir(mode=0o700,exist_ok=True)
SSH+=['-o','ControlMaster=auto','-o','ControlPersist=3600','-o','ControlPath='+str(mux_root/'ssh_%C')]
transport_file=B/'runtime/nas_transport.json'
transport=json.loads(transport_file.read_text()) if transport_file.exists() else {'name':'established_tunnel'}
if transport.get('name')=='verified_tailscale_fallback':
 SSH=CMD[:-3];HOST=CMD[-3]
ROOT='/nas/ouziyi/datasets/sim_franka/ICL014_fasten_screws'
REMOTE=ns['REMOTE'].replace("assert root.is_dir() and os.access(root,os.W_OK)","root.mkdir(exist_ok=True); assert root.is_dir() and os.access(root,os.W_OK)")
REMOTE_TIMES=[]
def run_transport(args,input=None,timeout=1200):
 # File-backed output avoids waiting for EOF held by a dead SSH proxy child.
 # Every invocation owns a process group, so cleanup cannot affect other jobs.
 import tempfile,signal
 scratch=B/'runtime/tmp';scratch.mkdir(exist_ok=True)
 with tempfile.TemporaryFile(dir=scratch) as src,tempfile.TemporaryFile(dir=scratch) as out,tempfile.TemporaryFile(dir=scratch) as err:
  src.write((input or '').encode());src.seek(0)
  proc=subprocess.Popen(args,stdin=src,stdout=out,stderr=err,start_new_session=True)
  try:
   proc.wait(timeout=timeout)
  except subprocess.TimeoutExpired:
   try:os.killpg(proc.pid,signal.SIGTERM)
   except ProcessLookupError:pass
   try:proc.wait(timeout=5)
   except subprocess.TimeoutExpired:
    try:os.killpg(proc.pid,signal.SIGKILL)
    except ProcessLookupError:pass
    proc.wait()
   raise
  finally:
   try:os.killpg(proc.pid,signal.SIGTERM)
   except ProcessLookupError:pass
  out.seek(0);err.seek(0)
  return subprocess.CompletedProcess(args,proc.returncode,out.read().decode(errors='replace'),err.read().decode(errors='replace'))
def remote(payload):
 tick=time.monotonic();(B/'reports/live_publish_phase.json').write_text(json.dumps({'mode':payload['mode'],'started_at':time.time(),'status':'running'}))
 p=run_transport(SSH+[HOST,'python3 -c '+shlex.quote(REMOTE)],input=json.dumps(dict(root=ROOT,**payload)),timeout=1200)
 REMOTE_TIMES.append({'mode':payload['mode'],'wall_s':time.monotonic()-tick,'returncode':p.returncode});(B/'reports/live_publish_phase.json').write_text(json.dumps({'mode':payload['mode'],'finished_at':time.time(),'status':'finished','wall_s':time.monotonic()-tick}))
 if p.returncode:raise RuntimeError(p.stderr[-4000:])
 return json.loads(p.stdout)
def publish(attempt,cleanup=False):
 attempt=Path(attempt).resolve();assert attempt.parent==B/'attempts'
 r=json.loads((attempt/'result.json').read_text());v=json.loads((attempt/'validation.json').read_text());assert r['accepted'] and v['passed']
 split,name=r['delivery_relative'].split('/');assert split in ('clean','hard')
 r['status']='completed';r['batch_authorized']=True;(attempt/'result.json').write_text(json.dumps(r,indent=2))
 implementations=B/'reports/publishing_implementations';implementations.mkdir(exist_ok=True)
 for implementation_kind,digest,raw in [('publisher',PUBLISHER_SHA256,PUBLISHER_SOURCE_BYTES),('atomic_library',ATOMIC_LIBRARY_SHA256,ATOMIC_LIBRARY_SOURCE_BYTES)]:
  record=implementations/(implementation_kind+'_'+digest+'.py')
  if record.exists():assert hashlib.sha256(record.read_bytes()).hexdigest()==digest
  else:
   temporary=record.with_suffix('.'+str(os.getpid())+'.tmp');temporary.write_bytes(raw);os.replace(temporary,record)
 start=time.monotonic();phase={};tick=time.monotonic();files=ns['inventory'](attempt);phase['local_inventory_s']=time.monotonic()-tick;mid=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
 base=dict(split=split,name=name,manifest_id=mid,files=files)
 remote(dict(base,mode='preflight'));prep=remote(dict(base,mode='prepare'))
 if not prep.get('already_published'):
  tick=time.monotonic();(B/'reports/live_publish_phase.json').write_text(json.dumps({'mode':'rsync','started_at':time.time(),'status':'running'}))
  p=run_transport(['rsync','-rt','--append-verify','--partial','--protect-args','--timeout=90','-e',shlex.join(SSH),str(attempt)+'/',HOST+':'+prep['stage']+'/'],timeout=3600)
  phase['rsync_transfer_s']=time.monotonic()-tick
  if p.returncode:raise RuntimeError(p.stderr[-4000:])
 proof=remote(dict(base,mode='verify'))
 # Independent post-publication full SHA walk (prepare verifies the final tree).
 post=remote(dict(base,mode='prepare'));assert post['already_published'] and post['sha256_verified']
 tick=time.monotonic();assert ns['inventory'](attempt)==files;phase['local_recheck_s']=time.monotonic()-tick;phase['remote_calls']=REMOTE_TIMES
 receipt=dict(transport=transport.get('name'),status='verified',split=split,episode=name,source_episode=r['source_episode'],nas_path=proof['destination'],manifest=files,manifest_id=mid,elapsed_s=time.monotonic()-start,phase_timing_s=phase,publisher_sha256=PUBLISHER_SHA256,atomic_library_sha256=ATOMIC_LIBRARY_SHA256,remote_full_sha_workers=4,implementation_archive='reports/publishing_implementations',verified_unix=time.time(),post_publish_full_sha256=True)
 out=B/'reports/nas_uploads';out.mkdir(exist_ok=True);rp=out/f'{split}_{name}.json';rp.write_text(json.dumps(receipt,indent=2))
 if cleanup:
  import shutil,tarfile
  for plan_path in (B/'inputs/franka').glob('*/*/replay_plan.json'):
   assert Path(json.loads(plan_path.read_text())['baseline']).resolve()!=attempt,'Cleanup would remove replay reference'
  audit=B/'reports/recovery'/f'{split}_{name}';audit.mkdir(parents=True,exist_ok=True)
  for rel in ('result.json','validation.json','actual_scene.json','effective_scene.json','code_sha256.json','replay_reference.json'):
   if (attempt/rel).is_file():shutil.copy2(attempt/rel,audit/rel)
  if (attempt/'source/code.tar.gz').is_file():shutil.copy2(attempt/'source/code.tar.gz',audit/'source.tar.gz')
  elif (attempt/'source').is_dir():
   with tarfile.open(audit/'source.tar.gz','w:gz') as archive:archive.add(attempt/'source',arcname='source')
  shutil.rmtree(attempt)
  receipt['local_cleanup']={'attempt_removed':str(attempt),'audit':str(audit),'completed':True};rp.write_text(json.dumps(receipt,indent=2))
 idx=B/'reports/delivered_index.json';d=json.loads(idx.read_text()) if idx.exists() else {};episodes=d.get('episodes',[]);episodes=[e for e in episodes if e.get('delivery_relative')!=split+'/'+name];episodes.append({'delivery_relative':split+'/'+name,'source_episode':r['source_episode'],'nas_path':proof['destination'],'receipt':str(rp),'verified':True});d.update(task='ICL014_fasten_screws',episodes=episodes,delivered=len(episodes),target_total=150,updated_at=time.time());idx.write_text(json.dumps(d,indent=2))
 # Keep frozen-motion evidence compact after the verified media closed loop.
 plan_path=B/'inputs/franka'/split/name/'replay_plan.json'
 if plan_path.exists():
  plan=json.loads(plan_path.read_text());ref=Path(plan['baseline'])/'trajectory.jsonl'
  if plan.get('reference_kind')=='diagnostic' and ref.is_file():
   import gzip
   raw=ref.read_bytes();assert hashlib.sha256(raw).hexdigest()==plan['source_trace_sha256'];packed=gzip.compress(raw,compresslevel=6);assert gzip.decompress(packed)==raw
   target=ref.with_suffix('.jsonl.gz');tmp=target.with_suffix('.partial');tmp.write_bytes(packed);os.replace(tmp,target);ref.unlink()
   receipt['reference_compaction']={'raw_bytes':len(raw),'compressed_bytes':len(packed),'raw_sha256_verified':True};rp.write_text(json.dumps(receipt,indent=2))
 print(json.dumps({k:v for k,v in receipt.items() if k!='manifest'},indent=2),flush=True)
if __name__=='__main__':
 with (B/'runtime/publish.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);publish(sys.argv[1], '--cleanup-local' in sys.argv)
