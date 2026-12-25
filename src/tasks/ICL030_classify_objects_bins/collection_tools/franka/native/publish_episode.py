"""Task-local publisher derived from reviewed ICL053 atomic publisher."""
import hashlib,json,os,shlex,subprocess,time,fcntl,sys
from pathlib import Path
B=Path(__file__).resolve().parents[1]
# Reuse inventory and remote no-overwrite/fsync implementation without executing its CLI.
ns={'__name__':'publisher_library'}
source=(B/'code/atomic_publish_library.py').read_text()
exec(compile(source,'reviewed_atomic_publisher','exec'),ns)
SSH=['ssh','-F','/dev/null','-T','-p','2222','-i','/root/.ssh/id_ed25519_196_transfer','-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=8','-o','ControlMaster=auto','-o','ControlPersist=600','-o','ControlPath=/root/autodl-tmp/ljx-f/icl030_ssh_%C','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','-o','HostKeyAlias=zyserver-nas']
HOST='ouziyi@127.0.0.1'
ROOT='/nas/ouziyi/datasets/sim_franka/ICL030_classify_objects_bins'
REMOTE=ns['REMOTE'].replace("assert root.is_dir() and os.access(root,os.W_OK)","root.mkdir(exist_ok=True); assert root.is_dir() and os.access(root,os.W_OK)")
def remote(payload):
 for retry in range(3):
  began=time.monotonic()
  p=subprocess.run(SSH+[HOST,'python3 -c '+shlex.quote(REMOTE)],input=json.dumps(dict(root=ROOT,**payload)),text=True,capture_output=True,timeout=1200)
  print(json.dumps({'nas_mode':payload['mode'],'connection_attempt':retry+1,'wall_s':time.monotonic()-began,'returncode':p.returncode,'error_tail':p.stderr[-600:]}),flush=True)
  if not p.returncode:return json.loads(p.stdout)
  if p.returncode!=255 or retry==2:raise RuntimeError(p.stderr[-4000:])
  time.sleep(3)
def publish(attempt,cleanup=False):
 attempt=Path(attempt).resolve();assert attempt.parent==B/'attempts'
 approval=json.loads((B/'reports/pilot_human_review.json').read_text());assert approval.get('accepted') is True,'First sample human review remains pending'
 r=json.loads((attempt/'result.json').read_text());v=json.loads((attempt/'validation.json').read_text());assert r['accepted'] and v['passed']
 split,name=r['delivery_relative'].split('/');assert split in ('clean','hard')
 r['status']='completed';r['batch_authorized']=True;(attempt/'result.json').write_text(json.dumps(r,indent=2))
 start=time.monotonic();files=ns['inventory'](attempt);mid=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
 base=dict(split=split,name=name,manifest_id=mid,files=files)
 remote(dict(base,mode='preflight'));prep=remote(dict(base,mode='prepare'))
 if not prep.get('already_published'):
  p=subprocess.run(['rsync','-rt','--append-verify','--partial','--protect-args','--timeout=90','-e',shlex.join(SSH),str(attempt)+'/',HOST+':'+prep['stage']+'/'],capture_output=True,text=True,timeout=3600)
  if p.returncode:raise RuntimeError(p.stderr[-4000:])
 proof=remote(dict(base,mode='verify'))
 # Independent post-publication full SHA walk (prepare verifies the final tree).
 post=remote(dict(base,mode='prepare'));assert post['already_published'] and post['sha256_verified']
 assert ns['inventory'](attempt)==files
 receipt=dict(status='verified',split=split,episode=name,source_episode=r['source_episode'],nas_path=proof['destination'],manifest=files,manifest_id=mid,elapsed_s=time.monotonic()-start,verified_unix=time.time(),post_publish_full_sha256=True)
 out=B/'reports/nas_uploads';out.mkdir(exist_ok=True);rp=out/f'{split}_{name}.json';rp.write_text(json.dumps(receipt,indent=2))
 if cleanup:
  import shutil,tarfile
  for plan_path in (B/'inputs/franka').glob('*/*/replay_plan.json'):
   assert Path(json.loads(plan_path.read_text())['baseline']).resolve()!=attempt,'Cleanup would remove replay reference'
  audit=B/'reports/recovery'/f'{split}_{name}';audit.mkdir(parents=True,exist_ok=True)
  for rel in ('result.json','validation.json','actual_scene.json','effective_scene.json','code_sha256.json','replay_reference.json','source.tar.gz','source_archive.json','qualification.json','postprocess_code_sha256.json'):
   if (attempt/rel).is_file():shutil.copy2(attempt/rel,audit/rel)
  if (attempt/'source').is_dir():
   with tarfile.open(audit/'source.tar.gz','w:gz') as archive:archive.add(attempt/'source',arcname='source')
  # Closed successful episode only; fail closed on live references.
  import importlib.util
  guard_path=Path('/root/autodl-tmp/ljx-f/fs_mirror/official/ICL053_put_object_cabinet/code/run_guard.py')
  spec=importlib.util.spec_from_file_location('icl030_reference_scan',guard_path);guard=importlib.util.module_from_spec(spec);spec.loader.exec_module(guard)
  opened=guard.open_file_inodes()
  for p in attempt.rglob('*'):
   assert not p.is_symlink(),'Unexpected symlink '+str(p)
   if p.is_file():
    st=p.stat();assert (st.st_dev,st.st_ino) not in opened,'Live file reference '+str(p)
  shutil.rmtree(attempt)
  receipt['local_cleanup']={'attempt_removed':str(attempt),'audit':str(audit),'completed':True};rp.write_text(json.dumps(receipt,indent=2))
 idx=B/'reports/delivered_index.json';d=json.loads(idx.read_text()) if idx.exists() else {};episodes=d.get('episodes',[]);episodes=[e for e in episodes if e.get('delivery_relative')!=split+'/'+name];episodes.append({'delivery_relative':split+'/'+name,'source_episode':r['source_episode'],'nas_path':proof['destination'],'receipt':str(rp),'verified':True});d.update(task='ICL030_classify_objects_bins',episodes=episodes,delivered=len(episodes),target_total=150,updated_at=time.time());idx.write_text(json.dumps(d,indent=2))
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
