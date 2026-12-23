"""Record an explicit diagnosed policy change; never retry a failure unchanged."""
from pathlib import Path
import argparse,ast,fcntl,hashlib,json,os,signal,time
from layout_identity import layout_sha256,adjustments_valid

B=Path(__file__).resolve().parents[1]

def read(path):return json.loads(path.read_text())
def write(path,data):
 temporary=path.with_suffix('.causal.tmp');temporary.write_text(json.dumps(data,indent=2));os.replace(temporary,path)
def alive(identity):
 try:return (Path('/proc')/str(identity['pid'])/'stat').read_text().split()[21]==identity['start_ticks']
 except (OSError,KeyError,IndexError):return False

def rearm(rel,policy,reason,preparation):
 assert rel in {f'{s}/episode{i:03d}' for s in ('clean','hard') for i in range(75)}
 assert Path(policy).name==policy and policy.endswith('.py')
 policy_path=B/'code'/policy;ast.parse(policy_path.read_text())
 preparation=Path(preparation).resolve();assert preparation.is_relative_to(B/'reports') and preparation.is_file()
 controller=read(B/'runtime/batch_controller.json');paused=False;idle_lock=None
 with (B/'runtime/causal_rearm.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   if alive(controller):
    os.kill(controller['pid'],signal.SIGSTOP);paused=True;deadline=time.monotonic()+2
    while (Path('/proc')/str(controller['pid'])/'status').read_text().split('State:')[1].split()[0] not in ('T','t'):assert time.monotonic()<deadline
   else:
    idle_lock=(B/'runtime/batch_controller.lock').open('a');fcntl.flock(idle_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   progress=read(B/'reports/batch_progress.json');assert progress.get('active_source')!=rel,'Current source cannot be rearmed'
   effective=read(B/'inputs/franka'/rel/'effective_scene.json');sha=effective['original_layout_sha256']
   qualification=B/'runtime/qualification'/rel;retained_qualification=None
   if qualification.exists():
    result=read(qualification/'result.json');audit=read(qualification/'scene_isolation_audit.json');qualified_effective=read(qualification/'effective_scene.json')
    assert result.get('accepted') and result.get('source_layout_sha256')==sha and result.get('delivery_relative')==rel,'Unaccepted qualification requires independent evidence handling'
    assert audit.get('passed') and audit.get('delivery')==rel and adjustments_valid(qualified_effective) and layout_sha256(qualified_effective)==layout_sha256(effective),'Accepted qualification identity mismatch'
    retained_qualification={'path':str(qualification),'result_sha256':hashlib.sha256((qualification/'result.json').read_bytes()).hexdigest(),'accepted_evidence_preserved':True,'new_capture_still_requires_independent_acceptance':True}
   index_path=B/'reports/deferred_motion.json';raw=index_path.read_bytes();index=json.loads(raw);prior=index['by_layout_sha256'][sha]
   evidence_path=Path(prior['evidence'])
   if not evidence_path.is_file():
    from offload_closed_diagnostics import restore
    restore(evidence_path)
   assert hashlib.sha256(evidence_path.read_bytes()).hexdigest()==prior['archive_sha256']
   delivered={r['split']+'/'+r['episode'] for p in (B/'reports/nas_uploads').glob('*.json') if (r:=read(p)).get('post_publish_full_sha256') and r.get('local_cleanup',{}).get('completed')}
   assert rel not in delivered
   qpath=B/'runtime/qualification_policy_overrides.json';cpath=B/'runtime/capture_policy_overrides.json';qmap=read(qpath);cmap=read(cpath);peers=[]
   for p in (B/'inputs/franka').glob('*/*/effective_scene.json'):
    other=str(p.parent.relative_to(B/'inputs/franka'));item=read(p)
    if other not in delivered and item['original_layout_sha256']==sha and layout_sha256(item)==layout_sha256(effective):cmap[other]=policy;qmap[other]=policy;peers.append(other)
   qmap[rel]=policy;del index['by_layout_sha256'][sha]
   stamp=str(time.time_ns());snapshot=B/'reports/deferred_recovery_snapshots'/('causal_'+stamp+'.json');snapshot.write_bytes(raw)
   report=B/'reports'/('causal_rearm_'+stamp+'.json')
   write(report,{'time':time.time(),'source':rel,'policy':policy,'policy_sha256':hashlib.sha256(policy_path.read_bytes()).hexdigest(),'reason':reason,'preparation':str(preparation),'preparation_sha256':hashlib.sha256(preparation.read_bytes()).hexdigest(),'same_effective_layout_remaining_sources':peers,'retained_accepted_qualification':retained_qualification,'prior_failure':prior,'prior_failure_SHA256_verified':True,'snapshot':str(snapshot),'snapshot_sha256':hashlib.sha256(raw).hexdigest(),'maximum_causal_attempts':1,'success_counted':False})
   # Publish the index last; the controller remains paused throughout.
   write(qpath,qmap);write(cpath,cmap);write(index_path,index)
   return {'source':rel,'policy':policy,'peers':peers,'report':str(report)}
  finally:
   if paused and alive(controller):os.kill(controller['pid'],signal.SIGCONT)
   if idle_lock is not None:idle_lock.close()

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('source');parser.add_argument('policy');parser.add_argument('--reason',required=True);parser.add_argument('--preparation',required=True);args=parser.parse_args()
 print(json.dumps(rearm(args.source,args.policy,args.reason,args.preparation)))
