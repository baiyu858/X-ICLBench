"""Promote only after complete measured three-pair qualification; retry old failures once for a causal fix."""
from pathlib import Path
import json,time,hashlib,sys,subprocess,os,fcntl
B=Path(__file__).resolve().parents[1];sys.path.insert(0,str(B/'code'))
from defer_motion import defer,HINTS
with (B/'runtime/batch_controller.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 q=B/'runtime/qualification/clean/episode003';r=json.loads((q/'result.json').read_text());assert r['accepted'];validated_policy=r['qualification_policy'];assert validated_policy in ('state_goal_strategy.py','state_goal_strategy_v3.py','wrist_range_strategy_v4.py','feedback_strategy_v2.py','robust_strategy.py')
 assert all(p['depth_m']>=.008 and p['xy_m']<.003 and p['axis_deg']<15 for p in r['final_pairs'])
 epoch=B/'reports/recovery_epochs/scene_isolation_v2';epoch.mkdir(parents=True,exist_ok=True)
 if not (epoch/'promoted.json').exists():
  for result in (B/'runtime/qualification').glob('*/*/result.json'):
   old=json.loads(result.read_text())
   if old.get('accepted'):continue
   rel=str(result.parent.relative_to(B/'runtime/qualification'))
   if any(h in str(old.get('error','')) for h in HINTS):defer(rel,old['error'])
   else:raise RuntimeError('Unclassified existing qualification requires diagnosis: '+rel)
  p=B/'reports/deferred_motion.json';(epoch/'deferred_at_promotion.json').write_bytes(p.read_bytes());p.write_text(json.dumps({'by_layout_sha256':{},'causal_recovery_generation':2,'previous_index':str(epoch/'deferred_at_promotion.json'),'reason':'Stale static collider removal, inactive pool reset fix, retained entry grasp and safe home; old failures receive one new causal attempt'},indent=2))
  p=B/'runtime/qualification_policy_overrides.json';(epoch/p.name).write_bytes(p.read_bytes());d=json.loads(p.read_text());p.write_text(json.dumps({k:validated_policy for k in d},indent=2))
  p=B/'code/qualify_layout_command.py';s=p.read_text();s=s.replace("policy_map.get(effective['delivery_relative'],'qualified_strategy.py')","policy_map.get(effective['delivery_relative'],"+repr(validated_policy)+")");compile(s,str(p),'exec');p.write_text(s)
  (q/'scene_isolation_audit.json').write_bytes((B/'runtime/scene_isolation_audit.json').read_bytes())
  (epoch/'promoted.json').write_text(json.dumps({'time':time.time(),'qualification':str(q),'frames':r['frames'],'pairs':r['final_pairs'],'source_pose_edits':False,'generation':2,'policy_sha256':hashlib.sha256((B/'code'/validated_policy).read_bytes()).hexdigest()},indent=2))
 subprocess.run(['/root/autodl-fs/ouziyi/isaac51/bin/python',str(B/'code/build_layout_replay.py'),'clean/episode003'],check=True)
 p=B/'reports/batch_progress.json';d=json.loads(p.read_text());d.update(stage='resuming_after_scene_isolation_fix',status='running',error=None,error_traceback=None,active_attempt=None,updated_at=time.time(),scene_isolation_version=2);p.write_text(json.dumps(d,indent=2))
# Batch takes the same exclusive lock once this promotion scope exits.
with (B/'logs/batch_runner_20261119.log').open('ab') as log:
 proc=subprocess.Popen([sys.executable,'-u',str(B/'code/batch_runner.py')],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps({'batch_controller_pid':proc.pid,'generation':2}))
