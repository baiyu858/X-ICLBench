"""Authoritative missing-only plan. Existing NAS entries never trigger acceptance or capture."""
import json,time,sys
from pathlib import Path
from publish_nas import sink_config,remote
T=Path(__file__).resolve().parents[1]
POLICY='reuse_all_NAS_existing_unconditionally; capture_missing_only; no_overwrite'
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.policy.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def refresh():
 proof=remote(sink_config(),{'mode':'inventory'},timeout=90);now=time.time()
 baseline=T/'reports/existing_reuse_policy.json'
 if not baseline.exists():
  save(baseline,dict(policy=POLICY,activated_at=now,existing_at_activation=proof['entries'],old_quality_audit_disregarded=True,new_outputs_require_individual_duration_limit=True))
 policy=json.loads(baseline.read_text());plan=json.loads((T/'source/legacy_plan.json').read_text())
 measured=T/('plan.json' if (T/'plan.json').exists() else 'inputs/plan_refresh_partial.json')
 measures={r['case_id']:r for r in json.loads(measured.read_text())['rows']} if measured.exists() else {}
 rows=[]
 for r in plan['rows']:
  s=r['split'];name=f"episode{r['episode_id']:03d}";present=name in proof['entries'][s]
  receipt=T/'reports/nas_uploads'/f'{s}_{name}.json'
  d=json.loads(receipt.read_text()) if receipt.exists() else {}
  new=present and d.get('status')=='verified' and d.get('verified_unix',0)>=policy['activated_at']
  m=measures.get(r['case_id'],{})
  rows.append(dict(case_id=r['case_id'],split=s,episode=name,source_episode=r['source_episode'],nas_path=f"/nas/ouziyi/datasets/sim_franka/{T.name}/{s}/{name}",nas_present=present,status='newly_delivered' if new else ('reused_existing' if present else 'missing'),action='skip_unconditionally' if present else 'capture_validate_publish',source_duration_s=m.get('source_video_duration_s'),duration_limit_s=m.get('duration_limit_s'),existing_quality_audit_required=False))
 counts={s:{k:sum(r['split']==s and r['status']==k for r in rows) for k in ('reused_existing','newly_delivered','missing')} for s in ('clean','hard')}
 d=dict(task=T.name,policy=POLICY,checked_at=now,rows=rows,counts=counts,existing_at_activation=policy['existing_at_activation'])
 save(T/'reports/batch_manifest.json',d);save(T/'reports/source_output_mapping.json',d)
 save(T/'reports/nas_inventory_current.json',dict(checked_at=now,franka=proof['entries']))
 return d
if __name__=='__main__':
 d=refresh();print(json.dumps(dict(counts=d['counts'],first_missing=next((r for r in d['rows'] if r['status']=='missing'),None)),indent=2))
