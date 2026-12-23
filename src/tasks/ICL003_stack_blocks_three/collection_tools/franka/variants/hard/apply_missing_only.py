"""Reconcile current directory existence, preserving explicit source mappings."""
import json,time,sys
from pathlib import Path
from selection_policy import POLICY,T
sys.path.insert(0,'/root/autodl-tmp/ljx-f')
from nas_sim_readonly import ReadOnlySFTP

def save(p,x):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(x,ensure_ascii=False,indent=2));q.replace(p)
def main():
 inv=json.loads((T/'reports/current_nas_inventory.json').read_text())
 with ReadOnlySFTP(root='/') as c:
  root='/nas/ouziyi/datasets/sim_franka/ICL003_stack_blocks_three';top=c.list(root,1000)
  for split in ['clean','hard']:
   listing=c.list(root+'/'+split,1000) if any(e['name']==split and e.get('directory') for e in top['entries']) else {'entries':[]}
   previous={e['name']:e for e in inv['sim_franka'].get(split,[])}
   inv['sim_franka'][split]=[previous.get(e['name'],dict(name=e['name'],path=root+'/'+split+'/'+e['name'],files=[])) for e in listing['entries'] if e.get('directory') and not e['name'].startswith(('.','_'))]
 inv['existing_refreshed_unix']=time.time();save(T/'reports/current_nas_inventory.json',inv)
 existing={s+'/'+e['name']:e['path'] for s,eps in inv['sim_franka'].items() for e in eps}
 mapping=json.loads((T/'reports/source_output_mapping.json').read_text())
 for row in mapping:
  key=row['split']+'/'+row['delivery_episode'];row['status']='reused_existing_unconditionally' if key in existing else 'missing';row['existing_path']=existing.get(key);row['selection_policy']=POLICY;row.pop('issues',None)
 save(T/'reports/source_output_mapping.json',mapping)
 policy=dict(policy=POLICY,authority='User latest instruction 2026-11-22: reuse NAS existing regardless of duration/quality/spec; only missing may run',allow_recollection=False,allow_replacement=False,updated_unix=time.time(),reused_existing=sorted(existing),runnable_missing=[r['split']+'/'+r['delivery_episode'] for r in mapping if r['status']=='missing'])
 save(T/'reports/execution_policy.json',policy)
 old=T/'reports/existing_delivery_audit.json'
 if old.exists():
  a=json.loads(old.read_text());a.update(superseded=True,not_used_for_execution=True,superseded_by=POLICY);save(old,a)
 index=T/'reports/delivered_index.json';d=json.loads(index.read_text()) if index.exists() else dict(task='ICL003_stack_blocks_three',target=150,episodes={})
 for row in mapping:
  if row['existing_path'] and row['source_episode'] not in d['episodes']:
   d['episodes'][row['source_episode']]=dict(status='reused_existing_unconditionally',nas_path=row['existing_path'],delivery_episode=row['split']+'/'+row['delivery_episode'],source_episode=row['source_episode'],selection_policy=POLICY,not_revalidated=True)
 d.update(reused_existing=sum(r['status']=='reused_existing_unconditionally' for r in mapping),missing=sum(r['status']=='missing' for r in mapping),updated_unix=time.time());save(index,d)
 print(json.dumps(dict(reused_existing=d['reused_existing'],missing=d['missing'],first_missing=next((r['split']+'/'+r['source_name'] for r in mapping if r['status']=='missing'),None))))
if __name__=='__main__':main()
