"""Read live identities, actual delivery receipts and forward progress for supervision."""
import json,time,os,statistics
from pathlib import Path
from guard import atomic,resources
R=Path(__file__).resolve().parent.parent

def identity(d):
 try:
  fields=Path('/proc')/str(d['pid'])/'stat';s=fields.read_text().split()
  return s[2] not in ('Z','X') and s[21]==str(d['start_ticks'])
 except (OSError,KeyError,ValueError):return False

def check():
 now=time.time();progress=json.loads((R/'reports/batch_progress.json').read_text());worker=json.loads((R/'runtime/worker.json').read_text());batch=json.loads((R/'runtime/batch_worker.json').read_text());heartbeat=json.loads((R/'runtime/heartbeat.json').read_text())
 previous=json.loads((R/'reports/supervision.json').read_text()) if (R/'reports/supervision.json').exists() else {}
 receipts=[json.loads(p.read_text()) for p in (R/'reports/nas_uploads').glob('*.json')]
 verified=[d for d in receipts if d.get('status')=='verified'];cleaned=[d for d in verified if d.get('local_cleanup',{}).get('completed')]
 failures=[]
 for p in (R/'reports/failures').glob('*'):
  if not p.is_file():continue
  d=json.loads(p.read_text());case=d.get('case')
  if case not in {v['source_episode'] for v in verified}:failures.append({'case':case,'error':d.get('error',d.get('receipt',{}).get('error')),'time':d.get('time')})
 res=resources();alerts=[]
 if not identity(worker):alerts.append('resident_identity_missing')
 if worker.get('poisoned'):alerts.append('resident_poisoned')
 if progress['phase']!='complete' and (not identity(batch) or batch.get('status')!='running'):alerts.append('batch_not_running')
 if res['data']['free_bytes']<5.5*2**30:alerts.append('data_storage_margin_low')
 if res['system']['free_bytes']<4*2**30:alerts.append('system_storage_floor')
 if res['fs']['free_inodes']<20000:alerts.append('shared_fs_inode_warning')
 if progress['phase']=='collecting' and now-heartbeat['time']>180:alerts.append('capture_heartbeat_stale')
 if progress['phase']=='nas_uploading' and now-progress['updated_at']>600:alerts.append('nas_stage_slow')
 new=max(0,len(verified)-previous.get('verified_count',len(verified)))
 previous_failures={p['case']:p for p in previous.get('unresolved_failures',[])}
 new_failures=[f for f in failures if f['case'] not in previous_failures or (f.get('time') or 0)>(previous_failures[f['case']].get('time') or 0)]
 if new_failures:alerts.append('new_failed_sources_require_analysis')
 last_delivery=max([d.get('verified_unix',0) for d in verified] or [now])
 if identity(batch) and now-last_delivery>1200:alerts.append('no_new_verified_delivery_for_20min')
 state={'checked_unix':now,'verified_count':len(verified),'cleaned_count':len(cleaned),'new_verified_since_last_check':new,'case':progress.get('case'),'phase':progress['phase'],'frame':heartbeat.get('frame'),'physics_phase':heartbeat.get('phase'),'heartbeat_age_s':round(now-heartbeat['time'],1),'stage_age_s':round(now-progress['updated_at'],1),'worker_alive_and_identity_matched':identity(worker),'controller_alive_and_identity_matched':identity(batch),'alerts':alerts,'unresolved_failures':failures,'resources':res,'last_delivery_age_s':round(now-last_delivery,1),'checks':previous.get('checks',0)+1,'inspection_interval_s':60 if alerts or failures or len(verified)<8 else 180 if len(verified)<20 else 300}
 atomic(R/'reports/supervision.json',state)
 print(json.dumps({**{k:v for k,v in state.items() if k not in ['resources','unresolved_failures']},'unresolved_failures':failures,'data_free_GiB':round(res['data']['free_bytes']/2**30,2),'system_free_GiB':round(res['system']['free_bytes']/2**30,2),'fs_free_inodes':res['fs']['free_inodes']},ensure_ascii=False))
 return state
if __name__=='__main__':check()
