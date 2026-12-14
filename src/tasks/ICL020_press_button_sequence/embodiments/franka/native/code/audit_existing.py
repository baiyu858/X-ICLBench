"""Read real NAS result/layout and explicit source identity before classifying reuse."""
import json,sys,time,signal
from pathlib import Path
T=Path(__file__).resolve().parents[1];sys.path.insert(0,'/root/autodl-tmp/ljx-f')
from nas_sim_readonly import ReadOnlySFTP
from refresh_sources import atomic
signal.alarm(3500)
plan=json.loads((T/'source/legacy_plan.json').read_text());inv=json.loads((T/'reports/nas_inventory_startup.json').read_text());rows=[]
with ReadOnlySFTP('/',connect_timeout=12) as c:
 for r in plan['rows']:
  split=r['split'];name=f"episode{r['episode_id']:03d}";p=f'/nas/ouziyi/datasets/sim_franka/ICL020_press_button_sequence/{split}/{name}'
  exists=name in {e['name'] for e in inv['franka'][split]['entries'] if e.get('directory')}
  if exists:
   result=c.read_bytes(p+'/result.json',1024**2);layout=c.read_bytes(p+'/layout.json',1024**2)
   d=T/'source/existing_franka'/split/name;d.mkdir(parents=True,exist_ok=True);(d/'result.json').write_bytes(result);(d/'layout.json').write_bytes(layout)
   result=json.loads(result);layout=json.loads(layout)
  else:
   d=Path('/autodl-fs/data/kangning/icl020_franka_x5_v2_20261117/data')/split/name
   result=json.loads((d/'result.json').read_text());layout=json.loads((d/'layout.json').read_text())
  assert result['source_episode']==r['source_episode'],('Source mapping mismatch',p)
  bad=layout['Table']!=r['selected_layout']['Table']
  rows.append(dict(case_id=r['case_id'],source_episode=r['source_episode'],output=p,nas_present=exists,local_candidate=None if exists else str(d),source_mapping_verified=True,legacy_accepted=result.get('accepted'),frames=result['frames'],duration_s=result['frames']/30,source_table=r['selected_layout']['Table'],actual_table=layout['Table'],reusable=False if bad else None,reason='source_table_dimensions_and_center_mismatch' if bad else 'requires_remaining_validation',checked_at=time.time()))
  atomic(T/'reports/existing_delivery_audit.json',dict(rows=rows,nas_count=sum(x['nas_present'] for x in rows),local_count=sum(not x['nas_present'] for x in rows),qualified=sum(x['reusable'] is True for x in rows),invalid=sum(x['reusable'] is False for x in rows)))
  print(json.dumps(dict(event='existing_audited',case_id=r['case_id'],nas_present=exists,reusable=not bad)),flush=True)
atomic(T/'reports/existing_audit_complete.json',dict(rows=len(rows),completed_at=time.time()))
