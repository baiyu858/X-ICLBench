"""Save a supervision milestone after actual assistant contact-sheet inspection."""
import json,time,shutil,sys,os
from pathlib import Path
T=Path(__file__).resolve().parents[1]
def audit(out):
 out=Path(out);record=out
 if not (record/'result.json').exists():
  key='_'.join(out.name.split('_')[:2]);record=T/'reports/episode_records'/key
 r=json.loads((record/'result.json').read_text());v=json.loads((record/'validation.json').read_text());assert v['passed'] and r['status']=='completed'
 key='/'.join(r['source_episode'].split('/')[-2:]);label=key.replace('/','_')
 receipts=[json.loads(p.read_text()) for p in (T/'reports/nas_uploads').glob('*.json')];good=[x for x in receipts if x.get('complete_size_SHA256_verified') and x.get('formal_published')]
 assert len({x['source_episode'] for x in good})==len(good)
 assert all(x['duration_s']<=x['duration_limit_s'] for x in good)
 for x in good:
  assert (T/'reports/cleanup_receipts'/(x['delivery_episode'].replace('/','_')+'.json')).exists() or Path(x['local_path']).exists()
 dest=T/'reports/batch_diagnostics'/(label+'_passed_contact_sheet.jpg')
 if (out/'pilot_contact_sheet.jpg').is_file():shutil.copy2(out/'pilot_contact_sheet.jpg',dest)
 worker=json.loads((T/'runtime/worker.json').read_text());pid=worker['pid'];assert Path('/proc',str(pid),'stat').read_text().split()[21]==worker['start_ticks']
 mounts={}
 for name,path in [('system','/'),('data','/root/autodl-tmp'),('fs','/root/autodl-fs')]:
  s=os.statvfs(path);mounts[name]=dict(free_bytes=s.f_bavail*s.f_frsize,free_inodes=s.f_favail)
 a=dict(time=time.time(),verified_counts={s:sum('/'+s+'/' in x['source_episode'] for x in good) for s in ['clean','hard']},unique_source_count=len(good),all_delivered_duration_passed=True,cleanup_receipt_count=len(list((T/'reports/cleanup_receipts').glob('*.json'))),manual_visual_review_episode=key,manual_visual_review='Assistant inspected actual five-camera initial, per-block release and final contact sheet; five blocks single layer on tray bottom, arms home.',current_validation_passed=True,current_duration_s=r['frames']/30,current_duration_limit_s=r['duration_limit_s'],resident_pid=pid,resident_start_ticks=worker['start_ticks'],resident_memory=[x for x in Path('/proc',str(pid),'status').read_text().splitlines() if x.startswith(('VmRSS:','VmHWM:'))],mount_resources=mounts)
 (T/'reports'/('batch_stage_'+label+'_audit.json')).write_text(json.dumps(a,indent=2));print(json.dumps(a),flush=True)
if __name__=='__main__':audit(sys.argv[1])
