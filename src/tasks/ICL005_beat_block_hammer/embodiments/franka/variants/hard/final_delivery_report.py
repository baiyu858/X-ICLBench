"""Existence-only final reconciliation; never audit or rerun reused outputs."""
import csv,io,json,re,time
from pathlib import Path
from audit_existing import T,save,POLICY
from nas_read import NASRead

ROOT='/nas/ouziyi/datasets/sim_franka/ICL005_beat_block_hammer'

def build():
 progress=json.loads((T/'reports/batch_progress.json').read_text())
 assert progress['phase']=='all_available_sources_delivered','Keep collecting missing sources before finalizing'
 mapping=json.loads((T/'reports/source_output_mapping.json').read_text())
 assert mapping['policy']==POLICY and mapping['quality_audit_disabled']
 present={};snapshots={}
 with NASRead('/') as nas:
  for split in ['clean','hard']:
   listing=nas.list(ROOT+'/'+split,1000);assert not listing.get('truncated',False)
   snapshots[split]=listing
   for entry in listing['entries']:
    match=re.fullmatch(r'(?:episode_?|ep_|epiosde)(\d+)',entry['name'])
    if entry.get('directory') and match:present.setdefault((split,int(match[1])),[]).append(ROOT+'/'+split+'/'+entry['name'])
 rows=[];missing=[];duration_rows=[]
 for original in mapping['rows']:
  row=dict(original);split=row['output_episode'].split('/')[0];key=(split,row['source_number']);paths=present.get(key,[])
  if not paths:missing.append(row['source_episode'])
  receipt_path=T/'reports/nas_uploads'/row['output_episode'].replace('/','_')
  receipt_path=receipt_path.with_suffix('.json')
  if row['action']=='collect_missing':
   assert receipt_path.is_file(),f'Missing delivery receipt: {row["source_episode"]}'
   receipt=json.loads(receipt_path.read_text());assert receipt['status']=='remote_verified' and receipt['cleanup_complete'] and receipt['proof']['sha256_verified']
   assert receipt['proof']['destination'] in paths
   duration=receipt['duration_record'];assert duration['franka_limit_s']==duration['source_video_duration_s']+4
   for camera,video in duration['videos'].items():
    assert video['passed'] and video['decode_passed'] and video['duration_s']<=duration['franka_limit_s']+1e-6
    duration_rows.append(dict(source_episode=row['source_episode'],source_video=duration['source_video_path'],source_duration_s=duration['source_video_duration_s'],limit_s=duration['franka_limit_s'],camera=camera,output_duration_s=video['duration_s'],frames=video['frames'],nas_path=receipt['proof']['destination']+'/'+camera))
   row.update(status='newly_delivered',remote_sha256_verified=True,media_cleanup_complete=True,duration_record=duration)
  else:
   row.update(status='reused_existing_by_user_instruction',quality_audit='disabled_by_user_instruction')
  row['nas_paths']=paths;rows.append(row)
 reused=sum(r['action']=='reuse_existing' for r in rows);new=len(rows)-reused
 report=dict(task='ICL005_beat_block_hammer',policy=POLICY,generated_unix=time.time(),nas_delivery_root=ROOT,available_sources=len(rows),reused_existing_without_quality_reaudit=reused,newly_collected_remote_verified=new,covered_sources=len(rows)-len(missing),remaining_missing=len(missing),missing_sources=missing,split_counts={s:sum(r['output_episode'].startswith(s+'/') and bool(r['nas_paths']) for r in rows) for s in ['clean','hard']},new_video_duration_measurements=len(duration_rows),existing_quality_or_duration_gaps='Not evaluated; all existing items reused per latest user instruction',all_available_sources_delivered=not missing)
 save(T/'reports/final_source_output_mapping.json',dict(policy=POLICY,rows=rows,generated_unix=time.time()))
 save(T/'reports/final_delivery_report.json',report);save(T/'reports/final_nas_existence_snapshot.json',snapshots)
 out=io.StringIO();writer=csv.DictWriter(out,fieldnames=['source_episode','source_video','source_duration_s','limit_s','camera','output_duration_s','frames','nas_path']);writer.writeheader();writer.writerows(duration_rows)
 (T/'reports/new_delivery_video_durations.csv').write_text(out.getvalue())
 assert not missing,missing
 return report

if __name__=='__main__':print(json.dumps(build(),indent=2,ensure_ascii=False))
