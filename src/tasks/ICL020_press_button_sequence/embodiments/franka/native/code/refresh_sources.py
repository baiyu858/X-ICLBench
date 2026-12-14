"""Refresh exact source evidence using one approved read-only SFTP session."""
import sys,json,time,hashlib,subprocess,signal,os
from pathlib import Path
T=Path(__file__).resolve().parents[1]
sys.path.insert(0,'/root/autodl-tmp/ljx-f')
from nas_sim_readonly import ReadOnlySFTP
def atomic(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
def main():
 signal.alarm(3500)
 plan=json.loads((T/'source/legacy_plan.json').read_text());inventory=json.loads((T/'reports/nas_inventory_startup.json').read_text())
 rows=[];audit=[]
 with ReadOnlySFTP('/',connect_timeout=12) as c:
  for row in plan['rows']:
   split=row['split'];name=f"episode{row['episode_id']:03d}";p=row['source_episode'];dest=T/'source/x5'/split/name;dest.mkdir(parents=True,exist_ok=True)
   fresh={}
   for filename in ['result.json','source_layout.json']+(['hard_scene.json'] if split=='hard' else []):
    b=c.read_bytes(p+'/'+filename,1024**2);assert len(b)<1024**2
    (dest/filename).write_bytes(b);fresh[filename]=hashlib.sha256(b).hexdigest()
   result=json.loads((dest/'result.json').read_text());assert result.get('success') is True,p
   assert fresh['result.json']==row['source_result_sha256'],('Source changed since legacy collection',p)
   if result.get('selected_layout'):assert result['selected_layout']==row['selected_layout'],p
   listing=c.list(p,500);atomic(dest/'listing.json',listing)
   media=dest/'source_video.mp4'
   if not media.exists():c.download(p+'/video.mp4',512*1024**2,str(media),read_requests=32,read_chunk_size=131072)
   probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration:stream=duration,nb_frames,r_frame_rate,start_time,time_base','-of','json',str(media)],text=True))
   duration=float(probe['streams'][0]['duration']);assert duration>0
   measure=dict(source_path=p,source_video=p+'/video.mp4',source_identifier=p.rsplit('/',1)[1],source_video_sha256=hashlib.sha256(media.read_bytes()).hexdigest(),probe=probe,source_duration_s=duration,franka_limit_s=duration+4,measured_at=time.time())
   atomic(dest/'duration.json',measure)
   row.update(source_evidence=str(dest),source_video_duration_s=duration,duration_limit_s=duration+4,source_fresh_sha256=fresh)
   existing={v['name'] for v in inventory['franka'][split]['entries'] if v.get('directory')}
   audit.append(dict(split=split,output=name,source_episode=p,source_duration_s=duration,duration_limit_s=duration+4,nas_present=name in existing,legacy_table=row['source_layout']['Table'],qualification='requires_source_table_correction',reason='Legacy runner overrides original source Table dimensions/center; Hard lighting also replaces source dome/native-room policy'))
   rows.append(row);plan['rows']=rows;atomic(T/'inputs/plan_refresh_partial.json',plan);atomic(T/'reports/source_output_mapping.json',audit)
   media.unlink()
   print(json.dumps(dict(event='source_refreshed',case_id=row['case_id'],source=p,duration=duration,limit=duration+4)),flush=True)
 plan['rows']=rows;plan.update(revision='exact_source_20261122',layout_policy='Source table, objects, full lighting; specified Franka cameras and synchronized clock')
 atomic(T/'plan.json',plan);atomic(T/'reports/source_refresh_complete.json',dict(rows=len(rows),splits={s:sum(r['split']==s for r in rows) for s in ['clean','hard']},completed_at=time.time()))
if __name__=='__main__':main()
