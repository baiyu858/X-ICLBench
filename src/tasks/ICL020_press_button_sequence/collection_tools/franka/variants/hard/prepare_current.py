"""Bind migrated inputs only after comparing with the refreshed NAS evidence."""
import json,hashlib,time,copy,gzip
from pathlib import Path
T=Path(__file__).resolve().parents[1]
def write(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
def sha(b):return hashlib.sha256(b).hexdigest()
a=json.loads(gzip.decompress((T/'reports/nas_episode_audit.json.gz').read_bytes()));old=json.loads((T/'source/legacy_plan.json').read_text());rows=[];audit=[];changed=[]
source={(r['split'],r['name']):r for r in a['rows'] if r['kind']=='x5'}
existing={(r['split'],r['name']):r for r in a['rows'] if r['kind']=='franka'}
for r0 in old['rows']:
 r=copy.deepcopy(r0);key=(r['split'],f"episode{r['episode_id']:03d}");s=source[(r['split'],r['source_episode'].rsplit('/',1)[1])];j=s['json'];errors=[]
 assert not s.get('error'),s.get('error')
 assert s['files']['result.json']['sha256']==r['source_result_sha256'],('source result changed',key)
 assert s['files']['source_layout.json']['sha256']==r['source_layout_sha256'],('source layout changed',key)
 assert j['result.json']['success'] is True
 assert j['source_layout.json']==r['source_layout']
 if r['split']=='hard':
  native=copy.deepcopy(j['hard_scene.json'])
  for item,mapped in zip(native['distractors'],r['hard_scene']['distractors']):
   for k in ['catalog_directory','resolved_path']:item['asset'][k]=mapped['asset'][k]
  assert native==r['hard_scene'],('hard scene changed beyond recorded path resolution',key)
 dest=T/'source/x5'/key[0]/key[1]
 for n,v in j.items():
  if n.endswith('.json'):write(dest/n,v)
 dur=s['source_timestamps']['measured_duration_s'];r.update(source_evidence=str(dest),source_video_duration_s=dur,duration_limit_s=dur+4)
 write(dest/'duration.json',dict(source_path=s['path'],source_video=s['path']+'/video.mp4',source_identifier=s['name'],source_duration_s=dur,franka_limit_s=dur+4,timestamps=s['source_timestamps'],probe=s['videos']['video.mp4'],measured_at=a['time']))
 write(T/'inputs/franka'/key[0]/key[1]/'input.json',r);rows.append(r)
 e=existing.get(key)
 if e:
  ej=e['json'];res=ej.get('result.json',{});validation=ej.get('validation.json',{});meta=ej.get('modalities.json',{});cor=ej.get('source_correspondence.json',{})
  if res.get('source_episode')!=s['path']:errors.append('source mapping')
  if ej.get('layout.json',{}).get('Table')!=r['selected_layout']['Table']:errors.append('source table')
  if not (res.get('accepted') is True and validation.get('passed') is True):errors.append('independent acceptance missing')
  if not (res.get('robot_task_success') and res.get('independent_task_success')):errors.append('task success evidence')
  if not meta or meta.get('fps')!=30:errors.append('synchronized metadata requires audit')
  expected=['video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4']
  for n in expected:
   streams=e['videos'].get(n,{}).get('streams',[])
   if not streams:errors.append(n+' missing');continue
   v=streams[0]
   if float(v.get('duration',1e9))>dur+4+1e-5:errors.append(n+' duration')
   if (v.get('width'),v.get('height'),v.get('r_frame_rate'))!=(640,480,'30/1'):errors.append(n+' profile')
  status='requires_recollection' if errors else 'candidate_requires_full_hash_and_physics_audit'
 else:status='missing'
 audit.append(dict(case_id=r['case_id'],split=key[0],episode=key[1],source=s['path'],nas_path=e['path'] if e else None,source_duration_s=dur,duration_limit_s=dur+4,status=status,reasons=errors))
old.update(rows=rows,revision='current_NAS_bound_20261124',current_audit_time=a['time']);write(T/'plan.json',old);write(T/'reports/source_output_mapping.json',audit)
write(T/'reports/current_preflight.json',dict(time=time.time(),source_rows=len(rows),counts={split:{status:sum(x['split']==split and x['status']==status for x in audit) for status in sorted({x['status'] for x in audit})} for split in ['clean','hard']},all_source_results_and_layouts_matched=True))
print((T/'reports/current_preflight.json').read_text())
