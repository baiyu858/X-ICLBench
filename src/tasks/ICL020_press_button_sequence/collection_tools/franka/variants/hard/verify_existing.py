"""Re-read all bytes against prior independently validated delivery, with fresh physical/video checks."""
import json,pathlib,subprocess,shlex,time,hashlib
T=pathlib.Path(__file__).resolve().parents[1];OLD=pathlib.Path('/root/ljx-f/sim_migration_20261123/handoff_originals/extracted/root/autodl-tmp/ljx-f/fs_mirror/official/ICL020_press_button_sequence')
rows=json.loads((T/'reports/source_output_mapping.json').read_text());payload=[]
for row in rows:
 if row['status'] not in ['candidate_requires_full_hash_and_physics_audit','verified_reuse']:continue
 p=OLD/'reports/nas_uploads'/f"{row['split']}_{row['episode']}.json"
 if not p.is_file():continue
 receipt=json.loads(p.read_text());payload.append(dict(row=row,receipt=receipt))
remote=r'''
import json,hashlib,pathlib,subprocess,sys,time
x=json.load(sys.stdin);results=[]
for item in x['items']:
 row=item['row'];receipt=item['receipt'];p=pathlib.Path(row['nas_path']);errors=[];events=[]
 try:
  assert str(p).startswith('/nas/ouziyi/datasets/sim_franka/ICL020_press_button_sequence/')
  assert receipt['status']=='verified' and receipt['published_reverified']
  for name,expected in receipt['manifest'].items():
   f=p/name;assert f.is_file() and f.stat().st_size==expected['size'],name
   h=hashlib.sha256()
   with f.open('rb') as stream:
    for chunk in iter(lambda:stream.read(4*1024**2),b''):h.update(chunk)
   assert h.hexdigest()==expected['sha256'],name+' hash'
  assert hashlib.sha256((p/'franka_config_input.yml').read_bytes()).hexdigest()==x['common_sha256']
  result=json.loads((p/'result.json').read_text());v=json.loads((p/'validation.json').read_text());cor=json.loads((p/'source_correspondence.json').read_text());assert result['accepted'] and v['passed'];assert cor['source_episode']==row['source']
  timeline=[json.loads(s) for s in (p/'video_frames.jsonl').read_text().splitlines()];n=result['frames'];assert len(timeline)==n
  for i,s in enumerate(timeline):
   assert s['frame_idx']==i and s['step']==int(i/30/.004+.5);assert abs(s['timestamp']-s['step']*.004)<1e-8
  labels=cor['sequence_labels'];completed=[];pending=None;last=-1
  for line in (p/'button_physics.jsonl').open():
   s=json.loads(line);assert s['step']==last+1;last=s['step']
   for label,j in s['buttons'].items():
    ratio=(j['position']-j['lower'])/(j['upper']-j['lower'])
    if ratio<.5:
     if pending is None:
      assert len(completed)<4 and label==labels[len(completed)];pending=label;events.append(dict(label=label,event='pressed',step=last))
     else:assert pending==label
    elif label==pending and ratio>.9:
     completed.append(label);pending=None;events.append(dict(label=label,event='released',step=last))
  assert completed==labels and pending is None and last==timeline[-1]['step']
  videos={}
  for name in ['video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4']:
   r=subprocess.run(['ffmpeg','-v','error','-xerror','-threads','1','-i',str(p/name),'-f','null','-'],capture_output=True,timeout=120);assert r.returncode==0,r.stderr[-500:]
   z=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-show_entries','stream=width,height,r_frame_rate,nb_read_frames,duration','-of','json',str(p/name)]))['streams'][0]
   assert int(z['nb_read_frames'])==n and (z['width'],z['height'],z['r_frame_rate'])==(640,480,'30/1');assert float(z['duration'])<=row['duration_limit_s']+1e-5;videos[name]=z
  results.append(dict(source=row['source'],nas_path=str(p),passed=True,full_manifest=receipt['manifest'],manifest_id=receipt['manifest_id'],file_count=len(receipt['manifest']),physical_events=events,videos=videos,storage_verification='all Parquet bytes equal independently accepted immutable delivery; schema evidence validation.json bound by SHA256',time=time.time()))
 except Exception as e:results.append(dict(source=row['source'],nas_path=str(p),passed=False,error=repr(e),time=time.time()))
print(json.dumps(results))
'''
start=time.time();r=subprocess.run(['/usr/bin/ssh','-F',str(T/'configs/nas.config'),'icl059-nas','python3 -c '+shlex.quote(remote)],input=json.dumps(dict(items=payload,common_sha256=hashlib.sha256((T/'configs/franka.yml').read_bytes()).hexdigest())),text=True,capture_output=True,timeout=1800)
assert r.returncode==0,r.stderr
out=dict(time=time.time(),elapsed_s=time.time()-start,rows=json.loads(r.stdout));(T/'reports/existing_verified.json').write_text(json.dumps(out,indent=2));print(json.dumps(dict(checked=len(out['rows']),passed=sum(r['passed'] for r in out['rows']),failures=[r for r in out['rows'] if not r['passed']])))
