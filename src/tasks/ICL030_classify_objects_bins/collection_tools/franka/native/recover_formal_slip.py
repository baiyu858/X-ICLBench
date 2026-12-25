"""Preserve diagnosed failed capture, seed one bounded initial-yaw branch, resume batch."""
from pathlib import Path
import argparse,json,hashlib,gzip,tarfile,shutil,time,os,subprocess,math
parser=argparse.ArgumentParser();parser.add_argument('attempt');parser.add_argument('label');parser.add_argument('--yaw-deg',type=float,default=-30);args=parser.parse_args()
b=Path(__file__).resolve().parents[1];a=Path(args.attempt).resolve();assert a.parent==b/'attempts'
r=json.loads((a/'result.json').read_text());case=r['delivery_relative'];error=r['error']['message'];assert r['status']=='failed' and error.startswith('Held object slipped '+args.label+':')
p=json.loads((b/'reports/batch_progress.json').read_text());assert p['case']==case and p['phase']=='recoverable_error_requires_diagnosis';proc=Path('/proc')/str(p['controller_pid'])/'stat';assert not proc.exists() or proc.read_text().split()[2]=='Z'
opened=[]
for fd in Path('/proc').glob('[0-9]*/fd/*'):
 try:
  if os.readlink(fd).startswith(str(a)+'/'):opened.append(str(fd))
 except (FileNotFoundError,PermissionError,ProcessLookupError):pass
assert not opened,opened
d=b/'reports/failed_capture_diagnostics'/a.name;d.mkdir(parents=True,exist_ok=True)
subprocess.run(['ffmpeg','-v','error','-sseof','-0.04','-i',str(a/'video.mp4'),'-frames:v','1','-y',str(d/'final_head.png')],check=True,timeout=30)
inventory=[{'path':f.relative_to(a).as_posix(),'size':f.stat().st_size,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()} for f in a.rglob('*') if f.is_file()];(d/'failed_attempt_inventory.json').write_text(json.dumps(inventory,indent=2))
for f in a.glob('*.json'):shutil.copy2(f,d/f.name)
for n in ['task_trace.jsonl','video_frames.jsonl']:
 (d/(n+'.gz')).write_bytes(gzip.compress((a/n).read_bytes(),compresslevel=3));assert gzip.decompress((d/(n+'.gz')).read_bytes())==(a/n).read_bytes()
with tarfile.open(d/'source.tar.gz','w:gz',compresslevel=3) as t:t.add(a/'source',arcname='source')
with tarfile.open(d/'source.tar.gz','r:gz') as t:assert all(t.extractfile(m).read()==(a/m.name).read_bytes() for m in t.getmembers() if m.isfile())
last=json.loads((a/'task_trace.jsonl').read_text().splitlines()[-1]);changes={x['object']:x for x in r['scene_switch']['adjustments']};old=changes.get(args.label,{});yaw=math.radians(args.yaw_deg);assert abs(yaw)<=math.pi/2
change={'object':args.label,'yaw_delta_rad':yaw,'position_delta_m':old.get('position_delta_m',[0.,0.,0.]),'reason':error,'policy':'Diagnosed formal physical grip loss; initial yaw only, preserve original task role and bounded XY/Z'};assert math.hypot(*change['position_delta_m'][:2])<=.05+1e-8 and change['position_delta_m'][2]==0;changes[args.label]=change
(d/'diagnosis.json').write_text(json.dumps({'at':time.time(),'case':case,'error':r['error'],'frame':r['frames'],'phase':last['phase'],'failed_object_final':last['objects'][args.label],'recovery':change,'open_references':opened},indent=2))
q=b/'reports/qualification'/case;rec=b/'reports/recovery'/case/('formal_failure_'+str(int(time.time())));rec.mkdir(parents=True,exist_ok=True)
for f in q.glob('*.json'):shutil.copy2(f,rec/f.name)
for n in ['qualified_actions.json.gz','qualified_effective_scene.json']:
 f=b/'inputs/franka'/case/n
 if f.exists():shutil.copy2(f,rec/n)
(q/'passed.json').unlink();(q/'history.json').write_text(json.dumps([{'attempt':'formal_failure','wall_s':r['collection_wall_s'],'frames':r['frames'],'error':error,'active':args.label,'adjustments':list(changes.values()),'diagnostic':str(d)}],indent=2))
shutil.rmtree(a);(d/'local_media_cleanup.json').write_text(json.dumps({'at':time.time(),'completed':True,'path':str(a),'reason':'Failed capture diagnostics, exact source and inventory preserved; closed references verified'},indent=2))
with (b/'logs/detached_batch_native_timing_recovery.log').open('ab',buffering=0) as log:
 child=subprocess.Popen(['python3','-u',str(b/'code/batch_controller.py')],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,close_fds=True)
print(json.dumps({'controller_pid':child.pid,'diagnostic':str(d),'prior_plan':str(rec),'recovery':change}))
