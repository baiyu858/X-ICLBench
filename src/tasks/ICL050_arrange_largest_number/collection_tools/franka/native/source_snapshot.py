"""Fetch exact small source records over one persistent read-only connection."""
import json,subprocess,shlex,time,gzip,hashlib
from pathlib import Path
T=Path(__file__).resolve().parents[1]
remote=r'''
import pathlib,json,hashlib,subprocess,concurrent.futures,time
root=pathlib.Path('/nas/ouziyi/datasets/sim/ICL050_arrange_largest_number')
franka=pathlib.Path('/nas/ouziyi/datasets/sim_franka/ICL050_arrange_largest_number')
def one(p):
 d={'path':str(p),'split':p.parent.name,'name':p.name,'files':{},'records':{}}
 for n in ['layout.json','layout_sampling.json','layout_source.json','hard_scene.json','result.json','independent_validation.json','scene_config_used.yml','native_config_used.yml','source_correspondence.json']:
  q=p/n
  if q.is_file():
   b=q.read_bytes();d['files'][n]={'size':len(b),'sha256':hashlib.sha256(b).hexdigest()};d['records'][n]=json.loads(b) if n.endswith('.json') else b.decode()
 if '/sim/' in str(p):
  q=p/'video.mp4';r=subprocess.run(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=duration,nb_frames,r_frame_rate:format=duration','-of','json',str(q)],capture_output=True,text=True,timeout=90)
  d['probe']=json.loads(r.stdout);s=d['probe']['streams'][0];d['duration_s']=float(s.get('duration',d['probe']['format']['duration']));d['limit_s']=d['duration_s']+4
 return d
items=[p for root0 in [root,franka] for split in ['clean','hard'] for p in (root0/split).iterdir() if p.is_dir() and (p.name.startswith('seed_') or p.name.startswith('episode'))]
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:rows=list(ex.map(one,items))
print(json.dumps({'time':time.time(),'rows':rows}))
'''
began=time.time();p=subprocess.run(['ssh','-o','BatchMode=yes','-F',str(T/'configs/nas.config'),'icl050-nas','python3 -c '+shlex.quote(remote)],capture_output=True,timeout=900)
if p.returncode:raise RuntimeError(p.stderr.decode()[-3000:])
d=json.loads(p.stdout);target=T/'source/nas_snapshot.json.gz'
with gzip.open(target,'wb') as f:f.write(p.stdout)
summary={'time':time.time(),'elapsed_s':time.time()-began,'snapshot_sha256':hashlib.sha256(p.stdout).hexdigest(),'counts':{}}
for kind,needle in [('x5','/sim/'),('franka','/sim_franka/')]:
 for split in ['clean','hard']:summary['counts'][kind+'_'+split]=sum(needle in r['path'] and r['split']==split for r in d['rows'])
(T/'reports/source_snapshot_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
