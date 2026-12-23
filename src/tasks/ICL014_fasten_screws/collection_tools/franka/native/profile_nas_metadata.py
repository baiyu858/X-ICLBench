from publish_episode import SSH,HOST
from pathlib import Path
import time,subprocess,shlex,json
B=Path(__file__).resolve().parents[1]
code=r'''
import os,pathlib,time,hashlib,json
root=pathlib.Path('/nas/ouziyi/datasets/sim_franka/ICL014_fasten_screws/clean/episode001')
t=time.monotonic();files=[p for p in root.rglob('*') if p.is_file()];walk=time.monotonic()-t
t=time.monotonic()
for p in files:
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
hash_s=time.monotonic()-t
samples=sorted(files,key=lambda p:p.stat().st_size)[:3]+sorted(files,key=lambda p:p.stat().st_size)[-1:];sync=[]
for p in samples:
 t=time.monotonic();fd=os.open(p,os.O_RDONLY)
 try:os.fsync(fd)
 finally:os.close(fd)
 sync.append({'file':str(p.relative_to(root)),'seconds':time.monotonic()-t})
print(json.dumps({'file_count':len(files),'walk_s':walk,'full_sha_read_s':hash_s,'fsync_samples':sync}))
'''
t=time.monotonic();p=subprocess.run(SSH+[HOST,'python3 -c '+shlex.quote(code)],capture_output=True,text=True,timeout=180);assert p.returncode==0,p.stderr;d=json.loads(p.stdout);d['ssh_total_wall_s']=time.monotonic()-t;(B/'reports/nas_metadata_profile.json').write_text(json.dumps(d,indent=2));print(json.dumps(d,indent=2),flush=True)
