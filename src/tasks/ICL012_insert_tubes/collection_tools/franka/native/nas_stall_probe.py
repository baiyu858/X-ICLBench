"""Bounded read-only metadata/process probe; never publishes or removes files."""
import json,os,shlex,subprocess,sys,time
from pathlib import Path
import nas_publish as publication
root=Path(__file__).resolve().parent.parent
split,name=sys.argv[1:3]
assert split in ('clean','hard') and name.startswith('episode') and name[7:].isdigit()
remote_code=r'''
import json,pathlib,os,sys,time
split,name=sys.argv[1:3];root=pathlib.Path('/nas/ouziyi/datasets/sim_franka/ICL012_insert_tubes')
incoming=root/'.incoming_direct'/split/name;final=root/split/name
rows=[]
for p in pathlib.Path('/proc').glob('[0-9]*'):
 try:
  cmd=(p/'cmdline').read_bytes().replace(bytes([0]),b' ').decode(errors='replace')
  if int(p.name)==os.getpid() or 'ICL012_insert_tubes' not in cmd or ('rsync' not in cmd and 'python' not in cmd):continue
  state=(p/'stat').read_text().split()[2];fds=[]
  for fd in (p/'fd').iterdir():
   try:
    target=os.readlink(fd)
    if '/ICL012_insert_tubes/' in target:fds.append(target)
   except OSError:pass
  rows.append({'pid':int(p.name),'state':state,'wchan':(p/'wchan').read_text(),'task_fds':fds})
 except (OSError,ValueError):pass
sizes=[]
if incoming.is_dir():
 for stage in incoming.iterdir():
  if not stage.is_dir():continue
  files=[]
  for base,ds,fs in os.walk(stage):
   for filename in fs:
    q=pathlib.Path(base)/filename
    try:files.append({'name':str(q.relative_to(stage)),'size':q.stat().st_size})
    except OSError:pass
  sizes.append({'manifest':stage.name,'bytes':sum(x['size'] for x in files),'count':len(files),'partial':[x for x in files if '/.' in '/'+x['name']]})
print(json.dumps({'published_exists':final.is_dir(),'stages':sizes,'processes':rows}))
'''
c=publication.sink_config()
command=['ssh','-F','/dev/null','-T','-p',str(c['port']),'-i',c['identity_file'],'-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=8','-o','HostKeyAlias='+c['host_key_alias']]+publication.multiplex_options()+[c['host'],'python3 -c '+shlex.quote(remote_code)+' '+shlex.quote(split)+' '+shlex.quote(name)]
started=time.monotonic()
try:
 result=subprocess.run(command,capture_output=True,text=True,timeout=25,env={k:v for k,v in os.environ.items() if k!='LD_LIBRARY_PATH'})
 report={'time':time.time(),'probe_s':time.monotonic()-started,'returncode':result.returncode,'result':json.loads(result.stdout) if result.returncode==0 else result.stderr[-500:]}
except subprocess.TimeoutExpired:report={'time':time.time(),'probe_s':time.monotonic()-started,'timeout':True}
with (root/'reports'/f'{split}_{name}_nas_stall_probes.jsonl').open('a') as stream:stream.write(json.dumps(report)+'\n')
print(json.dumps(report))
