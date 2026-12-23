import subprocess,time,json,sys,shlex
from pathlib import Path
from remote_read import CMD
b=Path(__file__).resolve().parents[1]
ssh=['ssh','-F','/dev/null','-T','-p','2222','-i','/root/.ssh/id_ed25519_196_transfer','-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=8','-o','HostKeyAlias=zyserver-nas','ouziyi@127.0.0.1']
code="import os,json,hashlib,pathlib; p=pathlib.Path('/nas/ouziyi/datasets/sim/ICL014_fasten_screws/clean/seed_000312/source_layout.json'); print(json.dumps({'host':os.uname().nodename,'hash':hashlib.sha256(p.read_bytes()).hexdigest(),'dest_parent':os.access('/nas/ouziyi/datasets/sim_franka',os.W_OK)}))"
p=subprocess.run(ssh+['python3 -c '+shlex.quote(code)],capture_output=True,text=True,timeout=20);print(p.returncode,p.stdout,p.stderr[-1000:],flush=True)
if p.returncode:sys.exit(1)
t=time.monotonic();p=subprocess.run(ssh+['head -c 4194304 /dev/zero'],capture_output=True,timeout=40);r={'bytes':len(p.stdout),'elapsed_s':time.monotonic()-t,'returncode':p.returncode,'identity':json.loads(subprocess.run(ssh+['python3 -c '+shlex.quote(code)],capture_output=True,text=True,timeout=20).stdout)};(b/'reports/nas_route_probe.json').write_text(json.dumps(r,indent=2));print(r)
