import subprocess,json
from pathlib import Path
B=Path(__file__).resolve().parents[1]
remote=r'''import os,json,time,pathlib
roots=['/root/autodl-fs/ouziyi','/root/autodl-tmp/ouziyi','/autodl-fs/data/ouziyi','/root']
skip={'Assets','assets','.git','.cache','isaac51','envs','site-packages','node_modules','third_party','datasets','anaconda3','miniconda3','cuda-12.8','autodl-fs','autodl-tmp','.local','.npm','.rustup','.vscode-server','.codex','proc','sys','dev'}
found=[];visited=0;start=time.monotonic();dirs={}
for root in roots:
 try:dirs[root]=[x.name for x in pathlib.Path(root).iterdir()][:250]
 except Exception as e:dirs[root]=str(e);continue
 for current,sub,files in os.walk(root,followlinks=False):
  depth=len(pathlib.Path(current).relative_to(root).parts)
  sub[:]=[x for x in sub if x not in skip and not x.startswith(('episode','seed_','attempt_')) and depth<9]
  for name in sub+files:
   visited+=1
   if any(k in name.lower() for k in ['t14','fasten_screw','icl014']):found.append(str(pathlib.Path(current)/name))
  if time.monotonic()-start>55 or visited>300000:break
 if time.monotonic()-start>55 or visited>300000:break
print(json.dumps({'roots':dirs,'found':found[:250],'visited_names':visited,'elapsed_s':time.monotonic()-start}))'''
cmd=['ssh','-F','/dev/null','-T','-p','41325','-i','/root/.ssh/id_ed25519_zyserver_migration','-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=15','root@connect.westb.seetacloud.com','/root/miniconda3/bin/python','-']
r=subprocess.run(cmd,input=remote.encode(),capture_output=True,timeout=90);assert r.returncode==0,r.stderr.decode();(B/'reports/t32_x5_history_search.json').write_bytes(r.stdout);print(r.stdout.decode()[:16000])
