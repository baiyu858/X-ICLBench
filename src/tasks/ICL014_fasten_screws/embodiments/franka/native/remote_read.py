import subprocess
CMD=['ssh','-F','/dev/null','-T','-i','/root/.ssh/id_ed25519_zyserver_migration','-i','/root/.ssh/zyserver_transfer_ed25519','-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=20','-o','ProxyCommand=/usr/local/bin/tailscale nc %h %p','linjiongxiao@100.81.143.109','python3','-']
def run(code,timeout=120):
 r=subprocess.run(CMD,input=code.encode(),capture_output=True,timeout=timeout)
 if r.returncode:raise RuntimeError(r.stderr.decode())
 return r.stdout
if __name__=='__main__':
 import json,pathlib
 b=pathlib.Path(__file__).resolve().parents[1]
 code='''import json,pathlib,os
out={}
for p in ['/nas/ouziyi/RoboDojo/yujunhan_archive/20261116_space_recovery','/data0/huangyulin/workspace','/data0/linjiongxiao','/nas','/nas/ouziyi/RoboDojo/task','/nas/ouziyi/RoboDojo/src','/nas/ouziyi/datasets/sim/ICL014_fasten_screws/hard/episode_000']:
 try:out[p]=[x.name for x in pathlib.Path(p).iterdir()]
 except Exception as e:out[p]={'error':str(e)}
p=pathlib.Path('/nas/ouziyi/datasets/sim/ICL014_fasten_screws/hard/episode_000/distractor_catalog.json');out['catalog']=json.loads(p.read_text())
print(json.dumps(out))
'''
 raw=run(code);(b/'reports/location_probe.json').write_bytes(raw);d=json.loads(raw);print(json.dumps({k:v for k,v in d.items() if k!='catalog'},indent=2));print('catalog',str(d['catalog'])[:5500])
