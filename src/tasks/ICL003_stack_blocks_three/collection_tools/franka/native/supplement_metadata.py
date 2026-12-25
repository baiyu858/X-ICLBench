import json,sys,time
from pathlib import Path
sys.path.insert(0,'/root/autodl-tmp/ljx-f')
from nas_sim_readonly import ReadOnlySFTP
from nas_batch import fetch_many
T=Path(__file__).resolve().parents[1];inv=json.loads((T/'reports/current_nas_inventory.json').read_text());jobs=[]
for kind,splits in inv.items():
 for split,eps in splits.items():
  for ep in eps:
   local=T/'source'/('x5' if kind=='sim' else 'existing_franka')/split/ep['name']
   for f in ep['files']:
    n=f['name'];dest=local/n
    if f.get('directory') or f['size']>4*2**20 or dest.exists():continue
    if n in ['hard_scene.json','official_scene.json','recorded_layout.json','layout_generation.json','native_config_used.yml','asset_dependencies.json'] or (n.endswith('.json') and (n.startswith('episode_') or n.startswith('ICL003_episode_'))):jobs.append(dict(remote=ep['path']+'/'+n,local=dest,size=f['size']))
with ReadOnlySFTP(root='/') as c:
 for off in range(0,len(jobs),24):
  r=fetch_many(c,jobs[off:off+24]);print(json.dumps(dict(fetched=off+len(r),total=len(jobs))),flush=True)
