from nas_read import NASRead
from refresh_inventory import clock,save
import json
from pathlib import Path
base='/nas/ouziyi/datasets/sim_franka/ICL005_beat_block_hammer/clean/episode_000'
with NASRead('/') as c:
 listing=c.list(base,1000);save(Path('reports/current_clean000_listing.json'),listing)
 out={}
 for n in ['result.json','layout.json','validation.json','storage_validation.json','independent_validation.json','franka_config_used.yml','modalities.json']:
  if any(r['name']==n for r in listing['entries']):out[n]=c.read_bytes(base+'/'+n,4*2**20).decode()
 videos={r['name']:clock(c,base+'/'+r['name'],r['size']) for r in listing['entries'] if r['name'].endswith('.mp4')}
 save(Path('reports/current_clean000_evidence.json'),dict(files=out,videos=videos))
 print('videos',[(k,v['duration_s']) for k,v in videos.items()]);print(out.get('result.json','')[:1600])
