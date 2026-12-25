import json,sys,hashlib,time
from pathlib import Path
from nas_read import NASRead
B=Path(__file__).resolve().parents[1];r='/nas/ouziyi/datasets/sim/ICL030_classify_objects_bins/clean/episode_000';D=B/'source/pilot_reference';D.mkdir(exist_ok=True)
expected={x['path']:x for x in map(json.loads,(B/'source/x5/SHA256SUMS.jsonl').read_text().splitlines())}
with NASRead('/') as c:
 for n in ['executed_sources.tar.gz','source_layout.json','runtime_asset_sha256.json','scene_profile.json','settled_inventory.json','result.json','video.mp4']:
  p=D/n;x=expected['clean/episode_000/'+n]
  if p.exists():assert hashlib.sha256(p.read_bytes()).hexdigest()==x['sha256'];continue
  receipt=c.download(r+'/'+n,x['bytes']+1,str(p),expected_sha256=x['sha256'],read_chunk_size=131072)
  (D/(n+'.receipt.json')).write_text(json.dumps(receipt,indent=2));print(n,'verified',flush=True)
