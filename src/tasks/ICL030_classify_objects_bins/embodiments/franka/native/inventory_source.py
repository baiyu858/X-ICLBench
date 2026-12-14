import sys,json,time,hashlib,signal
from pathlib import Path
sys.path.insert(0,'/root/autodl-tmp/ljx-f')
from nas_read import NASRead as ReadOnlySFTP
B=Path(__file__).resolve().parents[1];R='/nas/ouziyi/datasets/sim/ICL030_classify_objects_bins';start=time.monotonic();receipts=json.loads((B/'reports/source_read_receipts.json').read_text()) if (B/'reports/source_read_receipts.json').exists() else []
def save(p,data,remote):
 p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():assert p.read_bytes()==data
 else:p.write_bytes(data)
 receipts.append({'remote':remote,'local':str(p.relative_to(B)),'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
 (B/'reports/source_read_receipts.json').write_text(json.dumps(receipts,indent=2))
signal.signal(signal.SIGALRM,lambda *_: (_ for _ in ()).throw(TimeoutError('inventory total deadline')));signal.alarm(1800)
with ReadOnlySFTP('/') as c:
 for n in ['README.md','HARD_README_ZH.md','DATASET_INDEX.jsonl','HARD_DATASET_INDEX.jsonl','SHA256SUMS.jsonl','HARD_SHA256SUMS.jsonl']:
  p=R+'/'+n;local=B/'source/x5'/n
  if not local.exists():save(local,c.read_bytes(p,2**20),p)
 for p in ['/nas/ouziyi/datasets/sim_franka','/nas/ouziyi/datasets/sim_franka/ICL030_classify_objects_bins']:
  try:d=c.list(p,1000)
  except OSError as e:d={'path':p,'error':str(e)}
  (B/'reports'/('nas_existing_'+p.split('/')[-1]+'.json')).write_text(json.dumps(d,indent=2))
 rows=[]
 for split in ['clean','hard']:
  d=c.list(R+'/'+split,500);save(B/'source/x5'/split/'directory_inventory.json',json.dumps(d,indent=2).encode(),R+'/'+split)
  eps=[e for e in d['entries'] if e.get('directory')];assert len(eps)==75,(split,len(eps))
  for i,e in enumerate(eps):
   ep=e['name'];rp=R+'/'+split+'/'+ep;dest=B/'source/x5'/split/ep
   d=c.list(rp,500);save(dest/'directory_inventory.json',json.dumps(d,indent=2).encode(),rp)
   for f in d['entries']:
    n=f['name']
    if not f.get('directory') and n.endswith(('.json','.yml','.yaml','.usda','.toml','.jsonl')) and f['size']<=4*2**20:
     p=rp+'/'+n;local=dest/n
     if local.exists():continue
     if f['size']>131072:
      c.download(p,f['size']+1,str(local),read_chunk_size=131072);save(local,local.read_bytes(),p)
     else:save(local,c.read_bytes(p,f['size']+1),p)
   rows.append({'split':split,'source_episode':ep,'output_episode':f'episode{i:03d}','remote':rp,'local':str(dest.relative_to(B))})
   (B/'reports/source_mapping.json').write_text(json.dumps(rows,indent=2));print(split,ep,'metadata frozen',flush=True)
(B/'reports/source_inventory_summary.json').write_text(json.dumps({'complete':True,'episodes':len(rows),'elapsed_s':time.monotonic()-start,'files':len(receipts),'bytes':sum(r['bytes'] for r in receipts)},indent=2))
