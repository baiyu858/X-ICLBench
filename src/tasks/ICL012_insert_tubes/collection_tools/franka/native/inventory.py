import sys,json,time,hashlib,concurrent.futures
from pathlib import Path
sys.path.insert(0,'/root/autodl-tmp/ljx-f')
import nas_sim_readonly as nas
R=Path(__file__).resolve().parent.parent
start=time.monotonic()
cached=R/'source/x5/directory_inventory.json'
if cached.exists():
 listings=json.loads(cached.read_text())['splits']
else:
 with nas.ReadOnlySFTP(connect_timeout=60) as c:
  root=c.list('ICL012_insert_tubes',100)
  listings={p:c.list('ICL012_insert_tubes/'+p,200) for p in ['clean','hard']}
  cached.write_text(json.dumps({'root':root,'splits':listings},indent=2))
jobs=[(p,e['name']) for p,v in listings.items() for e in v['entries'] if e['directory']]
print('COUNTS', {p:sum(x[0]==p for x in jobs) for p in listings},flush=True)
def lane(items):
 out=[]
 with nas.ReadOnlySFTP(connect_timeout=60) as c:
  for p,e in items:
   f=R/'source/x5/layouts'/f'{p}__{e}__layout.json'
   if f.exists():b=f.read_bytes()
   else:
    b=c.read_bytes(f'ICL012_insert_tubes/{p}/{e}/'+'source_layout.json',2097152)
    json.loads(b);f.write_bytes(b)
   
   for name in (['result.json'] if p=='clean' else ['result.json','hard_scene.json','hard_scene_overrides.usda']):
    dest=f.parent/(p+'__'+e+'__'+name)
    if not dest.exists():
     receipt=c.download(f'ICL012_insert_tubes/{p}/{e}/'+name,2097152,dest,read_chunk_size=32768)
     with (R/'logs'/('transfer_'+items[0][1]+'.jsonl')).open('a') as log:log.write(json.dumps(receipt)+'\n')
   out.append({'split':p,'source_episode':e,'path':str(f),'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b)})
   if len(out)%10==0:print('FETCH',items[0],len(out),flush=True)
 return out
with concurrent.futures.ThreadPoolExecutor(2) as pool:
 rows=sum(list(pool.map(lane,[jobs[i::2] for i in range(2)])),[])
(R/'reports/source_inventory.json').write_text(json.dumps({'rows':rows,'elapsed_s':time.monotonic()-start},indent=2))
print('DONE',len(rows),time.monotonic()-start,flush=True)
