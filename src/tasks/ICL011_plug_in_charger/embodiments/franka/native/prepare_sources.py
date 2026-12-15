"""Read-only source freeze with persistent sessions and SHA-qualified cache reuse."""
import sys,json,time,hashlib,concurrent.futures,os,threading
from pathlib import Path
sys.path.insert(0,'/root/autodl-tmp/ljx-f')
from nas_sim_readonly import ReadOnlySFTP
T=Path(__file__).resolve().parents[1];REMOTE='/nas/ouziyi/datasets/sim/ICL011_plug_in_charger';A=Path('/root/autodl-tmp/ljx-f/resource_audit_011_014');layouts=json.loads((A/'full_layouts.json').read_text())['tasks'][T.name]['layouts'];cached={};lock=threading.Lock()
for p in (T/'source/x5').rglob('*'):
 if p.is_file():cached[hashlib.sha256(p.read_bytes()).hexdigest()]=p
textures={r['path']:r['sha256'] for r in json.loads((A/'table_remote.json').read_text()) if r.get('exists')}
def write(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
def lane(split):
 events=[];start=time.monotonic()
 with ReadOnlySFTP(root='/',connect_timeout=30) as c:
  listing=c.list(REMOTE+'/'+split,1000);write(T/'source/x5'/f'{split}_listing.json',listing)
  episodes=[e['name'] for e in listing['entries'] if e.get('directory') and e['name'].startswith('episode')]
  print(split,'source count',len(episodes),flush=True)
  for i,ep in enumerate(episodes):
   dest=T/'source/x5'/split/ep;dest.mkdir(parents=True,exist_ok=True);listingpath=dest/'directory_listing.json'
   if listingpath.exists():files=json.loads(listingpath.read_text())
   else:files=c.list(REMOTE+'/'+split+'/'+ep,1000);write(listingpath,files)
   info={f['name']:f for f in files['entries']};order=['replay_reference.json','source_layout.json','result.json','hard_scene.json','hard_scene_overrides.usda','table_texture.png','distractor_catalog.json']
   for name in order:
    if name not in info:continue
    size=info[name].get('size',0);p=dest/name;remote=REMOTE+'/'+split+'/'+ep+'/'+name;expected=None
    if name=='source_layout.json':expected=json.loads((dest/'replay_reference.json').read_text()).get('layout_sha256')
    if name=='hard_scene_overrides.usda':expected=json.loads((dest/'hard_scene.json').read_text()).get('overrides_sha256')
    if name=='distractor_catalog.json':expected=json.loads((dest/'hard_scene.json').read_text()).get('catalog',{}).get('sha256')
    if name=='table_texture.png':expected=textures.get(remote)
    if p.exists():data=p.read_bytes();method='existing_verified_size_and_source_SHA_when_available'
    elif expected and name=='source_layout.json' and split+'/'+ep+'/'+name in layouts:
     data=(json.dumps(layouts[split+'/'+ep+'/'+name],indent=2)+'\n').encode()
     if hashlib.sha256(data).hexdigest()==expected:p.write_bytes(data);method='reused_existing_NAS_audit_confirmed_by_current_source_SHA'
     else:data=c.read_bytes(remote,max(size+1,1024));p.write_bytes(data);method='downloaded'
    elif expected and expected in cached:
     src=cached[expected];data=src.read_bytes();assert hashlib.sha256(data).hexdigest()==expected;os.link(src,p);method='hardlinked_identical_source_SHA'
    else:
     if size>4*1024*1024:raise RuntimeError('Unexpected source metadata size '+remote)
     c.download(remote,max(size,1),str(p),expected_sha256=expected,read_requests=16,read_chunk_size=131072);data=p.read_bytes();method='downloaded'
    h=hashlib.sha256(data).hexdigest();assert len(data)==size,(p,len(data),size)
    if expected:assert h==expected,(p,h,expected)
    with lock:cached[h]=p
    events.append({'source':remote,'local':str(p),'bytes':len(data),'sha256':h,'expected_sha256':expected,'method':method})
   write(T/'reports'/f'source_transfer_{split}.json',{'completed':i+1,'total':len(episodes),'seconds':time.monotonic()-start,'events':events})
   print(split,i+1,len(episodes),ep,flush=True)
 return {'split':split,'episodes':episodes,'seconds':time.monotonic()-start,'files':len(events),'bytes':sum(r['bytes'] for r in events),'network_bytes':sum(r['bytes'] for r in events if r['method']=='downloaded')}
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:result=list(pool.map(lane,['clean','hard']))
 write(T/'reports/source_transfer_complete.json',result);print(result,flush=True)
