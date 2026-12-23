"""Batched metadata reads on the approved helper's read-only transport.
All requests pass the helper's validate_request; no remote exec or writes.
"""
import json,sys,struct,posixpath,hashlib,time,concurrent.futures,os
from pathlib import Path
sys.path.insert(0,'/root/autodl-tmp/ljx-f')
from nas_sim_readonly import string,u32
from nas_readonly_transport import ReadOnlySFTP
T=Path(__file__).resolve().parents[1];ROOT='/nas/ouziyi/datasets/sim/'+T.name
A=Path('/root/autodl-tmp/ljx-f/resource_audit_011_014');LAYOUT=json.loads((A/'full_layouts.json').read_text())['tasks'][T.name]['layouts'];TEXTURES={r['path']:r['sha256'] for r in json.loads((A/'table_remote.json').read_text()) if r.get('exists')}
def sha(b):return hashlib.sha256(b).hexdigest()
def atomic(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(d,indent=2));q.replace(p)
def batch(c,jobs):
 """At most 32 independent requests; match every response ID exactly once."""
 answers=[]
 for offset in range(0,len(jobs),32):
  ids={}
  for k,(kind,payload) in enumerate(jobs[offset:offset+32]):
   c.sequence+=1;rid=c.sequence;ids[rid]=offset+k;c.send(kind,payload)
  responses={}
  for _ in range(len(ids)):
   kind,p=c.receive();rid=p.number()
   if rid not in ids or rid in responses:raise RuntimeError('Unknown/duplicate SFTP reply ID')
   responses[rid]=(kind,p)
  answers.extend(responses[rid] for rid in ids)
 return answers
def checked_paths(c,paths):
 for p in paths:
  if not p.startswith(ROOT+'/') or '..' in p.split('/') or any(x in p for x in '\0\r\n'):raise PermissionError(p)
 result=[]
 for original,(kind,p) in zip(paths,batch(c,[(16,string(x)) for x in paths])):
  if kind!=104 or p.number()!=1:raise RuntimeError('REALPATH failed '+original)
  resolved=p.string().decode()
  if posixpath.commonpath([c.canonical_root,resolved])!=c.canonical_root:raise PermissionError('Resolved scope escape')
  if not resolved.startswith(ROOT+'/'):raise PermissionError('Source resolves outside this task')
  result.append(resolved)
 return result
def list_many(c,paths):
 resolved=checked_paths(c,paths);handles=[]
 for kind,p in batch(c,[(11,string(x)) for x in resolved]):
  if kind!=102:raise RuntimeError('OPENDIR failed')
  handles.append(p.string())
 rows=[[] for _ in paths];active=list(range(len(paths)))
 try:
  while active:
   again=[]
   for i,(kind,p) in zip(active,batch(c,[(12,string(handles[i])) for i in active])):
    if kind==101:
     code=p.number()
     if code!=1:raise RuntimeError('READDIR failed '+str(code))
     continue
    if kind!=104:raise RuntimeError('Invalid READDIR reply')
    for _ in range(p.number()):
     name=p.string().decode();p.string();attrs=p.attrs()
     if name not in ['.','..']:rows[i].append({'name':name,**attrs})
    again.append(i)
   active=again
 finally:
  for kind,p in batch(c,[(4,string(h)) for h in handles]):
   if kind!=101 or p.number()!=0:raise RuntimeError('CLOSE directory failed')
 return [{'root':'/','path':path,'entries':sorted(entries,key=lambda r:r['name']),'truncated':False} for path,entries in zip(paths,rows)]
def fetch_many(c,jobs):
 if not jobs:return []
 unique=[];aliases=[];known={}
 for r in jobs:
  h=r.get('expected')
  if h and h in known:aliases.append((r,known[h]))
  else:
   unique.append(r)
   if h:known[h]=r
 jobs=unique
 paths=[r['remote'] for r in jobs];resolved=checked_paths(c,paths)
 for r,(kind,p) in zip(jobs,batch(c,[(17,string(x)) for x in resolved])):
  if kind!=105:raise RuntimeError('STAT failed '+r['remote'])
  size=p.attrs().get('size')
  if size!=r['size'] or size>4*2**20:raise RuntimeError('Source size changed '+r['remote'])
 handles=[]
 for kind,p in batch(c,[(3,string(x)+u32(1)+u32(0)) for x in resolved]):
  if kind!=102:raise RuntimeError('READ-only OPEN failed')
  handles.append(p.string())
 buffers=[bytearray(r['size']) for r in jobs];readjobs=[];ranges=[]
 for i,r in enumerate(jobs):
  for off in range(0,r['size'],131072):
   n=min(131072,r['size']-off);ranges.append((i,off,n));readjobs.append((5,string(handles[i])+struct.pack('>Q',off)+u32(n)))
 # A truncated response is rejected and no local file is published.
 for (i,off,n),(kind,p) in zip(ranges,batch(c,readjobs)):
  if kind!=103:raise RuntimeError('READ failed '+jobs[i]['remote'])
  data=p.string()
  if len(data)!=n:raise RuntimeError('Short read; source retained for diagnosis')
  buffers[i][off:off+n]=data
 for kind,p in batch(c,[(4,string(h)) for h in handles]):
  if kind!=101 or p.number()!=0:raise RuntimeError('CLOSE file failed')
 events=[]
 for r,data in zip(jobs,buffers):
  p=r['local'];h=sha(data)
  if r.get('expected') and h!=r['expected']:raise RuntimeError('Source SHA mismatch '+r['remote'])
  q=p.with_suffix(p.suffix+'.part');q.write_bytes(data);os.link(q,p);q.unlink()
  events.append({'source':r['remote'],'local':str(p),'bytes':len(data),'sha256':h,'method':'downloaded_batched_helper_readonly'})
 for r,primary in aliases:
  data=primary['local'].read_bytes();assert sha(data)==r['expected'] and len(data)==r['size'];os.link(primary['local'],r['local']);events.append({'source':r['remote'],'local':str(r['local']),'bytes':len(data),'sha256':r['expected'],'method':'hardlinked_identical_source_SHA_same_batch'})
 return events
def lane(split):
 start=time.monotonic();events=[];cache={}
 for p in (T/'source/x5'/split).rglob('*'):
  if p.is_file():cache[sha(p.read_bytes())]=p
 with ReadOnlySFTP(root='/',connect_timeout=30) as c:
  listing=c.list(ROOT+'/'+split,1000);atomic(T/'source/x5'/f'{split}_listing.json',listing)
  names=[e['name'] for e in listing['entries'] if e.get('directory') and e['name'].startswith('episode')]
  for chunk in range(0,len(names),10):
   selected=names[chunk:chunk+10];listings={};needed=[]
   for ep in selected:
    d=T/'source/x5'/split/ep;d.mkdir(parents=True,exist_ok=True);p=d/'directory_listing.json'
    if p.exists():listings[ep]=json.loads(p.read_text())
    else:needed.append(ep)
   for ep,l in zip(needed,list_many(c,[ROOT+'/'+split+'/'+e for e in needed])):listings[ep]=l;atomic(T/'source/x5'/split/ep/'directory_listing.json',l)
   for phase in [0,1]:
    jobs=[]
    for ep in selected:
     d=T/'source/x5'/split/ep;info={r['name']:r for r in listings[ep]['entries']}
     order=['replay_reference.json','result.json','hard_scene.json'] if phase==0 else ['source_layout.json','hard_scene_overrides.usda','table_texture.png','distractor_catalog.json']
     for name in order:
      if name not in info:continue
      p=d/name;remote=ROOT+'/'+split+'/'+ep+'/'+name;size=info[name]['size'];expected=None
      if name=='source_layout.json':expected=json.loads((d/'replay_reference.json').read_text()).get('layout_sha256')
      if name=='hard_scene_overrides.usda':expected=json.loads((d/'hard_scene.json').read_text()).get('overrides_sha256')
      if name=='distractor_catalog.json':expected=json.loads((d/'hard_scene.json').read_text()).get('catalog',{}).get('sha256')
      if name=='table_texture.png':expected=TEXTURES.get(remote)
      method=None
      if p.exists():method='existing_verified'
      elif expected and name=='source_layout.json' and split+'/'+ep+'/'+name in LAYOUT:
       data=(json.dumps(LAYOUT[split+'/'+ep+'/'+name],indent=2)+'\n').encode()
       if sha(data)==expected:p.write_bytes(data);method='reused_audit_confirmed_by_current_source_SHA'
      if method is None and expected and expected in cache:
       src=cache[expected];assert sha(src.read_bytes())==expected;os.link(src,p);method='hardlinked_identical_source_SHA'
      if method:
       data=p.read_bytes();h=sha(data)
       if len(data)!=size or (expected and h!=expected):raise RuntimeError('Cached input mismatch '+str(p))
       events.append({'source':remote,'local':str(p),'bytes':size,'sha256':h,'method':method});cache[h]=p
      else:jobs.append({'remote':remote,'local':p,'size':size,'expected':expected})
    downloaded=fetch_many(c,jobs);events.extend(downloaded)
    for r in downloaded:cache[r['sha256']]=Path(r['local'])
   complete=min(chunk+len(selected),len(names));atomic(T/'reports'/f'source_transfer_{split}.json',{'completed':complete,'total':len(names),'seconds':time.monotonic()-start,'events':events});print(split,complete,'/',len(names),'seconds',round(time.monotonic()-start,2),flush=True)
 return {'split':split,'episodes':names,'files':len(events),'elapsed_s':time.monotonic()-start,'download_bytes':sum(r['bytes'] for r in events if r['method']=='downloaded_batched_helper_readonly')}
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:result=list(pool.map(lane,['clean','hard']))
 atomic(T/'reports/source_transfer_complete.json',result);print(result,flush=True)
