"""Batch missing immutable source metadata through the approved READ-only helper."""
import sys,json,time,struct,os,posixpath,hashlib,concurrent.futures
from pathlib import Path
sys.path.insert(0,'/root/autodl-tmp/ljx-f')
from nas_sim_readonly import ReadOnlySFTP,string,u32
R=Path(__file__).resolve().parent.parent;ROOT='/nas/ouziyi/datasets/sim/ICL012_insert_tubes'
M=Path('/autodl-fs/data/ouziyi/workspace/robodojo/task_packages/T12_insert_tubes/tools/collection_control/legacy_25504/t12_replace_nas_fast75_20261116_control')
def sha(b):return hashlib.sha256(b).hexdigest()
def batch(c,jobs):
 answers=[]
 for start in range(0,len(jobs),32):
  ids={}
  for kind,payload in jobs[start:start+32]:
   c.sequence+=1;ids[c.sequence]=None;c.send(kind,payload)
  for _ in ids:
   kind,p=c.receive();idx=p.number()
   if idx not in ids or ids[idx] is not None:raise RuntimeError('Invalid/duplicate response ID')
   ids[idx]=(kind,p)
  answers.extend(ids.values())
 return answers
jobs=[]
for f in sorted(M.glob('episode*.source.json')):
 m=json.loads(f.read_text());e=m['name']
 for name in ['source_layout.json','result.json','hard_scene.json','hard_scene_overrides.usda']:
  row=m['files'][name];local=R/'source/x5/layouts'/('hard__'+e+'__'+('layout.json' if name=='source_layout.json' else name));remote=ROOT+'/hard/'+e+'/'+name
  if local.exists():assert local.stat().st_size==row['size'] and sha(local.read_bytes())==row['sha256']
  else:jobs.append(dict(remote=remote,local=str(local),size=row['size'],sha256=row['sha256']))
print('MISSING',len(jobs),sum(x['size'] for x in jobs),flush=True)
def lane(items):
 receipts=[];started=time.monotonic()
 with ReadOnlySFTP(connect_timeout=60) as c:
  for start in range(0,len(items),12):
   work=items[start:start+12];paths=[x['remote'] for x in work]
   for path in paths:
    assert path.startswith(ROOT+'/hard/') and not any(x in path for x in ['\0','\r','\n']) and '..' not in path.split('/')
   resolved=[]
   for original,(kind,p) in zip(paths,batch(c,[(16,string(x)) for x in paths])):
    assert kind==104 and p.number()==1
    rp=p.string().decode();assert posixpath.commonpath([c.canonical_root,rp])==c.canonical_root and rp.startswith(ROOT+'/hard/');resolved.append(rp)
   for row,(kind,p) in zip(work,batch(c,[(17,string(x)) for x in resolved])):
    assert kind==105 and p.attrs().get('size')==row['size']
   handles=[]
   for kind,p in batch(c,[(3,string(x)+u32(1)+u32(0)) for x in resolved]):
    assert kind==102;handles.append(p.string())
   buffers=[bytearray(x['size']) for x in work];ranges=[]
   for i,x in enumerate(work):
    ranges.extend((i,off,min(32768,x['size']-off)) for off in range(0,x['size'],32768))
   while ranges:
    current=ranges[:32];ranges=ranges[32:]
    for (i,off,n),(kind,p) in zip(current,batch(c,[(5,string(handles[i])+struct.pack('>Q',off)+u32(n)) for i,off,n in current])):
     assert kind==103;data=p.string();assert 0<len(data)<=n;buffers[i][off:off+len(data)]=data
     if len(data)<n:ranges.append((i,off+len(data),n-len(data)))
   for kind,p in batch(c,[(4,string(h)) for h in handles]):assert kind==101 and p.number()==0
   for row,data in zip(work,buffers):
    assert len(data)==row['size'] and sha(data)==row['sha256'],'Source differs from verified NAS migration receipt: '+row['remote']
    dest=Path(row['local']);tmp=dest.with_name(dest.name+'.batch_part')
    with tmp.open('xb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
    os.link(tmp,dest);tmp.unlink();receipts.append(dict(row,method='batched_READ_only_helper',elapsed_s=time.monotonic()-started))
   (R/'reports'/('batch_fetch_'+Path(items[0]['local']).name+'.json')).write_text(json.dumps(receipts,indent=2));print('LANE',Path(items[0]['local']).name,len(receipts),time.monotonic()-started,flush=True)
 return receipts
started=time.monotonic()
if jobs:
 with concurrent.futures.ThreadPoolExecutor(2) as pool:
  futures=[pool.submit(lane,jobs[i::2]) for i in range(2)];receipts=[]
  for f in concurrent.futures.as_completed(futures):receipts+=f.result()
else:receipts=[]
records=[]
for split in ['clean','hard']:
 for f in sorted((R/'source/x5/layouts').glob(split+'*__layout.json')):
  _,e,_=f.name.split('__');json.loads(f.read_text());files={}
  for name in ['layout.json','result.json']+(['hard_scene.json','hard_scene_overrides.usda'] if split=='hard' else []):
   p=f.with_name(split+'__'+e+'__'+name);data=p.read_bytes();files[name]={'path':str(p),'bytes':len(data),'sha256':sha(data)}
  records.append({'split':split,'source_episode':e,'source_root':ROOT+'/'+split+'/'+e,'files':files})
assert len(records)==150
report={'complete':True,'records':records,'counts':{s:sum(x['split']==s for x in records) for s in ['clean','hard']},'final_batch_elapsed_s':time.monotonic()-started,'final_batch_downloaded_bytes':sum(x['size'] for x in receipts),'connection_reuse':'two READ-only SFTP sessions, 12 files per metadata batch, 32 outstanding requests maximum'}
(R/'reports/source_inventory.json').write_text(json.dumps(report,indent=2));print('DONE',len(records),time.monotonic()-started,flush=True)
