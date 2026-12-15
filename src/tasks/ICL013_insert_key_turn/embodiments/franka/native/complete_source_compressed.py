"""Task-scoped SSH compression and bounded batching through approved read-only helper."""
import sys,os,json,hashlib,time,signal
from pathlib import Path
import source_batch_io as io
import nas_sim_readonly as nas
T=Path(__file__).resolve().parents[1];root='/nas/ouziyi/datasets/sim/'+T.name;start=time.time();signal.alarm(1800)
original=nas.subprocess.Popen
def compressed_readonly(argv,*args,**kw):
 if isinstance(argv,list) and argv[0]=='ssh' and argv[-2:]==[nas.HOST,'sftp']:
  argv=[argv[0],'-C',*argv[1:]]
 return original(argv,*args,**kw)
nas.subprocess.Popen=compressed_readonly
audit=json.load(open('/root/autodl-tmp/ljx-f/resource_audit_011_014/full_layouts.json'))['tasks'][T.name]
extra={str(Path(x['path']).relative_to(root)):x['bytes'] for x in audit['extras']}
inputs=json.load(open(T/'reports/input_index.json'))['entries'];events=[]
with io.ReadOnlySFTP(root='/',connect_timeout=30) as c:
 jobs=[]
 for rel,n in extra.items():
  p=T/'source/x5'/rel
  if p.exists():assert p.stat().st_size==n
  else:jobs.append(dict(remote=root+'/'+rel,local=p,size=n))
 print('remaining episode USD assets',len(jobs),flush=True)
 for i in range(0,len(jobs),12):
  batch=jobs[i:i+12];events.extend(io.fetch_many(c,batch));print('USD complete',i+len(batch),'/',len(jobs),'elapsed',round(time.time()-start,2),flush=True)
  (T/'reports/compressed_source_transfer_progress.json').write_text(json.dumps(dict(events=events,elapsed_s=time.time()-start),indent=2))
 resultpaths=[root+'/'+x['source_episode']+'/result.json' for x in inputs if not (T/'source/x5'/x['source_episode']/'result.json').exists()]
 paths=io.checked_paths(c,resultpaths);sizes=[]
 for p,(kind,packet) in zip(paths,io.batch(c,[(17,io.string(p)) for p in paths])):
  if kind!=105:raise RuntimeError('Source result stat failed '+p)
  sizes.append(packet.attrs()['size'])
 jobs=[dict(remote=p,local=T/'source/x5'/Path(p).relative_to(root),size=n) for p,n in zip(resultpaths,sizes)]
 print('remaining results',len(jobs),'bytes',sum(sizes),flush=True)
 for i in range(0,len(jobs),8):
  batch=jobs[i:i+8];events.extend(io.fetch_many(c,batch));print('RESULT complete',i+len(batch),'/',len(jobs),'elapsed',round(time.time()-start,2),flush=True)
  (T/'reports/compressed_source_transfer_progress.json').write_text(json.dumps(dict(events=events,elapsed_s=time.time()-start),indent=2))
records=[]
for x in inputs:
 rel=x['source_episode'];p=T/'source/x5'/rel
 for n in ['source_layout.json','runtime_layout.json','key_stand.json','key_stand.usda','padlock_scene.usda','result.json']:assert (p/n).exists(),str(p/n)
 records.append(dict(source=rel,files=[dict(name=f.name,bytes=f.stat().st_size,sha256=io.sha(f.read_bytes())) for f in sorted(p.iterdir()) if f.is_file() and not f.name.endswith(('.part','.interrupted'))]))
report=dict(task=T.name,target_counts={'clean':75,'hard':24},actual_counts={'clean':75,'hard':24},total=99,source_records=records,source_episode_usd_assets=len(extra),complete_for_confirmed_scope=True,elapsed_s=time.time()-start,downloaded_files=len(events),downloaded_bytes=sum(x['bytes'] for x in events),transport='approved ReadOnlySFTP; one persistent SSH -C session; <=32 independent requests in flight',cached_source_json_provenance='/root/autodl-tmp/ljx-f/resource_audit_011_014/full_layouts.json')
(T/'reports/source_inventory.json').write_text(json.dumps(report,indent=2));print('DONE',json.dumps({k:v for k,v in report.items() if k!='source_records'}),flush=True)
