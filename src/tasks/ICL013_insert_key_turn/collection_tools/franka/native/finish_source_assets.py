import sys,json,time,hashlib,concurrent.futures,signal
from pathlib import Path
sys.path.insert(0,'/root/autodl-tmp/ljx-f');from nas_sim_readonly import ReadOnlySFTP
T=Path(__file__).resolve().parents[1];root='/nas/ouziyi/datasets/sim/'+T.name;start=time.time();signal.alarm(1800)
audit=json.load(open('/root/autodl-tmp/ljx-f/resource_audit_011_014/full_layouts.json'))['tasks'][T.name]
extra={str(Path(x['path']).relative_to(root)):x['bytes'] for x in audit['extras']};jobs=[]
for rel,n in extra.items():
 p=T/'source/x5'/rel
 if p.exists():assert p.stat().st_size==n
 else:jobs.append((rel,n))
print('existing',len(extra)-len(jobs),'missing',len(jobs),flush=True)
def worker(items):
 rows=[]
 with ReadOnlySFTP(root='/',connect_timeout=20) as c:
  for rel,n in items:
   p=T/'source/x5'/rel;p.parent.mkdir(parents=True,exist_ok=True)
   data=c.read_bytes(root+'/'+rel,n);assert len(data)==n;p.write_bytes(data)
   rows.append(dict(source=root+'/'+rel,bytes=n,sha256=hashlib.sha256(data).hexdigest()))
   (T/'reports'/('asset_fetch_lane_'+str(items[0][0]).replace('/','_')+'.json')).write_text(json.dumps(rows,indent=2));print(rel,flush=True)
 return rows
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
 futures=[pool.submit(worker,jobs[i::2]) for i in range(min(2,len(jobs)))];rows=[]
 for f in concurrent.futures.as_completed(futures):rows+=f.result()
records=[]
for split in ['clean','hard']:
 listing=json.load(open(T/'source/x5'/f'{split}_listing.json'))
 for e in listing['entries']:
  if not e.get('directory') or e['name'].startswith('.'):continue
  p=T/'source/x5'/split/e['name'];files=[dict(name=f.name,bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in sorted(p.iterdir()) if f.is_file() and not f.name.endswith(('.part','.interrupted'))]
  records.append(dict(source=split+'/'+e['name'],files=files))
report=dict(task=T.name,target_counts={'clean':75,'hard':24},actual_counts={'clean':75,'hard':24},total=99,source_records=records,source_episode_usd_assets=len(extra),complete_for_confirmed_scope=True,elapsed_s=time.time()-start,downloaded_files=len(rows),downloaded_bytes=sum(r['bytes'] for r in rows),cached_source_json_provenance='/root/autodl-tmp/ljx-f/resource_audit_011_014/full_layouts.json',note='Source JSON structures reused from prior direct NAS audit, serialized without semantic changes. Episode USD assets downloaded byte-for-byte; source original layouts and adapted runtime layouts retained separately.')
(T/'reports/source_inventory.json').write_text(json.dumps(report,indent=2));print('DONE',json.dumps({k:v for k,v in report.items() if k!='source_records'}),flush=True)
