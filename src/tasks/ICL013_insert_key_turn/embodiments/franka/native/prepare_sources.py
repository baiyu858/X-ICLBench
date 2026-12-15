import sys,json,time,hashlib,concurrent.futures,signal
from pathlib import Path
sys.path.insert(0,'/root/autodl-tmp/ljx-f');from nas_sim_readonly import ReadOnlySFTP
T=Path(__file__).resolve().parents[1];name=T.name;R='/nas/ouziyi/datasets/sim/'+name
old=json.load(open('/root/autodl-tmp/ljx-f/resource_audit_011_014/full_layouts.json'))['tasks'][name]
report={'task':name,'started_at':time.time(),'transport':'approved read-only SFTP; two persistent sessions','cached_audit':'/root/autodl-tmp/ljx-f/resource_audit_011_014/full_layouts.json','splits':{},'episodes':[]}
signal.alarm(1800)
with ReadOnlySFTP(root='/',connect_timeout=20) as c:
 for split in ['clean','hard']:
  listing=c.list(R+'/'+split,1000);(T/'source/x5'/f'{split}_listing.json').write_text(json.dumps(listing,indent=2));report['splits'][split]=[x['name'] for x in listing['entries'] if x.get('directory') and not x['name'].startswith('.')]
report['actual_counts']={k:len(v) for k,v in report['splits'].items()};report['complete_150']=sum(report['actual_counts'].values())==150
(T/'reports/source_inventory.json').write_text(json.dumps(report,indent=2));print(report['actual_counts'],flush=True)
# Reuse already downloaded source JSON evidence; retain its exact parsed structure.
for rel,value in old['layouts'].items():
 p=T/'source/x5'/rel;p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists():p.write_text(json.dumps(value,indent=2)+'\n')
 for f in p.parent.glob('*.part'):
  if f.with_suffix('').exists():f.rename(f.with_name(f.name+'.interrupted'))
jobs=[s+'/'+e for s,entries in report['splits'].items() for e in entries]
def lane(items):
 rows=[]
 with ReadOnlySFTP(root='/',connect_timeout=20) as c:
  for rel in items:
   dest=T/'source/x5'/rel;dest.mkdir(parents=True,exist_ok=True)
   lp=dest/'files.json'
   entries=json.loads(lp.read_text()) if lp.exists() else c.list(R+'/'+rel,200)
   lp.write_text(json.dumps(entries,indent=2));files=[]
   for e in entries['entries']:
    f=e['name'];p=dest/f
    # Metadata sufficient for actual configuration, mechanism, hard assets, identity.
    if e.get('directory') or f not in ['source_layout.json','runtime_layout.json','layout.json','workspace_adaptation.json','key_stand.json','key_stand.usda','padlock_scene.usda','hard_scene.json','hard_scene_overrides.usda','distractor_catalog.json','result.json','table_texture.png']:continue
    method='existing_verified_or_source_audit'
    if not p.exists():
     data=c.read_bytes(R+'/'+rel+'/'+f,min(max(e['size']+1,1),4*2**20));p.write_bytes(data);method='downloaded'
    files.append(dict(name=f,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size,method=method))
   row=dict(source=rel,files=files);rows.append(row)
   (T/'reports'/('source_lane_'+str(items[0]).replace('/','_')+'.json')).write_text(json.dumps(rows,indent=2))
   print('prepared',rel,flush=True)
 return rows
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
 futures=[pool.submit(lane,jobs[i::2]) for i in range(2)]
 for f in concurrent.futures.as_completed(futures):report['episodes']+=f.result()
report['elapsed_s']=time.time()-report['started_at'];(T/'reports/source_inventory.json').write_text(json.dumps(report,indent=2));print('DONE',report['elapsed_s'],flush=True)
