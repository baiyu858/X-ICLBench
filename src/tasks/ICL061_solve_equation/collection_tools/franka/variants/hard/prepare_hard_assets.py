import pathlib,json,hashlib,time,os,collections
B=pathlib.Path(__file__).resolve().parents[1];A=B/'assets/shared';t=time.monotonic();required={}
for p in sorted((B/'source/x5/hard').glob('*/hard_scene.json')):
 h=json.loads(p.read_text())
 for inst in h['distractors']:
  a=inst['asset']
  for rel,digest in [(a['path'],a['sha256']),*a.get('dependencies',{}).items()]:
   required.setdefault((rel,digest),dict(relative=rel,sha256=digest,episodes=[]))['episodes'].append(p.parent.name)
needed={h for _,h in required};known={};candidates=set();hashed=0
local_unified=pathlib.Path('/autodl-fs/data/ouziyi/workspace/robodojo/shared_runtime/assets/distractors/unified')
for rel,h in required:
 p=local_unified/rel
 if p.is_file():candidates.add(p)
for task in ['ICL053_put_object_cabinet','ICL014_fasten_screws','ICL030_classify_objects_bins','ICL013_insert_key_turn']:
 root=B.parent/task/'assets/shared';mp=root/'manifest.json'
 if not mp.is_file():continue
 m=json.loads(mp.read_text())
 for r in m.get('source_files',[]):
  if r.get('source_sha256') in needed:candidates.add(root/r['raw_blob'])
 for k in ['hard_files','files','base_files']:
  rows=m.get(k,[])
  if not isinstance(rows,list):continue
  for r in rows:
   if r.get('sha256') in needed:
    for key in ['local','destination','source','task_asset']:
     if r.get(key) and pathlib.Path(r[key]).is_file():candidates.add(pathlib.Path(r[key]))
 for folder in ['content','raw_blobs']:
  d=root/folder
  if d.is_dir():
   for p in d.iterdir():
    if p.name in needed and p.is_file():candidates.add(p)
for p in candidates:
 try:
  h=hashlib.sha256(p.read_bytes()).hexdigest();hashed+=1
  if h in needed:known.setdefault(h,str(p.resolve()))
 except FileNotFoundError:pass
rows=[];missing=[]
for (rel,h),row in sorted(required.items()):
 if h in known:
  p=pathlib.Path(known[h]);row.update(local=str(p),bytes=p.stat().st_size,status='verified_exact_local_content')
 else:row['status']='unresolved';missing.append(row)
 rows.append(row)
out=dict(status='complete' if not missing else 'incomplete',episodes=len(list((B/'source/x5/hard').glob('*/hard_scene.json'))),required_files=len(rows),matched_files=len(rows)-len(missing),unique_content_bytes=sum({r['sha256']:r.get('bytes',0) for r in rows}.values()),candidate_files_hashed=hashed,elapsed_s=time.monotonic()-t,files=rows,missing=missing)
(B/'reports/hard_assets_resolution.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k not in ['files','missing']});print('MISSING',[(r['relative'],r['sha256']) for r in missing])
