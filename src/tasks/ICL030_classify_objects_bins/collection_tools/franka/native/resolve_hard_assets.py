import json,hashlib,time,os,shutil
from pathlib import Path
B=Path(__file__).resolve().parents[1];start=time.monotonic();required={}
for p in [B/'source/hard_reference/distractor_catalog.json',*sorted((B/'source/x5/hard').glob('*/distractor_catalog.json'))]:
 for a in json.loads(p.read_text())['assets']:
  for rel,h in [(a['path'],a['sha256']),*a.get('dependencies',{}).items()]:
   r=required.setdefault((rel,h),{'relative':rel,'sha256':h,'catalogs':[]});r['catalogs'].append(str(p))
wanted={h for _,h in required};known={};candidates=set();prior=Path('/root/autodl-tmp/ljx-f/fs_mirror/official/ICL053_put_object_cabinet/assets/shared');m=json.loads((prior/'manifest.json').read_text())
for r in m['source_files']:
 if r['source_sha256'] in wanted:candidates.add(prior/r['raw_blob'])
for task in ['ICL011_plug_in_charger','ICL012_insert_tubes','ICL013_insert_key_turn','ICL014_fasten_screws']:
 root=B.parent/task
 for name in ['hard_assets_resolution.json']:
  p=root/'reports'/name
  if p.exists():
   for r in json.loads(p.read_text()).get('files',[]):
    if r.get('sha256') in wanted and r.get('local'):candidates.add(Path(r['local']))
base=Path('/autodl-fs/data/ouziyi/workspace/robodojo/shared_runtime/assets/distractors')
for p in base.rglob('*'):
 if p.is_file() and p.name in {Path(rel).name for rel,_ in required}:candidates.add(p)
for p in sorted(candidates):
 try:
  h=hashlib.sha256(p.read_bytes()).hexdigest()
  if h in wanted:known.setdefault(h,p)
 except FileNotFoundError:pass
rows=[];missing=[];extra=0;unique=set()
for (rel,h),r in required.items():
 dest=B/'assets/shared/hard_distractors'/rel
 if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest()==h:source=dest;method='existing_verified'
 elif h in known:
  source=known[h];dest.parent.mkdir(parents=True,exist_ok=True)
  if dest.exists():raise RuntimeError('Content conflict '+str(dest))
  if source.stat().st_dev==dest.parent.stat().st_dev:os.link(source,dest);method='verified_hardlink'
  else:shutil.copyfile(source,dest);method='verified_local_copy';extra+=source.stat().st_size
 else:r['status']='unresolved_exact_hash';missing.append(r);continue
 r.update(local=str(dest),reused_from=str(source),bytes=source.stat().st_size,status='verified_exact_content',method=method);rows.append(r);unique.add(h)
report={'status':'complete' if not missing else 'incomplete','files':rows,'missing':missing,'required_files':len(required),'matched_files':len(rows),'unique_bytes':sum({r['sha256']:r['bytes'] for r in rows}.values()),'new_local_copy_bytes':extra,'network_bytes':0,'elapsed_s':time.monotonic()-start,'catalog_scope':'all currently frozen catalogs; rerun after full150 metadata is frozen'}
(B/'reports/hard_assets_resolution.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k not in ['files','missing']});print('missing',[(r['relative'],r['sha256']) for r in missing])
