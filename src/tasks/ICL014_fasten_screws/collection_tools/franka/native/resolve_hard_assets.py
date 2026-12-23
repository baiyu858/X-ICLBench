from pathlib import Path
import json,hashlib,time,os,collections
B=Path(__file__).resolve().parents[1];start=time.monotonic();required={};used={}
for p in sorted((B/'source/x5/hard').glob('*/hard_scene.json')):
 d=json.loads(p.read_text())
 for inst in d['distractors']:
  a=inst['asset'];used.setdefault(a['id'],[]).append(p.parent.name)
  for rel,h in [(a['path'],a['sha256']),*a.get('dependencies',{}).items()]:
   key=(rel,h);required.setdefault(key,{'relative':rel,'sha256':h,'episodes':[]})['episodes'].append(p.parent.name)
known={};candidates=set();sbase=Path('/root/autodl-fs/ljx-f/official/ICL053_put_object_cabinet/assets/shared');m=json.loads((sbase/'manifest.json').read_text())
for r in m['source_files']:
 if r['source_sha256'] in {h for _,h in required}:candidates.add(sbase/r['raw_blob'])
base=Path('/autodl-fs/data/ouziyi/workspace/robodojo/shared_runtime/assets/distractors');names={Path(r).name for r,_ in required}
for root in [base,Path('/autodl-fs/data/ouziyi/workspace/robodojo/task_packages/T11_plug_in_charger/assets'),Path('/autodl-fs/data/ouziyi/workspace/robodojo/task_packages/T12_insert_tubes/assets'),Path('/autodl-fs/data/ouziyi/workspace/robodojo/task_packages/T13_insert_key_turn/assets'),Path('/autodl-fs/data/ouziyi/Assets/Object/RoboDojo')]:
 for p in root.rglob('*'):
  if p.is_file() and (p.name in names or p.suffix=='.usdz'):candidates.add(p)
for p in sorted(candidates):
 h=hashlib.sha256(p.read_bytes()).hexdigest()
 if h in {h for _,h in required}:known.setdefault(h,str(p))
rows=[];missing=[]
for (rel,h),r in sorted(required.items()):
 p=known.get(h)
 if p:r.update(local=p,status='verified_exact_content',bytes=Path(p).stat().st_size)
 else:r.update(status='unresolved_exact_hash');missing.append(r)
 rows.append(r)
out={'status':'complete' if not missing else 'incomplete','elapsed_s':time.monotonic()-start,'files':rows,'missing':missing,'unique_models':len(used),'required_files':len(rows),'matched_files':len(rows)-len(missing),'verified_unique_bytes':sum({r['sha256']:r.get('bytes',0) for r in rows}.values()),'candidate_files_hashed':len(candidates)}
(B/'reports/hard_assets_resolution.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k not in ['files','missing']});print('missing',[(r['relative'],r['sha256'],len(r['episodes'])) for r in missing])
