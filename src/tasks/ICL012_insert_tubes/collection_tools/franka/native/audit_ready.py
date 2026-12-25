import sys,json,hashlib,time,copy
from pathlib import Path
sys.path.insert(0,'/autodl-fs/data/ouziyi/workspace/robodojo')
from shared_runtime.table_appearance import write_table_texture
R=Path(__file__).resolve().parent.parent;A=R/'assets/shared';d=json.loads((A/'manifest.json').read_text());files={x['source']:x for x in d['files']};checked=[];missing=[];textures={}
for p in sorted((R/'source/x5/layouts').glob('hard*__hard_scene.json')):
 h=json.loads(p.read_text());episode=p.name.split('__')[1]
 for x in h['distractors']:
  asset=x['asset'];key=asset['resolved_path'];row=files.get(key)
  if not row or row['source_sha256']!=asset['sha256']:missing.append({'case':episode,'source':key,'expected_sha256':asset['sha256']});continue
  for dep,sha in asset.get('dependencies',{}).items():
   path=str(Path(asset['catalog_directory'])/dep);ref=files.get(path)
   if not ref or ref['source_sha256']!=sha:missing.append({'case':episode,'source':path,'expected_sha256':sha})
  checked.append({'episode':episode,'asset':asset['id'],'sha256':asset['sha256']})
 if h['table']['kind'] in ('wood','pattern'):
  sha=h['applied_table']['texture_sha256'];target=A/'table_textures'/(sha+'.png')
  if not target.exists():write_table_texture(target,h['table'])
  if hashlib.sha256(target.read_bytes()).hexdigest()!=sha:missing.append({'case':episode,'texture_sha_mismatch':str(target)})
  textures[episode]={'path':str(target),'sha256':sha,'method':'exact deterministic reconstruction verified against NAS source SHA256'}
ready={'source_layout_count':len(list((R/'source/x5/layouts').glob('*__layout.json'))),'source_result_count':len(list((R/'source/x5/layouts').glob('*__result.json'))),'hard_scene_count':len(list((R/'source/x5/layouts').glob('*__hard_scene.json'))),'asset_bindings_checked':len(checked),'missing':missing,'textures':textures,'time':time.time(),'all_task_assets_ready':False,'known_common_source_missing':d['known_missing_reused_dependencies']}
ready['all_task_assets_ready']=ready['source_layout_count']==150 and ready['source_result_count']==150 and ready['hard_scene_count']==75 and not missing
(R/'reports/assets_ready.json').write_text(json.dumps(ready,indent=2));print(json.dumps({k:v for k,v in ready.items() if k not in ['textures','missing']},indent=2));print('MISSING',missing[:5])
