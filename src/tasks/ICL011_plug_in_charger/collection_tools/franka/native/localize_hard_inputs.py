"""Create source-bound runtime overrides while retaining every original file."""
import json,hashlib,re,copy
from pathlib import Path
T=Path(__file__).resolve().parents[1];B=T/'assets/shared';report=[]
repairs=json.loads((T/'reports/authorized_repair_bundle.json').read_text())['models']
repairs.update(json.loads((T/'reports/authorized_paddle_bundle.json').read_text())['models'])
for folder in sorted((T/'source/x5/hard').iterdir()):
 scene=folder/'hard_scene.json';usd=folder/'hard_scene_overrides.usda';effective=T/'inputs/franka/hard'/folder.name/'effective_scene.json'
 if not (scene.exists() and usd.exists() and effective.exists()):continue
 d=json.loads(scene.read_text());mapping={};missing=[]
 for o in d['distractors']:
  a=o['asset'];p=B/'clutter'/a['sha256']/a['path']
  if a['id'] in ('headphones','eraser'):
   repair=json.loads((T/'reports/authorized_repair_bundle.json').read_text());p=Path(repair['models'][a['id']]);mapping[a['resolved_path']]=str(p);continue
  if a['id'] in repairs:mapping[a['resolved_path']]=repairs[a['id']]
  elif p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==a['sha256']:mapping[a['resolved_path']]=str(p)
  else:missing.append({'asset':a['id'],'path':a['resolved_path'],'expected_sha256':a['sha256']})
 text=usd.read_text();refs=set(re.findall(r'@([^@]+)@',text));
 for ref in refs:
  if ref in mapping:continue
  if ref.endswith('brown_photostudio_02_4k.hdr'):mapping[ref]=str(B/'Assets/Background/brown_photostudio_02_4k.hdr')
  elif ref.endswith('table_texture.png') and (folder/'table_texture.png').is_file():mapping[ref]=str(folder/'table_texture.png')
 for ref in refs:
  if ref not in mapping and not any(r['path']==ref for r in missing):missing.append({'asset':'unresolved_USD_reference','path':ref})
 localized=re.sub(r'@([^@]+)@',lambda m:'@'+mapping.get(m[1],m[1])+'@',text)
 out=effective.parent/'hard_scene_overrides.usda';out.write_text(localized)
 def localize(x):
  if isinstance(x,dict):return {k:localize(v) for k,v in x.items()}
  if isinstance(x,list):return [localize(v) for v in x]
  return mapping.get(x,x) if isinstance(x,str) else x
 (effective.parent/'hard_scene_effective.json').write_text(json.dumps(localize(d),indent=2))
 e=json.loads(effective.read_text());e['hard_asset_mapping']=mapping;e['hard_unresolved_assets']=missing;e['hard_runtime_override']=str(out);e['hard_runtime_ready']=not missing;e['hard_original_SHA256']=hashlib.sha256(usd.read_bytes()).hexdigest();e['hard_runtime_SHA256']=hashlib.sha256(out.read_bytes()).hexdigest();effective.write_text(json.dumps(e,indent=2))
 report.append({'source_episode':'hard/'+folder.name,'references':len(refs),'resolved':len(refs.intersection(mapping)),'missing':missing,'runtime_ready':not missing})
(T/'reports/hard_localization.json').write_text(json.dumps(report,indent=2));print({'scenes':len(report),'ready':sum(r['runtime_ready'] for r in report),'unresolved_scenes':[r['source_episode'] for r in report if r['missing']]})
