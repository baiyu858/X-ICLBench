from pathlib import Path
import json,hashlib,re,time
from nas_read import NASRead
from nas_sim_readonly import string
B=Path(__file__).resolve().parents[1];D=B/'assets/shared';rows=[];missing=[];start=time.monotonic()
with NASRead('/') as c:
 for source in sorted((B/'source/x5/hard').glob('*/hard_scene_overrides.usda')):
  scene=json.loads(source.with_name('hard_scene.json').read_text());text=source.read_text();mapping={}
  for remote in sorted(set(re.findall(r'@([^@]+)@',text))):
   if '/cache/hard_distractors/' in remote:
    rel=remote.split('/cache/hard_distractors/')[1];local=D/'hard_distractors'/rel;assert local.is_file(),local
   elif remote.endswith('/table_texture.png'):
    h=scene['applied_table']['texture_sha256'];local=D/'table_textures'/f'{h}.png';local.parent.mkdir(exist_ok=True)
    if local.exists():assert hashlib.sha256(local.read_bytes()).hexdigest()==h
    else:
     try:
      size=c.request(17,string(c.scoped_path(remote)))[1].attrs()['size'];c.download(remote,size+1,str(local),expected_sha256=h,read_chunk_size=131072)
     except OSError as e:missing.append({'source_episode':'hard/'+source.parent.name,'remote':remote,'sha256':h,'error':str(e)});continue
   else:raise RuntimeError('Unresolved source asset '+remote)
   mapping[remote]=str(local)
  if len(mapping)!=len(set(re.findall(r'@([^@]+)@',text))):continue
  for old,new in mapping.items():text=text.replace('@'+old+'@','@'+new+'@')
  dest=D/'localized_overrides'/source.parent.name/'hard_scene_overrides.usda';dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(text)
  row={'source_episode':'hard/'+source.parent.name,'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'localized':str(dest),'localized_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'asset_mapping':mapping};rows.append(row)
  (dest.parent/'path_mapping.json').write_text(json.dumps(row,indent=2));print(source.parent.name,'localized',flush=True)
  (B/'reports/override_localization.json').write_text(json.dumps({'status':'complete' if not missing else 'missing_source_assets','files':rows,'missing':missing,'elapsed_s':time.monotonic()-start},indent=2))
print('OVERRIDE_LOCALIZED',len(rows),'missing',len(missing),flush=True)
