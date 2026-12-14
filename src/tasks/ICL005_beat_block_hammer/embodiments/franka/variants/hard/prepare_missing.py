"""Prepare exact source-authored hard scenes for missing episodes only."""
import copy,hashlib,json,time
from pathlib import Path
from audit_existing import T,save
from nas_read import NASRead
from nas_batch import fetch_many

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 mapping=json.loads((T/'reports/source_output_mapping.json').read_text());manifest=json.loads((T/'assets/shared/manifest.json').read_text());jobs=[];entries=[];proof=[]
 recovered=manifest['recovered_assets'];textures=T/'assets/shared/table_textures';textures.mkdir(exist_ok=True)
 for row in mapping['rows']:
  if row['action']!='collect_missing':continue
  source=T/'source/x5'/row['source_episode'];hard=json.loads((source/'hard_scene.json').read_text());layout=json.loads((source/'official_layout.json').read_text());local=T/'inputs/franka'/row['source_episode'];local.mkdir(parents=True,exist_ok=True)
  catalog=source/'distractor_catalog.json';assert sha(catalog)==hard['catalog']['sha256']
  records=copy.deepcopy(hard['distractors']);asset_mapping=[]
  for item in records:
   a=item['asset'];original=a['resolved_path'];resolved=Path(original)
   if not resolved.is_file():resolved=Path(recovered[a['id']]['path'])
   assert sha(resolved)==a['sha256'],resolved
   root=Path(a['catalog_directory'])
   for relative,digest in a.get('dependencies',{}).items():assert sha(root/relative)==digest
   a['resolved_path']=str(resolved);asset_mapping.append(dict(id=a['id'],original=original,effective=str(resolved),sha256=a['sha256']))
  table=hard['table'];texture_path=None
  if table.get('texture_file'):
   digest=hard['applied_table']['texture_sha256'];texture_path=textures/(digest+'.png')
   if texture_path.exists():assert sha(texture_path)==digest
   elif not any(j['local']==texture_path for j in jobs):
    size=next(e['size'] for e in json.loads((source/'listing.json').read_text())['entries'] if e['name']==table['texture_file'])
    jobs.append(dict(remote=row['source_path']+'/'+table['texture_file'],local=texture_path,size=size,expected=digest))
  layout['icl005_layout']=dict(coordinate_frame='world',seed=hard['seed'],source_episode=row['source_episode'],source_hard_scene=str(source/'hard_scene.json'),source_hard_scene_sha256=sha(source/'hard_scene.json'),shared_clutter=records,source_catalog=str(catalog),source_catalog_sha256=sha(catalog),appearance=dict(seed=hard['seed'],table_style=table['style'],light_color='native',table_appearance=table,table_texture_path=str(texture_path) if texture_path else None,dome_light=hard['lighting'][0]))
  save(local/'layout.json',layout);save(local/'source_binding.json',dict(**row,asset_mapping=asset_mapping,source_hard_scene_sha256=sha(source/'hard_scene.json')))
  split,_=row['source_episode'].split('/');entries.append(dict(split=split,episode_id=row['source_number'],source_episode=row['source_episode'],output_episode=row['output_episode'],layout=str(local/'layout.json'),layout_sha256=sha(local/'layout.json'),action='collect_missing'))
  proof.append(dict(source=row['source_episode'],assets=asset_mapping,texture=str(texture_path) if texture_path else None))
 if jobs:
  with NASRead('/') as c:receipts=fetch_many(c,jobs)
  save(T/'reports/texture_download_receipts.json',receipts)
 plan=json.loads((T/'configs/plan.json').read_text());plan['entries']=entries;save(T/'configs/plan.json',plan)
 save(T/'reports/missing_input_preparation.json',dict(passed=True,entries=len(entries),prepared_unix=time.time(),downloaded_textures=len(jobs),rows=proof))
 print(json.dumps(dict(prepared=len(entries),textures_downloaded=len(jobs))))
if __name__=='__main__':main()
