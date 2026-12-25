"""Freeze all NAS Hard sources and reuse verified local asset bundles."""
import copy, hashlib, json, os, time
from pathlib import Path
import yaml

TASK=Path(__file__).resolve().parents[1]
PACKAGE=Path('/root/autodl-fs/ouziyi/T02_hanging_mug/collection_bundle/robodojo')
BASE=Path('/root/autodl-fs/ouziyi/Assets')
HARDWARE=Path('/autodl-fs/data/kangning/franka_config')
SHARED=TASK/'assets/shared'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
def linkdir(p,target):
 p.parent.mkdir(parents=True,exist_ok=True)
 if not p.exists():p.symlink_to(target,target_is_directory=True)
 if p.resolve()!=target.resolve():raise RuntimeError('Asset alias differs: '+str(p))
def mapped(raw):
 marker='/T02_hanging_mug/collection_bundle/robodojo/'
 if marker in raw:return SHARED/'t02'/raw.split(marker,1)[1]
 marker='/T02_hanging_mug/assets/releases/'
 if marker in raw:return SHARED/'releases'/raw.split(marker,1)[1]
 raise ValueError('Unexpected active asset '+raw)

def main():
 started=time.monotonic();SHARED.mkdir(parents=True,exist_ok=True)
 linkdir(SHARED/'t02',PACKAGE)
 linkdir(SHARED/'releases',Path('/root/autodl-fs/ouziyi/T02_hanging_mug/assets/releases'))
 for category in ['Room','Background','Material']:
  linkdir(SHARED/'base'/category,BASE/category)
 linkdir(SHARED/'base/Robots/franka',HARDWARE/'robot_assets/franka')
 linkdir(SHARED/'hardware',HARDWARE)
 original_template=TASK/'source/historical/icl002_hanging_mug_25504/project/native_tasks/icl002_hanging_mug_franka_right_fast30_close_smooth/scene_icl002.yml'
 template=yaml.safe_load(original_template.read_text());hardware_sha=sha(HARDWARE/'franka.yml')
 roots={};episodes=[];missing=[]
 def add(p,episode,role):
  p=Path(p)
  if not p.is_file():missing.append(dict(path=str(p),episode=episode,role=role));return
  item=roots.setdefault(str(p.resolve()),dict(path=str(p),resolved=str(p.resolve()),episodes=[],roles=[]))
  if episode not in item['episodes']:item['episodes'].append(episode)
  if role not in item['roles']:item['roles'].append(role)
 for directory in sorted((TASK/'source/x5/hard').glob('episode[0-9]*')):
  ep=directory.name
  layout=json.loads((directory/'source_layout.json').read_text());hard=json.loads((directory/'hard_layout.json').read_text());meta=json.loads((directory/'scene_metadata.json').read_text());result=json.loads((directory/'result.json').read_text())
  out=TASK/'inputs/franka/hard'/ep;out.mkdir(parents=True,exist_ok=True)
  scene=copy.deepcopy(template);scene['objects']={}
  for name,group,category in [('mug0','Rigid','mug'),('cup_holder','Geometry','cup_holder')]:
   spec=layout[group][category][0];item=next(x for x in hard['objects'] if x['instance_id']==name)
   asset=mapped(item['asset_path'])
   if name=='mug0' and spec.get('usd_path','').endswith('mug_thin_collision.usda'):
    raw=(directory/'mug_thin_collision.usda').read_text()
    import re
    raw=re.sub(r'@([^@]+)@',lambda m:'@'+str(mapped(m.group(1)))+'@',raw)
    key=hashlib.sha256(raw.encode()).hexdigest();asset=SHARED/'wrappers'/key/'mug_thin_collision.usda'
    asset.parent.mkdir(parents=True,exist_ok=True)
    if not asset.exists():asset.write_text(raw)
   add(asset,ep,name)
   scene['objects'][name]=dict(usd=str(asset),pos=spec['default_pos'],quat=spec['default_ori'],scale=spec.get('scale',[1,1,1]),physics=spec['physics'],visual=spec.get('visual',{}),category_idx=spec['category_idx'],expected_source_sha256=sha(asset))
  scene['table']={'size':layout['Table']['scale'],'center':layout['Table']['default_pos']}
  room=layout['Room'];scene['environment']['room'].update(default_pos=room['default_pos'],default_ori=room.get('default_ori',room.get('default_rot',[1,0,0,0])),scale=room['scale'])
  scene['environment']['ground']={**layout['Ground'],'env_spacing':7.}
  scene['lights']['presets'][0]['intensity']=layout['Background']['intensity']
  scene['lights']['presets'][0]['texture']='Background/'+layout['Background'].get('category_name',layout['Background'].get('default'))
  scene['table_appearance_source']=result['hard_context']['table']
  scene['table_texture_source']=str(mapped(hard['table']['texture_path'])) if hard['table'].get('texture_path') else None
  if scene['table_texture_source']:add(scene['table_texture_source'],ep,'table_texture')
  scene['lighting_generalization']=hard['lighting_generalization']
  scene['hard_clutter']=[]
  for item in hard['objects']:
   if item['role']!='distractor':continue
   entry=copy.deepcopy(item);entry['asset_path']=str(mapped(item['asset_path']));scene['hard_clutter'].append(entry);add(entry['asset_path'],ep,'clutter')
  scene['selection']=meta['selection'];scene['source_layout']=str(directory/'source_layout.json');scene['layout_adaptation']=False
  scene['scaled_geometry']=str(directory/'scaled_geometry.json');scene['collection_plan']={'side':'left' if scene['objects']['mug0']['pos'][0]<0 else 'right','common_sha256':hardware_sha,'source_episode':'hard/'+ep}
  scene['x5_pairing']={'source_episode':'hard/'+ep,'layout_adapted':False,'original_objects':{n:{k:s[k] for k in ['category_idx','pos','quat','scale']} for n,s in scene['objects'].items()},'source_layout_sha256':sha(directory/'source_layout.json'),'source_metadata_sha256':sha(directory/'scene_metadata.json')}
  for src,dst in [('source_layout.json','source_layout.json'),('scene_metadata.json','source_scene_metadata.json')]:
   target=out/dst
   if not target.exists():os.link(directory/src,target)
  (out/'scene.yml').write_text(yaml.safe_dump(scene,sort_keys=False))
  save(out/'layout.json',dict(source_episode='hard/'+ep,source_directory=str(directory),scene_sha256=sha(out/'scene.yml'),source_hashes={p.name:sha(p) for p in directory.iterdir() if p.is_file()},hardware_sha256=hardware_sha,layout_adapted=False))
  episodes.append(dict(source_episode='hard/'+ep,effective_input=str(out/'scene.yml'),side=scene['collection_plan']['side']))
 for rel in ['Room/Simple_Room_nolight/simple_room_nolight.usd','Background/brown_photostudio_02_4k.hdr','Robots/franka/Franka.usd','Robots/franka/panda.urdf']:
  add(SHARED/'base'/rel,'shared','environment_or_hardware')
 for p in (BASE/'Material/material_0564').rglob('*'):
  if p.is_file():add(p,'shared','ground_material')
 # Reuse the complete small task bundle to retain relative textures and catalogs.
 for rel in ['task_packages/T02_hanging_mug/assets/t02_usd_bundle','task_packages/T02_hanging_mug/assets/hard_cup_visual_repair','shared_runtime/assets/distractors/complete_t02','shared_runtime/assets/tablecloths']:
  for p in (PACKAGE/rel).rglob('*'):
   if p.is_file():add(p,'shared','task_bundle')
 for root in list(roots):
  if '/assets/releases/' in root:
   for p in Path(root).parent.rglob('*'):
    if p.is_file():add(p,'shared','release_asset_dependency')
 for item in roots.values():item.update(bytes=Path(item['path']).stat().st_size,sha256=sha(item['path']),method='existing_local_verified_reuse')
 report=dict(source_count=len(episodes),source_numbering='episode000..episode074',clean_policy='preserved_without_further_audit_per_user',elapsed_s=time.monotonic()-started,downloaded_asset_bytes=0,reused_unique_bytes=sum(x['bytes'] for x in roots.values()),files=list(roots.values()),missing=missing,directory_aliases_only=True)
 save(SHARED/'manifest.json',report);save(TASK/'reports/hard_input_index.json',episodes)
 if len(episodes)!=75 or missing:raise RuntimeError('Incomplete Hard preparation: '+str(missing))
 print(json.dumps({k:v for k,v in report.items() if k!='files'},ensure_ascii=False),flush=True)
if __name__=='__main__':main()
