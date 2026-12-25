import json,copy,hashlib,yaml,time
from pathlib import Path
R=Path(__file__).resolve().parent.parent
hardware=Path('/autodl-fs/data/kangning/franka_config/franka.yml');h=hashlib.sha256(hardware.read_bytes()).hexdigest()
assets=json.loads((R/'assets/shared/manifest.json').read_text());bindings={x['source']:str(R/'assets/shared'/x['runtime_path']) for x in assets['root_assets'] if x.get('runtime_path')}
rows=[]
for p in sorted((R/'source/x5/layouts').glob('*__layout.json')):
 split,source,_=p.name.split('__');res=p.with_name(f'{split}__{source}__result.json')
 if not res.is_file():continue
 layout=json.loads(p.read_text());result=json.loads(res.read_text());native=copy.deepcopy(layout)
 native.get('Geometry',{}).pop('camera_stand',None)
 color=result.get('visual_overrides',{}).get('color_rgb')
 if color is None:color=result.get('scene_profile',{}).get('table_color_rgb')
 if split=='clean' and color is None:raise RuntimeError('Missing actual source table color '+str(p))
 index=int(source.removeprefix('episode').lstrip('_'));case=f'{split}/{source}'
 input={'task':'ICL012_insert_tubes','case':case,'source_episode':source,'output_relpath':f'{split}/episode{index:03d}','source_path':str(p),'source_layout_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'source_result_sha256':hashlib.sha256(res.read_bytes()).hexdigest(),'source_layout':layout,'source_table_color_rgb':color,'runtime_layout':native,'hardware_authority':{'config_path':str(hardware),'config_sha256':h},'table_authority':'exact corresponding NAS source layout and measured visual overrides; user correction 2026-11-18','collection':{'fps':30,'dt_s':.004,'duration_limit_exclusive_s':40,'preferred_duration_s':30,'final_stability_s':2},'asset_bindings':bindings,'source_result_path':str(res),'source_task_visual_overrides':{k:copy.deepcopy(result[k]) for k in ['tube_colors','rack_geometry_override','environment_overrides','visual_overrides','scene_profile'] if k in result}}
 if split=='hard':
  hard=p.with_name(f'{split}__{source}__hard_scene.json')
  if not hard.exists():continue
  input['source_hard_scene']=json.loads(hard.read_text());input['source_hard_scene_sha256']=hashlib.sha256(hard.read_bytes()).hexdigest()
  runtime=copy.deepcopy(input['source_hard_scene'])
  for obj in runtime['distractors']:
   asset=obj['asset'];asset['resolved_path']=bindings[asset['resolved_path']]
   asset['local_dependencies']={dep:bindings[str(Path(asset['catalog_directory'])/dep)] for dep in asset.get('dependencies',{})}
  table=runtime['table']
  if table['kind'] in ('wood','pattern'):
   digest=runtime['applied_table']['texture_sha256'];input['runtime_table_texture']=str(R/'assets/shared/table_textures'/(digest+'.png'))
   assert Path(input['runtime_table_texture']).is_file()
  input['runtime_hard_scene']=runtime
 dst=R/'inputs/franka'/case;dst.mkdir(parents=True,exist_ok=True);(dst/'effective_scene.json').write_text(json.dumps(input,indent=2))
 rows.append({'case':case,'output_relpath':input['output_relpath'],'path':str(dst/'effective_scene.json'),'source_sha256':input['source_layout_sha256']})
(R/'inputs/franka/manifest.json').write_text(json.dumps({'records':rows,'hardware_sha256':h,'complete':len(rows)==150,'table_policy':'exact source per experiment'},indent=2))
print('INPUTS',len(rows))
