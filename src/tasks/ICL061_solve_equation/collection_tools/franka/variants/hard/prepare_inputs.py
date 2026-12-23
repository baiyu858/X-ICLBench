from pathlib import Path
import json,hashlib,time
B=Path(__file__).resolve().parents[1]
cfg=Path('/autodl-fs/data/kangning/franka_config/franka.yml');config_hash=hashlib.sha256(cfg.read_bytes()).hexdigest()
old=json.loads(Path('/root/autodl-fs/kangning/icl061_solve_equation_x5_20261113/plan/plan.json').read_text());plan=[];mapping=[]
for i in range(27):
 source=B/'source/x5/hard'/f'episode{i:03d}';d=json.loads((source/'layout_source.json').read_text());h=json.loads((source/'hard_scene.json').read_text());manifest=json.loads((source/'dataset_manifest.json').read_text())
 for n in ['layout.json','hard_scene.json','hard_scene_overrides.usda','table_texture.png','layout_source.json']:
  expected=manifest['files'].get(n,{}).get('sha256')
  if expected:assert hashlib.sha256((source/n).read_bytes()).hexdigest()==expected,(i,n)
 if h['table']['kind']=='pattern':assert hashlib.sha256((source/'table_texture.png').read_bytes()).hexdigest()==h['applied_table']['texture_sha256']
 row=dict(old[i]);row.update(split='hard',episode_id=i,episode_name=f'ICL061_hard_episode{i:03d}',layout=str(source/'layout.json'),layout_sha256=hashlib.sha256((source/'layout.json').read_bytes()).hexdigest(),source_layout=f'/nas/ouziyi/datasets/sim/ICL061_solve_equation/hard/episode{i:03d}/layout.json',franka_config_sha256=config_hash,source_hard_scene=str(source/'hard_scene.json'),output_relpath=f'hard/episode{i:03d}',source_episode=f'hard/episode{i:03d}',equation=d['equation'],time_scale=1.6)
 row.update(missing_mat=d['solution']['missing_mat'],missing_list=d['solution']['candidate_labels'],selected_label=d['solution']['candidate_labels'][0])
 row.update(source_sha256=row['layout_sha256'],source_variant='x5_sim_hard_exact',table=h['table'],lighting=h['lighting'],clutter=h['distractors'],clutter_count=len(h['distractors']),sim_seed=0,hard_scene_seed=h['seed'])
 row['hard_scene_sha256']=hashlib.sha256((source/'hard_scene.json').read_bytes()).hexdigest()
 row['hard_overrides_sha256']=hashlib.sha256((source/'hard_scene_overrides.usda').read_bytes()).hexdigest()
 inp=B/'inputs/franka/hard'/f'episode{i:03d}';inp.mkdir(parents=True,exist_ok=True);(inp/'input.json').write_text(json.dumps(row,indent=2));plan.append(row);mapping.append(dict(source_episode=row['source_episode'],delivery_relative=row['output_relpath'],source_layout_sha256=row['layout_sha256'],equation=row['equation']))
(B/'inputs/plan.json').write_text(json.dumps(plan,indent=2));(B/'inputs/hard_source_output_mapping.json').write_text(json.dumps(mapping,indent=2))
base=json.loads((B/'assets/shared/base_manifest.json').read_text())
for p in Path('/root/autodl-fs/ouziyi/Assets/Material/material_0122').rglob('*'):
 if p.is_file():base['files'][str(p.resolve())]=dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size,method='reused_existing_local')
base['unique_bytes']=sum({r['sha256']:r['bytes'] for r in base['files'].values()}.values());(B/'assets/shared/base_manifest.json').write_text(json.dumps(base,indent=2))
print('PREPARED_ACTUAL_HARD_INPUTS',len(plan),'base_bytes',base['unique_bytes'])
