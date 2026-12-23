import json,time,hashlib
from pathlib import Path
T=Path(__file__).resolve().parents[1];rows=[];missing=[]
for inp in sorted((T/'inputs/franka').glob('*/*/effective_scene.json')):
 d=json.load(open(inp));rel=d['source_episode'];src=T/'source/x5'/rel;original=json.load(open(src/'runtime_layout.json'))
 d['effective_layout']['Table']=original['Table'];proof=src/'result.json'
 material=None
 if proof.exists():
  r=json.load(open(proof));material=dict(table_material_validation=r.get('table_material_validation'),visual_overrides=r.get('visual_overrides'),result_sha256=hashlib.sha256(proof.read_bytes()).hexdigest())
 else:missing.append(rel)
 hard=src/'hard_scene.json';hs=json.load(open(hard)) if hard.exists() else None
 d['table_authority']=dict(policy='exact_corresponding_source_experiment',source_runtime_layout=str(src/'runtime_layout.json'),geometry=original['Table'],material_evidence=material,hard_table=hs.get('table') if hs else None,user_override='2026-11-18: source table dimensions/position/orientation/material/color/texture override common table only; canonical hardware YAML unchanged')
 inp.write_text(json.dumps(d,indent=2));rows.append(dict(source=rel,table=original['Table'],material_evidence_present=material is not None))
p=T/'configs/collection_policy.json';policy=json.load(open(p));policy['table_policy']='exact_corresponding_source_experiment';p.write_text(json.dumps(policy,indent=2))
(T/'reports/source_table_contract.json').write_text(json.dumps(dict(time=time.time(),entries=rows,missing_material_provenance=missing,complete=not missing),indent=2));print('tables frozen',len(rows),'material records pending',len(missing))
p=T/'code/initialize_scene.py';s=p.read_text();s=s.replace("cfg.scene.Table.scale=common['table']['size_m'];cfg.scene.Table.default_pos=common['table']['center_m']","cfg.scene.Table.scale=layout['Table']['scale'];cfg.scene.Table.default_pos=layout['Table']['default_pos']")
s=s.replace("reset_official_environment(env,layout,0);install_gripper_name_fix", "source_result=json.load(open(source/'result.json'));source_color=source_result['table_material_validation']['color_rgb']\nreset_official_environment(env,layout,0,table_color=source_color);install_gripper_name_fix")
p.write_text(s)
