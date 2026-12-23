import json,hashlib,copy,sys,os,time
from pathlib import Path
import yaml
T=Path(__file__).resolve().parents[1];aud=Path('/root/autodl-tmp/ljx-f/resource_audit_011_014/full_layouts.json')
d=json.loads(aud.read_text())['tasks'][T.name];canonical=Path('/autodl-fs/data/kangning/franka_config/franka.yml');raw=canonical.read_bytes();common=yaml.safe_load(raw);hh=hashlib.sha256(raw).hexdigest();(T/'configs/franka.yml').write_bytes(raw)
plan=[];missing=[];count={}
for split in ['clean','hard']:
 listing=T/'source/x5'/f'{split}_listing.json';names=[r['name'] for r in json.loads(listing.read_text())['entries'] if r.get('directory') and r['name'].startswith('episode')]
 count[split]=len(names)
 for index,name in enumerate(names):
  ep=split+'/'+name;source=T/'source/x5'/ep/'source_layout.json';origin='current_NAS_helper_read'
  if source.exists():original=source.read_bytes()
  else:
   layout=d['layouts'].get(ep+'/source_layout.json')
   if layout is None:missing.append(ep);continue
   original=(json.dumps(layout,indent=2)+'\n').encode();origin='existing_audit_reconstruction_pending_current_NAS_SHA_confirmation'
  layout=json.loads(original);effective=copy.deepcopy(layout);effective['Geometry'].pop('camera_stand',None)
  # Latest user correction: preserve the complete source Table record.
  bindings={}
  for kind in ['Rigid','Geometry']:
   for category,items in effective.get(kind,{}).items():
    for o in items:
     p=T/'assets/shared/Assets/Object/RoboDojo'/kind/category/f'{int(o["category_idx"]):05d}'/'object.usdz'
     if not p.exists():missing.append({'episode':ep,'asset':str(p)})
     bindings[o['label']]={'original_asset':f'{kind}/{category}/{int(o["category_idx"]):05d}/object.usdz','runtime_path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None}
  folder=T/'inputs/franka'/ep;folder.mkdir(parents=True,exist_ok=True)
  row={'task':T.name,'source_episode':ep,'source_path':'/nas/ouziyi/datasets/sim/'+T.name+'/'+ep,'source_layout_sha256':hashlib.sha256(original).hexdigest(),'source_verification':origin,'source_layout':json.loads(original),'effective_layout':effective,'hardware_config_path':str(canonical),'hardware_config_sha256':hh,'hardware_overrides':common,'asset_bindings':bindings,'hard_scene_file':str(source.parent/'hard_scene.json') if split=='hard' else None,'output_relpath':f'{split}/episode{index:03d}','status':'prepared_input; scene_and_physical_task_qualification_pending'}
  row['table_authority']='exact source experiment; latest user correction'
  source_result=source.parent/'result.json'
  if source_result.exists():
   result=json.loads(source_result.read_text());row['source_table_visual_overrides']=result.get('visual_overrides',{});row['source_environment_overrides']=result.get('environment_overrides',{})
  (folder/'effective_scene.json').write_text(json.dumps(row,indent=2));plan.append({k:row[k] for k in ['source_episode','source_path','source_layout_sha256','source_verification','output_relpath']})
report={'task':T.name,'counts':count,'expected':{'clean':75,'hard':74},'hardware_config_sha256':hh,'manifest':plan,'missing':missing,'created_unix':time.time(),'physical_validation_passed':False,'full_assets_complete':False}
(T/'reports/input_manifest.json').write_text(json.dumps(report,indent=2));print({'counts':count,'records':len(plan),'unavailable':len(missing),'fresh_source_layouts':sum(x['source_verification']=='current_NAS_helper_read' for x in plan)})
