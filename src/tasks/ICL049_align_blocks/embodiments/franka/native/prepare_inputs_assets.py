from pathlib import Path
import hashlib,json,time,copy,shutil,os
T=Path(__file__).resolve().parents[1];start=time.monotonic()
base=Path('/autodl-fs/data/ouziyi/workspace/robodojo/shared_runtime/assets/distractors/unified')
assets={};remote_map={};errors=[];rows=[]
def bind(remote,local,expected=None):
 local=Path(local)
 if remote in remote_map:return remote_map[remote]
 if not local.is_file():errors.append({'remote':remote,'local':str(local),'error':'local_missing'});return str(local)
 key=str(local.resolve());v=assets.get(key)
 if v is None:
  h=hashlib.sha256(local.read_bytes()).hexdigest();v={'sha256':h,'bytes':local.stat().st_size,'local':key,'remote_paths':[]};assets[key]=v
 if expected and v['sha256']!=expected:errors.append({'remote':remote,'local':str(local),'error':'sha_mismatch','expected':expected,'actual':v['sha256']})
 v['remote_paths'].append(remote);remote_map[remote]=str(local);return str(local)
oldplan=json.loads((T/'plan.json').read_text());sample=oldplan['rows'][0]
for split in ['clean','hard']:
 for ep in sorted((T/'source/x5'/split).iterdir()):
  layout=json.loads((ep/'layout.json').read_text());result=json.loads((ep/'result.json').read_text());idx=int(ep.name.split('_')[-1]) if '_' in ep.name else int(ep.name.replace('episode',''))
  assert result.get('success') is True,(split,ep.name)
  row={'split':split,'source_episode':'/nas/ouziyi/datasets/sim/ICL049_align_blocks/'+split+'/'+ep.name,'source_name':ep.name,'episode_id':idx,'case_id':len(rows),'layout':layout,'source_success':True,'source_result':{k:result[k] for k in ['derived_tool_asset','tool_push_distance_m','initial_objects'] if k in result},'source_files_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ep.iterdir() if p.is_file()},'scene_metadata':{},'assets':copy.deepcopy(sample['assets']),'asset_sha256':copy.deepcopy(sample['asset_sha256'])}
  if split=='hard':
   hard=json.loads((ep/'hard_scene.json').read_text());row['hard_scene_original_sha256']=hashlib.sha256((ep/'hard_scene.json').read_bytes()).hexdigest()
   for item in hard.get('distractors',[]):
    a=item['asset'];remote=a['resolved_path'];a['source_resolved_path']=remote;a['resolved_path']=bind(remote,base/a['path'],a.get('sha256'));a['catalog_directory']=str(base)
    for rel,sha in a.get('dependencies',{}).items():bind(str(Path(remote).parents[2]/rel) if False else str(Path(item['asset'].get('source_resolved_path')).parents[2])+'/'+rel,base/rel,sha)
   row['hard_scene']=hard
  rows.append(row)
  dest=T/'inputs/franka'/split/ep.name;dest.mkdir(parents=True,exist_ok=True)
  effective=copy.deepcopy(layout);effective.get('Geometry',{}).pop('camera_stand',None)
  data={'source_episode':row['source_episode'],'source_sha256':row['source_files_sha256'],'original_layout':str(ep/'layout.json'),'effective_layout':effective,'assets':row['assets'],'hardware_config':str(T/'configs/franka.yml'),'semantic_policy':'preserve X5 task objects/layout/table/appearance; specified Franka and camera hardware','duration_limit_s_exclusive':24}
  (dest/'effective_scene.json').write_text(json.dumps(data,indent=2));(dest/'input_record.json').write_text(json.dumps(row,indent=2))
oldplan['rows']=rows;(T/'plan.json').write_text(json.dumps(oldplan,indent=2))
p=T/'assets/shared/hard_clutter'
if not p.exists():p.symlink_to(base,target_is_directory=True)
shutil.copy2('/autodl-fs/data/kangning/franka_config/resources.json',T/'configs/resources.json')
summary={'elapsed_s':time.monotonic()-start,'source_counts':{s:sum(r['split']==s for r in rows) for s in ['clean','hard']},'unique_hard_asset_files':len(assets),'unique_hard_asset_bytes':sum(a['bytes'] for a in assets.values()),'downloaded_asset_bytes':0,'remote_map':remote_map,'assets':assets,'errors':errors}
(T/'assets/shared/manifest.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k not in ['remote_map','assets']},indent=2));assert not errors
