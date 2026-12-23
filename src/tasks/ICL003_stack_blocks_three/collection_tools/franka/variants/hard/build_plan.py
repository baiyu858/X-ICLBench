import json,hashlib,copy,time
from pathlib import Path
T=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 p=T/'reports/source_output_mapping.json'
 if p.exists():mapping=json.loads(p.read_text())
 else:
  r=json.loads((T/'source/existing_franka/clean/episode_000/result.json').read_text());name=Path(r['collection_plan']['source_layout']).parent.name
  m=next(x for x in json.loads((T/'reports/measured_video_durations.json').read_text()) if x['kind']=='sim' and x['split']=='clean' and x['source_name']==name)
  mapping=[dict(split='clean',source_name=name,source_episode='/nas/ouziyi/datasets/sim/ICL003_stack_blocks_three/clean/'+name,delivery_episode='episode_000',episode_id=0,case_id=0,source_head_video=m['path'],source_duration_s=m['video_media_duration_s'],duration_limit_s=m['video_media_duration_s']+4,layout=json.loads((T/'source/x5/clean'/name/'layout.json').read_text()))]
 rows=[];assets={}
 for row in mapping:
  if row.get('status')!='missing':continue
  row=copy.deepcopy(row);specs=[(kind,o) for kind in ['Rigid','Geometry'] for g in row['layout'].get(kind,{}).values() for o in g if o['label']!='camera_stand'];row['assets']={};row['asset_sha256']={}
  for kind,o in specs:
   d=T/'assets/shared/runtime_base/Object/RoboDojo'/kind/o['category']/f'{o["category_idx"]:05d}';p=d/'object.usd'
   if not p.exists():p=d/'object.usdz'
   assert p.is_file(),p
   row['assets'][o['label']]=str(p.resolve());row['asset_sha256'][o['label']]=sha(p);assets[str(p.resolve())]=dict(bytes=p.stat().st_size,sha256=sha(p))
  row['scene_metadata']={};row['source_files_sha256']={p.name:sha(p) for p in (T/'source/x5'/row['split']/row['source_name']).iterdir() if p.is_file() and p.name!='listing.json'}
  if row['split']=='hard':
   result=json.loads((T/'source/x5/hard'/row['source_name']/'result.json').read_text());row['hard_scene']=result['hard_scene'];row['reference_scene']=result['source_layout_used'];row['reference_scene_sha256']=result['layout_provenance']['source_scene_sha256']
   assert Path(row['reference_scene']).is_file() and sha(row['reference_scene'])==row['reference_scene_sha256']
  rows.append(row);dest=T/'inputs/franka'/row['split']/row['delivery_episode'];dest.mkdir(parents=True,exist_ok=True)
  (dest/'input_record.json').write_text(json.dumps(row,indent=2));effective=copy.deepcopy(row['layout']);effective.get('Geometry',{}).pop('camera_stand',None)
  (dest/'effective_scene.json').write_text(json.dumps(dict(source_episode=row['source_episode'],source_sha256=row['source_files_sha256'],effective_layout=effective,assets=row['assets'],source_duration_s=row['source_duration_s'],duration_limit_s=row['duration_limit_s'],hardware_config=str(T/'configs/franka.yml')),indent=2))
 plan=dict(task='ICL003_stack_blocks_three',native_task='stack_blocks',rows=rows,franka_config_sha256=sha(T/'configs/franka.yml'),created_unix=time.time(),duration_policy='per-source measured media duration +4 seconds, full physical run')
 # Shared loader uses the authoritative hash prefix.
 import sys
 sys.path.insert(0,'/autodl-fs/data/kangning')
 from franka_config import load_task_bundle
 plan['franka_config_sha256']=load_task_bundle(config_path=T/'configs/franka.yml')['common']['_sha256']
 plan['selection_policy']='reuse_all_existing_nas_outputs_missing_only_v2'
 q=T/'plan.tmp';q.write_text(json.dumps(plan,indent=2));q.replace(T/'plan.json');(T/'assets/shared/manifest.json').write_text(json.dumps(dict(files=assets,unique_bytes=sum(x['bytes'] for x in assets.values()),downloaded_bytes=0,note='Validated existing immutable assets; directory-level links only.'),indent=2));print(json.dumps(dict(rows=len(rows),task_asset_bytes=sum(x['bytes'] for x in assets.values()))))
if __name__=='__main__':main()
