"""Freeze current NAS source numbering, per-video limits and verified local assets."""
import copy,gzip,hashlib,json,time
from pathlib import Path
T=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False))
def main():
 audit=json.loads(gzip.decompress((T/'reports/current_nas_audit.json.gz').read_bytes()))
 assert not audit['tops']['franka']['exists'],'Reconcile existing delivery before collection'
 original=json.loads((T/'reports/original_asset_migration.json').read_text());hard=json.loads((T/'reports/hard_asset_migration.json').read_text());assert original['verified'] and hard['verified']
 assets={r['sha256']:r for r in original['records']};rows=[];mapping=[];durations=[];verification=[]
 model_keys=['label','kind','category','index','usd','sha256','low_m','high_m','extents_m','support_vertices_m','mass_kg','role','wall_parts','inner_xy_m','floor_z_m','rim_z_m','position_m','quaternion_wxyz']
 for split,fn,mf in [('clean','DATASET_MANIFEST.json','SHA256_MANIFEST.json'),('hard','HARD_DATASET_MANIFEST.json','HARD_SHA256_MANIFEST.json')]:
  manifest=json.loads((T/'source/x5'/fn).read_text());expected={r['path']:r for r in json.loads((T/'source/x5'/mf).read_text())['files']}
  index=manifest['episodes_index'];assert len(index)==75 and len({r['path'] for r in index})==75
  listing={r['name'] for r in audit['tops']['x5']['splits'][split] if r['directory']};assert listing=={r['episode'] for r in index}
  for item in index:
   name=item['episode'];source=next(x for x in audit['rows'] if x['kind']=='x5' and x['split']==split and x['name']==name)
   assert not source.get('error'),source
   metadata=source['metadata'];local=T/'source/x5'/split/name
   checks={}
   for filename,record in metadata.items():
    rel=split+'/'+name+'/'+filename
    if rel in expected:assert record['sha256']==expected[rel]['sha256'],rel
    assert sha(local/filename)==record['sha256'];checks[filename]=record['sha256']
   layout=json.loads((local/'source_layout.json').read_text());model_manifest=json.loads((local/'layout_manifest.json').read_text());assert model_manifest['seed']==item['seed']
   runtime={};asset_hashes={}
   for obj in model_manifest['objects']:
    rec=assets[obj['sha256']];assert sha(Path(rec['runtime_path']))==obj['sha256'];runtime[obj['label']]=rec['runtime_path'];asset_hashes[obj['label']]=obj['sha256']
   concise={k:copy.deepcopy(v) for k,v in model_manifest.items() if k in ['task_id','profile','seed','layout_version','layout_style','instruction','slots_local_xy','asset_profile','box_yaw_rad','environment','settled_initial_state']}
   concise['objects']=[{k:copy.deepcopy(obj[k]) for k in model_keys if k in obj} for obj in model_manifest['objects']]
   d=source['duration'];row=dict(case_id=len(rows),task='ICL028_pack_objects_into_box',split=split,source_name=name,source_episode=source['path'],source_relative=split+'/'+name,delivery_episode=name,delivery_nas='/nas/ouziyi/datasets/sim_franka/ICL028_pack_objects_into_box/'+split+'/'+name,seed=item['seed'],source_version=item['task_source_fingerprint'],source_files_sha256=checks,source_head_video=d['path'],source_duration_s=d['measured_duration_s'],duration_limit_s=d['max_franka_duration_s'],source_profile=str(local/'scene_profile.json'),layout=layout,manifest=concise,assets=runtime,asset_sha256=asset_hashes,status='missing')
   if split=='hard':row['hard_scene']=json.loads((local/'hard_scene.json').read_text())
   # Full support geometry stays once in the immutable raw manifest. Runtime
   # loads the selected source on demand; do not duplicate it 150 times.
   row['manifest_path']=str(local/'layout_manifest.json');row.pop('manifest')
   input_path=T/'inputs/franka'/split/name;save(input_path/'effective_scene.json',row)
   rows.append(row);mapping.append({k:row[k] for k in ['case_id','split','source_name','source_episode','source_relative','delivery_episode','delivery_nas','seed','source_version','status']})
   durations.append(dict(source_episode=row['source_episode'],source_relative=row['source_relative'],**d));verification.append(dict(source=row['source_relative'],verified=checks,layout_regenerated=False))
 save(T/'plan.json',dict(task='ICL028_pack_objects_into_box',native_task='stack_blocks',native_loader_role='shared scene defaults only; explicit ICL028 source_task and saved five-block layout replace public task behavior',franka_config_sha256=sha(T/'configs/franka.yml'),rows=rows))
 save(T/'reports/source_output_mapping.json',dict(rows=mapping,count=len(mapping),clean=75,hard=75,existing_reused=0))
 save(T/'reports/source_video_durations.json',durations);save(T/'reports/source_metadata_hash_verification.json',verification)
 save(T/'reports/current_existing_delivery_audit.json',dict(rows=[{k:r[k] for k in ['source_episode','source_name','status','duration_limit_s']} for r in rows],clean=0,hard=0,refreshed_unix=audit['utc']))
 save(T/'inputs/manifest.json',dict(count=150,assets_verified=True,source_listing_refreshed=True,source_layouts_regenerated=False,franka_config_sha256=sha(T/'configs/franka.yml')))
 print(json.dumps(dict(rows=len(rows),clean=75,hard=75,sample=rows[0]['source_episode'],source_duration_s=rows[0]['source_duration_s'],limit_s=rows[0]['duration_limit_s'])),flush=True)
if __name__=='__main__':main()
