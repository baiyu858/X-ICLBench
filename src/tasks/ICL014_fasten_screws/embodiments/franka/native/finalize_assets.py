from pathlib import Path
import json,hashlib,re,time
B=Path(__file__).resolve().parents[1];hard=json.loads((B/'reports/hard_assets_resolution.json').read_text());transfer=json.loads((B/'reports/exact_hard_transfer.json').read_text());remote={r['relative']:r for r in transfer['files']};rows=[]
for r in hard['files']:
 p=B/'assets/shared/hard_distractors'/r['relative'];assert p.is_file(),p;h=hashlib.sha256(p.read_bytes()).hexdigest();assert h==r['sha256'];r.update(task_asset=str(p),bytes=p.stat().st_size,status='verified_exact_content')
 if r['relative'] in remote:r['recovery_source']=remote[r['relative']]['source'];r['recovery_host']='t32-41325'
 rows.append(r)
base=json.loads((B/'assets/shared/base_manifest.json').read_text());unique={r['source_sha256']:r['bytes'] for r in base['files']};unique.update({r['sha256']:r['bytes'] for r in rows})
for ep in sorted((B/'source/x5/hard').iterdir()):
 if not ep.is_dir():continue
 scene=json.loads((ep/'hard_scene.json').read_text());text=(ep/'hard_scene_overrides.usda').read_text();mapped={}
 for item in scene['distractors']:
  a=item['asset'];p=B/'assets/shared/hard_distractors'/a['path'];mapped[a['resolved_path']]=str(p)
 for ref in re.findall(r'@([^@]+)@',text):
  if 'table_texture.png' in ref:mapped[ref]=str(ep/'table_texture.png')
  elif ref.endswith('brown_photostudio_02_4k.hdr'):mapped[ref]=str(B/'assets/shared/Assets/Background/brown_photostudio_02_4k.hdr')
  elif Path(ref).is_file():mapped[ref]=ref
 for old,new in mapped.items():text=text.replace('@'+old+'@','@'+new+'@')
 refs=re.findall(r'@([^@]+)@',text);unresolved=[r for r in refs if not Path(r).is_file()];assert not unresolved,(ep,unresolved)
 dst=B/'assets/shared/localized_overrides'/ep.name;dst.mkdir(parents=True,exist_ok=True);(dst/'hard_scene_overrides.usda').write_text(text);(dst/'path_mapping.json').write_text(json.dumps(mapped,indent=2))
manifest={'status':'all_required_asset_files_present_and_hashed','usd_dependency_audit_pending':True,'base_files':base['files'],'hard_files':rows,'unique_content_bytes':sum(unique.values()),'source_models':25,'hard_files_count':len(rows),'files_over_1_GiB_threshold':sum(unique.values())>2**30,'source_episode_count':150,'remote_asset_bytes_downloaded':transfer['total_bytes'],'remote_asset_transfer_s':transfer['seconds'],'data_disk_root':str(B),'nas_source_writes':False,'notes':['Missing generated hard versions in NAS source metadata were recovered from t32-41325 only after exact source catalogue hash matches.','Franka authority overrides original X5 robot, stand, cameras, table geometry; source task objects and hard appearance remain frozen.']}
(B/'assets/shared/manifest.json').write_text(json.dumps(manifest,indent=2));print('ASSETS_HASHED',sum(unique.values()),len(rows))
