import json,hashlib,os,time
from pathlib import Path
T=Path(__file__).resolve().parents[1]
for name,key in [('source_inventory.json','complete_for_confirmed_scope'),('hard_asset_audit.json','complete'),('dependency_closure.json','complete'),('table_assets.json','complete'),('source_table_contract.json','complete')]:assert json.load(open(T/'reports'/name))[key] is True,name
assetfiles=[]
for p in sorted((T/'source/x5').glob('*/*/*')):
 if p.is_file() and (p.suffix in ['.usd','.usda','.usdc','.usdz'] or p.name=='table_texture.png'):
  h=hashlib.sha256(p.read_bytes()).hexdigest();dest=T/'assets/shared/episode_assets'/h[:2]/(h+p.suffix);dest.parent.mkdir(parents=True,exist_ok=True)
  if not dest.exists():os.link(p,dest)
  assert hashlib.sha256(dest.read_bytes()).hexdigest()==h
  assetfiles.append(dict(source_record=str(p),shared_path=str(dest),sha256=h,bytes=p.stat().st_size,device=p.stat().st_dev,inode=p.stat().st_ino))
base=json.load(open(T/'reports/base_asset_migration.json'));hard=json.load(open(T/'reports/hard_asset_audit.json'));records=base['files']+hard['resolved'];unique={}
for r in records:
 p=Path(r['destination']);h=hashlib.sha256(p.read_bytes()).hexdigest();assert h==r['sha256'];unique[h]=p.stat().st_size
for r in assetfiles:unique[r['sha256']]=r['bytes']
hardware=[]
for root in [Path('/autodl-fs/data/kangning/franka_config/robot_assets'),Path('/autodl-fs/data/kangning/franka_config/assets/d435_robotwin'),Path('/autodl-fs/data/kangning/icl061_test/Robots/franka')]:
 for p in root.rglob('*'):
  if p.is_file() and not p.is_symlink():
   h=hashlib.sha256(p.read_bytes()).hexdigest();unique[h]=p.stat().st_size;hardware.append(dict(path=str(p),sha256=h,bytes=p.stat().st_size,reused_in_place=True))
report=dict(time=time.time(),task=T.name,complete=True,scope={'clean':75,'hard':24,'total':99},episode_asset_files=assetfiles,hardware_readonly_reuse=hardware,content_deduplicated_bytes_including_hardware=sum(unique.values()),distinct_contents=len(unique),network_retransfer_for_matching_local_assets=False,missing_assets=[],eraser_original_bytes_restored=json.load(open(T/'reports/eraser_exact_recovery.json'))['exact_bytes_recovered'],source_table_policy='exact source per experiment; user correction overrides common table',real_asset_roots=[str((T/'assets/shared/Assets').resolve()),str((T/'assets/shared/hard').resolve()),str((T/'assets/shared/episode_assets').resolve())],not_yet_qualified='Franka physical motion, actual camera/render/table readback and synchronized sample acceptance')
(T/'reports/asset_completion.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ['episode_asset_files','hardware_readonly_reuse']},indent=2))
(T/'docs/verified_preparation_notes.md').write_text('''# Verified preparation notes\n\nUser confirmed the actual scope: 75 clean and 24 hard sources, preserving original episode names. User subsequently required the table to match each source experiment exactly; effective inputs retain source table geometry and the corresponding actual material evidence, with canonical hardware snapshots unchanged.\n\nThe source eraser wrapper was absent at the recorded NAS paths. Its upstream mesh matched source SHA e67ab9025fe8a7540afb58fc9ad7cf0fc5a0695e4909b7d554bffec1565199eb. Reapplying the recorded historical conversion in an isolated task directory reproduced the exact required SHA d197970ad21e65263e40870cbf8f35cc58240234fb2fc5c158782fb9bff8f35b. No replacement geometry was admitted.\n\nApproved read-only SFTP with transparent SSH compression and bounded batches finished the remaining 174 USD/JSON downloads (25,322,512 uncompressed bytes) in 404.85 s, reusing completed files. This is an end-to-end observation, not an on-wire compression or isolated throughput benchmark.\n\nThe data disk came close to runtime admission limits. Only this task's already verified immutable asset groups were tiered to its FS shared_readonly directory; 418,108,652 unique bytes were estimated releasable from link counts, while concurrent-system measured free-space increase was 387,375,104 bytes. Assets sharing other hard links were not counted as uniquely released. Runtime and media remain on the data disk.\n\nPhysical sample success and rendering have not been established by CPU preparation. One resident and one active scene are required; no other task process was interrupted.\n''')
