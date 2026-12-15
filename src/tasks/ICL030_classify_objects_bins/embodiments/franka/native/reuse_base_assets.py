import json,hashlib,time,shutil,os
from pathlib import Path
B=Path(__file__).resolve().parents[1];D=B/'assets/shared/Assets';A=Path('/autodl-fs/data/ouziyi/Assets');audit=Path('/root/autodl-tmp/ljx-f/resource_audit_011_014/remote_hash_verification.json');known=json.loads(audit.read_text())['files'];rows=[];start=time.monotonic()
roots=['Room/Simple_Room_nolight','Material/material_0122','Material/material_0564'];hdr='Background/brown_photostudio_02_4k.hdr'
for rel in roots:
 target=D/rel;target.parent.mkdir(parents=True,exist_ok=True)
 if not target.exists():target.symlink_to(A/rel,target_is_directory=True)
p=D/'Background';p.mkdir(exist_ok=True)
if not (p/Path(hdr).name).exists():os.link('/root/autodl-tmp/ljx-f/fs_mirror/official/ICL053_put_object_cabinet/assets/shared/'+hdr,p/Path(hdr).name) if Path('/root/autodl-tmp/ljx-f/fs_mirror/official/ICL053_put_object_cabinet/assets/shared/'+hdr).exists() else shutil.copy2(A/hdr,p/Path(hdr).name)
for r in known:
 rel=r['rel']
 if not (rel==hdr or any(rel.startswith(x+'/') for x in roots)):continue
 p=D/rel;h=hashlib.sha256(p.read_bytes()).hexdigest();assert r['status']=='match' and h==r['remote_sha256'],rel
 rows.append({'remote':'/nas/ouziyi/RoboDojo/.cache/robodojo_assets_repo/Assets/'+rel,'local':str(p),'realpath':str(p.resolve()),'sha256':h,'bytes':p.stat().st_size,'method':'reuse_existing_hash_verified_asset','previous_remote_hash_evidence':str(audit)})
for src,n in [('/autodl-fs/data/kangning/franka_config/franka.yml','franka.yml'),('/autodl-fs/data/kangning/franka_config/collection_profile.yml','collection_profile.yml')]:shutil.copy2(src,B/'configs'/n)
for src,n in [('/autodl-fs/data/kangning/franka_config/robot_assets','Franka'),('/autodl-fs/data/kangning/icl061_test/robodojo_repo/Assets/Robots','Robots')]:
 p=B/'assets/shared'/n
 if not p.exists():p.symlink_to(src,target_is_directory=True)
report={'status':'base_environment_verified','network_asset_bytes':0,'elapsed_s':time.monotonic()-start,'unique_bytes':sum({r['sha256']:r['bytes'] for r in rows}.values()),'files':rows}
(B/'reports/base_asset_migration.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='files'})
