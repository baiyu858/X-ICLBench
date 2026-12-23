import json,hashlib,time,os,shutil
from pathlib import Path
T=Path(__file__).resolve().parents[1];start=time.monotonic();audit=Path('/root/autodl-tmp/ljx-f/resource_audit_011_014');A=Path('/autodl-fs/data/ouziyi/Assets');D=T/'assets/shared/Assets';D.mkdir(parents=True,exist_ok=True)
remote={x['rel']:x for x in json.load(open(audit/'remote_hash_verification.json'))['files']}
local=json.load(open(audit/'local_measurement.json'))['files']
known={}
prior=Path('/root/autodl-tmp/ljx-f/fs_mirror/official/ICL053_put_object_cabinet/assets/shared')
manifest=json.load(open(prior/'manifest.json'))
for x in manifest['source_files']:
 for key in ['bundle_path','relative_path','output_path','local_path']:
  if key in x:
   p=prior/x[key]
   if p.is_file():known[x['source_sha256']]=p
# Also scan existing task-owned assets on the data disk, hashing regular files only.
for p in prior.rglob('*'):
 if p.is_file() and not p.is_symlink():
  h=hashlib.sha256(p.read_bytes()).hexdigest();known.setdefault(h,p)
rows=[];total=0;new=0
for x in local:
 p=Path(x['path']);rel=p.relative_to(A)
 if not (str(rel).startswith(('Room/Simple_Room_nolight/','Material/material_0122/','Material/material_0564/','Object/RoboDojo/Rigid/key/','Object/RoboDojo/Geometry/key_slot/')) or str(rel)=='Background/brown_photostudio_02_4k.hdr'):continue
 if rel not in [Path(k) for k in remote]:raise RuntimeError('No source hash '+str(rel))
 r=remote[str(rel)];assert r['status']=='match' and r['remote_sha256']==x['sha256']
 h=hashlib.sha256(p.read_bytes()).hexdigest();assert h==x['sha256']
 dest=D/rel;dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists():assert hashlib.sha256(dest.read_bytes()).hexdigest()==h;method='already_present'
 elif h in known and known[h].stat().st_dev==dest.parent.stat().st_dev:
  os.link(known[h],dest);method='hardlink_verified_data_disk'
 else:shutil.copyfile(p,dest);new+=x['bytes'];method='copy_verified_existing_local'
 known.setdefault(h,dest);rows.append(dict(source=str(p),destination=str(dest),sha256=h,bytes=x['bytes'],method=method,remote_sha256=r['remote_sha256']));total+=x['bytes']
report=dict(task=T.name,files=rows,logical_bytes=total,new_copied_bytes=new,network_asset_bytes=0,unique_content_bytes=sum(p.stat().st_size for p in {h:Path(x['destination']) for x in rows for h in [x['sha256']]}.values()),elapsed_s=time.monotonic()-start,scope='Verified base room/ground/table/HDR/key/key-slot. Hard clutter and episode mechanisms audited separately; not yet complete.')
(T/'reports/base_asset_migration.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='files'},indent=2))
