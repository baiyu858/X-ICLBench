import json,pathlib,hashlib,os,shutil,time,collections
T=pathlib.Path(__file__).resolve().parents[1];A=pathlib.Path('/autodl-fs/data/ouziyi/Assets');AUD=pathlib.Path('/root/autodl-tmp/ljx-f/resource_audit_011_014');B=T/'assets/shared';start=time.monotonic()
old=pathlib.Path('/root/autodl-tmp/ljx-f/fs_mirror/official/ICL053_put_object_cabinet/assets/shared');m=json.loads((old/'manifest.json').read_text());bysha={r['source_sha256']:old/r['raw_blob'] for r in m['source_files']}
verify={r['rel']:r for r in json.loads((AUD/'remote_hash_verification.json').read_text())['files']}
files=json.loads((AUD/'local_measurement.json').read_text())['files'];rows=[]
for r in files:
 p=pathlib.Path(r['path']);rel=p.relative_to(A)
 if not(str(rel).startswith(('Room/Simple_Room_nolight/','Material/material_0122/','Material/material_0564/','Object/RoboDojo/Rigid/charger/00000/','Object/RoboDojo/Rigid/socket/00000/')) or str(rel)=='Background/brown_photostudio_02_4k.hdr'):continue
 v=verify[str(rel)];assert v['status']=='match' and v['expected']==r['sha256']
 src=bysha.get(r['sha256'],p);data=src.read_bytes();assert len(data)==r['bytes'] and hashlib.sha256(data).hexdigest()==r['sha256'],src
 dest=B/'Assets'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
 if dest.exists():assert hashlib.sha256(dest.read_bytes()).hexdigest()==r['sha256'];method='existing'
 else:
  try:os.link(src,dest);method='hardlink_existing_verified'
  except OSError:shutil.copyfile(src,dest);method='copy_existing_verified'
 rows.append({**r,'local':str(dest),'method':method,'verification':'local SHA256 matched existing NAS source SHA256 audit','unique_inode':list((dest.stat().st_dev,dest.stat().st_ino))})
report={'base_assets_complete':True,'full_task_assets_complete':False,'files':rows,'logical_bytes':sum(r['bytes'] for r in rows),'new_copied_bytes':sum(r['bytes'] for r in rows if r['method']=='copy_existing_verified'),'elapsed_s':time.monotonic()-start,'network_asset_download_bytes':0,'pending':'hard USD and clutter source qualification; hardware runtime closure'}
(T/'reports/base_assets.json').write_text(json.dumps(report,indent=2));print({k:v for k,v in report.items() if k!='files'})
