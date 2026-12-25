import json,pathlib,hashlib,time,shutil,os
B=pathlib.Path(__file__).resolve().parents[1];A=pathlib.Path('/autodl-fs/data/ouziyi/Assets');audit=pathlib.Path('/root/autodl-tmp/ljx-f/resource_audit_011_014');d=json.loads((audit/'full_layouts.json').read_text())['tasks']['ICL014_fasten_screws'];remote={r['rel']:r for r in json.loads((audit/'remote_hash_verification.json').read_text())['files']};start=time.monotonic();rows=[]
roots=[A/'Object/RoboDojo'/typ/cat/f'{int(idx):05d}' for typ,cat,idx in d['object_ids'] if cat!='camera_stand']+[A/'Room'/r for r in d['room_ids']]+[A/'Material'/r for r in d['material_ids']]
for p in roots:
 dst=B/'assets/shared/Assets'/p.relative_to(A);dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists():dst.symlink_to(p,target_is_directory=True)
 for f in sorted(p.rglob('*')):
  if not f.is_file():continue
  rel=str(f.relative_to(A));raw=f.read_bytes();sha=hashlib.sha256(raw).hexdigest();r=remote[rel];assert r['status']=='match' and r['remote_sha256']==sha
  rows.append({'source':'/nas/ouziyi/RoboDojo/.cache/robodojo_assets_repo/Assets/'+rel,'source_sha256':sha,'bytes':len(raw),'local':str(f),'task_asset':str(B/'assets/shared/Assets'/rel),'method':'reuse_hash_matched_local','evidence':str(audit/'remote_hash_verification.json')})
p=A/'Background/brown_photostudio_02_4k.hdr';raw=p.read_bytes();r=remote[str(p.relative_to(A))];assert hashlib.sha256(raw).hexdigest()==r['remote_sha256'];dst=B/'assets/shared/Assets/Background';dst.parent.mkdir(parents=True,exist_ok=True)
if not dst.exists():dst.symlink_to(p.parent,target_is_directory=True)
rows.append({'source':'/nas/ouziyi/RoboDojo/.cache/robodojo_assets_repo/Assets/Background/'+p.name,'local':str(p),'task_asset':str(dst/p.name),'source_sha256':r['remote_sha256'],'bytes':len(raw),'method':'reuse_hash_matched_local'})
for n,p in [('Franka','/autodl-fs/data/kangning/franka_config/robot_assets'),('Robots','/autodl-fs/data/ouziyi/Assets/Robots')]:
 dst=B/'assets/shared'/n
 if not dst.exists():dst.symlink_to(p,target_is_directory=True)
for src,name in [('/root/ICL061_25504采集配置.md','采集配置依据.md'),('/autodl-fs/data/kangning/franka_config/franka.yml','franka.yml'),('/root/流程_ICL014.txt','流程_ICL014.txt')]:shutil.copyfile(src,B/'configs'/name)
out={'status':'base_assets_verified','files':rows,'unique_content_bytes':sum({r['source_sha256']:r['bytes'] for r in rows}.values()),'elapsed_s':time.monotonic()-start,'downloaded_bytes':0,'scope':'task base models, room, materials, HDR; hard overrides/distractors pending'};(B/'assets/shared/base_manifest.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k!='files'})
