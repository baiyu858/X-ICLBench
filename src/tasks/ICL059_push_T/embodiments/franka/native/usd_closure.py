import json,time,hashlib,os
from pathlib import Path
from pxr import UsdUtils,Sdf
T=Path(__file__).resolve().parents[1];a=json.loads((T/'reports/asset_reuse_audit.json').read_text());roots={x['local_path'] for x in a['files'] if Path(x['local_path']).suffix in ['.usd','.usda','.usdc','.usdz']}
roots.update(['/autodl-fs/data/kangning/franka_config/robot_assets/franka/Franka.usd','/autodl-fs/data/kangning/franka_config/robot_assets/camera_stand/object.usd','/autodl-fs/data/kangning/franka_config/assets/d435_robotwin/robotwin_d435_with_mount.usdc','/autodl-fs/data/kangning/icl059_franka_nas_exact150_20261116/Assets/Room/Simple_Room_nolight/simple_room_nolight.usd'])
rows=[];files={}
for root in sorted(roots):
 p=Path(root)
 if not p.exists():rows.append(dict(root=root,error='root_missing'));continue
 layers,assets,unresolved=UsdUtils.ComputeAllDependencies(Sdf.AssetPath(root));rows.append(dict(root=root,layers=[l.identifier for l in layers],assets=assets,unresolved=unresolved))
 for q in [Path(l.realPath) for l in layers if l.realPath]+[Path(a) for a in assets if not '://' in a]:
  if q.is_file():
   st=q.stat();files[st.st_dev,st.st_ino]=dict(path=str(q),bytes=st.st_size)
 (T/'reports/usd_dependency_progress.json').write_text(json.dumps(dict(completed=len(rows),total=len(roots),latest=root),indent=2))
(T/'reports/usd_dependency_closure.json').write_text(json.dumps(dict(time=time.time(),roots=rows,unique_files=list(files.values()),unique_bytes=sum(f['bytes'] for f in files.values())),indent=2));print(json.dumps(dict(roots=len(rows),files=len(files),bytes=sum(f['bytes'] for f in files.values()),unresolved=[dict(root=r['root'],unresolved=r.get('unresolved'),error=r.get('error')) for r in rows if r.get('unresolved') or r.get('error')])),flush=True)
