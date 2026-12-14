import json,hashlib,yaml
from pathlib import Path
from pxr import UsdUtils
T=Path(__file__).resolve().parents[1];c=yaml.safe_load((T/'configs/franka.yml').read_text());out=[];files={}
for p in [c['robot']['usd_path'],c['camera_stand']['usd'],c['cameras']['wrist']['visual']['usd_path']]:
 layers,assets,unresolved=UsdUtils.ComputeAllDependencies(p)
 paths=[str(x.realPath) for x in layers]+list(assets)
 for f in paths:
  q=Path(f)
  if q.is_file():files[f]={'path':str(q.resolve()),'bytes':q.stat().st_size,'sha256':hashlib.sha256(q.read_bytes()).hexdigest()}
 out.append({'root':p,'layers':len(layers),'dependencies':list(assets),'unresolved':list(unresolved)})
report={'roots':out,'verified_local_files':list(files.values()),'bytes':sum(x['bytes'] for x in files.values()),'reuse':'canonical local hardware read-only; no network download'}
(T/'reports/hardware_dependencies.json').write_text(json.dumps(report,indent=2));print(json.dumps({'roots':out,'bytes':report['bytes']},indent=2))
