"""Resolve USD dependency graphs without starting a GPU simulator."""
import hashlib,json,time
from pathlib import Path
from pxr import UsdUtils,Ar
TASK=Path(__file__).resolve().parents[1];started=time.monotonic()
manifest=json.loads((TASK/'assets/shared/manifest.json').read_text());files={x['resolved']:x for x in manifest['files']};graphs=[];missing=[];builtins=set()
roots=[x for x in manifest['files'] if any(r in x['roles'] for r in ['mug0','cup_holder','clutter','environment_or_hardware']) and Path(x['path']).suffix.lower() in ['.usd','.usda','.usdc','.usdz']]
for item in roots:
 layers,assets,unresolved=UsdUtils.ComputeAllDependencies(item['path'])
 dependencies=[x.realPath for x in layers]+list(assets)
 graphs.append(dict(root=item['path'],layers=len(layers),assets=len(assets),unresolved=list(unresolved),episodes=item['episodes']))
 for raw in dependencies:
  outer=Ar.SplitPackageRelativePathOuter(raw)[0] if Ar.IsPackageRelativePath(raw) else raw
  p=Path(outer)
  if not p.is_file():missing.append(dict(asset=raw,source=item['path'],episodes=item['episodes']));continue
  key=str(p.resolve())
  if key not in files:files[key]=dict(path=str(p),resolved=key,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest(),method='existing_local_verified_dependency',episodes=item['episodes'],roles=['usd_dependency'])
 for raw in unresolved:
  if raw in ['OmniPBR.mdl','OmniGlass.mdl','OmniSurface.mdl','OmniSurfaceBase.mdl','gltf/pbr.mdl']:builtins.add(raw)
  else:missing.append(dict(asset=raw,source=item['path'],episodes=item['episodes']))
report=dict(elapsed_s=time.monotonic()-started,source_count=75,usd_roots=len(roots),graphs=graphs,engine_modules=sorted(builtins),files=list(files.values()),unique_bytes=sum(x['bytes'] for x in files.values()),missing=missing,passed=not missing)
(TASK/'reports/asset_closure.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k not in ['files','graphs']},indent=2),flush=True)
if missing:raise SystemExit(2)
