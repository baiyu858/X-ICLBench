import json,hashlib,time
from pathlib import Path
from pxr import UsdUtils
T=Path(__file__).resolve().parents[1];report=json.loads((T/'reports/hard_assets_progress.json').read_text());rows=[];seen=set();start=time.monotonic()
for asset in report['assets']:
 p=Path(asset.get('local',asset.get('runtime_path')))
 if str(p) in seen:continue
 seen.add(str(p));layers,assets,unresolved=UsdUtils.ComputeAllDependencies(str(p));rows.append({'root':str(p),'layer_count':len(layers),'layers':[str(l.realPath) for l in layers],'assets':list(assets),'unresolved':list(unresolved)})
out={'roots':rows,'root_count':len(rows),'unresolved':[{ 'root':r['root'],'paths':r['unresolved']} for r in rows if r['unresolved']],'elapsed_s':time.monotonic()-start}
(T/'reports/hard_dependency_closure.json').write_text(json.dumps(out,indent=2));print({'roots':len(rows),'unresolved':out['unresolved'],'elapsed_s':out['elapsed_s']})
