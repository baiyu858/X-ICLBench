from pxr import UsdUtils
from pathlib import Path
import json,time
b=Path(__file__).resolve().parents[1];m=json.loads((b/'assets/shared/manifest.json').read_text());roots=[r['task_asset'] for r in m['base_files'] if r['task_asset'].endswith(('.usd','.usdz','.usda','.usdc'))]+[r['task_asset'] for r in m['hard_files'] if Path(r['task_asset']).name.startswith('object.')];rows=[];start=time.monotonic()
for p in roots:
 layers,assets,missing=UsdUtils.ComputeAllDependencies(p);rows.append({'root':p,'layer_count':len(layers),'asset_count':len(assets),'missing':list(missing)})
report={'elapsed_s':time.monotonic()-start,'roots':rows,'passed':not any(r['missing'] for r in rows)};(b/'reports/usd_dependency_audit.json').write_text(json.dumps(report,indent=2));print('passed',report['passed'],'missing',[(r['root'],r['missing']) for r in rows if r['missing']])
