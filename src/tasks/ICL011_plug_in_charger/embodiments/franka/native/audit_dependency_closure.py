import json,time,hashlib
from pathlib import Path
from pxr import UsdUtils,Sdf
T=Path(__file__).resolve().parents[1];A=T/'assets/shared/Assets';roots=[A/'Room/Simple_Room_nolight/simple_room_nolight.usd',*[A/f'Object/RoboDojo/Rigid/{k}/00000/object.usdz' for k in ['charger','socket']]];out=[]
for p in roots:
 layers,assets,unresolved=UsdUtils.ComputeAllDependencies(str(p));out.append({'root':str(p),'layer_count':len(layers),'dependencies':[str(x) for x in assets],'unresolved':list(unresolved)})
(T/'reports/base_asset_dependency_closure.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
