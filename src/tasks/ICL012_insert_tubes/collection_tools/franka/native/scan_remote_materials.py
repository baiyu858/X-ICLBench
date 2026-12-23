from pathlib import Path
from pxr import Usd,Sdf
import json
r=Path(__file__).resolve().parent.parent
roots=[Path('/autodl-fs/data/kangning/franka_config/robot_assets/franka/Franka.usd'),Path('/autodl-fs/data/kangning/franka_config/robot_assets/camera_stand/object.usd')]
roots+=list((r/'runtime/franka_wrist_visual').rglob('*.usda'))
roots+=list((r/'assets/shared/native/Object').rglob('*.usdz'))
urls={}
for f in roots:
 stage=Usd.Stage.Open(str(f))
 for prim in stage.TraverseAll():
  for attr in prim.GetAttributes():
   if attr.GetTypeName()!=Sdf.ValueTypeNames.Asset:continue
   value=attr.Get()
   if value and str(value.path).startswith('http'):urls.setdefault(value.path,[]).append([str(f),str(attr.GetPath())])
(r/'reports/remote_material_dependencies.json').write_text(json.dumps(urls,indent=2));print(json.dumps(urls,indent=2))
