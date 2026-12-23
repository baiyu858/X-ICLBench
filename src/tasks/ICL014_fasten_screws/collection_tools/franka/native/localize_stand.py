from pathlib import Path
from pxr import Usd,Sdf
import hashlib,json,time
B=Path(__file__).resolve().parents[1];source=Path('/autodl-fs/data/kangning/franka_config/robot_assets/camera_stand/object.usd');out=B/'assets/shared/localized_hardware/camera_stand.usdc';out.parent.mkdir(exist_ok=True)
stage=Usd.Stage.Open(str(source));assert len(stage.GetUsedLayers())<=2, [x.identifier for x in stage.GetUsedLayers()]
def digest(stage):
 h=hashlib.sha256()
 for p in stage.Traverse():
  h.update(str((str(p.GetPath()),p.GetTypeName())).encode())
  for a in p.GetAttributes():
   if a.GetTypeName() not in (Sdf.ValueTypeNames.Asset,Sdf.ValueTypeNames.AssetArray):h.update(str((a.GetName(),str(a.GetTypeName()),a.Get(),a.GetConnections())).encode())
 return h.hexdigest()
before=digest(stage);changes=[]
for prim in stage.Traverse():
 for attr in prim.GetAttributes():
  if attr.GetTypeName()==Sdf.ValueTypeNames.Asset:
   v=attr.Get()
   if not v or not v.path:continue
   if v.path.startswith(('https://','http://')):
    path=B/'assets/shared/http'/v.path.split('://',1)[1];assert path.is_file();new=str(path)
   elif v.resolvedPath and Path(v.resolvedPath).is_file():new=v.resolvedPath
   else:continue
   if v.path!=new:changes.append({'prim':str(prim.GetPath()),'attribute':attr.GetName(),'source':v.path,'resolved':new});attr.Set(Sdf.AssetPath(new))
assert before==digest(stage);stage.GetRootLayer().Export(str(out));check=Usd.Stage.Open(str(out));assert digest(check)==before
report={'time':time.time(),'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'localized':str(out),'localized_sha256':hashlib.sha256(out.read_bytes()).hexdigest(),'bytes':out.stat().st_size,'all_nonasset_attribute_sha256':before,'geometry_transforms_material_parameters_unchanged':True,'changes':changes};(B/'reports/stand_asset_localization.json').write_text(json.dumps(report,indent=2));print(json.dumps({'bytes':out.stat().st_size,'resolved_assets':len(changes),'nonasset_attributes_verified':True}))
