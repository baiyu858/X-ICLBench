from pathlib import Path
from pxr import Sdf,Usd,UsdUtils,UsdGeom
import json,hashlib,os
B=Path(__file__).resolve().parents[1];D=B/'assets/shared';m=json.loads((B/'reports/core_asset_migration.json').read_text());out=[]
for r in m['files']:
 source=Path(r['source_wrapper']);dest=Path(r['runtime_wrapper']);layer=Sdf.Layer.FindOrOpen(str(source));s=layer.ExportToString();old='/nas/ouziyi/RoboDojo/.cache/robodojo_assets_repo/Assets';s=s.replace(old,str(D/'Assets'));local=Sdf.Layer.CreateAnonymous("localized.usda");assert local.ImportFromString(s);local.Export(str(dest))
 stage=Usd.Stage.Open(str(dest));assert stage
 bbox=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(stage.GetDefaultPrim()).ComputeAlignedRange();assert not bbox.IsEmpty()
 layers,assets,missing=UsdUtils.ComputeAllDependencies(str(dest));sdk_mdl=Path('/root/autodl-fs/ouziyi/isaac51/lib/python3.11/site-packages/isaacsim/kit/mdl/core/Base'); unresolved=[x for x in missing if not (sdk_mdl/x).is_file()];assert not unresolved,(dest,unresolved)
 out.append(dict(r,runtime_wrapper_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),localization='only absolute source asset root replaced; source wrapper preserved',extent_m=list(bbox.GetSize()),dependency_layers=len(layers),dependency_assets=len(assets),sdk_material_dependencies=[{'name':x,'local':str(sdk_mdl/x)} for x in missing],missing=unresolved))
(B/'reports/core_usd_localization.json').write_text(json.dumps({'passed':True,'files':out},indent=2));print('CORE_USD_VERIFIED',len(out))
for source,name in [(B.parent/'ICL014_fasten_screws/assets/shared/localized_hardware','localized_hardware'),(B.parent/'ICL014_fasten_screws/assets/shared/http','http')]:
 p=D/name
 if not p.exists():p.symlink_to(source,target_is_directory=True)
p=D/'Assets/Robots'
if not p.exists():p.symlink_to('/autodl-fs/data/kangning/icl061_test/robodojo_repo/Assets/Robots',target_is_directory=True)
