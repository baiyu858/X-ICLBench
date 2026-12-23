import json
from pxr import Usd,UsdShade,UsdGeom
env=collect._RESIDENT['env'];stage=env.scene_manager.stage
table=stage.GetPrimAtPath(str(env.scene_manager._tables[0].prim_path));rows=[]
for p in Usd.PrimRange(table,Usd.TraverseInstanceProxies()):
    values={}
    if p.IsA(UsdGeom.Gprim):
        for purpose in ['','preview','full']:
            m,rel=UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial(purpose)
            values[purpose or 'all']=dict(material=str(m.GetPath()),relationship=str(rel.GetPath()))
        values['primvars']={a.GetName():str(a.Get())[:200] for a in p.GetAttributes() if a.GetName().startswith('primvars:')}
    if p.IsA(UsdShade.Shader):
        values['shader']={a.GetName():dict(value=str(a.Get()),connections=[str(x) for x in a.GetConnections()]) for a in p.GetAttributes()}
    if p.GetRelationships():values['relationships']={r.GetName():[str(x) for x in r.GetTargets()] for r in p.GetRelationships() if 'material' in r.GetName()}
    if values:rows.append(dict(path=str(p.GetPath()),type=p.GetTypeName(),**values))
result={'table':str(table.GetPath()),'rows':rows}
(B/'reports/table_material_diagnostic.json').write_text(json.dumps(result,indent=2))
