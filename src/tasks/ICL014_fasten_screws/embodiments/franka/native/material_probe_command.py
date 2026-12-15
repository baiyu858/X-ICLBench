from pxr import Usd,Sdf
mats=[]
for prim in Usd.PrimRange.Stage(stage,Usd.TraverseInstanceProxies()):
 for attr in prim.GetAttributes():
  if attr.GetTypeName()==Sdf.ValueTypeNames.Asset:
   v=attr.Get()
   if v and ('http' in v.path or '.mdl' in v.path):mats.append({'prim':str(prim.GetPath()),'instance_proxy':prim.IsInstanceProxy(),'attr':attr.GetName(),'value':v.path})
(RUNTIME/'material_probe.json').write_text(json.dumps(mats,indent=2))
print('MATERIAL_PROBE',json.dumps(mats),flush=True)
