"""Apply exact source USD visual overrides through a task session sublayer."""
import json,re,hashlib
from pathlib import Path
import numpy as np
from pxr import Sdf,Usd,UsdGeom,UsdShade,UsdLux

def apply(g,case):
 T=g['TASK'];stage=g['stage'];source=T/'source/x5'/case
 previous=g.get('icl013_hard_layer')
 if previous:
  session=stage.GetSessionLayer();session.subLayerPaths=[p for p in session.subLayerPaths if p!=previous.identifier]
 if not case.startswith('hard/'):
  g['icl013_hard_layer']=None;return
 h=json.load(open(source/'hard_scene.json'));audit=json.load(open(T/'reports/hard_asset_audit.json'))
 mapping={r['source']:r for r in audit['resolved']}
 raw=(source/'hard_scene_overrides.usda').read_text();refs={}
 def localize(m):
  old=m.group(1)
  if old.endswith('/table_texture.png'):new=source/'table_texture.png'
  elif old.endswith('/Assets/Background/brown_photostudio_02_4k.hdr'):new=T/'assets/shared/Assets/Background/brown_photostudio_02_4k.hdr'
  else:
   row=mapping[old];new=Path(row['destination']);assert hashlib.sha256(new.read_bytes()).hexdigest()==row['sha256']
  assert new.is_file(),new
  refs[old]=str(new);return '@'+str(new)+'@'
 raw=re.sub(r'@([^@]+)@',localize,raw)
 oldtable=json.load(open(source/'result.json'))['table_material_validation']['table_path']
 actualtable=g['env'].scene_manager._tables[0].prim_path
 # The object ordinal differs because the canonical robot and stand are different.
 raw=raw.replace(oldtable,actualtable).replace('over "'+oldtable.rsplit('/',1)[-1]+'"','over "'+actualtable.rsplit('/',1)[-1]+'"')
 layer=Sdf.Layer.CreateAnonymous('ICL013_'+case.replace('/','_')+'.usda');assert layer.ImportFromString(raw)
 layer.Export(str(T/'inputs/franka'/case/'localized_hard_overrides.usda'))
 stage.GetSessionLayer().subLayerPaths.insert(0,layer.identifier);g['icl013_hard_layer']=layer
 g['icl013_hard_refs']=refs

def readback(g,case):
 T=g['TASK'];stage=g['stage'];source=T/'source/x5'/case
 if not case.startswith('hard/'):return None
 h=json.load(open(source/'hard_scene.json'));items=[]
 cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'])
 for item in h['distractors']:
  prim=stage.GetPrimAtPath(item['prim_path']);assert prim and prim.IsActive()
  b=cache.ComputeWorldBound(prim).ComputeAlignedRange();bounds=np.array([list(b.GetMin()),list(b.GetMax())]);expected=np.asarray(item['actual_bounds_world_m'])
  ops={op.GetOpName():op.Get() for op in UsdGeom.Xformable(prim).GetOrderedXformOps()}
  assert np.allclose(ops['xformOp:translate'],item['position_xyz_m'],atol=1e-7)
  assert abs(float(ops['xformOp:rotateZ'])-item['yaw_deg'])<1e-4
  assert np.allclose(ops['xformOp:scale'],[item['scale']]*3,atol=1e-6)
  items.append(dict(prim_path=item['prim_path'],bounds_world_m=bounds.tolist(),source_recorded_bounds_world_m=expected.tolist(),recorded_bounds_agree=bool(np.allclose(bounds,expected,atol=.0002)),source_outer_transform_verified=True,source_asset_sha256=item['asset']['sha256']))
 lights=[]
 for light in h['lighting']:
  p=stage.GetPrimAtPath(light['prim_path']);assert p and p.IsActive()
  actual={n:p.GetAttribute('inputs:'+n).Get() for n in ['intensity','exposure','color','enableColorTemperature']}
  assert abs(actual['intensity']-light['actual_intensity'])<1e-4
  assert abs(actual['exposure']-light['actual_exposure_ev'])<1e-4
  assert np.allclose(actual['color'],light['actual_color_rgb'],atol=1e-6)
  actual['color']=list(actual['color']);lights.append(dict(prim_path=light['prim_path'],**actual))
 tableprim=stage.GetPrimAtPath(g['env'].scene_manager._tables[0].prim_path)
 material=UsdShade.MaterialBindingAPI(tableprim).ComputeBoundMaterial()[0]
 assert 'Ego2SimTableAppearance' in str(material.GetPath()),str(material.GetPath())
 expected_layer=g['icl013_hard_layer'];expected_stage=Usd.Stage.Open(expected_layer)
 # Compare authored shader properties against exact source-localized USD, including texture.
 values={}
 for prim in Usd.PrimRange(material.GetPrim()):
  if prim.IsA(UsdShade.Shader):
   for attr in prim.GetAttributes():
    if not attr.GetName().startswith('inputs:'):continue
    expected=expected_stage.GetAttributeAtPath(attr.GetPath())
    if expected and expected.HasAuthoredValueOpinion():
     assert attr.Get()==expected.Get(),str(attr.GetPath())
     values[str(attr.GetPath())]=str(attr.Get())
 proof=dict(passed=True,source_episode=case,distractors=items,lighting=lights,table_material=str(material.GetPath()),table_shader_values=values,localized_asset_references=g['icl013_hard_refs'],source_overrides_sha256=hashlib.sha256((source/'hard_scene_overrides.usda').read_bytes()).hexdigest())
 (g['RUNTIME']/'hard_source_readback.json').write_text(json.dumps(proof,indent=2));return proof
