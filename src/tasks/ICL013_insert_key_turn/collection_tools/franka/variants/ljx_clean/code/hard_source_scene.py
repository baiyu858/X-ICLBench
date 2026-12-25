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
 h=json.load(open(source/'hard_scene.json'));audit=json.load(open(T/'reports/hard_asset_dependency_closures_20261130.json'))
 assert audit['complete']
 assert case in audit['verified_scene_ids'] if 'verified_scene_ids' in audit else audit['verified_scenes']==75
 mapping=audit['roots'];closed={}
 raw=(source/'hard_scene_overrides.usda').read_text();refs={};inactive=[]
 oldtable=json.load(open(source/'result.json'))['table_material_validation']['table_path']
 def localize(m):
  old=m.group(1)
  if old.endswith('/table_texture.png'):
   new=source/'table_texture.png'
   if not new.is_file():
    # A solid-colored export can retain a disconnected node from a prior
    # texture candidate. Prove exactly that USD input is unused before
    # clearing its now unresolvable reference in the localized copy.
    assert h['table']['kind']=='solid' and h['table']['texture_file'] is None,(case,old)
    authored=Sdf.Layer.CreateAnonymous('table_asset_check.usda');assert authored.ImportFromString(raw)
    check=Usd.Stage.Open(authored,load=Usd.Stage.LoadNone);base=oldtable+'/Ego2SimTableAppearance'
    texture=check.GetAttributeAtPath(base+'/Texture.inputs:file')
    diffuse=check.GetAttributeAtPath(base+'/Surface.inputs:diffuseColor')
    roughness=check.GetAttributeAtPath(base+'/Surface.inputs:roughness')
    assert texture and texture.Get().path==old and diffuse and not diffuse.GetConnections()
    assert raw.count('@'+old+'@')==1
    texture_prefix=base+'/Texture.'
    for prim in check.TraverseAll():
     for attr in prim.GetAttributes():
      assert not any(str(c).startswith(texture_prefix) for c in attr.GetConnections())
    rgb=np.asarray(h['table']['base_color_rgb'],float)
    linear=np.where(rgb<.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    assert np.allclose(diffuse.Get(),linear,atol=1e-6) and abs(roughness.Get()-h['table']['roughness'])<1e-6
    inactive.append(dict(original_reference=old,source_material='solid',authored_diffuse_linear_rgb=list(diffuse.Get()),authored_roughness=roughness.Get(),disconnected_texture=True))
    return m.group(0)
  elif old.endswith('/Assets/Background/brown_photostudio_02_4k.hdr'):new=T/'assets/shared/Assets/Background/brown_photostudio_02_4k.hdr'
  else:
   row=mapping[old];new=Path(row['resolved_path'])
   assert case in row['scenes']
   if 'relocated_dependencies' in row:
    dependencies=row['relocated_dependencies']
    for entry in dependencies:
     assert hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest()==entry['sha256']
    digest=hashlib.sha256(json.dumps(dependencies,sort_keys=True).encode()).hexdigest()
    assert digest==row['dependency_manifest_sha256']
   elif str(new)!=old:
    assert new.suffix=='.usdc' and len(row['dependencies'])==1 and new.parts[-3:]==Path(old).parts[-3:]
   assert hashlib.sha256(new.read_bytes()).hexdigest()==row['sha256']
   closed[old]=row['dependency_manifest_sha256']
  assert new.is_file(),new
  refs[old]=str(new);return '@'+str(new)+'@'
 raw=re.sub(r'@([^@]+)@',localize,raw)
 actualtable=g.get('table_prim_path') or g['env'].scene_manager._tables[0].prim_path
 # The object ordinal differs because the canonical robot and stand are different.
 raw=raw.replace(oldtable,actualtable).replace('over "'+oldtable.rsplit('/',1)[-1]+'"','over "'+actualtable.rsplit('/',1)[-1]+'"')
 layer=Sdf.Layer.CreateAnonymous('ICL013_'+case.replace('/','_')+'.usda');assert layer.ImportFromString(raw)
 if inactive:
  attribute=layer.GetAttributeAtPath(actualtable+'/Ego2SimTableAppearance/Texture.inputs:file')
  assert attribute and attribute.default.path==inactive[0]['original_reference'] and len(inactive)==1
  attribute.default=Sdf.AssetPath()
 layer.Export(str(T/'inputs/franka'/case/'localized_hard_overrides.usda'))
 stage.GetSessionLayer().subLayerPaths.insert(0,layer.identifier);g['icl013_hard_layer']=layer
 g['icl013_hard_refs']=refs
 g['icl013_inactive_hard_refs']=inactive
 assert set(closed)=={item['asset']['resolved_path'] for item in h['distractors']}
 g['icl013_verified_distractor_closures']=closed

def measure_bounds(stage,cache,prim,item):
 asset=item['asset']
 if asset.get('exact_support_geometry') or asset.get('runtime_bounds_method')=='certified_mesh_vertices':
  from shared_runtime.hard_scene_usd import exact_visible_bounds
  return np.asarray(exact_visible_bounds(stage,item['prim_path'])), 'exact_visible_mesh'
 b=cache.ComputeWorldBound(prim).ComputeAlignedRange()
 return np.array([list(b.GetMin()),list(b.GetMax())]), 'world_bbox'

def readback(g,case):
 T=g['TASK'];stage=g['stage'];source=T/'source/x5'/case
 if not case.startswith('hard/'):return None
 h=json.load(open(source/'hard_scene.json'));items=[]
 cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render'])
 for item in h['distractors']:
  prim=stage.GetPrimAtPath(item['prim_path']);assert prim and prim.IsActive()
  bounds,method=measure_bounds(stage,cache,prim,item);expected=np.asarray(item['actual_bounds_world_m'])
  ops={op.GetOpName():op.Get() for op in UsdGeom.Xformable(prim).GetOrderedXformOps()}
  assert np.allclose(ops['xformOp:translate'],item['position_xyz_m'],atol=1e-7)
  assert abs(float(ops['xformOp:rotateZ'])-item['yaw_deg'])<1e-4
  assert np.allclose(ops['xformOp:scale'],[item['scale']]*3,atol=1e-6)
  if not np.allclose(bounds,expected,atol=.0002,rtol=0):raise RuntimeError(f"{case}: {prim.GetPath()} bounds disagree after source-closure verification: {bounds.tolist()} vs {expected.tolist()}")
  items.append(dict(prim_path=item['prim_path'],bounds_world_m=bounds.tolist(),bounds_method=method,source_recorded_bounds_world_m=expected.tolist(),recorded_bounds_agree=True,source_outer_transform_verified=True,source_asset_sha256=item['asset']['sha256']))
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
 proof=dict(passed=True,source_episode=case,distractors=items,lighting=lights,table_material=str(material.GetPath()),table_shader_values=values,localized_asset_references=g['icl013_hard_refs'],inactive_missing_texture_references=g['icl013_inactive_hard_refs'],source_overrides_sha256=hashlib.sha256((source/'hard_scene_overrides.usda').read_bytes()).hexdigest())
 proof['verified_distractor_dependency_closures']=g['icl013_verified_distractor_closures']
 (g['RUNTIME']/'hard_source_readback.json').write_text(json.dumps(proof,indent=2));return proof

def apply_runtime(g,case):
 """Restore source visuals directly while keeping existing physics views valid."""
 import copy,os
 from core.common.franka.collection_tools.source_hard import replay_source_hard

 source=g['TASK']/'source/x5'/case
 # Verify the full localized source layer on a separate USD-only stage.
 reference=dict(TASK=g['TASK'],RUNTIME=g['RUNTIME'],env=g['env'],
                stage=Usd.Stage.CreateInMemory())
 apply(reference,case)
 scene=copy.deepcopy(json.loads((source/'hard_scene.json').read_text()))
 closures=json.loads((g['TASK']/'reports/hard_asset_dependency_closures_20261130.json').read_text())['roots']
 for item in scene['distractors']:
  asset=item['asset']
  if asset['kind']!='usd':
   continue
  original=asset['resolved_path']
  binding=closures[original]
  root=Path(binding['resolved_path'])
  asset['original_source_path']=original
  asset['original_source_sha256']=asset['sha256']
  asset['resolved_path']=str(root)
  asset['sha256']=binding['sha256']
  asset['catalog_directory']=str(root.parent)
  asset['dependencies']={
      os.path.relpath(entry['path'],root.parent):entry['sha256']
      for entry in binding['relocated_dependencies']
      if Path(entry['path'])!=root}
 if scene['table'].get('texture_file'):
  scene['table']['texture_file']=str(source/'table_texture.png')
 replay_source_hard(g['env'],dict(hard_scene=scene,source_episode=case),g['RUNTIME'])
 reference['stage']=g['stage']
 return readback(reference,case)
