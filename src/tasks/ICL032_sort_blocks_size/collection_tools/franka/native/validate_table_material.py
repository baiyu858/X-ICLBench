"""Independent file checks for the actual composed NAS tabletop material evidence."""
from pathlib import Path
import hashlib,json

def validate_table_material(out):
 out=Path(out)
 try:
  result=json.loads((out/'result.json').read_text())
  appearance=result['appearance_requested']
  if not appearance.get('hard_source'):return dict(passed=True,scope='not exact hard replay')
  source=Path(appearance['hard_source']);original=json.loads(source.read_text())
  check=json.loads((out/'table_material_validation.json').read_text())
  assert check['passed'] and check['override_location']=='session_sublayer'
  assert check['source_hard_scene_sha256']==hashlib.sha256(source.read_bytes()).hexdigest()
  assert check['style']==original['table']['style']==appearance['table_style']
  assert {o['checkpoint'] for o in check['observations']}=={'initial','final'}
  assert all(o['passed'] and o['geometry_count']>0 and len(o['geometry'])==o['geometry_count'] and all(g['bound_material']==o['expected_material'] for g in o['geometry']) for o in check['observations'])
  texture=original['table'].get('texture_file')
  if texture:
   digest=hashlib.sha256((source.parent/texture).read_bytes()).hexdigest()
   assert check['source_texture_sha256']==digest==hashlib.sha256((out/texture).read_bytes()).hexdigest()
   bounds=original['placement']['table_bounds_xy'];mapping=check['world_uv_mapping']
   assert mapping['policy']=='nas_world_xy_uv_v1' and mapping['source_bounds_xy']==bounds and mapping['uv_origin_world_xy']==bounds[:2] and mapping['uv_span_world_m']==[bounds[2]-bounds[0],bounds[3]-bounds[1]] and mapping['wrap']=='repeat' and mapping['hardware_geometry_unchanged']
   assert all(g['nas_world_uv_verified'] and g['max_uv_error']<1e-6 for o in check['observations'] for g in o['geometry'] if 'uv_count' in g)
  else:assert check['source_texture_sha256'] is None
  applied=result['hard_scene']['applied_table']
  assert applied['composed_material_verified'] and applied['verified_geometry_count']>0
  return dict(passed=True,style=check['style'],source_texture_sha256=check['source_texture_sha256'],world_uv_mapping=check.get('world_uv_mapping'),checkpoints=['initial','final'],verified_geometry_count=check['verified_geometry_count'])
 except Exception as e:return dict(passed=False,error=repr(e))
