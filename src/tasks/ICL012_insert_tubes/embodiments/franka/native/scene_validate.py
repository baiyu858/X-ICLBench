"""Independent numerical comparisons of actual stage against frozen source."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def validate_source_visuals(actual,effective,root):
 checks={};rb=actual.get('source_visual_readback');hard=effective.get('source_hard_scene')
 if not hard:
  # Original actual_scene format remains independently checkable for pilot and
  # first switched clean, before the numeric readback helper was introduced.
  lights={l['path']:l for l in actual['lights']}
  reference=json.loads((root/'reports/delivered/clean/episode000/actual_scene.json').read_text())
  checks['source_clean_lights_exact']=set(lights)==set(l['path'] for l in reference['lights']) and all(lights[l['path']]==l for l in reference['lights'])
  if rb:checks['actual_clean_table_binding']=rb['bound_table_material'].endswith('/Ego2SimVisualColor') and np.allclose(rb['table_diffuse'],effective['source_table_color_rgb'],atol=2e-6) and rb['table_texture_sha256'] is None
  return checks
 checks['hard_actual_readback_present']=rb is not None
 if not rb:return checks
 source=Path(effective['source_path']).with_name('hard__'+effective['source_episode']+'__hard_scene.json')
 checks['hard_source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()==effective['source_hard_scene_sha256']
 table=hard['table'];srgb=np.asarray(table['base_color_rgb']);linear=np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4)
 checks['hard_table_binding']=rb['bound_table_material'].endswith('/Ego2SimTableAppearance')
 checks['hard_table_roughness']=np.isclose(rb['table_roughness'],table['roughness'],atol=2e-6)
 checks['hard_table_color']=np.allclose(rb['table_diffuse'],linear,atol=2e-6)
 checks['hard_table_texture']=rb['table_texture_sha256']==hard.get('applied_table',{}).get('texture_sha256') if table['kind'] in ('pattern','wood') else rb['table_texture_sha256'] is None
 items={v['path']:v for v in rb['distractors']}
 checks['hard_distractor_count']=len(items)==len(hard['distractors'])
 for source_item in hard['distractors']:
  path=source_item['prim_path'];item=items.get(path)
  if item is None:checks[path+'_exact']=False;continue
  expected=np.eye(4);expected[:3,:3]=Rotation.from_euler('z',source_item['yaw_deg'],degrees=True).as_matrix()*source_item['scale'];expected[:3,3]=source_item['position_xyz_m']
  checks[path+'_exact']=item['asset_sha256']==source_item['asset']['sha256'] and item['runtime_asset_receipt']['runtime_matches_prepared_manifest'] and np.allclose(item['world_matrix'],expected,atol=2e-6) and np.allclose(item['bounds'],source_item['actual_bounds_world_m'],atol=1e-4) and item['physics_api_count']==0
 lights={l['path']:l for l in rb['lights']};expected_active=set()
 for spec in hard['lighting']:
  actual_light=lights.get(spec['prim_path']);expected_active.add(spec['prim_path'])
  checks['hard_source_dome']=actual_light is not None and actual_light['active'] and actual_light['intensity']==spec['actual_intensity'] and actual_light['exposure']==spec['actual_exposure_ev'] and np.allclose(actual_light['color'],spec['actual_color_rgb'],atol=1e-6) and actual_light['texture_sha256']==spec['texture_sha256']
  for l in spec.get('disabled_native_lights',[]):checks[l['prim_path']+'_disabled']=l['prim_path'] in lights and not lights[l['prim_path']]['active']
  for l in spec.get('preserved_native_lights',[]):
   got=lights.get(l['prim_path']);expected_active.add(l['prim_path']);checks[l['prim_path']+'_preserved']=got is not None and got['active'] and got['intensity']==l['intensity'] and got['exposure']==l['exposure_ev'] and np.allclose(got['color'],l['color_rgb'],atol=1e-6)
 checks['hard_no_extra_active_lights']={k for k,v in lights.items() if v['active']}==expected_active
 return checks
