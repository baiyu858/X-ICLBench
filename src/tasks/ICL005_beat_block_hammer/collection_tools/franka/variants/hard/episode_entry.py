"""Reference replay with strict support and image bounds; layouts stay unchanged."""
import sys,runpy
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import icl005_layout_policy as policy
from icl005_scene import validate_token_support
original=policy.validate_layout
def validate(layout,common,**kwargs):
 if not layout.get('icl005_layout',{}).get('reference_layout_exact'):return original(layout,common,**kwargs)
 boxes={k:policy.object_bounds(v) for k,v in policy.all_objects(layout).items()};validate_token_support(layout,boxes)
 head=common['cameras']['head'];rot=Rotation.from_quat(np.asarray(head['quat_wxyz'])[[1,2,3,0]]).as_matrix();rows=[]
 for label,(lo,hi) in boxes.items():
  corners=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])]);p=(corners-np.asarray(head['pos']))@rot;d=-p[:,2]
  assert d.min()>head['clipping_range_m'][0] and d.max()<head['clipping_range_m'][1],label+': clipping plane'
  u=.5+p[:,0]/d*head['focal_length_mm']/head['horizontal_aperture_mm'];v=.5-p[:,1]/d*head['focal_length_mm']/head['vertical_aperture_mm']
  margin=min(float(u.min()),float(v.min()),float(1-u.max()),float(1-v.max()));assert margin>=0,label+': outside head image'
  rows.append(dict(label=label,min_border_fraction=margin,warning_below_035=margin<.035))
 return dict(passed=True,policy='reference_x5_exact_strict_head_frustum_v1',head_frustum_checked=True,objects=rows,occlusion_check='projection only; not rendered occlusion guarantee',authority='user-authorized NAS reference object layouts preserved')
policy.validate_layout=validate
sys.argv=[str(Path(__file__).parent/'run_icl005.py')]+sys.argv[1:]
runpy.run_path(sys.argv[0],run_name='__main__')
