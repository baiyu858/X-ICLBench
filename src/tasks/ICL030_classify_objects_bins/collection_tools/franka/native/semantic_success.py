"""Final category membership, per user's semantic acceptance clarification."""
import numpy as np
from scipy.spatial.transform import Rotation
from geometry import world_vertices
from success import TARGETS
VERSION='icl030_semantic_bins_v2'
MAX_FINAL_DRIFT_M=0.03
def evaluate(samples,manifest,hold_s=1.,fps=30):
 window=list(samples)[-int(hold_s*fps):];failures=[];metrics={}
 if len(window)<int(hold_s*fps):failures.append('insufficient_final_observation')
 if not window:return dict(success=False,failure_reasons=failures,version=VERSION)
 models={m['label']:m for m in manifest['objects']}
 for label,bucket in TARGETS.items():
  try:
   positions=np.asarray([f['objects'][label]['position_m'] for f in window],float)
   if positions.shape!=(len(window),3) or not np.isfinite(positions).all():raise ValueError('invalid positions')
   drift=float(np.linalg.norm(np.ptp(positions,axis=0)))
   f=window[-1];s=f['objects'][label];b=f['objects'][bucket]
   br=Rotation.from_quat(np.roll(b['quaternion_wxyz'],-1)).as_matrix();bp=np.asarray(b['position_m'])
   vertices=(world_vertices(s['position_m'],s['quaternion_wxyz'],models[label])-bp)@br
   center=(positions[-1]-bp)@br
   # The object's center must be inside its correct bin footprint. Overhang,
   # arbitrary yaw, and resting against another object are acceptable.
   contained=bool(np.all(np.abs(center[:2])<=np.array([.126,.084])))
   supported=bool(-.045<=vertices[:,2].min()<=.085 and -.04<=center[2]<=.15)
   metrics[label]={'bin':bucket,'center_in_bin_m':center.tolist(),'lowest_mesh_z_m':float(vertices[:,2].min()),'final_drift_m':drift,'center_inside':contained,'supported_height':supported}
   if not contained:failures.append('wrong_bin_or_outside:'+label)
   if not supported:failures.append('not_resting_in_bin:'+label)
   if drift>MAX_FINAL_DRIFT_M:failures.append('still_moving:'+label)
  except (KeyError,ValueError,TypeError):failures.append('missing_or_invalid_state:'+label)
 if not window[-1].get('grippers_open') or not window[-1].get('grippers_retreated'):failures.append('release_not_verified')
 return dict(success=not failures,failure_reasons=failures,metrics=metrics,version=VERSION,observed_frames=len(window),settling_drift_tolerance_m=MAX_FINAL_DRIFT_M,policy='All seven items in category bins and released; slots, orientation, complete hull containment and exact home are not acceptance requirements')
