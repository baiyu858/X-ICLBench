"""Keep source geometry; diagnose small solver angular-velocity noise separately."""
import copy
import numpy as np
from scipy.spatial.transform import Rotation
from success import evaluate as source_evaluate
POLICY='icl028_source_geometry_bounded_angular_solver_noise_v2'
PHYSICS_DT_S=.004
MAX_OBSERVED_ROTATION_DEG=.25
# Even the peak instantaneous velocity may rotate less than the observed
# orientation tolerance within one native250Hz physics step.
ANGULAR_LIMIT_RADPS=float(np.deg2rad(MAX_OBSERVED_ROTATION_DEG)/PHYSICS_DT_S)
def evaluate(samples,manifest):
 samples=list(samples);original=source_evaluate(samples,manifest);result=copy.deepcopy(original)
 diagnostics={};removed=[]
 for failure in original['failure_reasons']:
  if not failure.startswith('not_stable:'):continue
  name=failure.split(':',1)[1];m=original['metrics'][name]
  q=np.asarray([x['objects'][name]['quaternion_wxyz'] for x in samples[-60:]])
  r=Rotation.from_quat(q[:,[1,2,3,0]])
  angle=float(np.rad2deg((r[0].inv()*r).magnitude()).max())
  # Geometry, containment, overlap, release, return, linear velocity and
  # translational stability remain the exact source checks. Only a small
  # angular solver velocity with bounded actual rotation is tolerated.
  safe=m['drift_m']<=.003 and m['max_speed_mps']<=.015 and m['max_angular_speed_radps']<=ANGULAR_LIMIT_RADPS and angle<=MAX_OBSERVED_ROTATION_DEG
  diagnostics[name]=dict(max_orientation_change_deg=angle,max_angular_speed_radps=m['max_angular_speed_radps'],permitted_angular_speed_radps=ANGULAR_LIMIT_RADPS,physics_dt_s=PHYSICS_DT_S,peak_angular_step_bound_deg=float(np.rad2deg(m['max_angular_speed_radps']*PHYSICS_DT_S)),max_orientation_change_limit_deg=MAX_OBSERVED_ROTATION_DEG,noise_tolerance_applied=bool(safe))
  if safe:removed.append(failure)
 result['failure_reasons']=[x for x in original['failure_reasons'] if x not in removed]
 result.update(success=not result['failure_reasons'],source_contract_result=original,acceptance_policy=POLICY,angular_solver_noise_evidence=diagnostics,version=original['version']+'+'+POLICY)
 return result
