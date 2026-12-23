"""User-approved semantic acceptance, 2026-11-18; velocity spikes are diagnostic."""
import numpy as np
from scipy.spatial.transform import Rotation
POLICY_VERSION='icl011_semantic_final_state_v2_user_20261118'
def stability(states):
 positions=np.array([x['position_m'] for x in states])
 quats=np.array([x['quaternion_wxyz'] for x in states])
 rotations=Rotation.from_quat(quats[:,[1,2,3,0]])
 span=float(np.linalg.norm(np.ptp(positions,axis=0)))
 angle=float(np.max((rotations[0].inv()*rotations).magnitude()))
 return {'passed':bool(span<.003 and angle<np.deg2rad(1)),
         'position_span_m':span,'rotation_span_deg':float(np.rad2deg(angle)),
         'diagnostic_peak_speed_m_s':max(x['speed'] for x in states),
         'diagnostic_peak_angular_speed_rad_s':max(x['angular_speed'] for x in states)}
