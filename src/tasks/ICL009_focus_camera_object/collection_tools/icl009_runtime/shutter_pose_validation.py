import math
import numpy as np
def validate(profile):
    tilt=math.radians(float(profile.get('shutter_approach_tilt_deg',0.)))
    if 'shutter_tool_rotation_camera' not in profile:
        if not 0<=tilt<=math.radians(45):raise ValueError('Legacy shutter approach tilt must be0..45degrees')
        return
    tool=np.asarray(profile['shutter_tool_rotation_camera'],float);approach=np.asarray(profile['shutter_approach_local'],float);normal=np.asarray(profile['shutter_normal_local'],float)
    if tool.shape!=(3,3) or not np.all(np.isfinite(tool)) or not np.allclose(tool.T@tool,np.eye(3),atol=1e-6) or abs(np.linalg.det(tool)-1)>1e-6:raise ValueError('Custom shutter tool rotation is not SO3')
    if approach.shape!=(3,) or normal.shape!=(3,) or abs(np.linalg.norm(approach)-1)>1e-6 or abs(np.linalg.norm(normal)-1)>1e-6 or not np.allclose(tool[:,0],approach,atol=1e-6):raise ValueError('Custom shutter approach/normal inconsistent')
    actual=math.acos(float(np.clip(-approach@normal,-1,1)))
    if not 0<=actual<math.pi/2 or abs(actual-tilt)>1e-6:raise ValueError('Custom shutter approach must face the button and match measured tilt')
