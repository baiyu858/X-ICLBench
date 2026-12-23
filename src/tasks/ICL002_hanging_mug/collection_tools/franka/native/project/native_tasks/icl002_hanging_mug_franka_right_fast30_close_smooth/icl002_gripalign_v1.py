"""Physical grasp/trajectory helpers. No rigid-body pose or velocity writes."""
import numpy as np
from scipy.interpolate import CubicSpline

def retime(positions,hz,minimum=.35,velocity=1.5,acceleration=8.,jerk=100.):
    points=np.asarray(positions,dtype=float)
    if len(points)<2:return np.repeat(points,2,axis=0),{}
    # Parametric native collision-checked joint path, smooth start and stop.
    spline=CubicSpline(np.linspace(0.,1.,len(points)),points,axis=0,bc_type='natural')
    duration=max(minimum,float(np.max(np.sum(np.abs(np.diff(points,axis=0)),axis=0)))/velocity*1.875)
    for _ in range(12):
        n=max(3,int(np.ceil(duration*hz)))
        u=np.linspace(0,1,n+1);blend=10*u**3-15*u**4+6*u**5
        q=spline(blend);v=np.diff(q,axis=0)*hz;a=np.diff(v,axis=0)*hz;j=np.diff(a,axis=0)*hz
        peak_v=float(np.abs(v).max(initial=0));peak_a=float(np.abs(a).max(initial=0));peak_j=float(np.abs(j).max(initial=0))
        factor=max(peak_v/velocity,(peak_a/acceleration)**.5,(peak_j/jerk)**(1/3))
        if factor<=1.0001:return q,dict(duration_s=n/hz,velocity_rad_s=peak_v,acceleration_rad_s2=peak_a,jerk_rad_s3=peak_j)
        duration=n/hz*max(1.025,1.015*factor)
    raise RuntimeError('Could not time native trajectory within derivative bounds')

def external_grasp(geometry):
    center=np.asarray(geometry['body_center_xy_m'])
    lo=np.asarray(geometry['bounds_min_m']);hi=np.asarray(geometry['bounds_max_m'])
    radius=max(abs(lo[1]-center[1]),abs(hi[1]-center[1]))
    return dict(angle_rad=np.pi/2,grasp_mode='external_body_pinch_v1',
        depth_below_rim_m=.020,grasp_local_m=[float(center[0]),float(center[1]),float(geometry['rim_z_m'])-.020],
        radius_m=float(radius),contact_joint_position_m=float(radius-.000404))
