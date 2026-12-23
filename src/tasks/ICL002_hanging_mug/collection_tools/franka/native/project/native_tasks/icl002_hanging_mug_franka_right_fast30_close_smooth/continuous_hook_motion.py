"""Smooth contact geometry and collision-aware cuRobo IK selection."""
import numpy as np


def rounded_polyline(points, radius=.002, spacing=.0005):
    points=np.asarray(points,dtype=float);out=[points[0]]
    def line(a,b):
        n=max(1,int(np.ceil(np.linalg.norm(b-a)/spacing)))
        out.extend(a+(b-a)*t for t in np.linspace(0,1,n+1)[1:])
    for i in range(1,len(points)-1):
        p=points[i];incoming=p-points[i-1];outgoing=points[i+1]-p
        li,lo=np.linalg.norm(incoming),np.linalg.norm(outgoing)
        if min(li,lo)<1e-8:continue
        d=min(radius,li/3,lo/3);a=p-incoming*d/li;b=p+outgoing*d/lo
        line(np.asarray(out[-1]),a)
        for t in np.linspace(0,1,17)[1:]:out.append((1-t)**2*a+2*(1-t)*t*p+t*t*b)
    line(np.asarray(out[-1]),points[-1])
    curve=np.asarray(out);keep=np.r_[True,np.linalg.norm(np.diff(curve,axis=0),axis=1)>1e-10];curve=curve[keep]
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(curve,axis=0),axis=1))]
    return curve,arc


def distance_profile(t,length,speed=.025,ramp=.25):
    # Cosine velocity ramps, continuous acceleration; only start/end stop.
    ramp=min(ramp,length/speed);duration=length/speed+ramp;t=np.clip(t,0,duration)
    ramp_distance=speed*ramp/2
    def enter(x):return speed/2*(x-ramp/np.pi*np.sin(np.pi*x/ramp))
    if t<ramp:s=enter(t)
    elif t>duration-ramp:s=length-enter(duration-t)
    else:s=ramp_distance+speed*(t-ramp)
    return float(s),duration


def closest_curobo_ik(solver,current,goal,array):
    position=np.asarray(goal[:3],dtype=np.float32)+np.asarray(solver.frame_bias)
    result=solver.ik_solver.solve_pose(goal_tool_poses=solver._build_goal_pose(position,np.asarray(goal[3:],dtype=np.float32)),
        current_state=solver._build_joint_state(np.asarray(current).tolist()),return_seeds=32)
    if result.success is None:raise RuntimeError('Continuous contact IK returned no feasibility')
    raw=array(result.js_solution.position);raw=raw.reshape(-1,raw.shape[-1])
    names=list(result.js_solution.joint_names);indices=[names.index(n) for n in solver.active_joints_name]
    q=raw[:,indices];valid=array(result.success).reshape(-1).astype(bool)
    if len(valid)!=len(q):raise RuntimeError('IK solution and feasibility dimensions differ')
    valid &= np.isfinite(q).all(axis=1)
    if not valid.any():raise RuntimeError('Continuous contact cuRobo IK has no collision-free solution')
    q=q[valid];dist=np.linalg.norm(q-np.asarray(current),axis=1);chosen=q[int(np.argmin(dist))]
    if np.max(np.abs(chosen-current))>.15:raise RuntimeError('Continuous contact IK branch discontinuity')
    return chosen
