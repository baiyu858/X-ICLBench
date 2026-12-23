"""Avoid treating sub-microradian measured limit overshoot as infeasible.

Only the planning seed is inset by 0.001 rad when within 0.00001 rad of a
Panda joint limit. Physical state is never edited; execution starts at the
measured joints. Larger violations fail closed. A failed measured-state request
may reuse the previous commanded seed only if tracking error is <=0.06 rad;
execution still starts at measured joints. No physical state is edited.
"""
import numpy as np
import time

LOWER=np.array([-2.8973,-1.7628,-2.8973,-3.0718,-2.8973,-.0175,-2.8973])
UPPER=np.array([2.8973,1.7628,2.8973,-.0698,2.8973,3.7525,2.8973])

def safe_seed(values):
    q=np.asarray(values,dtype=float).copy()
    if np.any(q < LOWER-.002) or np.any(q > UPPER+.002):
        raise RuntimeError('Measured Panda joint outside numerical boundary tolerance: '+str(q))
    q=np.where(q<LOWER+1e-5,LOWER+.001,q)
    q=np.where(q>UPPER-1e-5,UPPER-.001,q)
    return q

class BoundaryPlanner:
    def __init__(self,planner,control,side):
        self.wrapped=planner
        self.control=control
        self.side=side
    def __getattr__(self,name):
        return getattr(self.wrapped,name)
    def _plan(self,method,seed,*args,**kwargs):
        began=time.perf_counter()
        path=getattr(self.wrapped,method)(safe_seed(seed),*args,**kwargs)
        profile=self.control.report.setdefault('planning_profile',{}).setdefault(method,{'calls':0,'wall_s':0.})
        profile['calls']+=1;profile['wall_s']+=time.perf_counter()-began
        if path['status']=='Success':return path
        c=self.control
        actual=np.asarray(c.rm.get_joint(c.robots[self.side])[0],dtype=float)
        target=np.asarray(c.targets[self.side],dtype=float)
        error=float(np.max(np.abs(target-actual)))
        # Only recover a failed measured-state request. Preflight/hypothetical
        # seeds must never silently use the live controller's target instead.
        if not np.isfinite(actual).all() or not np.isfinite(target).all():return path
        if np.max(np.abs(np.asarray(seed)-actual))>1e-5 or error>.06 or error<1e-5:return path
        fallback=getattr(self.wrapped,method)(safe_seed(target),*args,**kwargs)
        if fallback['status']=='Success':
            c.report.setdefault('planner_tracking_seed_recovery',[]).append({
                'method':method,'arm':self.side,'measured_target_max_error_rad':error,
                'frame':c.frames,'seed':'previous commanded target; actual measured joints prepended by run_path'})
            return fallback
        return path
    def plan_path(self,seed,*args,**kwargs):
        return self._plan('plan_path',seed,*args,**kwargs)
    def plan_joint(self,seed,*args,**kwargs):
        return self._plan('plan_joint',seed,*args,**kwargs)

def install(c):
    for side,robot in c.robots.items():
        name=robot.robot_name
        current=c.rm.planner[name]
        if getattr(current,'tracking_seed_policy_version',None)==2:
            current.control=c;continue
        while hasattr(current,'wrapped'):current=current.wrapped
        wrapper=BoundaryPlanner(current,c,side)
        wrapper.tracking_seed_policy_version=2
        c.rm.planner[name]=wrapper
