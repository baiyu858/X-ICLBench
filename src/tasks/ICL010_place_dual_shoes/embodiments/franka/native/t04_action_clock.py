"""One held joint-position action per observation interval."""
import math
import numpy as np


def interval_steps(fps, physics_dt=.004):
    value=1./(float(fps)*physics_dt)
    if not math.isfinite(value) or value < 1 or not math.isclose(value,round(value),abs_tol=1e-8):
        raise ValueError('Observation period must be an integer multiple of physics dt')
    return int(round(value))


def rounded_steps(requested, interval):
    if requested < 0:raise ValueError('Negative step count')
    return int(math.ceil(requested/interval))*interval


def trajectory_actions(trajectory, interval):
    """Old trajectory executed two 4ms half-steps per point. Keep duration,
    selecting each 40ms interval's endpoint as the held upper-level target.
    """
    tr=np.asarray(trajectory,dtype=float)
    if tr.ndim!=2 or not len(tr) or not np.isfinite(tr).all():
        raise ValueError('Expected nonempty finite joint trajectory')
    previous=np.vstack([tr[:1],tr[:-1]])
    dense=np.empty((2*len(tr),tr.shape[1]))
    dense[0::2]=(previous+tr)/2;dense[1::2]=tr
    indices=np.minimum(np.arange(interval-1,len(dense)+interval-1,interval),len(dense)-1)
    return dense[indices]


def bounded_trajectory_actions(trajectory, interval, start, speed_scale=.5, max_joint_step=.02):
    """Slow down near-obstacle trajectories and bound each held target change.

    Retain every original dense-path vertex so limiting target jumps never
    creates a shortcut across multiple planner segments. Budget time along
    that path, with at least one action for each retained segment.
    """
    if not 0 < speed_scale <= 1 or not math.isfinite(max_joint_step) or max_joint_step<=0:
        raise ValueError('Invalid bounded trajectory settings')
    tr=np.asarray(trajectory,dtype=float);current=np.asarray(start,dtype=float)
    if tr.ndim!=2 or not len(tr) or tr.shape[1:]!=current.shape or not np.isfinite(tr).all() or not np.isfinite(current).all():
        raise ValueError('Invalid trajectory/start')
    # Keep planner vertices only when a turn or step budget requires it by
    # simply retaining them all; this intentionally prioritizes clearance
    # over preserving the old return-home duration.
    out=[]
    for point in tr:
        count=max(1,int(math.ceil(float(np.max(np.abs(point-current)))/max_joint_step)),
                  int(math.ceil(2/(interval*speed_scale))))
        before=current.copy()
        for i in range(1,count+1):out.append(before+(point-before)*(i/count))
        current=point
    return np.asarray(out)
