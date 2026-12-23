"""Execution timing profiles. Sampling clocks and physical checks stay authoritative."""
from copy import deepcopy

BALANCED_MINIMUM_SECONDS={
    'dual_approach':1.2,'dual_grasp':1.5,'dual_grasp_probe':1.2,
    'dual_lift':1.8,'dual_orient_carry':1.2,'dual_place':1.,'dual_retreat':1.,
}

def configure_motion(motion,profile):
    if profile not in ('cautious','balanced','fast'):raise ValueError('Unknown speed profile: '+profile)
    result=deepcopy(motion)
    if profile=='balanced':
        result['time_scale']=2.
        result['phase_minimum_seconds']=dict(BALANCED_MINIMUM_SECONDS)
        result['post_move_hold_s']=.1
    if profile=='fast':
        result['time_scale']=1.5
        result['phase_minimum_seconds']={
            'dual_approach':1.1,'dual_grasp':1.4,'dual_grasp_probe':1.1,
            'dual_lift':1.6,'left_orient_above_box':1.2,'left_place_inside_box':1.2,
            'left_retreat_from_box':1.2,'left_park':1.2,
            'right_orient_above_box':1.2,'right_place_inside_box':1.2,
            'right_retreat_from_box':1.2,
        }
        result['post_move_hold_s']=.1
    result['speed_profile']=profile
    return result

def minimum_duration(motion,phase,default):
    return float(motion.get('phase_minimum_seconds',{}).get(phase,default))
