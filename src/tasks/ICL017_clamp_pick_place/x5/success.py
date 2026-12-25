"""Independent ICL017 evidence contract; missing evidence always fails."""
import math
import numpy as np

REQUIRED_PHASES=('acquire_tool','trial_lift','transport','release','retreat')

def evaluate(frames,*,goal,target_half_extents,definition_confirmed=False,stable_seconds=1.):
    failures=[]
    def fail(reason):
        if reason not in failures:failures.append(reason)
    if not frames:return {'success':False,'accepted':False,'failure_reasons':['no_physics_samples']}
    times=np.asarray([f['time_s'] for f in frames],dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times)<=0):fail('invalid_timestamps')
    for phase in REQUIRED_PHASES:
        if not any(f.get('phase')==phase for f in frames):fail('missing_phase:'+phase)
    positions=np.asarray([f['target_position_m'] for f in frames],dtype=float)
    if positions.shape!=(len(frames),3) or not np.isfinite(positions).all():
        return {'success':False,'accepted':False,'failure_reasons':['invalid_target_state']}
    if len(frames)>1 and np.any(np.linalg.norm(np.diff(positions,axis=0),axis=1)>.02):fail('unexplained_target_jump')
    if any(f.get('robot_direct_target_contact',False) for f in frames):fail('robot_directly_grasped_target')
    if any(f.get('target_attached',False) or f.get('tool_fixed_to_robot',False) or f.get('tool_motor_commanded',False) for f in frames):fail('forbidden_shortcut')
    acquired=[f for f in frames if f.get('phase')=='acquire_tool']
    if not acquired or not any(f.get('robot_tool_contact_sides')==2 and f.get('tool_lift_m',0)>=.02 for f in acquired):fail('tool_not_physically_acquired')
    if not any(f.get('phase') in ('acquire_tool','lift_tool_clear') and f.get('tool_lowest_z_m',-math.inf)>=.780 for f in frames):fail('tool_not_fully_clear_of_table')
    lifted=[f for f in frames if f.get('phase')=='trial_lift']
    if not lifted or not any(f.get('tool_target_contact_sides')==2 and f.get('tool_target_tip_contact_sides')==2 and f.get('target_lift_m',0)>=.02 for f in lifted):fail('target_not_physically_lifted')
    transport=[f for f in frames if f.get('phase')=='transport']
    if not transport or any(f.get('robot_tool_contact_sides')!=2 or f.get('tool_target_contact_sides')!=2 or f.get('tool_target_tip_contact_sides')!=2 or f.get('relative_target_tool_drift_m',math.inf)>.01 for f in transport):fail('transport_contact_or_slip_failure')
    final=[f for f in frames if f['time_s']>=times[-1]-stable_seconds-1e-9]
    if not final or final[-1]['time_s']-final[0]['time_s']<stable_seconds-1e-6:fail('insufficient_stability_duration')
    half=np.asarray(target_half_extents,dtype=float)
    if half.shape!=(3,) or not np.isfinite(half).all() or np.any(half<=0):fail('invalid_target_geometry')
    else:
        for f in final:
            pos=np.asarray(f['target_position_m'],dtype=float)
            # Conservative planar bounding circle: all target geometry must fit inside.
            planar_radius=float(f.get('target_planar_radius_m',np.linalg.norm(half[:2])))
            vertical_half=float(f.get('target_vertical_half_extent_m',half[2]))
            if not math.isfinite(planar_radius) or not math.isfinite(vertical_half) or planar_radius<=0 or vertical_half<=0:fail('invalid_target_geometry')
            radial=float(np.linalg.norm(pos[:2]-np.asarray(goal['center_xy_m'])))+planar_radius
            if radial>goal['inner_radius_m']:fail('outside_destination')
            bottom=float(f.get('target_geometry_z_low_m',pos[2]-vertical_half));top=float(f.get('target_geometry_z_high_m',pos[2]+vertical_half))
            if not math.isfinite(bottom) or not math.isfinite(top) or bottom>top:fail('invalid_target_geometry')
            if bottom<goal['floor_z_m']-.002 or top>goal['rim_z_m']+.002:fail('not_supported_inside_bowl')
            if np.linalg.norm(f.get('target_velocity_mps',[math.inf]*3))>.015:fail('target_not_stable')
            if np.linalg.norm(f.get('target_angular_velocity_radps',[math.inf]*3))>.2:fail('target_not_stable')
            if not f.get('target_released',False) or f.get('tool_target_contact_sides',1)!=0:fail('target_not_released')
            if f.get('robot_tool_contact_sides')!=2:fail('tool_lost_after_release')
            if f.get('wrong_objects_in_bowl',[]):fail('wrong_object_transferred')
    if final and np.linalg.norm(np.ptp(np.asarray([f['target_position_m'] for f in final]),axis=0))>.003:fail('target_drift')
    if not definition_confirmed:fail('task_definition_unconfirmed')
    return {'success':not failures,'accepted':not failures,'failure_reasons':failures,'sample_count':len(frames),
      'contract_version':'icl017_contact_evidence_v2_tip_geometry','definition_confirmed':definition_confirmed}
