"""Real source hard-target contact policy; requires live qualification.

Geometry is measured from the actual pooled target, never from the clean cube.
Only robot controls are issued during the task. No object/fixture pose writes.
"""
import importlib.util
import time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

_spec=importlib.util.spec_from_file_location('icl053_hard_common',Path(__file__).with_name('task_strategy.py'))
common=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(common)

FLOOR=-.197683*.16
XY_LOW=np.array([-.367573*.22,-.363721*.22])
XY_HIGH=np.array([.362173*.22,.366025*.22])
CEILING=.05305-.002

def vertices(c):
    return np.asarray(c.target_geometry['vertices_m'],dtype=float)

def measured_bounds(c):
    p,r=c.pose('target');origin,rot=common.frame(c)
    world=vertices(c)@r.T+p
    local=(world-origin)@rot+[common.drawer_opening(c),0,0]
    return local.min(0),local.max(0)

def configure(c):
    if not c.source_case.startswith('hard/') or not hasattr(c,'target_geometry'):
        raise RuntimeError('Hard strategy requires a frozen true-target mesh')
    c.free_joint_speed=1.35;c.contact_joint_speed=1.0
    c.object_arm='left' if c.target_spec['pos_xy_m'][0]<0 else 'right'
    import json
    profiles=c.TASK/'configs/control_profiles.json'
    profile=json.loads(profiles.read_text()).get(c.source_case,{}) if profiles.exists() else {}
    if profile:
        if profile.get('object_arm') not in ('left','right'):raise RuntimeError('Invalid qualified control profile')
        c.object_arm=profile['object_arm'];c.report['control_profile']=profile;c.effective['control_profile']=profile
    c.held_joint_speed=1.1
    for name in ('close_tool_world','close_tcp_height_delta_m','close_approach_clearance_m'):
        if hasattr(c,name):delattr(c,name)

def exposed_rear_limit(c):
    import json
    bounds=json.loads((Path(__file__).parents[1]/'configs/cabinet_static_body_bounds.json').read_text())
    front=float(bounds['low_m_unscaled'][0])*c.cab['scale_xy']
    return common.drawer_opening(c)+front-.005

def grasp_tool(c):
    p,r=c.pose('target');points=vertices(c)@r.T;candidates=[]
    for angle in np.linspace(0,np.pi,72,endpoint=False):
        jaw=np.array([np.cos(angle),np.sin(angle),0.])
        candidates.append((float(np.ptp(points@jaw)),float(angle)))
    minimum=min(row[0] for row in candidates)
    width,angle=min((row for row in candidates if row[0]<=minimum+.00025),key=lambda row:min(row[1],np.pi-row[1]))
    if width>.0805:raise RuntimeError('Source target exceeds Franka top-grasp opening: '+str(width))
    jaw=np.array([np.cos(angle),np.sin(angle),0.])
    if (c.object_arm=='left' and jaw[0]>0) or (c.object_arm=='right' and jaw[0]<0):jaw=-jaw
    if hasattr(c,'report'):c.report['grasp_geometry_policy']={'width_m':width,'minimum_width_m':minimum,'preferred_jaw_yaw_rad':angle,'equivalent_width_tolerance_m':.00025,'opening_clearance_m':.08-width,'policy':'stable narrow grasp; placement rotation chosen for palm clearance','source_geometry_changed':False}
    return common.topdown(jaw),width

def destination(c,object_rotation,grasp_rotation=None):
    origin,cabrot=common.frame(c);points=vertices(c)
    if grasp_rotation is None:grasp_rotation=grasp_tool(c)[0]
    candidates=[]
    for angle in np.linspace(-np.pi/2,np.pi/2,72,endpoint=False):
        turn=Rotation.from_euler('z',angle).as_matrix()
        target_rotation=turn@object_rotation
        offsets=points@target_rotation.T@cabrot
        low=offsets.min(0);high=offsets.max(0);extent=high-low
        if extent[1]>XY_HIGH[1]-XY_LOW[1]-.008 or extent[2]>CEILING-FLOOR-.002:continue
        # Place as far forward as possible, with the whole object clear of the
        # cabinet body during release and at least 3mm from the front wall.
        x=XY_LOW[0]+.003-low[0]
        if x+high[0]>=exposed_rear_limit(c):continue
        y=-(low[1]+high[1])/2
        local=np.array([x,y,FLOOR-low[2]+.002])
        palm_projection=float(abs((turn@grasp_rotation)[:,1]@cabrot[:,0]))
        candidates.append((palm_projection,float(angle),local,target_rotation))
    if not candidates:
        raise RuntimeError('No source-size placement fits exposed drawer and measured cavity')
    _,angle,local,rotation=min(candidates,key=lambda row:(row[0],abs(row[1])))
    return common.metric(c,local,common.drawer_opening(c)),rotation,angle

def placement_options(c):
    hp,hr=c.hand(c.object_arm);pp,pr=c.pose('target');relative=hr.T@(pp-hp);relative_rotation=hr.T@pr
    _,cabrot=common.frame(c);options=[];opening=common.drawer_opening(c)
    for angle in np.linspace(-np.pi,np.pi,144,endpoint=False):
        rotation=Rotation.from_euler('z',angle).as_matrix()@pr
        offsets=vertices(c)@rotation.T@cabrot;low=offsets.min(0);high=offsets.max(0);extent=high-low
        if extent[1]>XY_HIGH[1]-XY_LOW[1]-.004 or extent[2]>CEILING-FLOOR-.002:continue
        x=XY_LOW[0]+.003-low[0]
        if x+high[0]>=exposed_rear_limit(c):continue
        center_y=-(low[1]+high[1])/2
        minimum_shift=XY_LOW[1]+.002-low[1]-center_y;maximum_shift=XY_HIGH[1]-.002-high[1]-center_y
        for shift in (0.,-.020,.020,.95*minimum_shift,.95*maximum_shift):
            y=center_y+shift
            if y+low[1]<XY_LOW[1]+.002 or y+high[1]>XY_HIGH[1]-.002:continue
            # A bounded gravity drop into the fully exposed drawer avoids
            # unnecessary palm insertion; final support/containment is unchanged.
            release_gap=.150
            local=np.array([x,y,FLOOR-low[2]+release_gap]);dest=common.metric(c,local,opening)
            hand_rotation=rotation@relative_rotation.T;hand_goal=dest-hand_rotation@relative
            projection=float(abs(hand_rotation[:,1]@cabrot[:,0]))
            options.append({'yaw_rad':float(angle),'y_shift_m':shift,'palm_depth_projection':projection,'destination_world':dest.tolist(),'hand_rotation':hand_rotation,'hand_goal':hand_goal})
    ranked=sorted(options,key=lambda row:(row['palm_depth_projection'],abs(row['yaw_rad']),abs(row['y_shift_m'])))
    near=[row for row in ranked if abs(row['yaw_rad'])<=np.pi/2]
    opposite=[row for row in ranked if abs(row['yaw_rad'])>np.pi/2]
    # Give both semantically valid object orientations a chance within the
    # bounded candidate budget, rather than exhausting near-identical shifts.
    balanced=[]
    for i in range(max(len(near),len(opposite))):
        if i<len(near):balanced.append(near[i])
        if i<len(opposite):balanced.append(opposite[i])
    return balanced

def execute_held_paths(c,planned,relative,release_gate_fn,phases=None):
    for stage in planned:
        phase=stage['phase']
        if phases is not None and phase not in phases:continue
        previous_speed=c.free_joint_speed;c.free_joint_speed=min(previous_speed,getattr(c,'held_joint_speed',1.1))
        try:c.run_path(c.object_arm,stage['path'],phase)
        finally:c.free_joint_speed=previous_speed
        hp,hr=c.hand(c.object_arm);pp,pr=c.pose('target');slip=float(np.linalg.norm(hr.T@(pp-hp)-relative))
        c.report.setdefault('held_offset_checks',[]).append({'phase':phase,'slip_m':slip})
        if slip>.03 and not (phase=='cube_place' and release_gate_fn(c)['ready']):raise RuntimeError('Real target lost stable grasp during '+phase+': '+str(slip))
        error=float(np.linalg.norm(hp-stage['goal']));tolerance=.025 if phase=='cube_place' else .035
        if error>tolerance and not (phase=='cube_place' and release_gate_fn(c)['ready']):raise RuntimeError('Measured held-path tracking error '+phase+': '+str(error))

def release_gate(c):
    low,high=measured_bounds(c);gap=low[2]-FLOOR
    inside=bool(np.all(low[:2]>XY_LOW-.005) and np.all(high[:2]<XY_HIGH+.005))
    near=bool(-.004<gap<.020 and high[2]<CEILING+.001)
    drop_limit=.170
    drop=bool(-.001<=gap<=drop_limit and high[0]<exposed_rear_limit(c))
    return {'ready':inside and (near or drop),'mode':'near_floor' if near else 'short_gravity_drop' if drop else 'blocked',
            'low':low.tolist(),'high':high.tolist(),'drop_gap_m':float(gap)}

def ensure_released(c):
    low,high=measured_bounds(c);before=float(low[2]-FLOOR)
    if before>.045:c.tick('cube_release_separation',15)
    low,high=measured_bounds(c);after=float(low[2]-FLOOR)
    c.report['release_separation']={'floor_gap_before_m':before,'floor_gap_after_m':after,'passed':after<.045}
    if after>=.045:raise RuntimeError('Actual target did not separate from open fingers')

def put_target(c):
    s=c.object_arm;p,pr=c.pose('target');initial=p.copy();tool,width=grasp_tool(c)
    original_contact_speed=c.contact_joint_speed
    if width>.075 or c.target_spec['name'] in ('tomato','strawberry'):c.contact_joint_speed=.65;c.held_joint_speed=.65
    offsets=vertices(c)@pr.T;lo=offsets.min(0);hi=offsets.max(0)
    center=p+(lo+hi)/2
    height=float(hi[2]-lo[2]);grasp_height=.012 if width>.075 else .73*height if height<.04 else min(.012,height*.30)
    if c.target_spec['name'] in ('tomato','strawberry'):
        grasp_height=.50*height
        c.report['rounded_target_grasp_policy']={'height_fraction':.50,'reason':'grasp actual middle cross-section; low12mm contact displaced rounded source target','source_geometry_changed':False}
    profile=c.effective.get('control_profile',{})
    if 'grasp_height_above_bottom_m' in profile:
        grasp_height=float(profile['grasp_height_above_bottom_m'])
        if not .005<=grasp_height<=height-.003:raise RuntimeError('Invalid profile grasp height')
    center[2]=p[2]+lo[2]+grasp_height
    transfer_spec=importlib.util.spec_from_file_location('icl053_hard_transfer',Path(__file__).with_name('object_transfer.py'))
    transfer=importlib.util.module_from_spec(transfer_spec);transfer_spec.loader.exec_module(transfer)
    tool=transfer.prepare_hard(c,center,tool,p,pr,destination);s=c.object_arm
    center=np.asarray(c.grasp_plan['center'])
    c.report['target_grasp']={'target':c.target_spec['name'],'width_m':width,'tcp_world':center.tolist()}
    c.grips[s]=.04;c.move(s,center+[0,0,.10],tool,'cube_approach')
    c.line(s,center,tool,'cube_descend',step=.025)
    if width>.075:c.tick('wide_grasp_alignment',8)
    if profile.get('grasp_alignment_frames'):
        c.tick('grasp_alignment',min(15,int(profile['grasp_alignment_frames'])))
    measured_hp,measured_hr=c.hand(s);measured_tcp=measured_hp+measured_hr@np.array([0.,0.,c.r['tcp_offset_m']])
    c.report['actual_grasp_alignment']={'desired_tcp':center.tolist(),'actual_tcp':measured_tcp.tolist(),'error_m':(measured_tcp-center).tolist(),'grasp_height_above_bottom_m':grasp_height}
    if width>.075:
        for gap in np.linspace(.04,.035,11)[1:]:c.grips[s]=float(gap);c.tick('wide_gripper_close',2)
        c.grips[s]=0.;c.tick('cube_close',16)
    else:c.grips[s]=0.;c.tick('cube_close',18)
    close_hp,close_hr=c.hand(s);close_relative=close_hr.T@(c.pose('target')[0]-close_hp)
    try:c.line(s,center+[0,0,.10],tool,'cube_lift',step=.025)
    except RuntimeError as exc:
        actual_lift=float(c.pose('target')[0][2]-initial[2])
        if 'Tracking error cube_lift:' not in str(exc) or actual_lift<.05:raise
        # The nominal 100mm waypoint is not a task requirement. Stabilize the
        # actual >=50mm physical grasp, then plan from measured hand/joints.
        c.report['measured_lift_continuation']={'nominal_tracking_error':str(exc),'actual_lift_m':actual_lift,'next':'stable-grasp check and actual-state held-path preflight'}
    lifted,_=c.pose('target');c.report['cube_lift_m']=float(lifted[2]-initial[2])
    if c.report['cube_lift_m']<.05:raise RuntimeError('Physical true-target grasp failed')
    c.tick('held_grasp_settle',12)
    if c.pose('target')[0][2]-initial[2]<.05:raise RuntimeError('Real target dropped during grasp settle')
    hp,hr=c.hand(s);pp,pr=c.pose('target');relative_drift=float(np.linalg.norm(hr.T@(pp-hp)-close_relative))
    c.report['initial_grasp_relative_drift_m']=relative_drift
    if relative_drift>.035:raise RuntimeError('Target was displaced rather than stably grasped during initial lift: '+str(relative_drift))
    finish_held_target(c,transfer,original_contact_speed)

def finish_held_target(c,transfer,original_contact_speed=1.):
    s=c.object_arm
    planned,choice,relative=transfer.plan_held_placement(c,placement_options(c))
    execute_held_paths(c,planned,relative,release_gate,phases=('cube_transfer_escape','cube_transfer_lift','cube_transfer_high'))
    # Closing the fingers can shift/rotate irregular shapes. Replan the final
    # descent from the measured grasp, keeping the target in the same drawer.
    planned,choice,relative=transfer.plan_held_placement(c,placement_options(c),descent_only=True)
    execute_held_paths(c,planned,relative,release_gate)
    c.report['placement_target_world']=choice['destination_world'];c.report['placement_rotation_delta_rad']=choice['yaw_rad']
    gate=release_gate(c);c.report['release_gate']=gate
    if not gate['ready']:raise RuntimeError('Measured hard-target release gate refused: '+str(gate))
    c.grips[s]=.04;c.tick('cube_release',20)
    ensure_released(c)
    hp,hr=c.hand(s);c.move(s,hp+[0,0,.15],hr,'cube_retreat',tcp=False)
    c.run_path(s,c.rm.planner[c.robots[s].robot_name].plan_joint(c.rm.get_joint(c.robots[s])[0],c.home[s]),'park_cube_arm')
    c.tick('cube_settle',15)
    c.contact_joint_speed=original_contact_speed

def evaluate(c):
    low,high=measured_bounds(c);opening=common.drawer_opening(c)
    checks={'drawer_was_opened':c.report.get('drawer_max_open_m',0)>.095,
            'real_target_was_lifted':c.report.get('cube_lift_m',0)>.05,
            'drawer_closed':abs(opening)<.008,
            'target_inside_xy':bool(np.all(low[:2]>XY_LOW-.005) and np.all(high[:2]<XY_HIGH+.005)),
            'target_on_drawer_floor':abs(float(low[2])-FLOOR)<.015,
            'target_below_actual_ceiling':float(high[2])<CEILING+.001}
    return {'passed':all(checks.values()),'checks':checks,'drawer_opening_m':opening,
            'target_name':c.target_spec['name'],'target_bounds_metric':{'low':low.tolist(),'high':high.tolist()}}

def close_drawer(c):
    opening_arm=c.opening_plan['arm'];nearest='left' if c.cab['pos_xy'][0]<0 else 'right'
    c.drawer_arm=nearest
    if nearest!=opening_arm:
        c.drawer_contact_seed=np.asarray(c.rm.get_joint(c.robots[nearest])[0]).copy()
        c.handle_roll_sign=1. if nearest=='left' else -1.
        _,rot=common.frame(c);jaw=rot[:,1];axis=np.sin(.44)*rot[:,0]-np.cos(.44)*np.array([0.,0.,1.]);c.close_tool_world=np.column_stack([np.cross(jaw,axis),jaw,axis])
        c.close_tcp_height_delta_m=-.010;c.close_approach_clearance_m=.035
        c.report['drawer_close_arm']={'opening_arm':opening_arm,'closing_arm':nearest,'tool':'closed fingertips tilted25deg toward cabinet, wrist stays outside body','tcp_height_delta_m':-.010,'approach_clearance_m':.035}
    return common.close_drawer(c)

def run_task(c):
    for name,fn in [('open_drawer',common.open_drawer),('put_target',put_target),('close_drawer',close_drawer)]:
        began=time.monotonic();start=c.frames;fn(c)
        c.report.setdefault('phase_timing',{})[name]={'wall_s':time.monotonic()-began,'frames':c.frames-start};c.save()
    return evaluate(c)
