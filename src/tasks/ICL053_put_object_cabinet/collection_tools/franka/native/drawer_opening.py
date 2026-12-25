"""Preflight one continuous approach, pinch, pull, and released-handle exit."""
import time
import numpy as np
from scipy.spatial.transform import Rotation
from contact_kinematics import _prepare_push

def prepare(c):
    rotation=Rotation.from_euler('z',c.cab['rotate_z_deg'],degrees=True).as_matrix()
    origin=np.r_[c.cab['pos_xy'],.767+.8032590483865325*c.cab['scale_z']]
    opening=float(np.asarray(c.fixture.get_joint_positions())[1])
    h=origin+rotation@np.array([-.4574335*.22-opening,0,.203581*.16])
    outward=-rotation[:,0];distance=max(.005,.12-opening)
    approach=[.07]+np.linspace(.07,.001,6)[1:].tolist()
    pull=(.001+np.linspace(distance/12,distance,12)).tolist()
    retreat=(pull[-1]+np.linspace(.015,.06,4)).tolist()
    attempts=[];preferred=c.drawer_arm
    import json
    profile_path=c.TASK/'configs/control_profiles.json'
    profile=json.loads(profile_path.read_text()).get(c.source_case,{}) if profile_path.exists() else {}
    via_ready=bool(profile.get('drawer_approach_via_ready'))
    for side in [preferred,'right' if preferred=='left' else 'left']:
        for roll in (1.,-1.):
            y=np.array([0.,0.,roll]);tool=np.column_stack([np.cross(y,rotation[:,0]),y,rotation[:,0]])
            goals=[h+outward*d-tool@np.array([0,0,c.r['tcp_offset_m']]) for d in approach+pull+retreat]
            for candidate in range(3):
                began=time.monotonic()
                try:
                    bridge=None;seed=np.asarray(c.rm.get_joint(c.robots[side])[0])
                    if via_ready:
                        ready=np.array([0.,-.785,0.,-2.356,0.,1.571,.785])
                        bridge=c.rm.planner[c.robots[side].robot_name].plan_joint(seed,ready)
                        if bridge['status']!='Success':raise RuntimeError('No collision-checked ready bridge for handle approach')
                        seed=ready
                    paths=_prepare_push(c,side,goals,tool,seed,global_approach=True,start_from_seed=via_ready)
                    if bridge is not None:
                        paths[0][0]['position']=np.concatenate([bridge['position'],paths[0][0]['position']])
                    attempts.append({'arm':side,'roll_sign':roll,'candidate':candidate,'passed':True,'waypoints':len(paths),'wall_s':time.monotonic()-began})
                    c.drawer_arm=side;c.handle_roll_sign=roll
                    c.opening_plan={'case':c.source_case,'arm':side,'roll':roll,'paths':paths,'attempts':attempts}
                    return attempts
                except RuntimeError as exc:
                    attempts.append({'arm':side,'roll_sign':roll,'candidate':candidate,'passed':False,'error':str(exc),'wall_s':time.monotonic()-began})
    c.opening_plan=None
    raise RuntimeError('No continuous full opening and exit path: '+str(attempts))

def run(c):
    plan=getattr(c,'opening_plan',None)
    if not plan or plan['case']!=c.source_case:
        raise RuntimeError('Missing source-matched complete opening preflight')
    s=plan['arm'];paths=plan['paths'];c.grips[s]=.04
    c.run_path(s,paths[0][0],'handle_approach')
    c.run_path(s,{'status':'Success','position':np.concatenate([p['position'] for p,g in paths[1:6]])},'handle_engage')
    if np.linalg.norm(c.hand(s)[0]-paths[5][1])>.025:raise RuntimeError('Continuous handle engage tracking error')
    c.grips[s]=0.;c.tick('pinch_handle',18)
    c.report.setdefault('drawer_initial_m',float(np.asarray(c.fixture.get_joint_positions())[1]))
    for path,goal in paths[6:18]:
        c.run_path(s,path,'pull_drawer',duration=.2)
        if np.linalg.norm(c.hand(s)[0]-goal)>.025:raise RuntimeError('Continuous drawer pull tracking error')
        c.report['drawer_max_open_m']=max(c.report.get('drawer_max_open_m',0.),float(np.asarray(c.fixture.get_joint_positions())[1]));c.save()
    opening=float(np.asarray(c.fixture.get_joint_positions())[1])
    if opening<.095:raise RuntimeError('Physical drawer pull failed: '+str(opening))
    c.drawer_contact_seed=np.asarray(c.rm.get_joint(c.robots[s])[0]).copy()
    c.grips[s]=.04;c.tick('release_handle',9)
    nearest='left' if c.cab['pos_xy'][0]<0 else 'right'
    direct_lateral=c.source_case.startswith('hard/') and s!=nearest
    if direct_lateral:
        hp,hr=c.hand(s);rot=Rotation.from_euler('z',c.cab['rotate_z_deg'],degrees=True).as_matrix()
        sideways=rot[:,1].copy();toward_base=np.asarray(c.robots[s].entity_origin_pose[:3])-hp
        if sideways@toward_base<0:sideways=-sideways
        goals=[hp+sideways*.11*i/6 for i in range(1,7)]
        parts=_prepare_push(c,s,goals,hr,np.asarray(c.rm.get_joint(c.robots[s])[0]),position_tolerance=.005)
        c.run_path(s,{'status':'Success','position':np.concatenate([part['position'] for part,g in parts])},'clear_handle_lateral')
        exit_error=float(np.linalg.norm(c.hand(s)[0]-goals[-1]))
    else:
        c.run_path(s,{'status':'Success','position':np.concatenate([p['position'] for p,g in paths[18:]])},'clear_handle')
        exit_error=float(np.linalg.norm(c.hand(s)[0]-paths[-1][1]))
    grip=np.asarray(c.rm.get_end_effector_real_val(c.robots[s])[0])
    released=bool(np.max(np.abs(grip-.04))<.005 and float(c.fixture.get_joint_positions()[1])>.02)
    c.report['handle_exit']={'policy':'direct_lateral' if direct_lateral else 'straight_then_optional_lateral','waypoint_error_m':exit_error,'gripper_measured_m':grip.tolist(),'actual_release_passed':released,'next':'collision-checked home plan from actual joints'}
    if not released:raise RuntimeError('Actual handle release/open drawer check failed')
    if exit_error>.025 and not direct_lateral:
        hp,hr=c.hand(s);rot=Rotation.from_euler('z',c.cab['rotate_z_deg'],degrees=True).as_matrix()
        sideways=rot[:,1].copy();toward_base=np.asarray(c.robots[s].entity_origin_pose[:3])-hp
        if sideways@toward_base<0:sideways=-sideways
        goals=[hp+sideways*.065*i/4 for i in (1,2,3,4)]
        parts=_prepare_push(c,s,goals,hr,np.asarray(c.rm.get_joint(c.robots[s])[0]),position_tolerance=.005)
        c.run_path(s,{'status':'Success','position':np.concatenate([part['position'] for part,g in parts])},'clear_handle_lateral')
        c.report['handle_exit']['lateral_clearance_m']=(sideways*.065).tolist()
    c.run_path(s,c.rm.planner[c.robots[s].robot_name].plan_joint(c.rm.get_joint(c.robots[s])[0],c.home[s]),'park_drawer_arm')
    c.report['drawer_open_after_park_m']=float(c.fixture.get_joint_positions()[1])
    if c.report['drawer_open_after_park_m']<.02:raise RuntimeError('Drawer opening lost during released-arm exit')
