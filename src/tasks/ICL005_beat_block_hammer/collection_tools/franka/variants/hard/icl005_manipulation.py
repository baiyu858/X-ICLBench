"""Franka handle pinch and calibrated head-face targeting from measured poses."""
import hashlib
from pathlib import Path
import yaml
import numpy as np
from scipy.spatial.transform import Rotation
from icl005_manipulation_geometry import GRASP_LOCAL_M,hammer_rotation_for_heading,hammer_collision_vertices
from icl005_strike_contract import FACE_CENTER,FACE_POLYGON,BLOCK_HALF_HEIGHT,strike_contact_metrics

def quaternion(matrix):return np.roll(Rotation.from_matrix(matrix).as_quat(),1).tolist()

def close_with_contact(audit,r,execute,current,set_grip):
    stable=0
    profile=yaml.safe_load((Path(__file__).parent/'configs/motion.yml').read_text())
    for value in np.linspace(r['gripper_open_m'],r['gripper_close_m'],int(profile['gripper_ramp_frames'])):
        set_grip(float(value));execute(current(),'close')
        stable=stable+1 if np.all(audit.last_forces>.02) else 0
        if stable>=5:break
    hold_frames=0;hold_target=current().copy()
    while stable<5 and hold_frames<15:
        execute(hold_target,'close');hold_frames+=1
        stable=stable+1 if np.all(audit.last_forces>.02) else 0
    return stable,hold_frames

def perform_hammer_task(audit,rm,robot,r,move,execute,current,set_grip,set_orientation,report,save,table_z,*,panda,side):
    report['hammer_motion_revision']='distance_dual_collision_vertical_v3_20261114'
    report['hammer_motion_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    save()
    hp,hr=audit.pose('hammer');initial=hp.copy();initial_rotation=hr.copy()
    from icl005_franka_planning import top_grasp
    for correction in range(3):
        hp,hr=audit.pose('hammer')
        grasp,er,_=top_grasp(hp,hr,r['tcp_offset_m'],report['task_strategy']['grasp_flip'])
        report['grasp_target_tcp']=grasp.tolist();report['grasp_orientation']=quaternion(er);save()
        approach_height=report['task_strategy'].get('approach_height_m',.12)
        set_orientation(quaternion(er));move(grasp+[0,0,approach_height],'approach' if correction==0 else 'reapproach',vertical_to=grasp)
        move(grasp,'grasp',linear=True)
        now,now_rotation=audit.pose('hammer')
        drift=float(np.linalg.norm(now-hp));angle=float(Rotation.from_matrix(hr.T@now_rotation).magnitude())
        report.setdefault('grasp_pose_rechecks',[]).append({'correction':correction,'drift_m':drift,'rotation_rad':angle});save()
        if drift<=.012 and angle<=np.deg2rad(15):break
        move(grasp+[0,0,.12],'grasp_recovery_retreat',linear=True)
    else:raise RuntimeError('Hammer moved during vertical descent after two pose corrections')
    # Retain the exact five-frame contact gate; late contact needs a bounded
    # hold after the closing sweep, rather than a lower acceptance threshold.
    stable,hold_frames=close_with_contact(audit,r,execute,current,set_grip)
    audit.grasp_validation={'passed':stable>=5,'finger_force_n':audit.last_forces.tolist(),'stable_frames':stable,
                            'stabilization':'native fixed joint after measured bilateral wood contact, matching reference T05'}
    audit.grasp_validation['post_close_hold_frames']=hold_frames
    report['grasp_contact']=audit.grasp_validation;save()
    panda.pickup_joint_seed=np.asarray(current()).copy()
    relative=audit.attach();rp,rr=relative
    audit.attachment_relative=relative
    panda.held_relative=relative
    hp,hr=audit.pose('hammer')
    panda.support_contact_bottom=float((hammer_collision_vertices()@hr.T+hp)[:,2].min())
    # Leave the measured support contact vertically before native trajectory
    # optimization. The initial PhysX-supported mesh can be ~0.5 mm inside its
    # contact shell; this is an escape from existing contact, not a transfer.
    ep,er=audit.hand();set_orientation(quaternion(er))
    move(ep+[0.,0.,.006]-[0.,0.,r['tcp_offset_m']],'support_escape_lift',linear=True)
    from icl005_attached_planning import attach_hammer,choose_native_heading
    planner=rm.planner[robot.robot_name]
    attachment_managers,sphere_count=attach_hammer(planner,relative,current())
    report['carried_hammer_collision_spheres']=sphere_count;save()
    strike_rotation=choose_native_heading(audit,planner,robot,current(),initial,initial_rotation,table_z,
                                         report['task_strategy']['heading_deg'],report,save)
    def hand_target(center,rotation,phase,linear=False,vertical_to=None):
        hand_rotation=rotation@rr.T
        hand_position=center-hand_rotation@rp
        # Runner move accepts TCP, translating +Z in world for a down-facing hand.
        # Correct arbitrary wrist rotations by cancelling its historical world-Z conversion.
        set_orientation(quaternion(hand_rotation))
        lower=None if vertical_to is None else vertical_to-hand_rotation@rp-[0,0,r['tcp_offset_m']]
        move(hand_position-[0,0,r['tcp_offset_m']],phase,linear=linear,vertical_to=lower)
    center,rotation=audit.pose('hammer')
    hand_target(center+[0,0,.18],rotation,'lift')
    report['hammer_lift_m']=float(audit.pose('hammer')[0][2]-initial[2]);save()
    if report['hammer_lift_m']<.04:raise RuntimeError('Hammer did not lift')
    hand_target(audit.pose('hammer')[0],strike_rotation,'reorient')
    bp,br=audit.pose('block');normal=br[:,2]
    surface=bp+normal*BLOCK_HALF_HEIGHT
    for phase,height in [('approach_block',.10),('strike',-.0015),('retreat_block',.10)]:
        # Short descending waypoints reduce the joint-space arc and contact overshoot.
        # Re-read the real block before every segment, including any small physical drift.
        heights=(.010,height) if phase=='strike' else (height,)
        for waypoint_height in heights:
            bp,br=audit.pose('block');normal=br[:,2];surface=bp+normal*BLOCK_HALF_HEIGHT
            center=surface+normal*waypoint_height-strike_rotation@FACE_CENTER
            if phase=='strike':
                report.setdefault('strike_waypoint_targets',[]).append({'height_m':waypoint_height,'measured_block_position_m':bp.tolist(),'hammer_center_target_m':center.tolist()})
            lower=surface-normal*.0015-strike_rotation@FACE_CENTER if phase=='approach_block' else None
            hand_target(center,strike_rotation,'strike_guided' if phase=='strike' else phase,
                        linear=phase in ('strike','retreat_block'),vertical_to=lower)
            if phase=='strike' and audit.impact_passed:break
        if phase=='strike':
            profile=yaml.safe_load((Path(__file__).parent/'configs/motion.yml').read_text())
            for _ in range(int(profile['strike_hold_frames'])):execute(current(),'strike_hold')
            # A nominal endpoint may only touch the PhysX contact shell without
            # loading the face. Correct from measured geometry; never relax acceptance.
            adjustments=[]
            for attempt in range(4):
                if audit.impact_passed:break
                measured_center,measured_rotation=audit.pose('hammer')
                block_center,block_rotation=audit.pose('block')
                block_normal=block_rotation[:,2]
                polygon=(measured_center+FACE_POLYGON@measured_rotation.T-block_center)@block_rotation
                geometry=strike_contact_metrics(measured_center,measured_rotation,block_center,block_rotation)
                if geometry['area_coverage']<.9 or geometry['normal_alignment_cos']<np.cos(np.deg2rad(30)):break
                gap=float(np.mean(polygon[:,2])-BLOCK_HALF_HEIGHT)
                # At most1mm per correction; stop at2.5mm measured face penetration.
                correction=min(.001,max(0.,gap+.0025))
                if correction<.00005:break
                adjustments.append({'attempt':attempt+1,'measured_gap_m':gap,'inward_correction_m':correction})
                hand_target(measured_center-block_normal*correction,strike_rotation,'strike_load_adjust',linear=True)
                for _ in range(int(profile['strike_load_hold_frames'])):execute(current(),'strike_load_hold')
            report['strike_load_adjustments']=adjustments
            report['impact']=audit.best_impact;save()
            if not audit.impact_passed:raise RuntimeError('No qualified functional-face contact; see contact_samples.jsonl')
    # Put the hammer back in its original supported orientation and location.
    center=initial.copy();center[2]=table_z-float((hammer_collision_vertices()@initial_rotation.T)[:,2].min())+.003
    hand_target(center+[0,0,.18],strike_rotation,'carry_return')
    hand_target(center+[0,0,.18],initial_rotation,'reorient_return',vertical_to=center)
    hand_target(center,initial_rotation,'place',linear=True)
    audit.release();set_grip(r['gripper_open_m'])
    for manager in attachment_managers:manager.detach('attached_object')
    panda.held_relative=None
    for _ in range(int(profile['release_frames'])):execute(current(),'release')
    hand_target(center+[0,0,.15],initial_rotation,'retreat',linear=True)
    report['placement']={'released':True,'final_hammer_pose':audit.object_pose('hammer')};save()
