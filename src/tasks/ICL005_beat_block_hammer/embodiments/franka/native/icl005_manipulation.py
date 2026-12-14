"""Franka handle pinch and calibrated head-face targeting from measured poses."""
import hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from icl005_manipulation_geometry import GRASP_LOCAL_M,hammer_rotation_for_heading,hammer_collision_vertices
from icl005_strike_contract import FACE_CENTER,FACE_POLYGON,BLOCK_HALF_HEIGHT,strike_contact_metrics

def quaternion(matrix):return np.roll(Rotation.from_matrix(matrix).as_quat(),1).tolist()

def perform_hammer_task(audit,rm,robot,r,move,execute,current,set_grip,set_orientation,report,save,table_z):
    report['hammer_motion_revision']='measured_block_guided_strike_v2'
    report['hammer_motion_source_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    save()
    hp,hr=audit.pose('hammer');initial=hp.copy();initial_rotation=hr.copy()
    down=np.array([0.,0.,-1.]);handle=hr[:,1];closing=np.cross(down,handle);closing/=np.linalg.norm(closing)
    # Franka closes along hand Y and approaches along hand +Z.
    er=np.column_stack((np.cross(closing,down),closing,down))
    grasp=hp+hr@GRASP_LOCAL_M
    report['grasp_target_tcp']=grasp.tolist();report['grasp_orientation']=quaternion(er);save()
    set_orientation(quaternion(er));move(grasp+[0,0,.12],'approach');move(grasp,'grasp')
    stable=0
    for value in np.linspace(r['gripper_open_m'],r['gripper_close_m'],45):
        set_grip(float(value));execute(current(),'close')
        stable=stable+1 if np.all(audit.last_forces>.02) else 0
        if stable>=5:break
    audit.grasp_validation={'passed':stable>=5,'finger_force_n':audit.last_forces.tolist(),'stable_frames':stable,
                            'stabilization':'native fixed joint after measured bilateral wood contact, matching reference T05'}
    report['grasp_contact']=audit.grasp_validation;save()
    relative=audit.attach();rp,rr=relative
    def hand_target(center,rotation,phase):
        hand_rotation=rotation@rr.T
        hand_position=center-hand_rotation@rp
        # Runner move accepts TCP, translating +Z in world for a down-facing hand.
        # Correct arbitrary wrist rotations by cancelling its historical world-Z conversion.
        set_orientation(quaternion(hand_rotation))
        move(hand_position-[0,0,r['tcp_offset_m']],phase)
    center,rotation=audit.pose('hammer')
    hand_target(center+[0,0,.18],rotation,'lift')
    report['hammer_lift_m']=float(audit.pose('hammer')[0][2]-initial[2]);save()
    if report['hammer_lift_m']<.04:raise RuntimeError('Hammer did not lift')
    strike_rotation=hammer_rotation_for_heading(90.)
    hand_target(audit.pose('hammer')[0],strike_rotation,'reorient')
    bp,br=audit.pose('block');normal=br[:,2]
    surface=bp+normal*BLOCK_HALF_HEIGHT
    for phase,height in [('approach_block',.10),('strike',-.0015),('retreat_block',.10)]:
        # Short descending waypoints reduce the joint-space arc and contact overshoot.
        # Re-read the real block before every segment, including any small physical drift.
        heights=(.05,.025,.010,.003,height) if phase=='strike' else (height,)
        for waypoint_height in heights:
            bp,br=audit.pose('block');normal=br[:,2];surface=bp+normal*BLOCK_HALF_HEIGHT
            center=surface+normal*waypoint_height-strike_rotation@FACE_CENTER
            if phase=='strike':
                report.setdefault('strike_waypoint_targets',[]).append({'height_m':waypoint_height,'measured_block_position_m':bp.tolist(),'hammer_center_target_m':center.tolist()})
            hand_target(center,strike_rotation,'strike_guided' if phase=='strike' else phase)
            if phase=='strike' and audit.impact_passed:break
        if phase=='strike':
            for _ in range(12):execute(current(),'strike_hold')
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
                if geometry['area_coverage']<.9 or geometry['normal_alignment_cos']<np.cos(np.deg2rad(10)):break
                gap=float(np.mean(polygon[:,2])-BLOCK_HALF_HEIGHT)
                # At most1mm per correction; stop at2.5mm measured face penetration.
                correction=min(.001,max(0.,gap+.0025))
                if correction<.00005:break
                adjustments.append({'attempt':attempt+1,'measured_gap_m':gap,'inward_correction_m':correction})
                hand_target(measured_center-block_normal*correction,strike_rotation,'strike_load_adjust')
                for _ in range(12):execute(current(),'strike_load_hold')
            report['strike_load_adjustments']=adjustments
            report['impact']=audit.best_impact;save()
            if not audit.impact_passed:raise RuntimeError('No qualified functional-face contact; see contact_samples.jsonl')
    # Put the hammer back in its original supported orientation and location.
    center=initial.copy();center[2]=table_z-float((hammer_collision_vertices()@initial_rotation.T)[:,2].min())+.003
    hand_target(center+[0,0,.18],strike_rotation,'carry_return')
    hand_target(center+[0,0,.18],initial_rotation,'reorient_return')
    hand_target(center,initial_rotation,'place')
    audit.release();set_grip(r['gripper_open_m'])
    for _ in range(20):execute(current(),'release')
    hand_target(center+[0,0,.15],initial_rotation,'retreat')
    report['placement']={'released':True,'final_hammer_pose':audit.object_pose('hammer')};save()
