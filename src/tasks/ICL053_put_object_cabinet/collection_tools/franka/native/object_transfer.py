"""Choose a cube grasp branch only after checking the full intended transfer.
No object/fixture transforms are changed; all paths use the current collision world.
"""
import time
import numpy as np
from scipy.spatial.transform import Rotation
from contact_kinematics import _prepare_push

def prepare(c,position,preferred_tool,destination):
    side=c.object_arm;seed=np.asarray(c.rm.get_joint(c.robots[side])[0]);offset=np.array([0.,0.,c.r['tcp_offset_m']])
    rejected=[]
    for angle in (0.,np.pi,np.pi/2,-np.pi/2,np.pi/4,-np.pi/4):
        flip=bool(abs(angle-np.pi)<1e-8)
        tool=preferred_tool@Rotation.from_euler('z',angle).as_matrix()
        # The nominal TCP is the cube center; execution remeasures the actual
        # held offset. Check every stage to reject terminal wrist branches early.
        approach=position+[0,0,.09]-tool@offset
        grasp=position-tool@offset
        lift=position+[0,0,.10]-tool@offset
        safe=destination+[0,0,.19]-tool@offset
        high_start=lift.copy();high_start[2]=safe[2]
        above=destination+[0,0,.07]-tool@offset
        place=destination-tool@offset
        goals=[approach];start=approach
        for end in (grasp,lift,high_start,safe,above,place):
            n=max(1,int(np.ceil(np.linalg.norm(end-start)/.015)))
            goals.extend([start+(end-start)*i/n for i in range(1,n+1)]);start=end
        for candidate in range(3):
            began=time.monotonic()
            try:
                paths=_prepare_push(c,side,goals,tool,seed,global_approach=True)
                c.grasp_plan={'case':c.source_case,'arm':side,'tool':tool,'approach_path':paths[0][0]}
                c.report['grasp_transfer_preflight']={'arm':side,'jaw_flipped_180deg':flip,'jaw_rotation_rad':angle,'waypoints':len(paths),'candidate':candidate,'rejected':rejected,'wall_s':time.monotonic()-began,'initial_layout_changed':bool(c.effective.get('layout_adjustment'))}
                return tool
            except RuntimeError as exc:
                rejected.append({'flipped':flip,'jaw_rotation_rad':angle,'candidate':candidate,'error':str(exc),'wall_s':time.monotonic()-began})
    c.grasp_plan=None
    raise RuntimeError('No grasp branch with fully checked cube transfer: '+str(rejected))

def prepare_hard(c,center,preferred_tool,target_position,target_rotation,destination_fn):
    """Check the real-object grasp offset and gradual placement yaw before moving."""
    from scipy.spatial.transform import Slerp
    search_started=time.monotonic()
    original_center=np.asarray(center).copy()
    points=np.asarray(c.target_geometry['vertices_m'])@target_rotation.T
    full_width=float(np.ptp(points@preferred_tool[:,1]))
    if full_width>.075:
        c.report['wide_target_grasp_policy']={'full_hull_width_m':full_width,'policy':'centered low contact and gradual closure; original source pose unchanged'}
    preferred_side=c.object_arm;offset=np.array([0.,0.,c.r['tcp_offset_m']]);rejected=[]
    destination,desired_object,turn=destination_fn(c,target_rotation,preferred_tool)
    sides=(preferred_side,'left' if preferred_side=='right' else 'right')
    angles=(0.,np.pi,.262,-.262,.524,-.524,.785,-.785)
    searches=[(side,0.,angle) for side in sides for angle in (0.,np.pi)]
    searches += [(side,height,angle) for height in (0.,.006,.010) for side in sides for angle in angles if not (height==0. and angle in (0.,np.pi))]
    for side,height_increment,jaw_angle in searches:
        seed=np.asarray(c.rm.get_joint(c.robots[side])[0]);approach_bridge=None
        if c.effective.get('control_profile',{}).get('approach_via_ready'):
            ready=np.array([0.,-.785,0.,-2.356,0.,1.571,.785])
            planner=c.rm.planner[c.robots[side].robot_name]
            approach_bridge=planner.plan_joint(seed,ready)
            if approach_bridge['status']!='Success':
                rejected.append({'arm':side,'error':'No collision-checked measured-to-ready approach bridge'})
                continue
            seed=ready
        center=original_center+np.array([0.,0.,height_increment])
        flip=bool(abs(jaw_angle-np.pi)<1e-6)
        tool=preferred_tool@Rotation.from_euler('z',jaw_angle).as_matrix()
        if side!=preferred_side:tool=tool@np.diag([-1.,-1.,1.])
        points=np.asarray(c.target_geometry['vertices_m'])@target_rotation.T
        width=float(np.ptp(points@tool[:,1]))
        if width>.0805:continue
        relative=tool.T@(target_position-center)+offset
        relative_rotation=tool.T@target_rotation
        desired_hand=desired_object@relative_rotation.T
        handgoal=destination-desired_hand@relative
        approach=center+[0,0,.10]-tool@offset;grasp=center-tool@offset;lift=grasp+[0,0,.10]
        safe_z=max(handgoal[2]+.19,lift[2]+.12)
        high_start=lift.copy();high_start[2]=safe_z
        safe=np.array([handgoal[0],handgoal[1],safe_z]);above=handgoal+[0,0,.07]
        goals=[approach];rotations=[tool];start=approach;start_rot=tool
        # Grasp qualification checks contact and vertical clearance. The
        # actual held transform is measured before any cabinet transfer;
        # plan_held_placement then collision-checks all transfer/descent
        # options. A guessed held transform must not reject a valid grasp.
        for end,end_rot in ((grasp,tool),(lift,tool),(high_start,tool)):
            angle=float(Rotation.from_matrix(start_rot.T@end_rot).magnitude())
            n=max(1,int(np.ceil(np.linalg.norm(end-start)/.015)),int(np.ceil(angle/.10)))
            turns=Slerp([0.,1.],Rotation.from_matrix(np.stack([start_rot,end_rot])))(np.arange(1,n+1)/n).as_matrix()
            goals.extend([start+(end-start)*i/n for i in range(1,n+1)]);rotations.extend(turns)
            start=end;start_rot=end_rot
        for candidate in range(2):
            if time.monotonic()-search_started>180:
                c.report['grasp_search_timeout']={'wall_s':time.monotonic()-search_started,'rejected':rejected}
                c.save()
                raise RuntimeError('Hard grasp search exceeded 180-second candidate budget: '+str(rejected[-3:]))
            began=time.monotonic()
            from run_guard import atomic_json
            atomic_json(c.RUNTIME/'grasp_search_progress.json',{'case':c.source_case,'arm':side,'height_increment_m':height_increment,'jaw_angle_rad':jaw_angle,'candidate':candidate,'rejected_count':len(rejected),'elapsed_s':began-search_started,'last_rejection':rejected[-1] if rejected else None})
            try:
                paths=_prepare_push(c,side,goals,tool,seed,global_approach=True,rotations=rotations,start_from_seed=approach_bridge is not None)
                if approach_bridge is not None:
                    paths[0][0]['position']=np.concatenate([approach_bridge['position'],paths[0][0]['position']])
                    c.report['grasp_approach_bridge']={'arm':side,'via':'panda_ready','both_legs_collision_checked':True,'joints':seed.tolist()}
                previous_side=c.object_arm;c.object_arm=side
                if previous_side!=side:
                    c.report.setdefault('arm_assignment_changes',[]).append({'phase':'object_preflight','from':previous_side,'to':side,'reason':'Preferred arm has no fully checked real-target transfer'})
                    if 'arm_assignment' in c.report:c.report['arm_assignment']['object']=side
                c.grasp_plan={'case':c.source_case,'arm':side,'tool':tool,'approach_path':paths[0][0],'center':center.copy()}
                c.report['grasp_transfer_preflight']={'preflight_scope':'grasp_and_vertical_clearance; actual-held full transfer planned before execution','real_target':c.target_spec['name'],'arm':side,'jaw_flipped_180deg':flip,'waypoints':len(paths),'placement_yaw_rad':float(turn),'candidate':candidate,'jaw_angle_rad':jaw_angle,'grasp_width_m':width,'grasp_height_increment_m':height_increment,'rejected':rejected,'wall_s':time.monotonic()-began,'initial_layout_changed':bool(c.effective.get('layout_adjustment'))}
                return tool
            except RuntimeError as exc:
                rejected.append({'arm':side,'height_increment_m':height_increment,'flipped':flip,'candidate':candidate,'error':str(exc),'wall_s':time.monotonic()-began})
    c.grasp_plan=None
    raise RuntimeError('No real-target grasp branch with fully checked transfer: '+str(rejected))

def plan_held_placement(c,options,descent_only=False):
    """Plan from the measured held-object transform, including the whole descent."""
    from scipy.spatial.transform import Slerp
    side=c.object_arm;hp,hr=c.hand(side);pp,pr=c.pose('target');relative=hr.T@(pp-hp)
    seed=np.asarray(c.rm.get_joint(c.robots[side])[0]);rejected=[]
    options=options[:20]
    if not options:raise RuntimeError('No actual-held target orientation fits exposed drawer')
    import json
    body=json.loads((c.TASK/'configs/cabinet_static_body_bounds.json').read_text())
    cabinet_top=.767+.8032590483865325*c.cab['scale_z']+float(body['high_m_unscaled'][2])*c.cab['scale_z']
    held_world=np.asarray(c.target_geometry['vertices_m'])@pr.T+pp
    below_hand=max(.14,float(hp[2]-held_world[:,2].min()))
    shared_safe_z=max(float(hp[2]),max(float(opt['hand_goal'][2]+.07) for opt in options),cabinet_top+.03+below_hand)
    c.report.setdefault('geometry_based_transfer_clearance',[]).append({'cabinet_top_world_m':cabinet_top,'hand_or_object_below_hand_m':below_hand,'minimum_above_cabinet_m':.03,'safe_hand_z_m':shared_safe_z,'descent_only':descent_only})
    common_paths={}
    for option in options:
        from run_guard import atomic_json
        atomic_json(c.RUNTIME/'placement_search_progress.json',{'case':c.source_case,'descent_only':descent_only,'rejected_count':len(rejected),'yaw_rad':option['yaw_rad'],'y_shift_m':option['y_shift_m'],'last_rejection':rejected[-1] if rejected else None})
        handgoal=np.asarray(option['hand_goal']);desired=np.asarray(option['hand_rotation'])
        safe_z=shared_safe_z;escape=hp.copy()
        nearest='left' if pp[0]<0 else 'right'
        needs_escape=not descent_only and side!=nearest and pp[1]<-.14
        if needs_escape:escape[1]=max(float(hp[1]),-.14)
        if needs_escape and abs(pp[0])>.30 and pp[0]*c.cab['pos_xy'][0]<0:escape[0]=float(np.clip(hp[0],-.20,.20))
        up=escape.copy();up[2]=safe_z
        high=np.array([handgoal[0],handgoal[1],safe_z])
        stages=[] if descent_only else ([('cube_transfer_escape',escape,hr)] if needs_escape else [])+[('cube_transfer_lift',up,hr)]
        stages += [('cube_transfer_high',high,desired),('cube_above_drawer',handgoal+[0,0,.07],desired),('cube_place',handgoal,desired)]
        goals=[];rotations=[];ranges=[];start=hp;start_rot=hr
        for phase,end,end_rot in stages:
            angle=float(Rotation.from_matrix(start_rot.T@end_rot).magnitude());distance=float(np.linalg.norm(end-start))
            if distance<.001 and angle<.005:continue
            n=max(1,int(np.ceil(distance/.015)),int(np.ceil(angle/.10)))
            turns=Slerp([0.,1.],Rotation.from_matrix(np.stack([start_rot,end_rot])))(np.arange(1,n+1)/n).as_matrix()
            begin=len(goals);goals.extend([start+(end-start)*i/n for i in range(1,n+1)]);rotations.extend(turns)
            ranges.append((phase,begin,len(goals),end));start=end;start_rot=end_rot
        began=time.monotonic()
        try:
            # Select a collision-aware redundant arm branch at safe height.
            # Keeping the grasp's local IK branch over the cabinet can cause
            # a self collision even when the same Cartesian placement is valid.
            planned=[];stage_seed=seed.copy()
            for phase,begin,end,goal in ranges:
                if phase in ('cube_transfer_high','cube_above_drawer'):
                    rot=rotations[end-1];quat=Rotation.from_matrix(rot).as_quat()
                    planner=c.rm.planner[c.robots[side].robot_name]
                    path=planner.plan_path(stage_seed,np.r_[goal,quat[3],quat[:3]].tolist(),c.robots[side].entity_origin_pose)
                    if path['status']!='Success':raise RuntimeError('No collision-checked safe-height transfer branch')
                    q=np.asarray(path['position'])[-1]
                    fp,fr=c.contact_kinematics.fk(q,np.asarray(c.robots[side].entity_origin_pose,dtype=float))
                    if np.linalg.norm(fp-goal)>.005 or Rotation.from_matrix(fr@rot.T).magnitude()>.02:
                        raise RuntimeError('Safe-height transfer branch failed FK check')
                else:
                    common_phase=phase in ('cube_transfer_escape','cube_transfer_lift')
                    if common_phase and phase in common_paths:path=common_paths[phase]
                    else:
                        prepared=_prepare_push(c,side,goals[begin:end],desired,stage_seed,rotations=rotations[begin:end],start_from_seed=True,position_tolerance=.005)
                        path={'status':'Success','position':np.concatenate([part['position'] for part,g in prepared])}
                        if common_phase:common_paths[phase]=path
                planned.append({'phase':phase,'path':path,'goal':goal})
                stage_seed=np.asarray(path['position'])[-1]
            receipt={key:option[key] for key in ('yaw_rad','y_shift_m','palm_depth_projection','destination_world')}
            receipt.update(arm=side,waypoints=len(goals),rejected=rejected,wall_s=time.monotonic()-began,measured_grasp_relative_m=relative.tolist(),descent_only=descent_only)
            c.report.setdefault('held_transfer_preflight',[]).append(receipt)
            return planned,option,relative
        except RuntimeError as exc:
            if phase in ('cube_transfer_escape','cube_transfer_lift'):
                c.report['shared_held_clearance_failure']={'phase':phase,'error':str(exc),'candidate_independent':True}
                raise RuntimeError('Shared initial held clearance failed: '+str(exc)) from exc
            rejected.append({'yaw_rad':option['yaw_rad'],'y_shift_m':option['y_shift_m'],'error':str(exc)[:1000],'wall_s':time.monotonic()-began})
    raise RuntimeError('No measured held-target placement path: '+str(rejected))
