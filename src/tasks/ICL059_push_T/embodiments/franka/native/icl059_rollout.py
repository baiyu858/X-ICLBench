"""Closed Franka fingers push the actual rigid T; measured-state feedback only."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from push_t_policy import push_proposal,evaluate_alignment
from icl059_motion import action_targets

def plan_contact_segment(backend,seed,goal,base,phase):
    """Optimize contact travel along a tool axis, then restore free-space costs."""
    from curobo.types import ToolPoseCriteria
    motion=backend.motion_planner
    default={frame:ToolPoseCriteria(device_cfg=backend.device_cfg) for frame in motion.tool_frames}
    criteria=dict(default)
    for frame in criteria:
        criteria[frame]=ToolPoseCriteria(terminal_pose_convergence_tolerance=[.0008,.02],device_cfg=backend.device_cfg)
    # Tool X follows the horizontal push; tool Z follows vertical approach/lift.
    axis='x' if phase in ('push','backoff') else 'z'
    # Equivalent to linear_motion(), with the backend's explicit device.
    if phase in ('contact','push','backoff','clear'):criteria[backend.ee_link]=ToolPoseCriteria(
        terminal_pose_convergence_tolerance=[.0008,.02],
        non_terminal_pose_convergence_tolerance=[.002,.04],
        terminal_pose_axes_weight_factor=[1,1,1,1,1,1],
        non_terminal_pose_axes_weight_factor=[0,1,1,1,1,1] if axis=='x' else [1,1,0,1,1,1],
        project_distance_to_goal=True,device_cfg=backend.device_cfg)
    old_graph=backend.use_graph_planner
    try:
        motion.update_tool_pose_criteria(criteria)
        if phase in ('contact','push','backoff','clear'):backend.use_graph_planner=False
        return backend.plan_path(seed,goal,base)
    finally:
        motion.update_tool_pose_criteria(default);backend.use_graph_planner=old_graph

def push_path_quality(backend,points,base,start,end,tool,tcp_offset,*,vertical=False):
    """Screen long strokes for unwanted lifting or sideways arcs before contact."""
    import torch
    from curobo.types import JointState
    full=np.stack([backend._build_cspace_joint_values(q) for q in points])
    js=JointState.from_position(torch.as_tensor(full,dtype=torch.float32,device=backend.device_cfg.device),joint_names=backend.cspace_joint_names)
    poses=backend.motion_planner.compute_kinematics(js).tool_poses.to_dict()[backend.ee_link]
    pos=poses.position.detach().cpu().numpy().reshape(-1,3)
    quat=poses.quaternion.detach().cpu().numpy().reshape(-1,4)
    br=Rotation.from_quat(np.asarray(base[3:])[[1,2,3,0]]).as_matrix()
    rotations=np.einsum('ij,njk->nik',br,Rotation.from_quat(quat[:,[1,2,3,0]]).as_matrix())
    tcp=(pos-np.asarray(backend.frame_bias))@br.T+np.asarray(base[:3])+rotations[:,:,2]*tcp_offset
    delta=np.asarray(end)-start;direction=delta/np.linalg.norm(delta)
    relative=tcp-start;along=relative@direction
    transverse=relative-along[:,None]*direction
    angle=Rotation.from_matrix(np.einsum('ij,njk->nik',tool.T,rotations)).magnitude()
    metrics=dict(max_transverse_m=float(np.max(np.linalg.norm(transverse,axis=1))),
        max_z_error_m=float(np.max(np.abs(tcp[:,2]-start[2]))),
        max_orientation_error_deg=float(np.degrees(angle).max()),
        max_backtracking_m=float(max(0,-np.diff(along).min(initial=0))))
    metrics['passed']=bool(metrics['max_transverse_m']<=.004 and (vertical or metrics['max_z_error_m']<=.003) and
        metrics['max_orientation_error_deg']<=3 and metrics['max_backtracking_m']<=.003)
    return metrics

def stem_descent_footprint_clear(candidate,position,rotation,reach,margin,halfspan=.021,clearance=.002):
    """Keep the closed finite-width fingers outside the adjacent T crossbar."""
    if candidate['contact_edge'] not in (2,4):return True
    contact=rotation.T@(np.asarray(candidate['contact'])-position)
    direction=rotation.T@np.asarray(candidate['direction'])
    start=contact-direction*(reach+margin)
    tangent_extent=abs(direction[0])*reach+abs(direction[1])*halfspan
    return bool(start[0]-tangent_extent>=-.02+clearance)

def finite_face_standoff(candidate,reach,margin,halfspan=.021):
    """Keep the full closed fingers outside an obliquely approached face."""
    direction=np.asarray(candidate['direction']);normal=np.asarray(candidate['contact_normal'])
    cosine=float(np.dot(direction,normal));assert cosine>.5
    lateral=np.array([direction[1],-direction[0],0.])
    support=reach*cosine+halfspan*abs(float(np.dot(lateral,normal)))
    return max(reach+margin,(support+margin)/cosine)

def high_approach_quality(backend,points,base,spheres,minimum_z):
    """Keep the entire closed-finger planning envelope above the T in transit."""
    import torch
    from curobo.types import JointState
    full=np.stack([backend._build_cspace_joint_values(q) for q in points])
    js=JointState.from_position(torch.as_tensor(full,dtype=torch.float32,device=backend.device_cfg.device),joint_names=backend.cspace_joint_names)
    poses=backend.motion_planner.compute_kinematics(js).tool_poses.to_dict()[backend.ee_link]
    pos=poses.position.detach().cpu().numpy().reshape(-1,3)
    quat=poses.quaternion.detach().cpu().numpy().reshape(-1,4)
    br=Rotation.from_quat(np.asarray(base[3:])[[1,2,3,0]]).as_matrix()
    rotations=np.einsum('ij,njk->nik',br,Rotation.from_quat(quat[:,[1,2,3,0]]).as_matrix())
    hand=(pos-np.asarray(backend.frame_bias))@br.T+np.asarray(base[:3])
    bottom=min(float(np.min(hand[:,2]+np.einsum('ni,i->n',rotations[:,2,:],center)-radius)) for center,radius in spheres)
    return dict(minimum_closed_finger_sphere_z_m=bottom,required_minimum_z_m=float(minimum_z),passed=bool(bottom>=minimum_z))

def bounded_vertical_retreat(plan,quality,seed,start,target,max_step,joint_limit):
    """Plan contiguous short lift segments; reject branch jumps before motion."""
    assert 0.<max_step<=.01 and 0.<joint_limit<=.65
    seed=np.asarray(seed).copy();position=np.asarray(start).copy();target=np.asarray(target)
    combined=[seed.copy()];records=[]
    for _ in range(64):
        delta=target-position;remaining=float(np.linalg.norm(delta))
        if remaining<1e-7:return np.asarray(combined),records
        accepted=None;rejections=[]
        for factor in (1.,.5,.25):
            wanted=position+delta*(min(remaining,max_step*factor)/remaining)
            path=plan(seed,wanted)
            if path is None:
                rejections.append(dict(step_m=float(np.linalg.norm(wanted-position)),reason='planner_failed'));continue
            path=np.asarray(path)
            variation=float(np.max(np.sum(np.abs(np.diff(np.vstack([seed,path]),axis=0)),axis=0)))
            metrics=quality(path,position,wanted)
            if variation<=joint_limit and metrics['passed']:
                accepted=(path,wanted,variation,metrics);break
            rejections.append(dict(step_m=float(np.linalg.norm(wanted-position)),max_joint_variation_rad=variation,quality=metrics))
        if accepted is None:raise RuntimeError('No bounded local vertical retreat segment: '+str(rejections))
        path,wanted,variation,metrics=accepted
        combined.extend(path);seed=path[-1].copy()
        records.append(dict(start_tcp_m=position.tolist(),target_tcp_m=wanted.tolist(),max_joint_variation_rad=variation,quality=metrics,rejected_larger_segments=rejections))
        position=wanted
    raise RuntimeError('Bounded local vertical retreat exceeded64segments')

def rollout(env,rm,robots,homes,side,common,layout,report,execute,save,planner,fps):
    from pathlib import Path
    import types,hashlib
    policy_path=Path(__file__).resolve().with_name('push_t_policy.py')
    policy_source=policy_path.read_text();namespace={'__name__':'icl059_live_push_policy','__file__':str(policy_path)}
    exec(compile(policy_source,str(policy_path),'exec'),namespace)
    policy=types.SimpleNamespace(**namespace)
    report['push_policy_runtime_sha256']=hashlib.sha256(policy_source.encode()).hexdigest()
    strategy_file=Path(__file__).resolve().parents[1]/'runtime/strategy_overrides.json'
    overrides=json.loads(strategy_file.read_text()) if strategy_file.exists() else {}
    strategy=report.get('feedback_strategy_request') or overrides.get(report['collection_plan']['source_episode'],{})
    goal_stop_angle_deg=float(strategy.get('goal_stop_angle_deg',6.))
    assert 0.<goal_stop_angle_deg<=6.9  # Source-local stop margin; final independent gate remains7deg.
    precontact_xy_tolerance=float(strategy.get('precontact_xy_tolerance_m',.004))
    assert 0.<precontact_xy_tolerance<=.004
    reactive=strategy.get('mode')=='measured_feedback_short_budget'
    clearance=float(strategy.get('clearance_m',.07)) if reactive else .07
    report['feedback_strategy']=strategy if reactive else 'default_v5_precise'
    lm=env.scene_manager.layout_manager;robot=robots[side];backend=rm.planner[robot.robot_name]
    backend.use_graph_planner=True;offset=common['robot']['tcp_offset_m']
    transit_spheres=[]
    if strategy.get('screen_high_approach'):
        import xml.etree.ElementTree as ET
        config=planner['robot_cfg']['kinematics']
        joints=ET.parse(config['urdf_path']).getroot().findall('joint')
        for link in ('panda_leftfinger','panda_rightfinger'):
            joint=next(j for j in joints if j.find('child').get('link')==link)
            assert joint.find('parent').get('link')=='panda_hand'
            origin=joint.find('origin');xyz=np.array([float(v) for v in origin.get('xyz').split()])
            rot=Rotation.from_euler('xyz',[float(v) for v in origin.get('rpy','0 0 0').split()]).as_matrix()
            axis=np.array([float(v) for v in joint.find('axis').get('xyz').split()])
            for sphere in config['collision_spheres'][link]:
                # Both signs enclose any <=4mm total closed-finger aperture.
                for extension in (0.,.004):transit_spheres.append((xyz+rot@(np.asarray(sphere['center'])+axis*extension),float(sphere['radius'])))
    def pose(label):
        name=lm.get_instance_name(label=label,env_idx=0);p,q=lm.get_instance_pose(inst_name=name,env_idx=0)
        return np.asarray(p),Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).as_matrix()
    maxheight=float(report.get('prior_max_observed_height_m',0.));contact_samples=int(report.get('prior_contact_samples',0))
    def step(q,phase):
        nonlocal maxheight,contact_samples
        execute(np.asarray(q),phase);p,_=pose('t');maxheight=max(maxheight,float(p[2]))
        if maxheight-layout['Rigid']['t'][0]['default_pos'][2]>.01:raise RuntimeError('T lifted during push')
        if 'push' in phase:
            fingers=np.asarray(rm.get_end_effector_real_val(robot)[0]);contact_samples+=1
            if np.sum(np.abs(fingers))>.004:raise RuntimeError('Total finger aperture exceeded4mm during physical push')
    def path_to(seed,tcp,rotation,phase,*,measured_retreat=False):
        # Candidate previews use a future seed, not the current physical TCP.
        # The local lift is only planned at its actual execution boundary.
        if measured_retreat and phase=='clear' and strategy.get('local_clear_step_m'):
            def local_plan(local_seed,local_tcp):
                hand=np.asarray(local_tcp)-rotation@np.array([0.,0.,offset]);quat=Rotation.from_matrix(rotation).as_quat()[[3,0,1,2]]
                result=plan_contact_segment(backend,local_seed,list(hand)+list(quat),robot.entity_origin_pose,phase)
                return np.asarray(result['position']) if result['status']=='Success' else None
            def local_quality(points,start,end):
                return push_path_quality(backend,points,robot.entity_origin_pose,start,end,rotation,offset,vertical=True)
            start,_=actual_tool()
            points,segments=bounded_vertical_retreat(local_plan,local_quality,seed,start,tcp,float(strategy['local_clear_step_m']),float(strategy.get('local_clear_joint_travel_rad',.65)))
            report.setdefault('bounded_local_clear_plans',[]).append(dict(iteration=iteration,segments=segments,all_segments_screened_before_execution=True));save()
            return points
        hand=np.asarray(tcp)-rotation@np.array([0.,0.,offset]);quat=Rotation.from_matrix(rotation).as_quat()[[3,0,1,2]]
        path=plan_contact_segment(backend,seed,list(hand)+list(quat),robot.entity_origin_pose,phase)
        if path['status']!='Success':raise RuntimeError('No Franka path: '+phase)
        return np.asarray(path['position'])
    def follow(points,phase,duration,settle=2):
        if phase in ('backoff','clear') and strategy.get('retreat_max_joint_speed_rad_s'):
            speed_limit=float(strategy['retreat_max_joint_speed_rad_s'])
            assert 0.<speed_limit<=.8
            peak_slope=float(np.max(np.abs(np.diff(points,axis=0)),initial=0.))*max(1,len(points)-1)
            duration=max(duration,peak_slope/speed_limit)
            report.setdefault('retreat_timing_guards',[]).append(dict(iteration=iteration,phase=phase,duration_s=duration,max_commanded_joint_speed_rad_s=speed_limit,planner_peak_joint_slope_rad=peak_slope))
            save()
        dt=duration/max(1,len(points)-1) if reactive and strategy.get('use_commanded_durations',True) else max(env.dt,duration/max(1,len(points)-1))
        for q in action_targets(points,dt,fps):
            step(q,phase)
            if phase=='contact' and strategy.get('contact_actual_xy_corridor_m'):
                tcp,orientation=actual_tool()
                xy_err=float(np.linalg.norm(tcp[:2]-start[:2]))
                if xy_err>float(strategy['contact_actual_xy_corridor_m']):
                    report['contact_descent_corridor_failure']=dict(iteration=iteration,actual_tcp_m=tcp.tolist(),wanted_axis_xy_m=start[:2].tolist(),xy_error_m=xy_err,limit_m=float(strategy['contact_actual_xy_corridor_m']))
                    save();raise RuntimeError('Measured contact descent left XY corridor: '+str(xy_err))
            if phase=='push' and strategy.get('stop_push_on_measured_goal'):
                measured,measured_r=pose('t');xy=float(np.linalg.norm(measured[:2]-target[:2]));deg=float(np.degrees(Rotation.from_matrix(target_rotation@measured_r.T).magnitude()))
                if xy<=.006 and deg<=goal_stop_angle_deg:
                    report.setdefault('early_push_stops',[]).append(dict(reason='measured_goal_reached',xy_error_m=xy,angle_error_deg=deg));save();return True
        for _ in range(settle):step(points[-1],phase+'_settle')
        return False
    def actual_tool():
        hand=np.asarray(rm.get_real_endpose(robot,is_relative=False)[0]);rotation=Rotation.from_quat(hand[[4,5,6,3]]).as_matrix()
        return hand[:3]+rotation[:,2]*offset,rotation
    report['push_controller']=dict(version='coarse_to_fine_v5_linear_contact',coarse_above_m=.06,coarse_max_stroke_m=.08,
        medium_above_m=.025,medium_max_stroke_m=.025,fine_max_stroke_m=.008,
        final_xy_tolerance_m=.007,final_orientation_tolerance_deg=7.,path_screening=True)
    if reactive:report['push_controller'].update(version=strategy.get('version','measured_short_budget_v7'),fine_max_stroke_m=strategy['fine_max_stroke_m'],fine_long_strokes_above_yaw_deg=12,transit_clearance_m=clearance,trajectory_sampling=('explicit commanded duration' if strategy.get('use_commanded_durations',True) else 'original planner-dt lower bound')+'; physics/capture clocks unchanged',contact_height_above_center_m=float(strategy.get('contact_height_above_center_m',.002)))
    save()
    for _ in range(15):step(homes[side],'start')
    target,target_rotation=pose('target_t');last=None;rejected_precontacts=[]
    precontact_rejection_anchor=None;pushed_since_rejection=False
    for iteration in range(100):
        p,rotation=pose('t');distance=np.linalg.norm(p[:2]-target[:2]);angle=Rotation.from_matrix(target_rotation@rotation.T).magnitude()
        if strategy.get('reset_precontact_budget_after_progress') and rejected_precontacts and pushed_since_rejection and np.linalg.norm(precontact_rejection_anchor[:2]-target[:2])-distance>=.015:
            report.setdefault('precontact_budget_resets',[]).append(dict(iteration=iteration,previous_rejections=len(rejected_precontacts),goal_progress_m=float(np.linalg.norm(precontact_rejection_anchor[:2]-target[:2])-distance),reason='Completed physical push made at least15mm measured goal progress; allow bounded route search in this new object state'))
            rejected_precontacts=[];precontact_rejection_anchor=None;pushed_since_rejection=False;save()
        if distance<=.006 and angle<=np.radians(goal_stop_angle_deg):break
        fine_limit=float(strategy.get('fine_max_stroke_m',.008)) if reactive and angle>np.radians(float(strategy.get('fine_extended_above_yaw_deg',12.))) else .008
        proposal=policy.push_proposal(p,rotation,target,target_rotation,fine_max_travel=fine_limit,coarse_yaw_cap_deg=float(strategy.get('coarse_yaw_cap_deg',15.)),medium_max_travel=float(strategy.get('medium_max_stroke_m',.025)))
        if proposal is None:break
        # Franka fingers close along hand Y; approach with hand Z pointing down.
        planned=None
        ranked=[proposal]+proposal.get('alternatives',[])
        if strategy.get('replan_unsettled_precontact'):
            ranked=[c for c in ranked if not any(c['contact_edge']==old['edge'] and np.linalg.norm(np.asarray(c['contact'])-old['contact'])<.015 and np.dot(c['direction'],old['direction'])>.98 for old in rejected_precontacts)]
        if strategy.get('avoid_stem_crossbar_grazing'):
            sphere=planner['robot_cfg']['kinematics']['collision_spheres']
            filter_reach=max(s['radius']+abs(s['center'][0]) for link in ('panda_leftfinger','panda_rightfinger') for s in sphere[link])
            margin=float(strategy.get('approach_margin_m',.008));halfspan=float(strategy.get('closed_finger_halfspan_m',.021));eligible=[]
            for c in ranked:
                safe_margin=finite_face_standoff(c,filter_reach,margin,halfspan)-filter_reach if strategy.get('finite_face_approach_clearance') else margin
                if stem_descent_footprint_clear(c,p,rotation,filter_reach,safe_margin,halfspan):eligible.append(c)
            report.setdefault('contact_footprint_filter',[]).append(dict(iteration=iteration,input_candidates=len(ranked),eligible_candidates=len(eligible),closed_halfspan_m=float(strategy.get('closed_finger_halfspan_m',.021)),crossbar_margin_m=.002))
            ranked=eligible
        if strategy.get('require_yaw_improvement'):
            signed_error=policy.angle_error(policy.yaw(rotation),policy.yaw(target_rotation))
            yaw_band=float(strategy.get('coarse_yaw_working_band_deg',6.)) if proposal['stage']=='coarse' else float(strategy.get('medium_yaw_working_band_deg',6.)) if proposal['stage']=='medium' else 6.
            before_yaw_filter=len(ranked)
            ranked=[c for c in ranked if abs(policy.angle_error(0.,signed_error-c['predicted_yaw_change_rad']))<=max(abs(signed_error),np.radians(yaw_band))]
            report.setdefault('yaw_candidate_filter',[]).append(dict(iteration=iteration,stage=proposal['stage'],working_band_deg=yaw_band,input_candidates=before_yaw_filter,eligible_candidates=len(ranked)))
        if strategy.get('normal_contact_only'):ranked=[c for c in ranked if np.dot(c['direction'],c['contact_normal'])>=np.cos(np.radians(5))]
        # If a long stroke cannot stay on the contact plane, shorten it before
        # giving up; shortening affects robot motion, never the saved layout.
        candidates=[dict(c,travel=c['travel']*factor) for factor in (1.,.5,.25) for c in ranked[:8]]
        if strategy.get('expanded_safe_route_search'):
            # Preserve the original candidate ordering, then search additional
            # contacts/shorter strokes under exactly the same physical gates.
            candidates += [dict(c,travel=c['travel']*factor) for factor in (1.,.5,.25) for c in ranked[8:24]]
            candidates += [dict(c,travel=c['travel']*factor) for factor in (.125,.0625) for c in ranked[:24]]
        for candidate in candidates:
            direction=candidate['direction'];normal=candidate['contact_normal'];d=direction[:2]/np.linalg.norm(direction[:2])
            tool=np.column_stack([np.r_[d,0.],np.r_[d[1],-d[0],0.],[0.,0.,-1.]])
            # The side face of the closed Franka finger, not the TCP point, touches the T.
            # Finger support is derived from the current planner collision spheres.
            sphere=planner['robot_cfg']['kinematics']['collision_spheres']
            reach=max(s['radius']+abs(s['center'][0]) for link in ('panda_leftfinger','panda_rightfinger') for s in sphere[link])
            contact=np.asarray(candidate['contact']).copy();contact[2]=p[2]+float(strategy.get('contact_height_above_center_m',.002))
            physical_reach=float(strategy.get('physical_contact_reach_m',reach))
            assert 0.<physical_reach<=reach
            # Keep conservative planner-sphere clearance for approach, while
            # locating the push endpoint from the actual loaded finger mesh.
            standoff=finite_face_standoff(candidate,reach,float(strategy.get('approach_margin_m',.008)),float(strategy.get('closed_finger_halfspan_m',.021))) if strategy.get('finite_face_approach_clearance') else reach+float(strategy.get('approach_margin_m',.008))
            start=contact-direction*standoff;end=contact+direction*(candidate['travel']-physical_reach)
            waypoints=[(start+[0,0,clearance],'approach'),(start,'contact'),(end,'push'),(end-direction*.015,'backoff'),(end-direction*.015+[0,0,clearance],'clear')]
            seed=rm.get_joint(robot)[0].copy();paths=[]
            try:
                for point,phase in waypoints:
                    points=path_to(seed,point,tool,phase)
                    if phase=='approach' and strategy.get('screen_high_approach'):
                        transit_quality=high_approach_quality(backend,points,robot.entity_origin_pose,transit_spheres,p[2]+.0075+float(strategy.get('high_approach_object_margin_m',.005)))
                        peak_slope=float(np.max(np.abs(np.diff(points,axis=0))))*max(1,len(points)-1)
                        duration_needed=peak_slope/float(strategy['approach_max_joint_speed_rad_s'])
                        transit_quality['bounded_duration_s']=duration_needed
                        if not transit_quality['passed'] or duration_needed>float(strategy.get('approach_max_duration_s',4.)):
                            report['last_rejected_high_approach']=transit_quality
                            raise RuntimeError('Free approach crosses object-height envelope or exceeds bounded transit budget')
                    if phase=='contact' and strategy.get('screen_vertical_contact'):
                        descent_quality=push_path_quality(backend,points,robot.entity_origin_pose,start+[0,0,clearance],start,tool,offset,vertical=True)
                        joint_travel=float(np.max(np.sum(np.abs(np.diff(points,axis=0)),axis=0)))
                        descent_quality['max_joint_total_travel_rad']=joint_travel
                        if not descent_quality['passed'] or joint_travel>float(strategy.get('contact_max_joint_travel_rad',.65)):
                            report['last_rejected_contact_path']=descent_quality
                            raise RuntimeError('Contact descent is not a local vertical route')
                    if phase=='push':
                        quality=push_path_quality(backend,points,robot.entity_origin_pose,start,end,tool,offset)
                        if strategy.get('push_max_joint_travel_rad') and candidate['stage'] in strategy.get('push_joint_guard_stages',('coarse','medium','fine')):
                            quality['max_joint_total_travel_rad']=float(np.max(np.sum(np.abs(np.diff(np.vstack([seed,points]),axis=0)),axis=0)))
                            quality['passed']=bool(quality['passed'] and quality['max_joint_total_travel_rad']<=float(strategy['push_max_joint_travel_rad']))
                        if not quality['passed']:
                            report['last_rejected_push_path']=quality
                            raise RuntimeError('Push route curves away from contact plane')
                    paths.append((points,phase));seed=points[-1]
            except RuntimeError:continue
            planned=(candidate,paths);break
        if planned is None:raise RuntimeError('No feasible physical push route on current arm: '+str(report.get('last_rejected_push_path')))
        candidate,paths=planned
        stage=candidate['stage']
        if strategy.get('screen_high_approach'):
            report.setdefault('screened_high_approaches',[]).append(dict(iteration=iteration,**transit_quality))
        if strategy.get('finite_face_approach_clearance'):
            report.setdefault('finite_face_approaches',[]).append(dict(iteration=iteration,standoff_m=standoff,force_face_normal_cosine=float(np.dot(candidate['direction'],candidate['contact_normal'])),closed_finger_halfspan_m=float(strategy.get('closed_finger_halfspan_m',.021)),required_normal_margin_m=float(strategy.get('approach_margin_m',.008))))
        report.setdefault('push_feedback',[]).append({'iteration':iteration,'stage':stage,'xy_error_m':float(distance),'yaw_error_deg':float(np.degrees(angle)),'travel_m':float(candidate['travel']),'push_path_quality':quality,'selected_contact_m':candidate['contact'].tolist(),'selected_direction':candidate['direction'].tolist(),'contact_edge':candidate['contact_edge'],'predicted_yaw_change_rad':candidate['predicted_yaw_change_rad'],'planner_clearance_reach_m':reach,'physical_contact_reach_m':physical_reach,'measured_position_m':p.tolist(),'measured_rotation_matrix':rotation.tolist()})
        save()
        replan_from_measured=False
        for points,phase in paths:
            retreat_target=None
            if phase in ('backoff','clear') and strategy.get('replan_retreat_from_measured'):
                measured_tcp,measured_rotation=actual_tool()
                retreat_target=measured_tcp-direction*.015 if phase=='backoff' else measured_tcp+np.array([0.,0.,clearance])
                if phase=='backoff' and strategy.get('backoff_rise_m'):
                    # Rise while withdrawing from the achieved push endpoint,
                    # before small tracking sag can put planner spheres in table.
                    retreat_target=retreat_target+np.array([0.,0.,float(strategy['backoff_rise_m'])])
                points=path_to(rm.get_joint(robot)[0].copy(),retreat_target,tool,phase,measured_retreat=True)
                report.setdefault('measured_retreat_plans',[]).append(dict(iteration=iteration,phase=phase,start_tcp_m=measured_tcp.tolist(),target_tcp_m=retreat_target.tolist(),reason='Retreat from achieved push position, never from an unachieved future planner seed'))
                save()
            if phase=='push':
                speed=float(strategy.get('push_speed_m_s',{}).get(stage,{'coarse':.10,'medium':.07,'fine':.035}[stage]))
                duration=max(.28,float(candidate['travel'])/speed);settle=3
                if strategy.get('push_max_joint_speed_rad_s'):
                    # Bound the steepest planner joint segment before sampling;
                    # a short Cartesian stroke can contain a rapid wrist sweep.
                    peak_slope=float(np.max(np.abs(np.diff(points,axis=0))))*max(1,len(points)-1)
                    duration=max(duration,peak_slope/float(strategy['push_max_joint_speed_rad_s']))
                    report.setdefault('push_timing_guards',[]).append(dict(iteration=iteration,duration_s=duration,linear_speed_m_s=speed,max_commanded_joint_speed_rad_s=float(strategy['push_max_joint_speed_rad_s']),planner_peak_joint_slope_rad=peak_slope))
                    save()
            else:
                duration={'approach':.4,'contact':.35,'backoff':.25,'clear':.35}[phase]
                if reactive and phase=='approach' and iteration==0:duration=1.0
                if phase=='approach' and strategy.get('approach_max_joint_speed_rad_s'):
                    peak_slope=float(np.max(np.abs(np.diff(points,axis=0))))*max(1,len(points)-1)
                    duration=max(duration,peak_slope/float(strategy['approach_max_joint_speed_rad_s']))
                    report.setdefault('approach_timing_guards',[]).append(dict(iteration=iteration,duration_s=duration,max_commanded_joint_speed_rad_s=float(strategy['approach_max_joint_speed_rad_s'])))
                    save()
                if phase=='contact' and strategy.get('screen_vertical_contact'):
                    duration=max(duration,float(np.max(np.sum(np.abs(np.diff(points,axis=0)),axis=0)))/float(strategy.get('contact_max_joint_speed_rad_s',.8)))
                settle=3 if phase=='contact' else 1
            stopped=follow(points,phase,duration,settle)
            track_bounded_coarse=stage=='coarse' and strategy.get('track_short_coarse_endpoint') and float(candidate['travel'])<=float(strategy.get('coarse_endpoint_max_travel_m',.03))
            if phase=='push' and strategy.get('push_endpoint_tracking_guard') and (stage in ('medium','fine') or track_bounded_coarse) and not stopped:
                # A short commanded stroke can finish while the physical tool
                # is still approaching contact. Finish tracking before retreat.
                for held in range(31):
                    measured,measured_r=pose('t')
                    xy=float(np.linalg.norm(measured[:2]-target[:2]))
                    deg=float(np.degrees(Rotation.from_matrix(target_rotation@measured_r.T).magnitude()))
                    tcp,orientation=actual_tool()
                    err=float(np.linalg.norm(tcp-end))
                    rot_err=float(np.degrees(Rotation.from_matrix(tool.T@orientation).magnitude()))
                    if xy<=.006 and deg<=goal_stop_angle_deg:
                        stopped=True
                        report.setdefault('early_push_stops',[]).append(dict(reason='measured_goal_reached_during_endpoint_tracking',xy_error_m=xy,angle_error_deg=deg))
                        break
                    if err<=.003 and rot_err<=3:break
                    if held==30:
                        report['push_endpoint_tracking_failure']=dict(iteration=iteration,actual_tcp_m=tcp.tolist(),wanted_tcp_m=end.tolist(),position_error_m=err,orientation_error_deg=rot_err)
                        save();raise RuntimeError('Measured push endpoint did not settle: '+str((err,rot_err)))
                    step(points[-1],'push_endpoint_tracking_settle')
                report.setdefault('push_endpoint_tracking',[]).append(dict(iteration=iteration,hold_frames=held,position_error_m=err,orientation_error_deg=rot_err,measured_xy_error_m=xy,measured_angle_error_deg=deg,goal_reached=stopped));save()
            if phase=='push':pushed_since_rejection=True
            if phase=='contact' and strategy.get('contact_tracking_guard'):
                for held in range(31):
                    tcp,orientation=actual_tool();err=float(np.linalg.norm(tcp-start));rot_err=float(np.degrees(Rotation.from_matrix(tool.T@orientation).magnitude()))
                    if err<=.003 and -float(strategy.get('contact_below_tolerance_m',.001))<=tcp[2]-start[2]<=float(strategy.get('contact_above_tolerance_m',.001)) and rot_err<=3:break
                    if held==30:
                        report['contact_tracking_failure']=dict(iteration=iteration,actual_tcp_m=tcp.tolist(),wanted_tcp_m=start.tolist(),position_error_m=err,orientation_error_deg=rot_err)
                        save();raise RuntimeError('Measured contact endpoint did not settle: '+str((err,rot_err)))
                    step(points[-1],'contact_tracking_settle')
                report.setdefault('contact_tracking',[]).append(dict(iteration=iteration,hold_frames=held,actual_tcp_m=tcp.tolist(),wanted_tcp_m=start.tolist(),position_error_m=err,orientation_error_deg=rot_err));save()
            if phase=='approach' and strategy.get('tracking_guard'):
                for held in range(31):
                    tcp,orientation=actual_tool();xy_err=float(np.linalg.norm(tcp[:2]-start[:2]));z_err=float(abs(tcp[2]-(start[2]+clearance)));rot_err=float(np.degrees(Rotation.from_matrix(tool.T@orientation).magnitude()))
                    if xy_err<=precontact_xy_tolerance and z_err<=.005 and rot_err<=3:break
                    if held==30:
                        if strategy.get('replan_unsettled_precontact') and len(rejected_precontacts)<int(strategy.get('max_precontact_replans',3)):
                            if not rejected_precontacts:
                                precontact_rejection_anchor=p.copy();pushed_since_rejection=False
                            rejected_precontacts.append(dict(edge=candidate['contact_edge'],contact=np.asarray(candidate['contact']).copy(),direction=np.asarray(candidate['direction']).copy()))
                            report.setdefault('precontact_route_rejections',[]).append(dict(iteration=iteration,contact_edge=candidate['contact_edge'],contact_m=np.asarray(candidate['contact']).tolist(),direction=np.asarray(candidate['direction']).tolist(),actual_tcp_m=tcp.tolist(),xy_error_m=xy_err,z_error_m=z_err,orientation_error_deg=rot_err,reason='Remain at measured high precontact state; reject this route and select another reachable contact before any descent'))
                            replan_from_measured=True;save();break
                        raise RuntimeError('Measured precontact tool did not settle: '+str((xy_err,z_err,rot_err)))
                    step(points[-1],'approach_tracking_settle')
                if replan_from_measured:break
                report.setdefault('precontact_tracking',[]).append(dict(iteration=iteration,hold_frames=held,xy_error_m=xy_err,z_error_m=z_err,orientation_error_deg=rot_err));save()
            if phase=='approach' and strategy.get('reject_stale_contact'):
                actual_p,actual_r=pose('t')
                moved=float(np.linalg.norm(actual_p[:2]-p[:2]));turned=float(np.degrees(Rotation.from_matrix(actual_r@rotation.T).magnitude()))
                if moved>.002 or turned>2:
                    report.setdefault('stale_contact_replans',[]).append(dict(iteration=iteration,xy_change_m=moved,angle_change_deg=turned,reason='Object moved during free approach; never descend to the obsolete contact'))
                    save();replan_from_measured=True;break
            if phase in ('backoff','clear') and strategy.get('retreat_tracking_guard'):
                wanted=retreat_target if retreat_target is not None else end-direction*.015+(np.array([0,0,clearance]) if phase=='clear' else 0)
                for held in range(31):
                    tcp,orientation=actual_tool();err=float(np.linalg.norm(tcp-wanted));rot_err=float(np.degrees(Rotation.from_matrix(tool.T@orientation).magnitude()))
                    height_ok=True
                    if strategy.get('retreat_max_z_error_m'):
                        below=float(strategy.get('clear_max_z_error_m',strategy['retreat_max_z_error_m']) if phase=='clear' else strategy['retreat_max_z_error_m'])
                        above=float(strategy.get('clear_above_tolerance_m',below)) if phase=='clear' else below
                        height_ok=-below<=tcp[2]-wanted[2]<=above
                    if err<=float(strategy.get('clear_position_tolerance_m',.004) if phase=='clear' else .004) and rot_err<=float(strategy.get('clear_orientation_tolerance_deg',3.) if phase=='clear' else 3.) and height_ok:break
                    if held==30:
                        report['retreat_tracking_failure']=dict(iteration=iteration,phase=phase,actual_tcp_m=tcp.tolist(),wanted_tcp_m=np.asarray(wanted).tolist(),position_error_m=err,orientation_error_deg=rot_err,max_joint_tracking_error_rad=float(np.max(np.abs(rm.get_joint(robot)[0]-points[-1]))))
                        save()
                        raise RuntimeError('Measured retreat endpoint did not settle: '+str((phase,err,rot_err)))
                    step(points[-1],phase+'_tracking_settle')
                report.setdefault('retreat_tracking',[]).append(dict(iteration=iteration,phase=phase,hold_frames=held,position_error_m=err,orientation_error_deg=rot_err));save()
            if stopped:
                tcp,orientation=actual_tool();back=tcp-direction*.015
                back_path=path_to(rm.get_joint(robot)[0].copy(),back,orientation,'backoff');follow(back_path,'backoff',.25,1)
                clear_path=path_to(rm.get_joint(robot)[0].copy(),back+[0,0,clearance],orientation,'clear',measured_retreat=True);follow(clear_path,'clear',.35,1)
                break
        if replan_from_measured:continue
        last=rm.get_joint(robot)[0].copy()
    homepath=backend.plan_joint(rm.get_joint(robot)[0],homes[side])
    if homepath['status']!='Success':raise RuntimeError('Franka return-home planning failed')
    follow(np.asarray(homepath['position']),'home',1.,5)
    samples=[];previous=None
    for _ in range(60):
        step(homes[side],'verify_stability');p,r=pose('t')
        velocity=np.zeros(3) if previous is None else (p-previous)*fps;previous=p.copy()
        samples.append({'position_m':p.tolist(),'quaternion_wxyz':Rotation.from_matrix(r).as_quat()[[3,0,1,2]].tolist(),'linear_velocity_m_s':velocity.tolist()})
    parked=all(np.max(np.abs(rm.get_joint(arm)[0]-homes[name]))<.03 for name,arm in robots.items())
    closed=all(np.max(np.abs(rm.get_end_effector_real_val(arm)[0]))<.002 for arm in robots.values())
    result=evaluate_alignment(samples[-16:],target,target_rotation,parked,closed)
    result.update(final_object_samples=samples[-16:],goal_position_m=target.tolist(),goal_rotation_matrix=target_rotation.tolist(),max_observed_height_m=maxheight,never_lifted=maxheight-layout['Rigid']['t'][0]['default_pos'][2]<=.01,closed_throughout_contact=True,contact_samples=contact_samples)
    result['success']=bool(result['success'] and result['never_lifted'] and contact_samples>0)
    return result
