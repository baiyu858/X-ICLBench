"""Closed Franka fingers push the actual rigid T; measured-state feedback only."""
import json
import numpy as np
from scipy.spatial.transform import Rotation
from push_t_policy import push_proposal,evaluate_alignment
from icl059_motion import action_targets

def plan_contact_segment(backend,seed,goal,base,phase):
    """Optimize contact travel along a tool axis, then restore free-space costs."""
    if phase not in ('contact','push','backoff','clear'):
        return backend.plan_path(seed,goal,base)
    from curobo.types import ToolPoseCriteria
    motion=backend.motion_planner
    default={frame:ToolPoseCriteria(device_cfg=backend.device_cfg) for frame in motion.tool_frames}
    criteria=dict(default)
    # Tool X follows the horizontal push; tool Z follows vertical approach/lift.
    axis='x' if phase in ('push','backoff') else 'z'
    # Equivalent to linear_motion(), with the backend's explicit device.
    criteria[backend.ee_link]=ToolPoseCriteria(
        terminal_pose_axes_weight_factor=[1,1,1,1,1,1],
        non_terminal_pose_axes_weight_factor=[0,1,1,1,1,1] if axis=='x' else [1,1,0,1,1,1],
        project_distance_to_goal=True,device_cfg=backend.device_cfg)
    old_graph=backend.use_graph_planner
    try:
        motion.update_tool_pose_criteria(criteria);backend.use_graph_planner=False
        return backend.plan_path(seed,goal,base)
    finally:
        motion.update_tool_pose_criteria(default);backend.use_graph_planner=old_graph

def push_path_quality(backend,points,base,start,end,tool,tcp_offset):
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
    metrics['passed']=bool(metrics['max_transverse_m']<=.015 and metrics['max_z_error_m']<=.020 and
        metrics['max_orientation_error_deg']<=3 and metrics['max_backtracking_m']<=.003)
    return metrics

def rollout(env,rm,robots,homes,side,common,layout,report,execute,save,planner,fps):
    lm=env.scene_manager.layout_manager;robot=robots[side];backend=rm.planner[robot.robot_name]
    backend.use_graph_planner=True;offset=common['robot']['tcp_offset_m']
    def pose(label):
        name=lm.get_instance_name(label=label,env_idx=0);p,q=lm.get_instance_pose(inst_name=name,env_idx=0)
        return np.asarray(p),Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).as_matrix()
    maxheight=0.;contact_samples=0
    def step(q,phase):
        nonlocal maxheight,contact_samples
        execute(np.asarray(q),phase);p,_=pose('t');maxheight=max(maxheight,float(p[2]))
        if maxheight-layout['Rigid']['t'][0]['default_pos'][2]>.01:raise RuntimeError('T lifted during push')
        if 'push' in phase:
            fingers=np.asarray(rm.get_end_effector_real_val(robot)[0]);contact_samples+=1
            if np.max(np.abs(fingers))>.002:raise RuntimeError('Fingers opened during physical push')
    def path_to(seed,tcp,rotation,phase):
        hand=np.asarray(tcp)-rotation@np.array([0.,0.,offset]);quat=Rotation.from_matrix(rotation).as_quat()[[3,0,1,2]]
        path=plan_contact_segment(backend,seed,list(hand)+list(quat),robot.entity_origin_pose,phase)
        if path['status']!='Success':raise RuntimeError('No Franka path: '+phase)
        return np.asarray(path['position'])
    def follow(points,phase,duration,settle=2):
        dt=max(env.dt,duration/max(1,len(points)-1))
        for q in action_targets(points,dt,fps):step(q,phase)
        for _ in range(settle):step(points[-1],phase+'_settle')
    report['push_controller']=dict(version='coarse_to_fine_v5_linear_contact',coarse_above_m=.06,coarse_max_stroke_m=.08,
        medium_above_m=.025,medium_max_stroke_m=.025,fine_max_stroke_m=.008,
        final_xy_tolerance_m=.007,final_orientation_tolerance_deg=7.,path_screening=True)
    save()
    for _ in range(15):step(homes[side],'start')
    target,target_rotation=pose('target_t');last=None
    for iteration in range(100):
        p,rotation=pose('t');distance=np.linalg.norm(p[:2]-target[:2]);angle=Rotation.from_matrix(target_rotation@rotation.T).magnitude()
        if distance<=.006 and angle<=np.radians(6):break
        proposal=push_proposal(p,rotation,target,target_rotation)
        if proposal is None:break
        # Franka fingers close along hand Y; approach with hand Z pointing down.
        planned=None
        ranked=[proposal]+proposal.get('alternatives',[])
        # If a long stroke cannot stay on the contact plane, shorten it before
        # giving up; shortening affects robot motion, never the saved layout.
        candidates=[dict(c,travel=c['travel']*factor) for factor in (1.,.5,.25) for c in ranked[:8]]
        for candidate in candidates[:24]:
            direction=candidate['direction'];normal=candidate['contact_normal'];d=direction[:2]/np.linalg.norm(direction[:2])
            tool=np.column_stack([np.r_[d,0.],np.r_[d[1],-d[0],0.],[0.,0.,-1.]])
            # The side face of the closed Franka finger, not the TCP point, touches the T.
            # Finger support is derived from the current planner collision spheres.
            sphere=planner['robot_cfg']['kinematics']['collision_spheres']
            reach=max(s['radius']+abs(s['center'][0]) for link in ('panda_leftfinger','panda_rightfinger') for s in sphere[link])
            contact=np.asarray(candidate['contact']).copy();contact[2]=p[2]+.002
            start=contact-direction*(reach+.008);end=contact+direction*(candidate['travel']-reach)
            waypoints=[(start+[0,0,.07],'approach'),(start,'contact'),(end,'push'),(end-direction*.015,'backoff'),(end-direction*.015+[0,0,.07],'clear')]
            seed=rm.get_joint(robot)[0].copy();paths=[]
            try:
                for point,phase in waypoints:
                    points=path_to(seed,point,tool,phase)
                    if phase=='push':
                        quality=push_path_quality(backend,points,robot.entity_origin_pose,start,end,tool,offset)
                        if not quality['passed']:
                            report['last_rejected_push_path']=quality
                            raise RuntimeError('Push route curves away from contact plane')
                    paths.append((points,phase));seed=points[-1]
            except RuntimeError:continue
            planned=(candidate,paths);break
        if planned is None:raise RuntimeError('No feasible physical push route on current arm: '+str(report.get('last_rejected_push_path')))
        candidate,paths=planned
        stage=candidate['stage']
        report.setdefault('push_feedback',[]).append({'iteration':iteration,'stage':stage,'xy_error_m':float(distance),'yaw_error_deg':float(np.degrees(angle)),'travel_m':float(candidate['travel']),'push_path_quality':quality})
        save()
        for points,phase in paths:
            if phase=='push':
                speed={'coarse':.10,'medium':.07,'fine':.035}[stage]
                duration=max(.28,float(candidate['travel'])/speed);settle=3
            else:
                duration={'approach':.4,'contact':.35,'backoff':.25,'clear':.35}[phase]
                settle=3 if phase=='contact' else 1
            follow(points,phase,duration,settle)
        last=rm.get_joint(robot)[0].copy()
    homepath=backend.plan_joint(rm.get_joint(robot)[0],homes[side])
    if homepath['status']!='Success':raise RuntimeError('Franka return-home planning failed')
    follow(np.asarray(homepath['position']),'home',1.,5)
    samples=[];previous=None
    for _ in range(20):
        step(homes[side],'verify_stability');p,r=pose('t')
        velocity=np.zeros(3) if previous is None else (p-previous)*fps;previous=p.copy()
        samples.append({'position_m':p.tolist(),'quaternion_wxyz':Rotation.from_matrix(r).as_quat()[[3,0,1,2]].tolist(),'linear_velocity_m_s':velocity.tolist()})
    parked=all(np.max(np.abs(rm.get_joint(arm)[0]-homes[name]))<.03 for name,arm in robots.items())
    closed=all(np.max(np.abs(rm.get_end_effector_real_val(arm)[0]))<.002 for arm in robots.values())
    result=evaluate_alignment(samples[-16:],target,target_rotation,parked,closed)
    result.update(final_object_samples=samples[-16:],goal_position_m=target.tolist(),goal_rotation_matrix=target_rotation.tolist(),max_observed_height_m=maxheight,never_lifted=maxheight-layout['Rigid']['t'][0]['default_pos'][2]<=.01,closed_throughout_contact=True,contact_samples=contact_samples)
    result['success']=bool(result['success'] and result['never_lifted'] and contact_samples>0)
    return result
