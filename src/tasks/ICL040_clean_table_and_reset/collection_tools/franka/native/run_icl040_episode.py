"""Physical pilot: measured Franka DLS control and synchronized data.

The optional flexible-cloth variant uses a contact-gated particle attachment.
CuRobo handles travel; measured DLS handles slow contact segments.
All configured grasps and final placements must pass measured checks to succeed.
"""
import json
import math
import sys
from core.common.franka.collection_tools.storage_guard import require_space, atomic_write
from core.common.franka.collection_tools.grasp_geometry import choose_grasp
from icl040_task_spec import wipe_path, linear_contact_reference
from cloth_contact import measure_cloth_contact


def run_episode(args, report, config, sim, stage, arms, objects, captures):
    import numpy as np
    import torch
    import imageio.v2 as imageio
    from scipy.spatial.transform import Rotation
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, PhysxSchema
    from isaaclab.utils.math import quat_apply, compute_pose_error, skew_symmetric_matrix
    from core.common.franka.collection_tools.synchronized_parquet import SynchronizedParquet

    out=args.out;dt=float(report.get('physics_dt_s',.004));fps=report['fps'];common_robot=report['franka_config']['robot'];tcp=common_robot['tcp_offset_m']
    wipe_tool_name=report['scene'].get('wipe_tool_name','cloth')
    assisted_cloth=report['scene'].get('deformable_wipe_tool',{}).get('name')==wipe_tool_name
    wipe_tool_only=bool(getattr(args,'wipe_tool_only',False))
    if dt<=0 or dt*fps>1:raise ValueError('Invalid observation schedule')
    report.update(kind='physical_ICL040_full_execution_demo',training_episode=False,
        physical_sorting_verified=False,independent_task_success=False,
        action_contract='one_held_joint_target_per_observation_v1',
        instruction=report['scene']['instruction'],controller='measured world-frame damped least squares',
        limitations=['engineering controller and masses; GPU grasp/reach/collision verification pending',
                     'conservative Cartesian segments; no global collision planner',
                     'demo only; not counted toward reviewed clean/hard plan'],
        physics_dt_s=dt,recording_format='project_shared_parquet_five_camera_v1_franka7',
        camera_videos={n:dict(file=n+'.mp4',frames=0,resolution=c['optics']['resolution']) for n,c in captures.items()})
    device=next(iter(arms.values())).device
    arr=lambda x:x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x)
    info={};targets={};home={};home_tools={};home_quats={}
    for side,robot in arms.items():
        ai=[robot.joint_names.index(name) for name in common_robot['arm_joint_names']]
        gi=[robot.joint_names.index(name) for name in common_robot['finger_joint_names']]
        bi=robot.body_names.index(common_robot['tcp_parent_link'])
        info[side]=dict(ai=ai,gi=gi,bi=bi,ji=bi-1 if robot.is_fixed_base else bi,
            wrist_bi=robot.body_names.index(report['wrist_mount']['link']))
        targets[side]=robot.data.joint_pos.clone()
        home[side]=targets[side][0,ai].clone()
    names={s:[arms[s].joint_names[i] for i in info[s]['ai']+info[s]['gi']] for s in arms}
    recorder=SynchronizedParquet(out,{n:c['optics']['resolution'] for n,c in captures.items()},names,fps=fps,tcp_offset_m=tcp)
    recorder.metadata['physics_dt_s']=dt
    index=(out/'video_frames.jsonl').open('w');events=(out/'expert_progress.jsonl').open('w')
    object_states=(out/'object_states.jsonl').open('w')
    velocity_targets={side:torch.zeros_like(targets[side]) for side in arms}
    velocity_log=(out/'joint_velocity_targets.jsonl').open('w')
    planner=None
    clutter_reference={}
    report['clutter_validation']={'passed':True,'checked_observations':0,'max_displacement_m':0.,'minimum_object_xy_gap_m':None,'scope':'sampled arm link origins / object bounds and physical clutter displacement'}
    step_count=0;frame_count=0;phase='initial';local_vertices={};geometry_vertices={}
    offset=torch.tensor([[0.,0.,tcp]],device=device)
    desired_quat=torch.tensor([[0.,1.,0.,0.]],device=device)
    motion=report['scene'].get('motion',{})
    pressed={}
    wipe_contact_active=False

    def log(event,**values):
        row=dict(phase=phase,event=event,time_s=step_count*dt,**values)
        events.write(json.dumps(row)+'\n');events.flush()
        print('[SORTING DEMO] '+json.dumps(row),flush=True)
        report['phase']=phase
        atomic_write(out/'progress.json',row)

    def hand(side):
        robot=arms[side];bi=info[side]['bi']
        pos=robot.data.body_link_pos_w[:,bi];quat=robot.data.body_link_quat_w[:,bi]
        return pos+quat_apply(quat,offset),quat,pos

    def object_pose(name):
        body=objects[name]
        if getattr(body,'is_deformable_cloth',False):
            points=body.world_positions()
            return points.mean(axis=0),np.array([1.,0.,0.,0.])
        return arr(body.data.root_pos_w[0]).copy(),arr(body.data.root_quat_w[0]).copy()

    def corners(name,exact=False):
        if getattr(objects[name],'is_deformable_cloth',False):
            points=objects[name].world_positions();lo=points.min(0);hi=points.max(0)
            return np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
        pos,q=object_pose(name)
        points=Rotation.from_quat(np.roll(q,-1)).apply(geometry_vertices[name] if exact else local_vertices[name])+pos
        lo=points.min(0);hi=points.max(0)
        return np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])

    def task_grasp(spec,pinch,side):
        bounds=corners(spec['name'],exact=spec.get('grasp_bounds_mode')=='mesh')
        point=choose_grasp(bounds,pinch,side)
        if spec.get('grasp_xy_mode')=='center':
            point[:2]=(bounds.min(0)[:2]+bounds.max(0)[:2])/2
        if 'grasp_height_fraction' in spec:
            fraction=float(spec['grasp_height_fraction'])
            if not 0.<fraction<1.:raise ValueError('Grasp height fraction must be between zero and one')
            point[2]=bounds[:,2].min()+fraction*np.ptp(bounds[:,2])
        point[2]+=float(spec.get('grasp_z_offset_m',0.))
        return point

    def observe():
        nonlocal frame_count
        if frame_count%fps==0:require_space(out,2.)
        sim.render()
        rgb={};depth={};states={};matrices={}
        cache=UsdGeom.XformCache(Usd.TimeCode.Default())
        for side,robot in arms.items():
            i=info[side];pos,q,_=hand(side)
            states[side]=dict(joint=arr(robot.data.joint_pos[0,i['ai']]),
                fingers=arr(robot.data.joint_pos[0,i['gi']]),ee_pose=np.r_[arr(pos[0]),arr(q[0])],
                target=arr(targets[side][0,i['ai']+i['gi']]))
        for name,c in captures.items():
            rgb[name]=np.asarray(c['rgb'].get_data())[:,:,:3].copy()
            depth[name]=np.asarray(c['depth'].get_data()).copy()
            w,h=c['optics']['resolution']
            if rgb[name].shape!=(h,w,3) or not rgb[name].any():raise RuntimeError('Invalid RGB: '+name)
            side=next((s for s in arms if name=='cam_'+s+'_wrist'),None)
            if side:
                wrist_index=info[side]['wrist_bi'];body=arms[side]
                q=body.data.body_link_quat_w[:,wrist_index];p=body.data.body_link_pos_w[:,wrist_index]
                rot=Rotation.from_quat(np.roll(arr(q[0]),-1)).as_matrix()
                body_matrix=np.eye(4);body_matrix[:3,:3]=rot;body_matrix[:3,3]=arr(p[0])
                mount=report['wrist_mount'];mount_matrix=np.eye(4)
                mount_matrix[:3,:3]=Rotation.from_quat(np.roll(mount['quat_wxyz'],-1)).as_matrix()
                mount_matrix[:3,3]=mount['pos'];matrices[name]=body_matrix@mount_matrix
            else:matrices[name]=np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(c['path']))).T
        velocity_log.write(json.dumps(dict(frame_idx=frame_count,timestamp=step_count*dt,targets_rad_s={side:arr(v[0,info[side]['ai']]).tolist() for side,v in velocity_targets.items()}))+'\n');velocity_log.flush()
        if clutter_reference and len(local_vertices)==len(objects):
            guard=report['clutter_validation'];guard['checked_observations']+=1
            for name,reference in clutter_reference.items():
                pos,_=object_pose(name);shift=float(np.linalg.norm(pos-reference))
                guard['max_displacement_m']=max(guard['max_displacement_m'],shift)
                if shift>.015:
                    guard['passed']=False;raise RuntimeError(name+': distractor displaced')
                bounds=corners(name);low=bounds.min(0);high=bounds.max(0)
                for side,robot in arms.items():
                    points=arr(robot.data.body_link_pos_w[0])
                    if np.any(np.all((points>low-.025)&(points<high+.025),axis=1)):
                        guard['passed']=False;raise RuntimeError(side+': arm too close to '+name)
                for spec in report['scene']['objects']:
                    ob=corners(spec['name']);gap=float(np.linalg.norm(np.maximum(np.maximum(low[:2]-ob.max(0)[:2],ob.min(0)[:2]-high[:2]),0)))
                    old=guard['minimum_object_xy_gap_m'];guard['minimum_object_xy_gap_m']=gap if old is None else min(old,gap)
                    if gap<.03:
                        guard['passed']=False;raise RuntimeError(spec['name']+': object too close to '+name)
        if wipe_contact_active and phase.startswith('cloth_wipe_'):
            points=objects[wipe_tool_name].world_positions()
            contact=measure_cloth_contact(points,report['scene']['table']['surface_z_m'],pressed)
            monitor=report.setdefault('wipe_contact_monitor',dict(passed=True,frames=0,minimum_surface_fraction=1.))
            monitor['frames']+=1
            monitor['minimum_surface_fraction']=min(monitor['minimum_surface_fraction'],contact['surface_fraction'])
            bottom=float(points[:,2].min());surface=report['scene']['table']['surface_z_m']
            contact['bottom_gap_m']=bottom-surface
            if contact['surface_fraction']<float(pressed['minimum_contact_fraction']) or not surface-.002<=bottom<=surface+.009:
                monitor['passed']=False
                raise RuntimeError('Continuous cloth/table contact lost: '+json.dumps(contact))
        recorder.append(step_count*dt,states,depth,matrices)
        if getattr(objects.get(wipe_tool_name),'assist_active',False):
            anchor_pos=arr(objects[wipe_tool_name].assist_anchor.get_world_pose()[0])
            anchor_error=float(np.linalg.norm(anchor_pos-arr(hand('right')[0][0])))
            report['grasp_frame_max_tracking_error_m']=max(report.get('grasp_frame_max_tracking_error_m',0.),anchor_error)
            if anchor_error>.03:raise RuntimeError('Cloth grasp frame did not follow the gripper: '+str(anchor_error))
        object_states.write(json.dumps(dict(frame_idx=frame_count,timestamp=step_count*dt,
            objects={name:dict(position_m=object_pose(name)[0].tolist(),quaternion_wxyz=object_pose(name)[1].tolist()) for name in objects}))+'\n')
        object_states.flush()
        for name,c in captures.items():
            c['writer'].append_data(rgb[name]);report['camera_videos'][name]['frames']+=1
            if frame_count==0:imageio.imwrite(out/(name+'.png'),rgb[name])
        index.write(json.dumps(dict(frame_idx=frame_count,timestamp=step_count*dt,physics_step=step_count,phase=phase))+'\n')
        index.flush();frame_count+=1
        report.update(frames=frame_count,rendered=True)

    def tick():
        nonlocal step_count
        if step_count*dt>=args.max_seconds:raise TimeoutError('Episode wall in simulation-time limit reached')
        for side,robot in arms.items():
            robot.set_joint_position_target(targets[side]);robot.set_joint_velocity_target(velocity_targets[side]);robot.write_data_to_sim()
        cloth_body=objects.get(wipe_tool_name)
        if getattr(cloth_body,'pin_active',False):
            p,q,_=hand('right')
            cloth_body.move_contact_patch(arr(p[0]),arr(q[0]),dt)
        if getattr(cloth_body,'assist_active',False):
            cloth_body.move_assist_anchor(arr(hand('right')[0][0]))
        sim.step(render=False);step_count+=1
        for robot in arms.values():robot.update(dt)
        for body in objects.values():body.update(dt)
        # No command may change inside this block: one action per observation.
        if step_count==math.floor(frame_count/(fps*dt)+.5):observe()

    def block():
        next_step=math.floor(frame_count/(fps*dt)+.5)
        while step_count<next_step:tick()

    def hold_steps(seconds):
        for _ in range(max(1,round(seconds*fps))):yield

    def hold(seconds):
        for _ in hold_steps(seconds):block()

    def move_steps(side,position,label,timeout=None,orientation=None,position_tolerance=.012,angle_tolerance=.12):
        nonlocal phase
        phase=label;goal=torch.tensor([list(position)],dtype=torch.float32,device=device)
        goal_quat=desired_quat if orientation is None else orientation
        robot=arms[side];i=info[side];stable=0
        linear_wipe=label.startswith('cloth_wipe_') and motion.get('linear_wipe_tracking',False)
        segment_start=arr(hand(side)[0][0]).copy() if linear_wipe else None
        contact=label.endswith(('_descend','_lift','_lower','_retreat','_clearance')) or label.startswith('cloth_wipe_')
        if planner is not None and not contact:
            log('curobo_plan_begin',arm=side,goal_position_m=list(map(float,position)))
            try:
                qs,vs=planner.plan(side,arr(robot.data.joint_pos[0,i['ai']]).tolist(),position,
                    arr(goal_quat[0]),fps,float(motion.get('carried_bowl_time_scale',motion.get('curobo_time_scale',1.))) if label.startswith(('bowl_red_','bowl_blue_')) and label.endswith('_transfer') else float(motion.get('curobo_time_scale',1.)))
            except RuntimeError as exc:
                distance_to_goal=float(torch.linalg.vector_norm(goal-hand(side)[0]))
                if not (label.endswith('_transfer') and distance_to_goal<.18):raise
                log('short_transfer_cartesian_fallback',arm=side,distance_m=distance_to_goal,planner_error=str(exc))
            else:
                log('curobo_plan_ready',arm=side,trajectory_seconds=(len(qs)-1)/fps)
                for q,v in zip(qs[1:],vs[1:]):
                    targets[side][:,i['ai']]=torch.as_tensor(q,device=device,dtype=targets[side].dtype)
                    velocity_targets[side][:,i['ai']]=torch.as_tensor(v,device=device,dtype=targets[side].dtype)
                    yield
                velocity_targets[side].zero_()
                for _ in range(round(3*fps)):
                    yield;pos,quat,_=hand(side)
                    pe,re=compute_pose_error(pos,quat,goal,goal_quat)
                    distance=float(torch.linalg.vector_norm(pe));angle=float(torch.linalg.vector_norm(re))
                    stable=stable+1 if distance<position_tolerance and angle<angle_tolerance else 0
                    if stable>=3:
                        log('waypoint_reached',arm=side,backend='curobo',position_error_m=distance,angle_error_rad=angle);return
                raise RuntimeError(f'{label}: CuRobo tracking failed; distance={distance:.4f} angle={angle:.4f}')
        velocity_targets[side].zero_()
        initial_distance=float(torch.linalg.vector_norm(goal-hand(side)[0]))
        if timeout is None:
            timeout=max(12.,initial_distance/.03+6.)
        log('waypoint_begin',arm=side,goal_position_m=list(map(float,position)),
            travel_distance_m=initial_distance,timeout_s=timeout,position_tolerance_m=position_tolerance)
        for _ in range(round(timeout*fps)):
            pos,quat,_=hand(side)
            pe,re=compute_pose_error(pos,quat,goal,goal_quat)
            distance=float(torch.linalg.vector_norm(pe));angle=float(torch.linalg.vector_norm(re))
            stable=stable+1 if distance<position_tolerance and angle<angle_tolerance else 0
            if stable>=3:
                velocity_targets[side].zero_()
                log('waypoint_reached',arm=side,position_error_m=distance,angle_error_rad=angle);return
            jac=robot.root_physx_view.get_jacobians()[:,i['ji'],:,:][:,:,i['ai']].clone()
            world_offset=quat_apply(quat,offset)
            jac[:,:3,:]-=torch.bmm(skew_symmetric_matrix(world_offset),jac[:,3:,:])
            control_pe=pe
            if linear_wipe:
                reference=linear_contact_reference(segment_start,position,arr(pos[0]),float(motion['wipe_reference_speed_m_s'])/fps)
                control_pe=torch.as_tensor([reference],device=device,dtype=pos.dtype)-pos
            error=torch.cat([control_pe,re],dim=-1)
            contact_distance=motion.get('contact_slow_distance_m',.06)
            initial_lift=label.endswith('_lift') and initial_distance-distance<.025
            precision=initial_lift or distance<=contact_distance
            position_step=motion.get('precision_position_step_m',.018) if precision else motion.get('travel_position_step_m',.018)
            joint_step=motion.get('precision_joint_step_rad',.04) if precision else motion.get('travel_joint_step_rad',.04)
            gain=motion.get('precision_gain',1.) if precision else motion.get('travel_gain',1.)
            if label.startswith('cloth_wipe_'):gain*=float(motion.get('wipe_gain_scale',1.))
            if linear_wipe:
                position_step=float(motion['wipe_position_step_m'])
                joint_step=float(motion['wipe_joint_step_rad'])
                gain=float(motion['wipe_tracking_gain'])
            if label.startswith(('bowl_red_','bowl_blue_')) and label.endswith(('_lift','_clearance','_lower')):
                gain*=float(motion.get('bowl_contact_gain_scale',1.))
                joint_step=min(joint_step,float(motion.get('bowl_contact_joint_step_rad',joint_step)))
            error[:,:3]=torch.clamp(error[:,:3],-position_step,position_step)
            error[:,3:]=torch.clamp(error[:,3:],-.10,.10)
            regularizer=.08**2*torch.eye(6,device=device).unsqueeze(0)
            dq=jac.transpose(1,2)@torch.linalg.solve(jac@jac.transpose(1,2)+regularizer,error.unsqueeze(-1))
            q=robot.data.joint_pos[:,i['ai']]+(gain*dq.squeeze(-1)).clamp(-joint_step,joint_step)
            limits=robot.data.soft_joint_pos_limits[:,i['ai'],:]
            targets[side][:,i['ai']]=torch.maximum(torch.minimum(q,limits[:,:,1]-.003),limits[:,:,0]+.003)
            if linear_wipe and motion.get('wipe_velocity_feedforward',False):
                requested=(targets[side][:,i['ai']]-robot.data.joint_pos[:,i['ai']])*fps
                maximum=float(motion['wipe_max_joint_velocity_rad_s'])
                requested=requested.clamp(-maximum,maximum)
                old_velocity=velocity_targets[side][:,i['ai']]
                delta=float(motion['wipe_max_joint_acceleration_rad_s2'])/fps
                velocity_targets[side][:,i['ai']]=old_velocity+(requested-old_velocity).clamp(-delta,delta)
            yield
        raise RuntimeError(f'{label}: measured TCP failed to converge; distance={distance:.4f} angle={angle:.4f}')

    def move(*args,**kwargs):
        for _ in move_steps(*args,**kwargs):block()

    def gripper_steps(side,width,label,ramp=False):
        nonlocal phase
        phase=label
        if ramp:
            initial=targets[side][:,info[side]['gi']].clone()
            count=max(1,round(float(motion.get('gripper_ramp_s',.8))*fps))
            for step in range(1,count+1):
                targets[side][:,info[side]['gi']]=initial+(width-initial)*(step/count)
                yield
        else:
            targets[side][:,info[side]['gi']]=width
        # Wait for measured finger motion to settle, retaining a timeout.
        stable=0
        for k in range(max(1,round(.7*fps))):
            yield
            speed=float(torch.max(torch.abs(arms[side].data.joint_vel[0,info[side]['gi']])))
            position=arms[side].data.joint_pos[0,info[side]['gi']]
            open_ok=width<common_robot['gripper_open_m']-.001 or bool(torch.all(torch.abs(position-width)<.002))
            stable=stable+1 if speed<.003 and open_ok else 0
            if k>=round(.15*fps) and stable>=3:break

    def gripper(*args,**kwargs):
        for _ in gripper_steps(*args,**kwargs):block()

    def go_home_steps(side):
        nonlocal phase
        robot=arms[side];i=info[side]
        joint_error=float(torch.max(torch.abs(robot.data.joint_pos[0,i['ai']]-home[side])))
        joint_speed=float(torch.max(torch.abs(robot.data.joint_vel[0,i['ai']])))
        if joint_error<=.04 and joint_speed<=.08:
            phase=side+'_home'
            log('home_verified',arm=side,joint_error_rad=joint_error,max_velocity_rad_s=joint_speed)
            return
        if planner is not None:
            phase=side+'_home'
            log('curobo_joint_home_begin',arm=side,desired_joints=arr(home[side]).tolist())
            qs,vs=planner.plan_home(side,arr(robot.data.joint_pos[0,i['ai']]).tolist(),
                arr(home[side]).tolist(),fps,float(motion.get('curobo_time_scale',1.)))
            for q,v in zip(qs[1:],vs[1:]):
                targets[side][:,i['ai']]=torch.as_tensor(q,device=device,dtype=targets[side].dtype)
                velocity_targets[side][:,i['ai']]=torch.as_tensor(v,device=device,dtype=targets[side].dtype)
                yield
            velocity_targets[side].zero_()
            targets[side][:,i['ai']]=home[side]
        else:
            # Bring the released hand above its home workspace before folding the
            # joints. A direct joint interpolation from a far-side release can
            # sweep the hand/elbow across the table or the robot's own base.
            current=arr(hand(side)[0][0]);home_tool=home_tools[side]
            if assisted_cloth and wipe_tool_only:
                staging_z=min(float(home_tool[2])-.06,float(current[2])+.12)
                if staging_z>current[2]+.03:
                    yield from move_steps(side,[current[0],current[1],staging_z],side+'_home_raise',
                         timeout=12.,position_tolerance=.04)
                    current=arr(hand(side)[0][0])
            # Retreat has already raised the empty hand 15 cm above placement.
            # Do not demand home-height + 5 cm at the far-side XY: this can
            # exceed the reachable workspace with the tool held vertically.
            # Retract inward at the achieved retreat height, then raise near base.
            retract_z=float(current[2])
            table_z=report['scene']['table']['surface_z_m']
            if retract_z<table_z+.10:
                raise RuntimeError(f'{side}: insufficient clearance for home retraction ({retract_z-table_z:.3f} m)')
            # Recorded return motion remains in progress at 9 s on long paths.
            # Budget for horizontal travel at 4 cm/s plus settling time.
            retract_distance=float(np.linalg.norm(current[:2]-home_tool[:2]))
            retract_timeout=max(20. if assisted_cloth and wipe_tool_only else 12.,retract_distance/.04+4.)
            log('home_retract_begin',arm=side,position_m=current.tolist(),height_above_table_m=retract_z-table_z,
                travel_distance_m=retract_distance,timeout_s=retract_timeout)
            yield from move_steps(side,[home_tool[0],home_tool[1],retract_z],side+'_home_retract',timeout=retract_timeout,position_tolerance=.05)
            safe_z=float(home_tool[2]) if assisted_cloth and wipe_tool_only else max(retract_z,float(home_tool[2]))+.05
            yield from move_steps(side,[home_tool[0],home_tool[1],safe_z],side+'_home_above',orientation=home_quats[side],position_tolerance=.05)
            phase=side+'_home'
            start=robot.data.joint_pos[0,i['ai']].clone()
            log('home_begin',arm=side,desired_joints=arr(home[side]).tolist())
            home_steps=max(1,round(motion.get('home_interpolation_s',4.)*fps))
            for k in range(1,home_steps+1):
                t=k/home_steps;u=t*t*(3-2*t)
                targets[side][:,i['ai']]=start+(home[side]-start)*u;yield
        stable=0
        for attempt in range(round(4*fps)):
            yield
            errors=robot.data.joint_pos[0,i['ai']]-home[side]
            error=float(torch.max(torch.abs(errors)))
            velocity=float(torch.max(torch.abs(robot.data.joint_vel[0,i['ai']])))
            stable=stable+1 if error<=.06 and velocity<=.10 else 0
            if attempt%max(1,round(.5*fps))==0:
                log('home_convergence',arm=side,max_error_rad=error,max_velocity_rad_s=velocity,
                    joint_errors_rad=arr(errors).tolist())
            if stable>=max(1,round(.24*fps)):
                log('home_verified',arm=side,joint_error_rad=error,max_velocity_rad_s=velocity);return
        raise RuntimeError(f'{side}: home did not physically converge; max error={error:.3f} rad, velocity={velocity:.3f} rad/s, joint_errors={arr(errors).tolist()}')

    def go_home(side):
        for _ in go_home_steps(side):block()

    try:
        if report['scene'].get('distractors'):
            observe()
            for _ in range(round(.8*fps)):block()
            for spec in report['scene']['distractors']:
                name='distractor_'+spec['name'];clutter_reference[name]=object_pose(name)[0]
                prim=stage.GetPrimAtPath('/World/Objects/'+name)
                box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(prim).ComputeAlignedRange()
                lo=np.array(box.GetMin());hi=np.array(box.GetMax())
                spec['planner_box']={'center_m':((lo+hi)/2).tolist(),'dims_m':(hi-lo+.02).tolist()}
        if motion.get('backend')=='curobo':
            from core.common.franka.collection_tools.sorting_curobo import SortingPlanner
            from render_robodojo import NATIVE
            planner=SortingPlanner(report['franka_config'],report['scene']['table'],report['assets'],out,dt,options=motion,obstacles=report['scene'].get('distractors',[]),planner_root=NATIVE/'icl010')
            report['controller']='RoboDojo CuRobo q/dq travel + slow measured DLS contact'
            report['motion_backend']='curobo'
            report['limitations']=['Planner collision scope: robot self and common table; other arm, loose objects and carried meshes not included.', 'GPU full episode verification pending.']
        for side,robot in arms.items():
            i=info[side];limits=robot.data.soft_joint_pos_limits[0,i['ai'],:]
            margin=torch.minimum(home[side]-limits[:,0],limits[:,1]-home[side])
            if float(margin.min())<.05:
                raise RuntimeError(f'{side}: initial pose too close to a joint limit; margin={arr(margin).tolist()}')
            pos,quat,_=hand(side)
            home_tools[side]=arr(pos[0]).copy();home_quats[side]=quat.clone()
        for name,body in objects.items():
            body.update(dt)
            if getattr(body,'is_deformable_cloth',False):
                pos,_=object_pose(name)
                local_vertices[name]=geometry_vertices[name]=corners(name)-pos
                continue
            prim=stage.GetPrimAtPath('/World/Objects/'+name)
            bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(prim).ComputeAlignedRange()
            low=np.asarray(bounds.GetMin());high=np.asarray(bounds.GetMax())
            world=np.array([[x,y,z] for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])])
            pos,q=object_pose(name)
            # Store geometry in the body frame, not a rotated world AABB.
            cache=UsdGeom.XformCache(Usd.TimeCode.Default())
            rigid_prims=[p for p in Usd.PrimRange(prim) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            if len(rigid_prims)!=1:raise RuntimeError('Ambiguous rigid geometry frame: '+name)
            body_transform=cache.GetLocalToWorldTransform(rigid_prims[0])
            pose_transform=Gf.Matrix4d(1.)
            pose_transform.SetRotate(body_transform.ExtractRotation())
            pose_transform.SetTranslateOnly(body_transform.ExtractTranslation())
            inverse=pose_transform.GetInverse();parts=[]
            from pxr import Usd
            for mesh_prim in Usd.PrimRange(prim):
                if mesh_prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(mesh_prim).ComputeVisibility()!='invisible':
                    points=np.asarray(UsdGeom.Mesh(mesh_prim).GetPointsAttr().Get())
                    if points.size:
                        matrix=np.asarray(cache.GetLocalToWorldTransform(mesh_prim)*inverse)
                        parts.append((np.c_[points,np.ones(len(points))]@matrix)[:,:3])
            if not parts and name!=wipe_tool_name:raise RuntimeError('No visible mesh geometry: '+name)
            geometry_vertices[name]=np.concatenate(parts) if parts else Rotation.from_quat(np.roll(q,-1)).inv().apply(world-pos)
            local_low=geometry_vertices[name].min(0);local_high=geometry_vertices[name].max(0)
            local_vertices[name]=np.array([[x,y,z] for x in (local_low[0],local_high[0]) for y in (local_low[1],local_high[1]) for z in (local_low[2],local_high[2])])

        if frame_count==0:observe()
        phase='initial_home_stability';hold(1.)
        stable=0
        for attempt in range(round(3*fps)):
            block();checks={}
            for side,robot in arms.items():
                i=info[side]
                error=float(torch.max(torch.abs(robot.data.joint_pos[0,i['ai']]-home[side])))
                velocity=float(torch.max(torch.abs(robot.data.joint_vel[0,i['ai']])))
                checks[side]=dict(error_rad=error,velocity_rad_s=velocity)
            stable=stable+1 if all(c['error_rad']<=.06 and c['velocity_rad_s']<=.10 for c in checks.values()) else 0
            if stable>=max(1,round(.4*fps)):break
        else:
            raise RuntimeError('Initial home cannot be physically held; refusing to collect a full episode: '+json.dumps(checks))
        report['initial_home_checks']=checks
        log('initial_home_verified',arms=checks)
        report['recorded_initial_poses']={name:dict(position=object_pose(name)[0].tolist(),quaternion_wxyz=object_pose(name)[1].tolist()) for name in objects}
        scene=report['scene']
        if scene.get('preflight_all_approaches') and not wipe_tool_only:
            audit=[]
            for spec in scene['objects']:
                if spec['name']==wipe_tool_name:continue
                side=spec['arm'];kind=spec['category'];pinch='bowl' if kind in ('plates','round','big_bowl','small_bowl','bowl') else 'cup' if kind=='cup' else 'fruit'
                quat=np.array([0.,2**-.5,2**-.5,0.] if pinch=='bowl' else [0.,1.,0.,0.])
                target=task_grasp(spec,pinch,side)+np.array([0.,0.,.14])
                try:
                    planner.plan(side,arr(arms[side].data.joint_pos[0,info[side]['ai']]).tolist(),target,quat,fps)
                    audit.append(dict(object=spec['name'],passed=True,target_m=target.tolist()))
                except Exception as exc:
                    audit.append(dict(object=spec['name'],passed=False,target_m=target.tolist(),error=str(exc)))
            report['approach_preflight']=audit
            log('approach_preflight',results=audit)
            if not all(row['passed'] for row in audit):
                raise RuntimeError('Unreachable initial approaches: '+json.dumps([row for row in audit if not row['passed']]))
        checks=[]
        scene=report['scene'];table_z=scene['table']['surface_z_m']
        sorting_specs=[] if wipe_tool_only else [spec for spec in scene['objects'] if spec['name']!=wipe_tool_name]
        def pick_place_steps(spec):
            name=spec['name'];kind=spec['category'];side=spec['arm']
            original,_=object_pose(name)
            pinch='bowl' if kind in ('plates','round','big_bowl','small_bowl','bowl') else 'cup' if kind=='cup' else 'fruit'
            desired_quat=torch.tensor([[0.,2**-.5,2**-.5,0.]] if pinch=='bowl' else [[0.,1.,0.,0.]],device=device)
            def object_move_steps(*args,**kwargs):
                return move_steps(*args,orientation=desired_quat,**kwargs)
            yield from gripper_steps(side,common_robot['gripper_open_m'],name+'_open')
            grasp=task_grasp(spec,pinch,side)
            yield from object_move_steps(side,grasp+[0,0,.14],name+'_approach')
            grasp=task_grasp(spec,pinch,side)
            log('grasp_target', object=name, tcp_m=grasp.tolist())
            yield from object_move_steps(side,grasp,name+'_descend',position_tolerance=float(spec.get('grasp_position_tolerance_m',.025 if name=='produce_yellow' else .006)))
            yield from hold_steps(float(motion.get('pregrasp_settle_s',.2)))
            yield from gripper_steps(side,common_robot['gripper_close_m'],name+'_close',ramp=True)
            yield from object_move_steps(side,grasp+[0,0,.11],name+'_lift')
            lifted,_=object_pose(name);rise=float(lifted[2]-original[2])
            if rise<.025:raise RuntimeError(name+': measured lift failed '+str(rise))
            log('physical_lift_verified',object=name,lift_m=rise)
            tool=arr(hand(side)[0][0]);carry_offset=tool-lifted
            current_bounds=corners(name)
            bottom_z=table_z+.003
            if name=='plate_top':
                bottom_z=table_z+float(scene['stack_goal']['measured_plate_height_m'])+.003
            # Rim release shifted the 24 cm plate +6.5 cm in the first measured run.
            # Offset the commanded center and retain the unchanged measured goal check.
            command_xy=np.asarray(spec['goal_xy'],dtype=float).copy()
            if kind=='plates':
                command_xy[0]+=float(scene.get('plate_command_x_offset_m',{}).get(name,-.055))
            origin_target=np.r_[command_xy,bottom_z-(current_bounds[:,2].min()-lifted[2])]
            destination=origin_target+carry_offset
            safe_z=max(float(tool[2]),float(destination[2])+.10)
            yield from object_move_steps(side,[tool[0],tool[1],safe_z],name+'_clearance')
            if kind=='bowl':
                yield from hold_steps(float(motion.get('bowl_transfer_settle_s',.25)))
                carried=object_pose(name)[0]
                if carried[2]<original[2]+.025:raise RuntimeError(name+': grip lost before transfer')
                carry_offset=arr(hand(side)[0][0])-carried
                destination[:2]=command_xy+carry_offset[:2]
            yield from object_move_steps(side,[destination[0],destination[1],safe_z],name+'_transfer')
            if kind=='bowl':
                yield from hold_steps(float(motion.get('bowl_transfer_settle_s',.25)))
                carried=object_pose(name)[0]
                if carried[2]<original[2]+.025:raise RuntimeError(name+': grip lost during transfer')
                tool=arr(hand(side)[0][0]);carry_offset=tool-carried
                bounds=corners(name)
                destination=np.r_[command_xy,table_z+.003-(bounds[:,2].min()-carried[2])]+carry_offset
            yield from object_move_steps(side,destination,name+'_lower')
            yield from gripper_steps(side,common_robot['gripper_open_m'],name+'_release')
            yield from object_move_steps(side,destination+[0,0,.14],name+'_retreat')
            yield from hold_steps(float(motion.get('placement_settle_s',.35)))
            now,_=object_pose(name);error=float(np.linalg.norm(now[:2]-spec['goal_xy']))
            check=dict(object=name,physical_lift_m=rise,goal_xy_error_m=error,passed=error<.035)
            checks.append(check);report['item_checks']=checks;log('placement_checked',**check)
            if not check['passed']:raise RuntimeError(name+': placement failed '+str(error))

        if motion.get('parallel_sorting',False) and sorting_specs:
            # Each arm retains its own controller/trajectory and orientation.
            # Both targets are advanced once before the same physics interval.
            for spec in sorting_specs:
                sign=-1 if spec['arm']=='left' else 1
                if min(sign*spec['initial'][0],sign*spec['goal_xy'][0])<.10:
                    raise RuntimeError('Parallel sorting requires separate left/right workspaces')
            def arm_queue(side):
                for spec in sorting_specs:
                    if spec['arm']==side:yield from pick_place_steps(spec)
                yield from go_home_steps(side)
            active={side:arm_queue(side) for side in arms}
            saved_phases={side:'parallel_sorting_start' for side in arms}
            parallel_report={'enabled':True,'minimum_link_origin_gap_m':None,
                'guard_scope':'sampled cross-arm body origins; not full swept mesh collision checking'}
            report['parallel_sorting']=parallel_report
            while active:
                for side in list(active):
                    phase=saved_phases[side]
                    try:next(active[side])
                    except StopIteration:del active[side]
                    saved_phases[side]=phase
                if active:
                    gap=float(torch.cdist(arms['left'].data.body_pos_w,arms['right'].data.body_pos_w).min())
                    old_gap=parallel_report['minimum_link_origin_gap_m']
                    parallel_report['minimum_link_origin_gap_m']=gap if old_gap is None else min(gap,old_gap)
                    if gap<.10:raise RuntimeError('Parallel arms are too close: '+str(gap))
                    phase='parallel_sorting: '+ ' | '.join(saved_phases[side] for side in active)
                    block()
        else:
            for object_index,spec in enumerate(sorting_specs):
                for _ in pick_place_steps(spec):block()
                side=spec['arm']
                next_side=sorting_specs[object_index+1]['arm'] if object_index+1<len(sorting_specs) else None
                if motion.get('keep_arm_between_consecutive_objects',False) and next_side==side:
                    log('intermediate_home_skipped',arm=side,next_object=sorting_specs[object_index+1]['name'])
                else:
                    go_home(side)
        # Flexible cloth has local particle attachments only while grasped.
        # Surface contact is judged from its measured bottom at each waypoint.
        name=wipe_tool_name;side='right';original,_=object_pose(name)
        cloth_attachments=[]
        if assisted_cloth:
            report['grasp_mode']='contact_gated_particle_attachment'
            if scene['deformable_wipe_tool'].get('local_particle_patch',False):
                report['grasp_mode']='assisted_local_particle_patch'
            report['limitations'].append('cloth grasp is assisted: a local particle patch follows the closed gripper' if scene['deformable_wipe_tool'].get('local_particle_patch',False) else 'cloth grasp is assisted by a temporary PhysX particle attachment')
        desired_quat=torch.tensor([[0.,1.,0.,0.]],device=device)
        gripper(side,common_robot['gripper_open_m'],'cloth_open')
        b=corners(name);grasp=(b.min(0)+b.max(0))/2
        if assisted_cloth:
            grasp[0]=b.min(0)[0]+.04
            grasp[1]=b.min(0)[1]+.006
            grasp[2]=b.max(0)[2]-.01
        elif scene.get('visual_revision','').startswith('textured_rolled_blue_rag_'):
            # Pinch the middle of the roll at its center height.  The old cloth
            # had a raised tab, so its near-end/top grasp misses this cylinder.
            grasp[0]=(b.min(0)[0]+b.max(0)[0])/2
            grasp[2]=(b.min(0)[2]+b.max(0)[2])/2
        else:
            grasp[0]=b.min(0)[0]+.04;grasp[2]=b.max(0)[2]-.01
        move(side,grasp+[0,0,.12],'cloth_approach')
        if assisted_cloth:grasp[2]+=float(motion.get('cloth_grasp_height_bias_m',0.))
        move(side,grasp,'cloth_descend',position_tolerance=.016)
        gripper(side,common_robot['gripper_close_m'],'cloth_close',ramp=True)
        if assisted_cloth:
            finger_names=('panda_leftfinger','panda_rightfinger')
            robot=arms[side]
            cloth_points=objects[name].world_positions()
            hand_pos=arr(hand(side)[0][0])
            near=int(np.sum(np.linalg.norm(cloth_points-hand_pos,axis=1)<.035))
            finger_width=float(np.max(arr(robot.data.joint_pos[0,info[side]['gi']])))
            # A nearly flat grasp can leave a fingertip loaded against the
            # table. Reopen and raise a few millimeters before retrying; retain
            # the same measured closure and nearby-particle requirements.
            for retry in range(2):
                if near<12 or finger_width<=.012:break
                log('cloth_close_retry',finger_width_m=finger_width,nearby_particles=near,retry=retry)
                gripper(side,common_robot['gripper_open_m'],'cloth_retry_open')
                retry_point=arr(hand(side)[0][0]).copy();retry_point[2]+=.006
                move(side,retry_point,'cloth_retry_'+str(retry)+'_lift',position_tolerance=.003)
                gripper(side,common_robot['gripper_close_m'],'cloth_retry_close',ramp=True)
                cloth_points=objects[name].world_positions();hand_pos=arr(hand(side)[0][0])
                near=int(np.sum(np.linalg.norm(cloth_points-hand_pos,axis=1)<.035))
                finger_width=float(np.max(arr(robot.data.joint_pos[0,info[side]['gi']])))
            if near<12 or finger_width>.012:
                raise RuntimeError(f'Assisted cloth grasp rejected: {near} nearby particles, finger width {finger_width:.4f} m')
            robot_prim=stage.GetPrimAtPath('/World/Robot_'+side)
            use_pins=scene['deformable_wipe_tool'].get('local_particle_patch',False)
            if use_pins:
                count=objects[name].pin_contact_patch(hand_pos,arr(hand(side)[1][0]),
                    balanced_layers=scene['deformable_wipe_tool'].get('balanced_grasp_layers',False),
                    layers=int(scene['deformable_wipe_tool']['layers']))
                report['cloth_grasp_layer_counts']=objects[name].pin_layer_counts
                log('cloth_local_patch_pinned',particle_count=count,layer_counts=objects[name].pin_layer_counts)
            use_anchor=scene['deformable_wipe_tool'].get('kinematic_grasp_frame',False) and not use_pins
            if use_anchor:
                objects[name].move_assist_anchor(hand_pos,teleport=True)
                objects[name].assist_active=True
            for finger_name in (() if use_pins else ('grasp_frame',) if use_anchor else finger_names):
                matches=[stage.GetPrimAtPath(objects[name].prim_path+'_GraspAnchor')] if use_anchor else [p for p in Usd.PrimRange(robot_prim) if p.GetName()==finger_name]
                if len(matches)!=1:raise RuntimeError('Could not locate gripper finger '+finger_name)
                path=Sdf.Path('/World/Objects/'+name+'/Assist_'+finger_name)
                attachment=PhysxSchema.PhysxPhysicsAttachment.Define(stage,path)
                attachment.CreateActor0Rel().SetTargets([Sdf.Path('/World/Objects/'+name)])
                attachment.CreateActor1Rel().SetTargets([matches[0].GetPath()])
                if scene['deformable_wipe_tool'].get('explicit_particle_anchors',False):
                    distance=np.linalg.norm(cloth_points-hand_pos,axis=1)
                    indices=np.flatnonzero(distance<.02)
                    indices=indices[np.argsort(distance[indices])[:64]]
                    if len(indices)<12:raise RuntimeError('Too few cloth vertices inside the pinch region')
                    rest=objects[name].rest_points
                    if len(rest)!=len(cloth_points):raise RuntimeError('Cloth vertex mapping changed')
                    bi=robot.body_names.index(finger_name) if not use_anchor else None
                    finger_pos=arr(robot.data.body_link_pos_w[0,bi]) if not use_anchor else hand_pos
                    finger_quat=arr(robot.data.body_link_quat_w[0,bi]) if not use_anchor else np.array([1.,0.,0.,0.])
                    local=Rotation.from_quat(np.roll(finger_quat,-1)).inv().apply(cloth_points[indices]-finger_pos)
                    attachment.CreatePoints0Attr().Set([Gf.Vec3f(*map(float,p)) for p in rest[indices]])
                    attachment.CreatePoints1Attr().Set([Gf.Vec3f(*map(float,p)) for p in local])
                    # Anchors may lie inside the pad contact envelope.  Exclude
                    # their collisions with this finger so attachment and
                    # collision constraints do not push against each other.
                    attachment.CreateFilterType0Attr().Set('Vertices')
                    filtered=np.arange(len(rest)) if use_anchor else indices
                    attachment.CreateCollisionFilterIndices0Attr().Set(filtered.astype(int).tolist())
                    log('cloth_anchor_points_defined',finger=finger_name,anchor_count=len(indices))
                else:
                    PhysxSchema.PhysxAutoAttachmentAPI.Apply(attachment.GetPrim())
                attachment.CreateAttachmentEnabledAttr(True)
                cloth_attachments.append(attachment)
            log('cloth_assist_defined',nearby_particles=near,finger_width_m=finger_width,
                finger_paths=[str(a.GetActor1Rel().GetTargets()[0]) for a in cloth_attachments])
            hold(.04)
        move(side,grasp+[0,0,.11],'cloth_lift')
        if assisted_cloth:hold(.4)
        lifted,_=object_pose(name);rise=float(lifted[2]-original[2])
        if rise<.02:raise RuntimeError(name+' measured lift failed '+str(rise))
        if assisted_cloth:log('cloth_assist_lift_verified',lift_m=rise,hold_seconds=.4)
        tool=arr(hand(side)[0][0]);carry_offset=tool-lifted
        coverage=[]
        pressed=scene['wipe'].get('pressed_contact',{})
        for waypoint_index,point in enumerate(wipe_path({'wipe':scene['wipe']},table_z+.002)):
            now=object_pose(name)[0];cloth_bottom=corners(name)[:,2].min()
            target=np.r_[point[:2],table_z+.002-(cloth_bottom-now[2])]+carry_offset
            if pressed:target[2]=table_z+float(pressed['tcp_height_above_table_m'])
            move(side,target,'cloth_wipe_'+str(waypoint_index),position_tolerance=.004 if pressed else .012)
            if pressed:hold(float(pressed.get('settle_at_turn_s',0.)))
            if assisted_cloth:
                for correction in range(5):
                    bottom=float(corners(name)[:,2].min())
                    points=objects[name].world_positions()
                    contact_fraction=measure_cloth_contact(points,table_z,pressed)['surface_fraction'] if pressed else None
                    if abs(bottom-table_z)<.009 and (not pressed or contact_fraction>=float(pressed['minimum_contact_fraction'])):break
                    if pressed:
                        at_floor=target[2]<=table_z+float(pressed['minimum_tcp_height_m'])+.001
                        target[2]=max(table_z+float(pressed['minimum_tcp_height_m']),target[2]-.004)
                        if at_floor and pressed.get('slack_adjustment_m',0.):
                            slack=object_pose(name)[0][:2]-arr(hand(side)[0][0])[:2]
                            length=float(np.linalg.norm(slack))
                            if length>.005:
                                delta=slack/length*min(float(pressed['slack_adjustment_m']),length*.25)
                                target[:2]+=delta
                                log('cloth_contact_slack_adjustment',waypoint=waypoint_index,delta_xy_m=delta.tolist())
                        move(side,target,'cloth_wipe_'+str(waypoint_index)+'_press_'+str(correction)+'_lower',position_tolerance=.003)
                        hold(.15)
                        continue
                    target[2]+=float(np.clip(table_z+.002-bottom,-.02,.02))
                    target[2]=max(target[2],table_z+.015)
                    log('cloth_contact_height_adjustment',waypoint=waypoint_index,bottom_z_m=bottom,target_z_m=float(target[2]))
                    move(side,target,'cloth_wipe_'+str(waypoint_index)+'_contact_'+str(correction),position_tolerance=.006)
            now=object_pose(name)[0];bottom=float(corners(name)[:,2].min())
            near=abs(bottom-table_z)<.009
            contact_stats=measure_cloth_contact(objects[name].world_positions(),table_z,pressed) if pressed else {}
            contact_fraction=contact_stats.get('surface_fraction')
            gap=float(arr(hand(side)[0][0])[2]-table_z)
            coverage.append(dict(point=point,cloth_xy=now[:2].tolist(),bottom_z_m=bottom,near_table=near,tcp_above_table_m=gap,cloth_contact_fraction=contact_fraction,cloth_particle_contact_fraction=contact_stats.get('particle_fraction'),cloth_contact_measurement=contact_stats.get('basis'),cloth_contact_area_m2=contact_stats.get('contact_area_m2')))
            if pressed and (contact_fraction<float(pressed['minimum_contact_fraction']) or gap>float(pressed['tcp_height_above_table_m'])+.006):
                raise RuntimeError('Pressed cloth contact check failed at waypoint '+str(waypoint_index))
            report['wipe_waypoints']=coverage
            if not near:raise RuntimeError('Cloth lost table contact at wipe waypoint '+str(waypoint_index))
            if pressed:wipe_contact_active=True
        report['wipe_waypoints']=coverage
        wipe_contact_active=False
        now=object_pose(name)[0];tool=arr(hand(side)[0][0]);carry_offset=tool-now
        goal=np.r_[scene['objects'][-1]['goal_xy'],table_z+.008-(corners(name)[:,2].min()-now[2])]+carry_offset
        if assisted_cloth:
            goal[:2]+=np.asarray(scene['deformable_wipe_tool'].get('return_xy_bias_m',[0.,0.]))
            goal[2]-=float(scene['deformable_wipe_tool'].get('release_lower_extra_m',0.))
            if pressed:goal[2]=max(goal[2],table_z+float(pressed['tcp_height_above_table_m']))
        move(side,[tool[0],tool[1],tool[2]+.12],'cloth_raise')
        move(side,[goal[0],goal[1],goal[2]+.12],'cloth_return_transfer')
        move(side,goal,'cloth_return_lower',position_tolerance=.016)
        if assisted_cloth:hold(.4)
        if assisted_cloth and scene['deformable_wipe_tool'].get('return_center_feedback',False):
            # The folded shape changes while carrying: align the measured cloth
            # centroid on the support surface before releasing the pinned patch.
            cloth_goal=np.asarray(scene['objects'][-1]['goal_xy'])
            for correction in range(4):
                error_xy=cloth_goal-object_pose(name)[0][:2]
                log('cloth_return_center_check',error_xy_m=error_xy.tolist(),error_m=float(np.linalg.norm(error_xy)))
                if np.linalg.norm(error_xy)<.012:break
                goal=arr(hand(side)[0][0]).copy()
                goal[:2]+=np.clip(error_xy,-.06,.06)
                move(side,goal,'cloth_return_align_'+str(correction)+'_lower',position_tolerance=.006)
                hold(.25)
            if np.linalg.norm(cloth_goal-object_pose(name)[0][:2])>.018:
                raise RuntimeError('Cloth centroid did not converge before release')
            goal=arr(hand(side)[0][0]).copy()
        for attachment in cloth_attachments:
            attachment.GetAttachmentEnabledAttr().Set(False)
            stage.RemovePrim(attachment.GetPath())
        if assisted_cloth:
            objects[name].assist_active=False
            if objects[name].pin_active:log('cloth_local_patch_released',particle_count=len(objects[name].pin_indices))
            objects[name].release_contact_patch()
        if cloth_attachments:log('cloth_assist_released',attachment_count=len(cloth_attachments))
        gripper(side,common_robot['gripper_open_m'],'cloth_release')
        if assisted_cloth:hold(.8)
        move(side,goal+[0,0,.12],'cloth_retreat')
        go_home('right');go_home('left')
        phase='final_stability';before={n:object_pose(n)[0] for n in objects};hold(1.)
        stable=all(np.linalg.norm(object_pose(n)[0]-before[n])<.01 for n in objects)
        homes=all(float(torch.max(torch.abs(arms[s].data.joint_pos[0,info[s]['ai']]-home[s])))<.06 for s in arms)
        goal_checks={x['name']:float(np.linalg.norm(object_pose(x['name'])[0][:2]-x['goal_xy']))<.035 for x in scene['objects']}
        stack=True
        if 'stack_goal' in scene:
            bottom_center=object_pose('plate_bottom')[0];upper_center=object_pose('plate_top')[0]
            stack_gap=float(upper_center[2]-bottom_center[2])
            stack=bool(.018<stack_gap<.09 and np.linalg.norm(upper_center[:2]-bottom_center[:2])<.035 and goal_checks['plate_top'] and goal_checks['plate_bottom'])
            report['plate_center_height_gap_m']=stack_gap
        if wipe_tool_only:
            tool_goal_error=float(np.linalg.norm(object_pose(wipe_tool_name)[0][:2]-scene['objects'][-1]['goal_xy']))
            diagnostic_passed=bool(stable and homes and rise>=.02 and tool_goal_error<.035 and all(x['near_table'] for x in coverage))
            report.update(wipe_tool_diagnostic_passed=diagnostic_passed,
                wipe_tool_lift_m=rise,wipe_tool_goal_xy_error_m=tool_goal_error,
                independent_task_success=False,physical_sorting_verified=False)
            log('wipe_tool_diagnostic',passed=diagnostic_passed,lift_m=rise,
                goal_xy_error_m=tool_goal_error,near_table=all(x['near_table'] for x in coverage))
            if not diagnostic_passed:raise RuntimeError('Wipe tool diagnostic physical checks failed')
            return
        success=stable and homes and stack and all(goal_checks.values()) and all(x['near_table'] for x in coverage)
        report.update(independent_task_success=success,physical_sorting_verified=success,final_stable=stable,both_arms_home=homes,plate_stack_verified=stack if 'stack_goal' in scene else None,goal_checks=goal_checks,wipe_near_surface_verified=all(x['near_table'] for x in coverage))
        log('final_checks',success=success,stable=stable,homes=homes,stack=stack,goals=goal_checks)
        if not success:raise RuntimeError('Final physical checks failed')
    finally:
        report.update(frames=frame_count,simulation_seconds=step_count*dt,phase=phase)
        original_error=sys.exc_info()[0] is not None
        errors=[]
        for name,close in [('index',index.close),('events',events.close),('object_states',object_states.close),('velocity_targets',velocity_log.close)]:
            try:close()
            except Exception as exc:errors.append(dict(resource=name,error=repr(exc)))
        try:report['data_validation']=recorder.close(frame_count,report['camera_videos'])
        except Exception as exc:
            report['data_validation']=dict(passed=False,error=repr(exc));errors.append(dict(resource='modalities',error=repr(exc)))
        if errors:
            report['recording_close_errors']=errors
            if not original_error:raise RuntimeError('Recording close failed: '+json.dumps(errors))
