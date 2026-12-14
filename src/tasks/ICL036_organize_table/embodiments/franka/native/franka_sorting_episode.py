"""Physical pilot: measured Franka DLS control, contact grasps, synchronized data.

No object pose writes, fixed joints, or kinematic attachments are used here.
CuRobo handles travel; measured DLS handles slow contact segments.
All configured grasps and final placements must pass measured checks to succeed.
"""
import json
import math
import sys
from storage_guard import require_space, atomic_write
from grasp_geometry import choose_grasp


def run_episode(args, report, config, sim, stage, arms, objects, captures):
    import numpy as np
    import torch
    import imageio.v2 as imageio
    from scipy.spatial.transform import Rotation
    from pxr import Usd, UsdGeom
    from isaaclab.utils.math import quat_apply, compute_pose_error, skew_symmetric_matrix
    from franka_synchronized_parquet import SynchronizedParquet
    from franka_observation_trace import ObservationTrace

    out=args.out;dt=float(report.get('physics_dt_s',.004));fps=report['fps'];stride=round(1/(fps*dt));common_robot=report['franka_config']['robot'];tcp=common_robot['tcp_offset_m']
    if not math.isclose(stride*dt,1/fps):raise ValueError('Non-integral observation schedule')
    report.update(kind='physical_Franka_sorting_collection_demo',training_episode=False,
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
    trace=ObservationTrace(out/'observation_trace.hdf5',captures)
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
        return arr(body.data.root_pos_w[0]).copy(),arr(body.data.root_quat_w[0]).copy()

    def corners(name,exact=False):
        pos,q=object_pose(name)
        points=Rotation.from_quat(np.roll(q,-1)).apply(geometry_vertices[name] if exact else local_vertices[name])+pos
        lo=points.min(0);hi=points.max(0)
        return np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])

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
        recorder.append(step_count*dt,states,depth,matrices)
        trace.observation(rgb)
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
        ordered={s:arr(targets[s][0,info[s]['ai']+info[s]['gi']]) for s in arms}
        for side,robot in arms.items():
            robot.set_joint_position_target(targets[side]);robot.set_joint_velocity_target(velocity_targets[side]);robot.write_data_to_sim()
        sim.step(render=False);step_count+=1
        for robot in arms.values():robot.update(dt)
        for body in objects.values():body.update(dt)
        trace.control(step_count*dt,ordered)
        # No command may change inside this block: one action per observation.
        if step_count%stride==0:observe()

    def block():
        for _ in range(stride):tick()

    def hold(seconds):
        for _ in range(max(1,round(seconds*fps))):block()

    def move(side,position,label,timeout=None,orientation=None,position_tolerance=.012,angle_tolerance=.12):
        nonlocal phase
        phase=label;goal=torch.tensor([list(position)],dtype=torch.float32,device=device)
        goal_quat=desired_quat if orientation is None else orientation
        robot=arms[side];i=info[side];stable=0
        contact=label.endswith(('_descend','_lift','_lower','_retreat','_clearance'))
        if planner is not None and not contact:
            log('curobo_plan_begin',arm=side,goal_position_m=list(map(float,position)))
            qs,vs=planner.plan(side,arr(robot.data.joint_pos[0,i['ai']]).tolist(),position,
                arr(goal_quat[0]),fps,float(motion.get('curobo_time_scale',1.)))
            log('curobo_plan_ready',arm=side,trajectory_seconds=(len(qs)-1)/fps)
            for q,v in zip(qs[1:],vs[1:]):
                targets[side][:,i['ai']]=torch.as_tensor(q,device=device,dtype=targets[side].dtype)
                velocity_targets[side][:,i['ai']]=torch.as_tensor(v,device=device,dtype=targets[side].dtype)
                block()
            velocity_targets[side].zero_()
            for _ in range(round(3*fps)):
                block();pos,quat,_=hand(side)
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
                log('waypoint_reached',arm=side,position_error_m=distance,angle_error_rad=angle);return
            jac=robot.root_physx_view.get_jacobians()[:,i['ji'],:,:][:,:,i['ai']].clone()
            world_offset=quat_apply(quat,offset)
            jac[:,:3,:]-=torch.bmm(skew_symmetric_matrix(world_offset),jac[:,3:,:])
            error=torch.cat([pe,re],dim=-1)
            contact_distance=motion.get('contact_slow_distance_m',.06)
            initial_lift=label.endswith('_lift') and initial_distance-distance<.025
            precision=initial_lift or distance<=contact_distance
            position_step=motion.get('precision_position_step_m',.018) if precision else motion.get('travel_position_step_m',.018)
            joint_step=motion.get('precision_joint_step_rad',.04) if precision else motion.get('travel_joint_step_rad',.04)
            gain=motion.get('precision_gain',1.) if precision else motion.get('travel_gain',1.)
            error[:,:3]=torch.clamp(error[:,:3],-position_step,position_step)
            error[:,3:]=torch.clamp(error[:,3:],-.10,.10)
            regularizer=.08**2*torch.eye(6,device=device).unsqueeze(0)
            dq=jac.transpose(1,2)@torch.linalg.solve(jac@jac.transpose(1,2)+regularizer,error.unsqueeze(-1))
            q=robot.data.joint_pos[:,i['ai']]+(gain*dq.squeeze(-1)).clamp(-joint_step,joint_step)
            limits=robot.data.soft_joint_pos_limits[:,i['ai'],:]
            targets[side][:,i['ai']]=torch.maximum(torch.minimum(q,limits[:,:,1]-.003),limits[:,:,0]+.003)
            block()
        raise RuntimeError(f'{label}: measured TCP failed to converge; distance={distance:.4f} angle={angle:.4f}')

    def gripper(side,width,label,ramp=False):
        nonlocal phase
        phase=label
        if ramp:
            initial=targets[side][:,info[side]['gi']].clone()
            count=max(1,round(float(motion.get('gripper_ramp_s',.8))*fps))
            for step in range(1,count+1):
                targets[side][:,info[side]['gi']]=initial+(width-initial)*(step/count)
                block()
        else:
            targets[side][:,info[side]['gi']]=width
        # Wait for measured finger motion to settle, retaining a timeout.
        stable=0
        for k in range(max(1,round(.7*fps))):
            block()
            speed=float(torch.max(torch.abs(arms[side].data.joint_vel[0,info[side]['gi']])))
            position=arms[side].data.joint_pos[0,info[side]['gi']]
            open_ok=width<common_robot['gripper_open_m']-.001 or bool(torch.all(torch.abs(position-width)<.002))
            stable=stable+1 if speed<.003 and open_ok else 0
            if k>=round(.15*fps) and stable>=3:break

    def go_home(side):
        nonlocal phase
        robot=arms[side];i=info[side]
        if planner is not None:
            phase=side+'_home'
            log('curobo_joint_home_begin',arm=side,desired_joints=arr(home[side]).tolist())
            qs,vs=planner.plan_home(side,arr(robot.data.joint_pos[0,i['ai']]).tolist(),
                arr(home[side]).tolist(),fps,float(motion.get('curobo_time_scale',1.)))
            for q,v in zip(qs[1:],vs[1:]):
                targets[side][:,i['ai']]=torch.as_tensor(q,device=device,dtype=targets[side].dtype)
                velocity_targets[side][:,i['ai']]=torch.as_tensor(v,device=device,dtype=targets[side].dtype)
                block()
            velocity_targets[side].zero_()
            targets[side][:,i['ai']]=home[side]
        else:
            # Bring the released hand above its home workspace before folding the
            # joints. A direct joint interpolation from a far-side release can
            # sweep the hand/elbow across the table or the robot's own base.
            current=arr(hand(side)[0][0]);home_tool=home_tools[side]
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
            retract_timeout=max(12.,retract_distance/.04+4.)
            log('home_retract_begin',arm=side,position_m=current.tolist(),height_above_table_m=retract_z-table_z,
                travel_distance_m=retract_distance,timeout_s=retract_timeout)
            move(side,[home_tool[0],home_tool[1],retract_z],side+'_home_retract',timeout=retract_timeout,position_tolerance=.05)
            safe_z=max(retract_z,float(home_tool[2]))+.05
            move(side,[home_tool[0],home_tool[1],safe_z],side+'_home_above',orientation=home_quats[side],position_tolerance=.05)
            phase=side+'_home'
            start=robot.data.joint_pos[0,i['ai']].clone()
            log('home_begin',arm=side,desired_joints=arr(home[side]).tolist())
            home_steps=max(1,round(motion.get('home_interpolation_s',4.)*fps))
            for k in range(1,home_steps+1):
                t=k/home_steps;u=t*t*(3-2*t)
                targets[side][:,i['ai']]=start+(home[side]-start)*u;block()
        stable=0
        for attempt in range(round(4*fps)):
            block()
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
            from sorting_curobo import SortingPlanner
            planner=SortingPlanner(report['franka_config'],report['scene']['table'],report['assets'],out,dt,options=motion,obstacles=report['scene'].get('distractors',[]))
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
            prim=stage.GetPrimAtPath('/World/Objects/'+name)
            bounds=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render']).ComputeWorldBound(prim).ComputeAlignedRange()
            low=np.asarray(bounds.GetMin());high=np.asarray(bounds.GetMax())
            world=np.array([[x,y,z] for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])])
            pos,q=object_pose(name)
            # Store geometry in the body frame, not a rotated world AABB.
            cache=UsdGeom.XformCache(Usd.TimeCode.Default())
            inverse=cache.GetLocalToWorldTransform(prim).GetInverse();parts=[]
            from pxr import Usd
            for mesh_prim in Usd.PrimRange(prim):
                if mesh_prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(mesh_prim).ComputeVisibility()!='invisible':
                    points=np.asarray(UsdGeom.Mesh(mesh_prim).GetPointsAttr().Get())
                    if points.size:
                        matrix=np.asarray(cache.GetLocalToWorldTransform(mesh_prim)*inverse)
                        parts.append((np.c_[points,np.ones(len(points))]@matrix)[:,:3])
            if not parts:raise RuntimeError('No visible mesh geometry: '+name)
            geometry_vertices[name]=np.concatenate(parts)
            local_vertices[name]=Rotation.from_quat(np.roll(q,-1)).inv().apply(world-pos)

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
        counts={k:0 for k in report['scene']['target_regions']};checks=[]
        for object_index,spec in enumerate(report['scene']['objects']):
            name=spec['name'];kind=spec['category'];side=spec['arm'];bounds=corners(name)
            original,_=object_pose(name)
            # Panda finger translation is local Y. Rz(90) Rx(180) maps
            # this axis onto world X, across the selected bowl wall.
            desired_quat=torch.tensor([[0.,2**-.5,2**-.5,0.]] if (kind=='bowl' or (kind=='cup' and bounds[:,0].max()-bounds[:,0].min()>.078))
                else [[0.,1.,0.,0.]],device=device)
            grasp=choose_grasp(bounds,kind,side)
            log('grasp_candidate',object=name,category=kind,point_m=grasp.tolist(),
                strategy='radial_bowl_wall_pinch_v3' if kind=='bowl' else ('centered_upper_wall_pinch_v2' if kind=='cup' else 'existing_grasp'),
                tool_quaternion_wxyz=arr(desired_quat[0]).tolist())
            gripper(side,common_robot['gripper_open_m'],name+'_open')
            move(side,grasp+[0,0,float(motion.get('approach_height_m',.16))],name+'_approach')
            if kind=='cup':
                # Refresh after approach; do not close at a stale cup location.
                grasp=choose_grasp(corners(name),kind,side)
                move(side,grasp,name+'_descend',position_tolerance=.003,angle_tolerance=.06)
                shift=float(np.linalg.norm(object_pose(name)[0][:2]-original[:2]))
                log('cup_alignment',object=name,object_shift_xy_m=shift,tool_position_m=arr(hand(side)[0][0]).tolist())
                if shift>.008:
                    raise RuntimeError(f'{name}: cup displaced {shift:.4f} m during approach; refusing stale-position closure')
            else:
                grasp=choose_grasp(corners(name),kind,side)
                move(side,grasp,name+'_descend',position_tolerance=.003 if kind in ('bowl','fruit') else .012)
            if kind=='fruit' and bounds[:,1].max()-bounds[:,1].min()>.078:
                if np.linalg.norm(object_pose(name)[0][:2]-original[:2])>.008:
                    grasp=choose_grasp(corners(name),kind,side)
                    move(side,grasp+[0,0,.10],name+'_realign_above')
                    grasp=choose_grasp(corners(name),kind,side)
                    move(side,grasp,name+'_descend',position_tolerance=.003)
            hold(float(motion.get('pregrasp_settle_s',.3)))
            log('pregrasp_alignment',object=name,tool_position_m=arr(hand(side)[0][0]).tolist(),
                object_position_m=object_pose(name)[0].tolist())
            gripper(side,common_robot['gripper_close_m'],name+'_close',ramp=kind in ('cup','bowl') or bounds[:,1].max()-bounds[:,1].min()>.078)
            opening=arr(arms[side].data.joint_pos[0,info[side]['gi']])
            log('gripper_closure',object=name,finger_positions_m=opening.tolist(),
                object_position_m=object_pose(name)[0].tolist())
            if kind=='cup' and float(opening.sum())<.001:
                raise RuntimeError(f'{name}: fingers closed empty (sum={opening.sum():.6f} m); no physical grasp')
            move(side,grasp+[0,0,float(motion.get('lift_height_m',.12))],name+'_lift')
            lifted,_=object_pose(name);rise=float(lifted[2]-original[2])
            if rise<.025:raise RuntimeError(f'{name}: physical grasp failed; measured lift {rise:.4f} m')
            log('physical_lift_verified',object=name,lift_m=rise)
            tool=arr(hand(side)[0][0]);carry_offset=tool-lifted
            region=report['scene']['target_regions'][kind];slot=counts[kind];counts[kind]+=1
            category_count=sum(item['category']==kind for item in report['scene']['objects'])
            if category_count==1:
                # One item per region: use its near-side center, with room
                # for the measured object footprint plus acceptance margin.
                half=np.array(region['half_extent_xy'])
                footprint=(bounds[:,:2].max(0)-bounds[:,:2].min(0))/2
                near_offset=min(float(motion.get('single_target_near_offset_m',.105)),float(half[1]-footprint[1]-.015))
                if near_offset<0:raise RuntimeError(name+': object does not fit target region')
                xy=np.array(region['center_xy'])+[0.,-near_offset]
            else:
                xy=np.array(region['center_xy'])+[-.075 if slot==0 else .075,-.06 if kind=='cup' else -.03+.04*slot]
            current_bounds=corners(name)
            origin_target=np.r_[xy,report['scene']['table']['surface_z_m']+.006-(current_bounds[:,2].min()-lifted[2])]
            destination=origin_target+carry_offset
            safe_z=max(float(tool[2]),float(destination[2])+float(motion.get('transfer_clearance_m',.15)))
            move(side,[tool[0],tool[1],safe_z],name+'_clearance')
            move(side,[destination[0],destination[1],safe_z],name+'_transfer')
            move(side,destination,name+'_lower')
            gripper(side,common_robot['gripper_open_m'],name+'_release')
            move(side,destination+[0,0,float(motion.get('retreat_height_m',.15))],name+'_retreat')
            hold(float(motion.get('placement_settle_s',.6)))
            b=corners(name,exact=True);delta=b[:,:2]-np.array(region['center_xy'])
            inside=bool(np.all(np.abs(delta)<=np.array(region['half_extent_xy'])-.003))
            check=dict(object=name,physical_lift_m=rise,inside_category=inside)
            checks.append(check);report['item_checks']=checks
            log('placement_checked',**check)
            if not inside:raise RuntimeError(name+': released object outside correct category region')
            remaining=report['scene']['objects'][object_index+1:]
            if motion.get('skip_home_between_same_arm_objects',False) and remaining and remaining[0]['arm']==side:
                log('home_skipped_for_next_pick',arm=side,next_object=remaining[0]['name'])
            else:
                go_home(side)
        phase='final_stability';before={n:object_pose(n)[0] for n in objects};hold(1.)
        stable=all(np.linalg.norm(object_pose(n)[0]-before[n])<.003 and np.linalg.norm(arr(b.data.root_lin_vel_w[0]))<.02 for n,b in objects.items())
        homes=all(float(torch.max(torch.abs(arms[s].data.joint_pos[0,info[s]['ai']]-home[s])))<.06 for s in arms)
        # Recheck EVERY object after all later motions, not only at release.
        inside_final=[]
        for item in report['scene']['objects']:
            region=report['scene']['target_regions'][item['category']]
            b=corners(item['name'],exact=True);inside_final.append(bool(np.all(np.abs(b[:,:2]-region['center_xy'])<=np.array(region['half_extent_xy'])-.003)))
        success=stable and homes and all(inside_final) and len(checks)==len(report['scene']['objects'])
        report.update(independent_task_success=success,physical_sorting_verified=success,
            final_stable=stable,both_arms_home=homes,final_category_checks=inside_final)
        log('final_checks',success=success,stable=stable,homes=homes,inside_final=inside_final)
        if not success:raise RuntimeError('Final physical task checks failed')
    finally:
        report.update(frames=frame_count,simulation_seconds=step_count*dt,phase=phase)
        original_error=sys.exc_info()[0] is not None
        errors=[]
        for name,close in [('trace',trace.close),('index',index.close),('events',events.close),('object_states',object_states.close),('velocity_targets',velocity_log.close)]:
            try:close()
            except Exception as exc:errors.append(dict(resource=name,error=repr(exc)))
        try:report['data_validation']=recorder.close(frame_count,report['camera_videos'])
        except Exception as exc:
            report['data_validation']=dict(passed=False,error=repr(exc));errors.append(dict(resource='modalities',error=repr(exc)))
        if errors:
            report['recording_close_errors']=errors
            if not original_error:raise RuntimeError('Recording close failed: '+json.dumps(errors))
