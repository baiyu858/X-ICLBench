"""Fixed-layout physical pilot; every grasp must pass a measured lift check.

No object pose writes, attachments, or reward changes are used. Pilot output
is diagnostic video and state, not an accepted training episode.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from task_packages.T01_pick_place_object.tools.expert.motion_planning import RoboDojoMotionPlanningAdapter
from task_packages.T01_pick_place_object.tools.expert.grasp_planner import (
    set_active_arm, top_down_orientation_wxyz, link6_position_for_gripper_center,
)
from task_packages.T01_pick_place_object.tools.expert.embodiment import GRIPPER_CENTER_IN_LINK6_M
from task_packages.T01_pick_place_object.tools.expert.scene_state import _jsonable
exec(compile(Path(__file__).with_name('native_tableware_capture.py').read_text(), str(Path(__file__).with_name('native_tableware_capture.py')), 'exec'), globals())



class DesktopMotionAdapter(RoboDojoMotionPlanningAdapter):
    """Keep commanded joints during finger motion and retain native plans."""
    def __init__(self,*args,**kwargs):
        self._arm_targets={};self.stage_controls={};self.record_stage=None
        self.motion_speed_factor=min(2.0,max(1.0,float(os.environ.get('ICL036_MOTION_SPEED_FACTOR','1.5'))))
        super().__init__(*args,**kwargs)

    def _hold_control(self,action=None):
        control=super()._hold_control(action)
        for prefix,robot in self._robots.items():
            key=self.robot_manager.process_name(robot.arm_name)
            if key in self._arm_targets:control[key]['position']=list(self._arm_targets[key])
        return control

    def _execute_controls(self,sequence,*,render,on_step):
        import copy
        if not sequence:return
        sequence=list(sequence)
        keys=[self.robot_manager.process_name(r.arm_name) for r in self._robots.values()]
        def stationary(control,reference):
            return all(k not in control or (
                control[k]['position']==reference[k]['position'] and
                all(abs(v)<1e-9 for v in control[k]['velocity'])) for k in keys)
        # Endpoint holds and closed-loop settle ticks retain their real duration.
        moving_end=len(sequence)
        while moving_end>0 and stationary(sequence[moving_end-1],sequence[-1]):
            moving_end-=1
        if self.record_stage and moving_end>0:
            self.stage_controls[self.record_stage]=copy.deepcopy(sequence)
        factor=self.motion_speed_factor
        if self.record_stage and self.record_stage.endswith(('_grasp','_lift')):
            factor=min(factor,1.5)
        if self.record_stage and self.record_stage.startswith('keyboard_') and self.record_stage.endswith('_contact'):
            factor=1.0
        if self.record_stage and factor>1.0 and moving_end>2:
            count=max(2,math.ceil(moving_end/factor))
            indices=sorted({round(i*(moving_end-1)/(count-1)) for i in range(count)})
            actual_factor=(moving_end-1)/(len(indices)-1)
            moving=copy.deepcopy([sequence[i] for i in indices])
            for control in moving:
                for key in keys:
                    if key in control:
                        control[key]['velocity']=[actual_factor*v for v in control[key]['velocity']]
            sequence=moving+sequence[moving_end:]
        for robot in self._robots.values():
            key=self.robot_manager.process_name(robot.arm_name)
            if key in sequence[-1]:self._arm_targets[key]=list(sequence[-1][key]['position'])
        return super()._execute_controls(sequence,render=render,on_step=on_step)


def run_expert(env, repo, out, items, common):
    GRIPPER_CENTER_IN_LINK6_M=[common['robot']['tcp_offset_m'],0.,0.]
    alignment=json.loads(Path(__file__).with_name('configs').joinpath('native_keyboard_alignment.json').read_text())
    (out/'native_keyboard_alignment_used.json').write_text(json.dumps(alignment,indent=2)+'\n')
    allowed = {'mouse', 'garage', 'alarm', 'keyboard'}
    # Clear the mouse physically before approaching the keyboard right edge.
    if set(items)==allowed:items=['alarm','mouse','keyboard','garage']
    (out/'execution_order.json').write_text(json.dumps(dict(labels=items,reason='Move mouse onto its pad before keyboard yaw correction; keep all other objects in collision world'),indent=2)+'\n')
    (out/'native_tableware_capture.py').write_text(Path(__file__).with_name('native_tableware_capture.py').read_text())
    if not items or len(items) != len(set(items)) or set(items) - allowed:
        raise ValueError(f'Invalid items: {items}')
    layout = env.scene_manager.config.get('env0')
    adapter = DesktopMotionAdapter(env, position_tolerance_m=.012)
    adapter.prepare()
    homes = {arm: adapter.current_arm_joints(arm) for arm in ('left', 'right')}
    import shared_runtime.camera_profile as camera_profile
    from franka_config import front_specs
    camera_profile.THIRD_PERSON_CAMERAS=front_specs(common)
    recorder = RGBVideoRecorder(env, out / 'video.mp4', camera_name='cam_head',
                                fps=common['cameras']['fps'], every_steps=round(1/(common['cameras']['fps']*float(env.dt))), all_cameras=True, include_third_person=True,common=common,adapter=adapter)
    motion_start_frame=recorder.frame_count
    motion_fps=float(common['cameras']['fps'])
    max_motion_seconds=float(os.environ.get('ICL036_MAX_MOTION_SECONDS','45'))
    base_capture=recorder.capture
    def capture_with_motion_deadline(*args,**kwargs):
        result=base_capture(*args,**kwargs)
        elapsed=(recorder.frame_count-motion_start_frame)/motion_fps
        if elapsed>max_motion_seconds:raise RuntimeError(f'ICL036 motion exceeded {max_motion_seconds:g} s ({elapsed:.2f} s)')
        return result
    recorder.capture=capture_with_motion_deadline
    # Apply every front camera optical/extrinsic value from the shared config.
    from pxr import UsdGeom,Gf
    for name,spec in common['cameras']['front'].items():
        camera=UsdGeom.Camera(env.scene_manager.stage.GetPrimAtPath('/World/'+name))
        for op in UsdGeom.Xformable(camera.GetPrim()).GetOrderedXformOps():
            if op.GetOpType()==UsdGeom.XformOp.TypeOrient:
                q=spec['quat_wxyz'];op.Set(Gf.Quatf(q[0],*q[1:]))
        camera.CreateFocalLengthAttr(spec['focal_length_mm'])
        camera.CreateHorizontalApertureAttr(spec['horizontal_aperture_mm'])
        camera.CreateVerticalApertureAttr(spec['vertical_aperture_mm'])
        camera.CreateClippingRangeAttr(Gf.Vec2f(*spec['clipping_range_m']))
    records = []
    active_item = None

    def log(stage, **data):
        entry = {'stage': stage, 'frame': recorder.frame_count, 'motion_seconds': recorder.frame_count / motion_fps, **_jsonable(data)}
        records.append(entry)
        (out / 'expert_progress.json').write_text(json.dumps(records, indent=2))
        print('[ICL036 EXPERT]', stage, flush=True)
        if stage.endswith('_placed') and recorder._previous_frame is not None:
            recorder._imageio.imwrite(out/(stage+'.png'),recorder._previous_frame)

    def find(label):
        for kind in ('Rigid', 'Geometry'):
            for instances in layout.get(kind, {}).values():
                for item in instances:
                    if item.get('label') == label:
                        found = env.scene_manager.get_objects(env_ids=[0], object_name=item['inst_name'],
                                                              object_type=kind.lower())
                        if len(found) != 1:
                            raise RuntimeError(f'Cannot uniquely locate {label}')
                        return item, next(iter(found.values()))
        raise KeyError(label)

    def pose(label):
        item, obj = find(label)
        pos, ori = obj.get_world_pose()
        return np.asarray(_jsonable(pos), float).reshape(-1, 3)[0], np.asarray(_jsonable(ori), float).reshape(-1, 4)[0]

    def bbox(label):
        item, _ = find(label)
        kind = 'Rigid' if label in allowed else 'Geometry'
        meta = json.loads((__import__('shared_runtime.asset_paths',fromlist=['asset_root']).asset_root(repo) / 'Object/RoboDojo' / kind / item['category'] /
                           f"{int(item['category_idx']):05d}" / 'metadata.json').read_text())
        return np.asarray(meta['geometry']['aligned_bbox']['vertices'], float) * np.asarray(item['scale'])

    def physical_vertices(label):
        from pxr import Usd,UsdGeom,UsdPhysics
        item,body=find(label);stage=env.scene_manager.stage
        root=stage.GetPrimAtPath(item['prim_path'])
        xforms=UsdGeom.XformCache();cloud=[];paths=[]
        for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdGeom.Mesh) and (prim.HasAPI(UsdPhysics.CollisionAPI) or '/collision/' in str(prim.GetPath())):
                points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
                if len(points):
                    world=np.c_[points,np.ones(len(points))]@np.asarray(xforms.GetLocalToWorldTransform(prim))
                    cloud.append(world[:,:3]);paths.append(str(prim.GetPath()))
        if not cloud:
            log('collision_geometry_fallback',object=label)
            return bbox(label)
        p,q=pose(label)
        local=Rotation.from_quat(np.roll(q,-1)).inv().apply(np.concatenate(cloud)-p)
        low,high=local.min(0),local.max(0)
        log('physical_contact_bounds',object=label,low_m=low,high_m=high,collision_paths=paths)
        return np.array([[x,y,z] for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])])

    def finger_contact_geometry(arm,normal,tangent,height_max):
        """Measure the real closed-finger surfaces at keyboard height."""
        from pxr import Usd,UsdGeom
        stage=env.scene_manager.stage
        ee=adapter.current_action()[f'{arm}_ee_pose']
        tcp=np.asarray(ee[:3])+Rotation.from_quat(np.roll(ee[3:],-1)).apply(GRIPPER_CENTER_IN_LINK6_M)
        cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'])
        fingers=[]
        for prim in stage.Traverse():
            if prim.GetName() in ('panda_leftfinger','panda_rightfinger'):
                bounds=cache.ComputeWorldBound(prim).ComputeAlignedRange()
                center=(np.asarray(bounds.GetMin())+np.asarray(bounds.GetMax()))/2
                fingers.append((float(np.linalg.norm(center-tcp)),prim))
        if len(fingers)<2:raise RuntimeError('Cannot locate physical Franka finger meshes')
        chosen=sorted(fingers,key=lambda row:row[0])[:2]
        xforms=UsdGeom.XformCache();cloud=[]
        for _,root in chosen:
            for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
                if prim.IsA(UsdGeom.Mesh):
                    points=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
                    if len(points):
                        world=np.c_[points,np.ones(len(points))]@np.asarray(xforms.GetLocalToWorldTransform(prim))
                        cloud.append(world[:,:3])
        if not cloud:raise RuntimeError('Finger mesh point cloud is empty')
        points=np.concatenate(cloud)
        top=common['table']['center_m'][2]+common['table']['size_m'][2]/2
        section=points[(points[:,2]>=top+.001)&(points[:,2]<=height_max)]
        if not len(section):
            log('finger_section_missing',mesh_min=points.min(0),mesh_max=points.max(0),tcp=tcp,height_max=height_max)
            raise RuntimeError('No finger surface intersects the keyboard side height')
        relative=section-tcp
        projections=relative@normal
        offset=float(projections.max())
        front=relative[projections>=offset-.002]
        lateral=float(np.mean(front@tangent))
        log('finger_contact_geometry',arm=arm,normal_offset_m=offset,tangent_offset_m=lateral,
            points=len(section),finger_paths=[str(prim.GetPath()) for _,prim in chosen])
        return offset,lateral

    def contact_servo(arm,goal,quat,stage,timeout=4.):
        return contact_servos({arm:(goal,quat)},stage,timeout)

    def contact_servos(goals,stage,timeout=6.):
        """One measured contact-control tick for all participating arms."""
        import copy
        states={}
        def array(value):return value.detach().cpu().numpy()
        for arm,(goal,quat) in goals.items():
            robot=adapter._robot(arm)
            asset=env.robot_manager.robot_key[env.robot_manager.robot_list.index(robot)]
            bi=asset.body_names.index(common['robot']['tcp_parent_link'])
            states[arm]=(robot,asset,bi,[asset.joint_names.index(n) for n in common['robot']['arm_joint_names']],np.asarray(goal),Rotation.from_quat(np.roll(quat,-1)))
        stride=round(1/(float(env.dt)*common['cameras']['fps']));stable=0
        for tick in range(round(timeout*common['cameras']['fps'])):
            control=adapter._hold_control();points=[];distance=angle=0.;diagnostics={}
            for arm,(robot,asset,bi,ai,goal,goal_rot) in states.items():
                hand_rot=Rotation.from_quat(np.roll(array(asset.data.body_link_quat_w[0,bi]),-1))
                offset=hand_rot.apply([0.,0.,common['robot']['tcp_offset_m']])
                point=array(asset.data.body_link_pos_w[0,bi])+offset;points.append(point)
                error_p=goal-point
                error_r=(goal_rot*Rotation.from_matrix(hand_rot.as_matrix()@np.asarray(robot.delta_matrix)).inv()).as_rotvec()
                distance=max(distance,float(np.linalg.norm(error_p)));angle=max(angle,float(np.linalg.norm(error_r)))
                diagnostics[arm]=dict(current_tcp_m=point.tolist(),goal_tcp_m=goal.tolist(),position_error_m=float(np.linalg.norm(error_p)),angle_error_rad=float(np.linalg.norm(error_r)))
                ji=bi-1 if asset.is_fixed_base else bi
                jac=array(asset.root_physx_view.get_jacobians()[0,ji,:,:][:,ai]).copy()
                ox,oy,oz=offset
                skew=np.array([[0.,-oz,oy],[oz,0.,-ox],[-oy,ox,0.]])
                jac[:3]-=skew@jac[3:]
                error=np.r_[np.clip(error_p,-.008,.008),np.clip(error_r,-.03,.03)]
                dq=jac.T@np.linalg.solve(jac@jac.T+.04**2*np.eye(6),error)
                target=array(asset.data.joint_pos[0,ai])+np.clip(2.0*dq,-.05,.05)
                limits=array(asset.data.soft_joint_pos_limits[0,ai,:]);target=np.clip(target,limits[:,0]+.003,limits[:,1]-.003)
                control[adapter.robot_manager.process_name(robot.arm_name)]={'position':target.tolist(),'velocity':[0.]*7}
                closed=adapter._map_gripper(robot,0.)
                control[adapter.robot_manager.process_name(robot.gripper_name)]={'position':closed,'velocity':[0.]*len(closed)}
            if len(points)==2 and np.linalg.norm(points[0]-points[1])<.10:raise RuntimeError('Dual keyboard TCP separation below 10 cm')
            if tick % 30 == 0:log(stage+'_servo_feedback',tick=tick,arms=diagnostics,keyboard_pose=pose('keyboard'))
            stable=stable+1 if distance<.050 and angle<.06 else 0
            if stable>=2:
                log(stage+'_done',backend='measured_contact_servo',arms=list(goals),position_error_m=distance,angle_error_rad=angle)
                return
            adapter._execute_controls([copy.deepcopy(control) for _ in range(stride)],render=False,on_step=recorder.capture)
        raise RuntimeError(f'{stage}: contact TCP did not converge ({distance:.4f} m, {angle:.4f} rad)')

    def move(arm, center, quat, grip, stage):
        action = adapter.current_action()
        action[f'{arm}_ee_pose'] = list(link6_position_for_gripper_center(center, quat, GRIPPER_CENTER_IN_LINK6_M)) + list(quat)
        action[f'{arm}_ee_joint_state'] = [grip]
        # Synchronize furniture and other task objects for the active base.
        # Exclude only the object being deliberately contacted by the fingers.
        sync_world(arm)
        log(stage, arm=arm, center=center, orientation=quat)
        if stage.startswith(('keyboard_push_','keyboard_side_push_')):
            contact_servo(arm,center,quat,stage)
            return
        if stage in ('keyboard_retreat','keyboard_side_retreat'):
            ee=adapter.current_action()[f'{arm}_ee_pose']
            point=np.asarray(ee[:3])+Rotation.from_quat(np.roll(ee[3:],-1)).apply(GRIPPER_CENTER_IN_LINK6_M)
            contact_servo(arm,point+[0,0,.04],quat,stage+'_clearance')
        adapter.position_tolerance_m=.01 if stage.endswith('_grasp') and active_item in ('garage','alarm') else .012
        adapter.record_stage=stage
        try:
            result = adapter.execute_path(action, arm_prefix=arm, render=False, on_step=recorder.capture)
        finally:adapter.record_stage=None
        log(stage + '_done', result=result.__dict__)

    def gripper(arm, value):
        action = adapter.current_action()
        action[f'{arm}_ee_joint_state'] = [value]
        outcome=adapter.execute_gripper_closed_loop(action, arm_prefix=arm, render=False, on_step=recorder.capture)
        log('gripper_settled',arm=arm,command=value,result=outcome.__dict__)

    def settle(steps=100):
        for _ in range(steps):
            env.sim_step(render=False)
            recorder.capture()

    def home(arm):
        sync_world(arm)
        previous_stage=adapter.record_stage
        adapter.record_stage=arm+'_return_home'
        try:
            adapter.execute_joint_path(homes[arm], adapter.current_action(), arm_prefix=arm,
                                       render=False, on_step=recorder.capture)
        finally:adapter.record_stage=previous_stage

    def align_keyboard(vertices,contact_height):
        """Trim yaw with opposing edge pushes; never set the object pose."""
        tolerance=math.radians(alignment['yaw_tolerance_deg'])
        low,high=vertices.min(0),vertices.max(0);mid=(low+high)/2
        used=set()
        for cycle in range(alignment['max_correction_pairs']):
            for side,normal_sign in [('left',1.),('right',-1.)]:
                p,q=pose('keyboard');rotation=Rotation.from_quat(np.roll(q,-1))
                yaw=rotation.as_euler('xyz')[2]
                if abs(yaw)<=tolerance:
                    for previous in sorted(used):gripper(previous,1);home(previous)
                    settle(60)
                    final_yaw=Rotation.from_quat(np.roll(pose('keyboard')[1],-1)).as_euler('xyz')[2]
                    log('keyboard_alignment_verified',yaw_deg=math.degrees(final_yaw),tolerance_deg=alignment['yaw_tolerance_deg'])
                    if abs(final_yaw)>tolerance:raise RuntimeError('Keyboard yaw drifted after withdrawal')
                    return
                # Keep the right-front approach clear of the unsorted mouse.
                if side=='right' and yaw>0:continue
                desired_turn=-float(np.sign(yaw))
                tangent=(-desired_turn if side=='left' else desired_turn)*min(.055,.7*(high[1]-low[1])/2)
                edge_x=low[0] if side=='left' else high[0]
                set_active_arm(side);gripper(side,0)
                outside=np.array([edge_x-normal_sign*.025,mid[1]+tangent,mid[2]])
                point=p+rotation.apply(outside);point[2]=contact_height
                quat=top_down_orientation_wxyz(yaw+math.pi/2)
                prefix=f'keyboard_align_{side}_{cycle}'
                move(side,point+[0,0,.10],quat,0,prefix+'_pre')
                move(side,point,quat,0,prefix+'_contact')
                normal=rotation.apply([normal_sign,0.,0.]);axis=rotation.apply([0.,1.,0.])
                corners=rotation.apply(vertices)+p
                offset,lateral=finger_contact_geometry(side,normal,axis,float(corners[:,2].mean())+.004)
                p,q=pose('keyboard');rotation=Rotation.from_quat(np.roll(q,-1))
                yaw=rotation.as_euler('xyz')[2]
                step=float(np.clip(abs(yaw)*.10,.006,.015))
                edge=np.array([edge_x-normal_sign*offset,mid[1]+tangent-lateral,mid[2]])
                goal=p+rotation.apply(edge)+rotation.apply([normal_sign*step,0.,0.])
                goal[2]=contact_height
                log(prefix+'_push',yaw_before_deg=math.degrees(yaw),step_m=step)
                contact_servo(side,goal,quat,prefix+'_push',timeout=6.)
                ee=adapter.current_action()[f'{side}_ee_pose']
                point=np.asarray(ee[:3])+Rotation.from_quat(np.roll(ee[3:],-1)).apply(GRIPPER_CENTER_IN_LINK6_M)
                contact_servo(side,point+[0,0,.04],quat,prefix+'_clearance',timeout=6.)
                move(side,point+[0,0,.10],quat,0,prefix+'_retreat')
                used.add(side);settle(30)
                after=Rotation.from_quat(np.roll(pose('keyboard')[1],-1)).as_euler('xyz')[2]
                log(prefix+'_feedback',yaw_after_deg=math.degrees(after),object_position=pose('keyboard')[0])
        for side in sorted(used):gripper(side,1);home(side)
        yaw=Rotation.from_quat(np.roll(pose('keyboard')[1],-1)).as_euler('xyz')[2]
        if abs(yaw)>tolerance:raise RuntimeError(f'Keyboard alignment failed: {math.degrees(yaw):.3f} deg')
        log('keyboard_alignment_verified',yaw_deg=math.degrees(yaw),tolerance_deg=alignment['yaw_tolerance_deg'])

    def sync_world(arm):
        from curobo.scene import Scene
        from task_packages.T01_pick_place_object.tools.expert.scene import franka_planner_scene_model
        robot = adapter._robot(arm)
        base = np.asarray(robot.entity_origin_pose[:3], float)
        base_rot = Rotation.from_quat(np.roll(robot.entity_origin_pose[3:], -1))
        model = franka_planner_scene_model([
            {'default_root_pos': base.tolist(), 'default_root_rot': list(robot.entity_origin_pose[3:])}
        ], common['table']['center_m'][2]+common['table']['size_m'][2]/2)
        # Replace legacy camera/stand proxies with the actual aligned USD meshes.
        # CameraStand is visual-only in PhysX, but its geometry remains a planner obstacle.
        for key in list(model['cuboid']):
            if 'camera_stand' in key or 'head_camera' in key:
                del model['cuboid'][key]
        from pxr import Usd,UsdGeom
        stage_usd=env.scene_manager.stage
        cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'])
        count=0
        for prim in stage_usd.Traverse():
            path=str(prim.GetPath())
            on_stand='/geometry/camera_stand/' in path
            on_mount=path in ('/World/HeadCameraHousing','/World/HeadCameraBoom','/World/HeadCameraBracket')
            if not ((on_stand and prim.IsA(UsdGeom.Mesh)) or on_mount):continue
            box=cache.ComputeWorldBound(prim).ComputeAlignedRange()
            low=np.asarray(box.GetMin());high=np.asarray(box.GetMax())
            if not np.isfinite(np.r_[low,high]).all():raise RuntimeError('Invalid actual stand bounds: '+path)
            center=base_rot.inv().apply((low+high)/2-base)
            rotation=np.roll(base_rot.inv().as_quat(),1)
            model['cuboid'][f'aligned_camera_part_{count}']=dict(dims=np.maximum(high-low,.001).tolist(),pose=center.tolist()+rotation.tolist())
            count+=1
        if count<4:raise RuntimeError('Aligned camera geometry missing from planner')
        for label in ('mouse', 'keyboard', 'garage', 'alarm', 'drawer', 'monitor', 'cube_cushion', 'frame'):
            if label == active_item:
                continue
            p, q = pose(label)
            vertices = bbox(label)
            local_center = (vertices.min(0) + vertices.max(0)) / 2
            rotation = Rotation.from_quat(np.roll(q, -1))
            xyz = base_rot.inv().apply(p + rotation.apply(local_center) - base)
            ori = np.roll((base_rot.inv() * rotation).as_quat(), 1)
            model['cuboid'][label] = {'dims': np.maximum(vertices.max(0) - vertices.min(0),.001).tolist(),
                                      'pose': xyz.tolist() + ori.tolist()}
        for item in getattr(env,'_icl036_collection_clutter',[]):
            center=base_rot.inv().apply(np.asarray(item['center'])-base)
            model['cuboid']['collection_clutter_'+item['name']]=dict(dims=item['dims'],pose=center.tolist()+np.roll(base_rot.inv().as_quat(),1).tolist())
        # Save the requested world before update, so cache failures remain diagnosable.
        with (out / 'collision_scenes.jsonl').open('a') as stream:
            stream.write(json.dumps({'arm': arm, 'contact_item': active_item,
                'cuboid_count':len(model['cuboid']), 'aligned_camera_parts':count, 'model': model}) + '\n')
        adapter._planner(robot).motion_planner.update_world(Scene.create(model))

    try:
        recorder.warmup(render_frames=10)
        settle(20)
        if recorder._previous_frame is not None:
            recorder._imageio.imwrite(out/'initial_head.png',recorder._previous_frame)
        log('initial', poses={name: pose(name) for name in allowed})
        for label in items:
            active_item = label
            arm = 'right' if label in ('mouse', 'keyboard') else 'left'
            set_active_arm(arm)
            p, q = pose(label)
            vertices = bbox(label)
            rot = Rotation.from_quat(np.roll(q, -1))
            world_vertices = rot.apply(vertices) + p
            center = (world_vertices.min(0) + world_vertices.max(0)) / 2
            if False: # Original figurine-only grasp is replaced by cup rim grasp.
                # A tall figurine cannot be grasped at bbox mid-height from
                # above: its head collides with the palm before descent ends.
                # Use a real mesh section below the top to locate the neck.
                _, body = find(label)
                mesh = np.asarray(body.sample_mesh_vertices()[0], dtype=float)
                grasp_z = mesh[:, 2].max() - .035
                section = mesh[np.abs(mesh[:, 2] - grasp_z) < .008]
                if len(section) < 4:
                    raise RuntimeError('Figurine upper grasp section is empty')
                center[:2] = (section[:, :2].min(0) + section[:, :2].max(0)) / 2
                center[2] = grasp_z
                log('garage_grasp_section', center=center,
                    section_extents=section.max(0)-section.min(0))
            if label=='mouse':center[2]-=.0066
            yaw = rot.as_euler('xyz')[2] + math.pi / 2
            quat = top_down_orientation_wxyz(yaw)
            if label in ('garage','alarm'):
                from grasp_geometry import choose_grasp
                center=choose_grasp(world_vertices,'cup' if label=='garage' else 'bowl',arm)
                if label=='alarm':
                    low,high=world_vertices.min(0),world_vertices.max(0)
                    center=(low+high)/2;center[1]=low[1]+.006;center[2]=high[2]-.006
                quat=top_down_orientation_wxyz(math.pi/2)
                log(label+'_tableware_grasp',center=center,category='cup' if label=='garage' else 'bowl')
            if label == 'keyboard':
                vertices=physical_vertices(label)
                world_vertices=rot.apply(vertices)+p
                center=(world_vertices.min(0)+world_vertices.max(0))/2
                # Two separated closed fingertips share the forward push. CuRobo
                # handles each approach; both measured targets execute together.
                quat=top_down_orientation_wxyz(0)
                body_low,body_high=vertices.min(0),vertices.max(0);body_mid=(body_low+body_high)/2
                contact_height=common['table']['center_m'][2]+common['table']['size_m'][2]/2+.0094
                # Stage 1: left arm translates X by pushing the left edge.
                # Stage 2 is forbidden until the measured object X is verified.
                target_x=float(pose('frame')[0][0]);target_y=float(pose('frame')[0][1])
                x_tolerance=.005
                set_active_arm('left');gripper('left',0)
                p_now,q_now=pose(label);current_rot=Rotation.from_quat(np.roll(q_now,-1))
                yaw=float(current_rot.as_euler('xyz')[2])
                if p_now[0]>target_x+x_tolerance:
                    raise RuntimeError('Keyboard is right of frame; left-edge push cannot correct negative X')
                if target_x-p_now[0]>x_tolerance:
                    edge=np.array([body_low[0]-.025,body_mid[1],body_mid[2]])
                    point=p_now+current_rot.apply(edge);point[2]=contact_height
                    quat=top_down_orientation_wxyz(yaw+math.pi/2)
                    move('left',point+[0,0,.16],quat,0,'keyboard_x_pre_push')
                    move('left',point,quat,0,'keyboard_x_contact')
                    corners=current_rot.apply(vertices)+p_now
                    normal_offset,tangent_offset=finger_contact_geometry('left',current_rot.apply([1.,0.,0.]),current_rot.apply([0.,1.,0.]),float(corners[:,2].mean())+.004)
                    for i in range(32):
                        p_now,q_now=pose(label);current_rot=Rotation.from_quat(np.roll(q_now,-1))
                        yaw=float(current_rot.as_euler('xyz')[2]);error=target_x-float(p_now[0])
                        log('keyboard_x_feedback',iteration=i,object_position=p_now,target_x_m=target_x,error_m=error,yaw_rad=yaw)
                        if abs(error)<=x_tolerance:break
                        if error<0:raise RuntimeError('Keyboard X overshot during left-arm push')
                        # Positive-Y contact for positive yaw produces correcting torque.
                        steering=float(np.clip(.20*yaw,-.04,.04))
                        edge=np.array([body_low[0]-normal_offset,body_mid[1]+steering-tangent_offset,body_mid[2]])
                        point=p_now+current_rot.apply(edge)
                        point[0]+=min(.016,max(0.,error-.002));point[2]=contact_height
                        quat=top_down_orientation_wxyz(yaw+math.pi/2)
                        contact_servo('left',point,quat,f'keyboard_x_push_{i}',timeout=6.)
                    ee=adapter.current_action()['left_ee_pose']
                    point=np.asarray(ee[:3])+Rotation.from_quat(np.roll(ee[3:],-1)).apply(GRIPPER_CENTER_IN_LINK6_M)
                    contact_servo('left',point+[0,0,.04],ee[3:],'keyboard_x_clearance',timeout=6.)
                    move('left',point+[0,0,.16],ee[3:],0,'keyboard_x_retreat')
                    gripper('left',1);home('left');settle(60)
                measured_x=float(pose(label)[0][0])
                if abs(measured_x-target_x)>x_tolerance:
                    raise RuntimeError(f'Keyboard X alignment failed before dual forward push: {measured_x:.4f} vs {target_x:.4f} m')
                log('keyboard_x_verified',measured_x_m=measured_x,target_x_m=target_x,tolerance_m=x_tolerance)
                geometry={}
                # Both hands contact the lower edge, inset from its actual corners.
                corner_x={'left':body_low[0]+.018,'right':body_high[0]-.018}
                if corner_x['right']-corner_x['left']<.10:
                    raise RuntimeError('Keyboard corner contact separation below 10 cm')
                log('keyboard_dual_contact_design',left='lower-left corner',right='lower-right corner',corner_inset_m=.018)
                for side in ('left','right'):
                    set_active_arm(side);gripper(side,0)
                    p_now,q_now=pose(label);current_rot=Rotation.from_quat(np.roll(q_now,-1))
                    yaw=current_rot.as_euler('xyz')[2];quat=top_down_orientation_wxyz(yaw)
                    edge=np.array([corner_x[side],body_low[1]-.018,body_mid[2]])
                    contact=p_now+current_rot.apply(edge);contact[2]=contact_height
                    move(side,contact+[0,0,.16],quat,0,'keyboard_dual_'+side+'_pre')
                    move(side,contact,quat,0,'keyboard_dual_'+side+'_contact')
                    geometry[side]=finger_contact_geometry(side,current_rot.apply([0.,1.,0.]),current_rot.apply([1.,0.,0.]),float(world_vertices[:,2].mean())+.004)
                for i in range(48):
                    p_now,q_now=pose(label);current_rot=Rotation.from_quat(np.roll(q_now,-1))
                    yaw_error=float(current_rot.as_euler('xyz')[2])
                    log('keyboard_dual_feedback',yaw_rad=yaw_error,object_position=p_now)
                    if abs(p_now[1]-target_y)<.005 and abs(yaw_error)<math.radians(2):break
                    advance=float(np.clip(target_y-p_now[1],0.,.025))
                    correction=float(np.clip(.08*yaw_error,-.004,.004));goals={}
                    for side in ('left','right'):
                        normal_offset,tangent_offset=geometry[side]
                        edge=np.array([corner_x[side]-tangent_offset,body_low[1]-normal_offset,body_mid[2]])
                        point=p_now+current_rot.apply(edge)
                        point[1]+=max(0.,advance+(correction if side=='left' else -correction))
                        point[2]=contact_height
                        goals[side]=(point,top_down_orientation_wxyz(yaw_error))
                    contact_servos(goals,f'keyboard_dual_push_{i}')
                # Withdraw together vertically before either arm returns home.
                for height in (.04,):
                    goals={}
                    for side in ('left','right'):
                        ee=adapter.current_action()[f'{side}_ee_pose'];r=Rotation.from_quat(np.roll(ee[3:],-1))
                        point=np.asarray(ee[:3])+r.apply(GRIPPER_CENTER_IN_LINK6_M)
                        point[2]=contact_height+height;goals[side]=(point,ee[3:])
                    contact_servos(goals,'keyboard_dual_retreat_'+str(height),timeout=6.)
                for side in ('left','right'):
                    ee=adapter.current_action()[f'{side}_ee_pose'];r=Rotation.from_quat(np.roll(ee[3:],-1))
                    point=np.asarray(ee[:3])+r.apply(GRIPPER_CENTER_IN_LINK6_M)
                    point[2]=contact_height+.16
                    move(side,point,ee[3:],0,'keyboard_dual_'+side+'_retreat')
                    gripper(side,1);home(side)
                settle()
                align_keyboard(vertices,contact_height)
                log('keyboard_placed', pose=pose(label))
                keyboard_checks=env._keyboard_checks()
                coverage=bool(env.reward_manager.check_once(keyboard_checks[1],0))
                if not coverage:raise RuntimeError('Keyboard footprint does not yet cover native frame rectangle')
                continue
            gripper(arm, 1)
            move(arm, center + [0, 0, .17], quat, 1, label + '_pregrasp')
            try:
                move(arm, center, quat, 1, label + '_grasp')
            except Exception as exc:
                if label!='alarm' or 'motion planning failed' not in str(exc):raise
                low,high=world_vertices.min(0),world_vertices.max(0)
                center=(low+high)/2;center[1]=low[1]+.006;center[2]=high[2]-.006
                quat=top_down_orientation_wxyz(math.pi/2)
                log('alarm_front_rim_candidate',center=center)
                move(arm,center+[0,0,.12],quat,1,'alarm_front_pregrasp')
                move(arm,center,quat,1,'alarm_front_grasp')
            gripper(arm, 0)
            move(arm, center + [0, 0, .16], quat, 0, label + '_lift')
            lifted, lifted_q = pose(label)
            if lifted[2] - p[2] < .025:
                raise RuntimeError(f'{label}: physical grasp failed, lift={lifted[2]-p[2]:.4f} m')
            log(label + '_lift_verified', pose=pose(label))
            # Keep the actual object-to-gripper translation measured after lift.
            ee = adapter.current_action()[f'{arm}_ee_pose']
            grasp_center = np.asarray(ee[:3]) + Rotation.from_quat(np.roll(ee[3:], -1)).apply(GRIPPER_CENTER_IN_LINK6_M)
            offset = grasp_center - lifted
            support = {'mouse': 'mousemat', 'garage': 'cube_cushion', 'alarm': 'drawer'}[label]
            sp, sq = pose(support)
            sv = Rotation.from_quat(np.roll(sq, -1)).apply(bbox(support)) + sp
            target = (sv.min(0) + sv.max(0)) / 2
            if label=='alarm':target[1]=sv[:,1].min()+.071
            target[2] = sv[:, 2].max() - (rot.apply(vertices)[:, 2].min()) + .008
            # The mouse's local +Y must point along world +X.
            dest_quat = top_down_orientation_wxyz(0) if label in ('mouse','garage','alarm') else quat
            # Rotate the measured offset along with the gripper yaw change.
            change = Rotation.from_quat(np.roll(dest_quat, -1)) * Rotation.from_quat(np.roll(quat, -1)).inv()
            dest_center = target + change.apply(offset)
            # Keep clearance above the destination without forcing a distant
            # Franka into an unreachable high-wrist pose near full extension.
            safe_z = max(1.08, dest_center[2] + .07)
            if label=='alarm':safe_z=dest_center[2]+.04
            if label=='garage':safe_z=max(common['table']['center_m'][2]+common['table']['size_m'][2]/2+.17,dest_center[2]+.07)
            move(arm, [*grasp_center[:2], safe_z], quat, 0, label + '_clearance')
            if label=='garage':
                move(arm,[dest_center[0],grasp_center[1],safe_z],dest_quat,0,label+'_cabinet_detour')
            move(arm, [*dest_center[:2], safe_z], dest_quat, 0, label + '_transport')
            move(arm, dest_center, dest_quat, 0, label + '_place')
            gripper(arm, 1)
            retreat=dest_center + [0,0,.16]
            if label in ('garage','alarm'):retreat=np.array([*dest_center[:2],safe_z])
            if label in ('garage','alarm'):
                robot=adapter._robot(arm);key=adapter.robot_manager.process_name(robot.arm_name)
                original=adapter.stage_controls[label+'_place']
                sequence=[]
                for old_control in reversed(original):
                    control=adapter._hold_control()
                    control[key]={'position':list(old_control[key]['position']),
                                  'velocity':[-v for v in old_control[key]['velocity']]}
                    sequence.append(control)
                sequence[-1][key]['velocity']=[0.]*7
                log(label+'_retreat',strategy='reverse_verified_native_descent')
                adapter.record_stage=label+'_verified_reverse_retreat'
                try:adapter._execute_controls(sequence,render=False,on_step=recorder.capture)
                finally:adapter.record_stage=None
                desired=np.asarray(sequence[-1][key]['position'])
                for _ in range(180):
                    error=float(np.max(np.abs(np.asarray(adapter.current_arm_joints(arm))-desired)))
                    if error<.03:break
                    adapter._execute_controls([adapter._hold_control()],render=False,on_step=recorder.capture)
                if error>=.03:raise RuntimeError(f'{label} reverse retreat joint error {error:.4f} rad')
                log(label+'_retreat_done',joint_error_rad=error)
            else:
                move(arm, retreat, dest_quat, 1, label + '_retreat')
            home(arm)
            settle()
            log(label + '_placed', pose=pose(label))
        settle(180)
        env.run_reward()
        checks = env._single_item_score_options()
        # Native stability predicates update their baseline on evaluation.
        # Establish it, advance physics, then evaluate the final stationary state.
        for group in checks:
            for check in group:
                env.reward_manager.check_once(check, 0)
        settle(100)
        per_item = {name: [bool(env.reward_manager.check_once(c, 0)) for c in group]
                    for name, group in zip(('mouse', 'keyboard', 'garage', 'alarm'), checks)}
        support_checks={}
        for label,support in [('garage','cube_cushion'),('alarm','drawer')]:
            p,q=pose(label);sp,sq=pose(support)
            ov=Rotation.from_quat(np.roll(q,-1)).apply(bbox(label))+p
            sv=Rotation.from_quat(np.roll(sq,-1)).apply(bbox(support))+sp
            low,high=sv.min(0),sv.max(0)
            from native_support_surface import mesh_triangles,surface_height
            support_item,_=find(support)
            triangles=mesh_triangles(env.scene_manager.stage,env.scene_manager.stage.GetPrimAtPath(support_item['prim_path']))
            surface=surface_height(triangles,p[:2])
            bottom=float(ov[:,2].min());gap=bottom-surface
            within=bool(np.all(ov[:,:2].min(0)>=low[:2]-.003) and np.all(ov[:,:2].max(0)<=high[:2]+.003))
            support_checks[label]=dict(whole_footprint_on_support=within,bottom_gap_m=float(gap),support_surface_z_m=surface,bbox_ceiling_z_m=float(high[2]),object_position_m=p.tolist())
            supported=within if label=='alarm' else bool(np.all(p[:2]>=low[:2]) and np.all(p[:2]<=high[:2]))
            per_item[label].append(bool(supported and -.01<=gap<=.015))
        log('tableware_support_checks',checks=support_checks)
        keyboard_yaw=Rotation.from_quat(np.roll(pose('keyboard')[1],-1)).as_euler('xyz')[2]
        per_item['keyboard'].append(bool(abs(keyboard_yaw)<=math.radians(alignment['yaw_tolerance_deg'])))
        log('keyboard_final_alignment',yaw_deg=math.degrees(keyboard_yaw),tolerance_deg=alignment['yaw_tolerance_deg'])
        home_ok = bool(env.reward_manager.check_once(env.reward_manager.all_robot_back_to_origin(), 0))
        pilot_success = all(all(per_item[name]) for name in items) and home_ok
        success = set(items) == allowed and pilot_success
        log('final_checks', per_item=per_item, robots_home=home_ok, task_success=success)
        if not pilot_success:raise RuntimeError('Final native checks failed: '+json.dumps(dict(per_item=per_item,robots_home=home_ok)))
        recorder.close()
        return {'task_success': success, 'pilot_success': pilot_success,
                'parquet_validation': recorder.modalities.validation,
                'dataset_schema_version': 'icl036_franka_shared_synchronized_v1',
                'item_checks': per_item, 'robots_home': home_ok,
                'camera_videos': recorder.camera_videos, 'frames': recorder.frame_count}
    finally:
        recorder.close()
