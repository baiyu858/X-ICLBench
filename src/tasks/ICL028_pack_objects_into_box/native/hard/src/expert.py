"""Ground-truth classification FSM, official cuRobo, measured PhysX guards."""
from pathlib import Path
from types import SimpleNamespace
import copy,itertools,json,traceback,hashlib,xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.episode_recorder import EpisodeRecorder,TCP
from success import box_corners,evaluate,TARGETS
from geometry import world_vertices
from release_poses import release_bases,release_attitudes

def arr(value):
    if hasattr(value,'detach'):value=value.detach().cpu().numpy()
    return np.asarray(value)

def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')

def run(env,cfg,objects,state,manifest,out,dt,*,max_objects=5,replay_source=None,object_order=None):
    from omegaconf import OmegaConf
    from shared_runtime.native_x5 import NativeX5Arm,NativeJointView,robot_root
    from shared_runtime.native_curobo import NativeCuroboBackend
    from shared_runtime.curobo_planning import resample_path,quaternion
    from env.robot_manager.control_manager import MetaControl
    from pxr import Usd,UsdGeom,UsdPhysics
    result={'success':False,'complete_task':False,'task_reward_passed':False,'original_official_four_object_reward_applicable':False,'events':[],
            'planner_backend':'official RobotManager cuRobo through shared_runtime.NativeCuroboBackend',
            'physics_attachments_used':False,'object_teleport_used':False,'completed_objects':[]}
    manager=env.robot_manager;manager.set_origin_endpose();manager.set_robot_init_state();env.reward_manager.init_state()
    ep=SimpleNamespace(native_env=env,manager=manager,repo=Path(__file__).resolve().parents[3]/'runtime/RoboDojo',physics_dt=dt,
                       result=result,args=SimpleNamespace(output_dir=out),configs=OmegaConf.to_container(cfg.robot.robots,resolve=True),
                       pending_controls={},arms=[],stage=env.scene_manager.stage,step_count=0)
    ep.robots=[NativeJointView(k) for k in manager.robot_key]
    ep.arms=[NativeX5Arm(ep,i) for i in range(2)]
    planning=json.loads((Path(__file__).resolve().parents[3]/'configs/planning_profile.json').read_text())
    result['planning_profile']=planning
    models={o['label']:o for o in manifest['objects']}
    grasp_specs={o['label']:o for o in json.loads((Path(__file__).resolve().parents[3]/'configs/task_spec.json').read_text())['objects']}
    ep.native_objects={name:obj for name,obj in objects.items() if name!='pack_box'}
    homes=[a.robot.get_joint_positions()[a.arm].copy() for a in ep.arms]
    # The upstream X5 cuRobo sphere model omits link7/link8. Measure the
    # fully open finger collision meshes and guard them alongside cuRobo.
    open_fingers=[];open_finger_parts=[]
    for arm in ep.arms:
        if float(arm.robot.get_joint_positions()[arm.grip[0]])<.035:raise RuntimeError('Open finger calibration requires open grippers')
        toolp,toolr=arm.pose();vertices=[];parts=[]
        cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy','guide'],False,True)
        for link,view in arm.finger_views.items():
            root=ep.stage.GetPrimAtPath(arm.root_path+'/'+link)
            fp,fq=view.get_world_poses();fp=arr(fp)[0];fr=Rotation.from_quat(np.roll(arr(fq)[0],-1)).as_matrix()
            for prim in Usd.PrimRange(root):
                if not prim.HasAPI(UsdPhysics.CollisionAPI) or UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:continue
                bound=cache.ComputeRelativeBound(prim,root).ComputeAlignedRange()
                if bound.IsEmpty():continue
                low,high=np.array(bound.GetMin()),np.array(bound.GetMax())
                corners=np.array(list(itertools.product(*zip(low,high))))
                component=(corners@fr.T+fp-toolp)@toolr
                parts.append(component);vertices.extend(component.tolist())
        if not vertices:raise RuntimeError('Missing native finger collision geometry')
        measured=np.asarray(vertices)
        if not np.isfinite(measured).all() or np.max(np.abs(measured))>.5:raise RuntimeError('Invalid native finger collision envelope')
        open_fingers.append(measured);open_finger_parts.append(parts)
    write(out/'open_finger_collision_envelopes.json',{'source':'measured native link7/link8 collider bounds in link6 frame',
          'vertices_m':[v.tolist() for v in open_fingers],'component_vertices_m':[[p.tolist() for p in parts] for parts in open_finger_parts],'upstream_sphere_model_omits_fingers':True})
    hard_plan=json.loads((out/'hard_scene.json').read_text())
    clutter_boxes=[]
    for item in hard_plan['distractors']:
        low,high=np.asarray(item['actual_bounds_world_m'],dtype=float)
        clutter_boxes.append(('clutter/'+item['asset']['id'],(low+high)/2,high-low+.006,np.eye(3)))
    if not 9<=len(clutter_boxes)<=11:raise RuntimeError('Mixed Hard requires9..11 measured clutter obstacles')
    lows=np.array([c-d/2 for _,c,d,_ in clutter_boxes]);highs=np.array([c+d/2 for _,c,d,_ in clutter_boxes])
    taskxy=np.array([m['position_m'][:2] for m in manifest['objects']]);region_low=taskxy.min(0)-.13;region_high=taskxy.max(0)+.13
    relevant=(lows[:,:2]<=region_high).all(1)&(highs[:,:2]>=region_low).all(1)
    clutter_transit_top=float(highs[relevant,2].max()) if relevant.any() else .765
    routing_top=min(clutter_transit_top,.84)
    result['routing_clearance_top_z_m']=routing_top
    result.update(hard_clutter_proxy_count=len(clutter_boxes),hard_clutter_measured_frames_checked=0,mixed_clutter_transit_top_z_m=clutter_transit_top)
    write(out/'clutter_collision_proxies.json',{'source':'measured USD world AABBs,3mm expansion','visual_physics_preserved':True,'included_in_curobo':True,'finger_and_payload_sweeps_checked':True,'boxes':[{'name':n,'center_m':c.tolist(),'extents_m':d.tolist()} for n,c,d,_ in clutter_boxes]})
    active=None;payload=None;frames=[];initial=state();capture=None;command_log=None;trajectory=None

    def check_measured_clutter(current):
        def check(points,label):
            lo,hi=points.min(0),points.max(0)
            overlaps=np.minimum(hi,highs)-np.maximum(lo,lows)
            hits=np.flatnonzero((overlaps>.002).all(1))
            if len(hits):raise RuntimeError(label+': measured visual intersection with '+clutter_boxes[int(hits[0])][0])
        for arm in ep.arms:
            pos,rot=arm.pose()
            for component in open_finger_parts[arm.index]:check(component@rot.T+pos,'finger'+str(arm.index))
        if active is not None and payload is not None:
            item=current[active];check(world_vertices(item['position_m'],item['quaternion_wxyz'],models[active]),'payload '+active)
        result['hard_clutter_measured_frames_checked']+=1
    default_order=[name for name in TARGETS if models[name]['role']!='already_sorted']
    order=default_order if object_order is None else list(object_order)
    if len(order)!=len(set(order)) or not set(order).issubset(default_order):raise ValueError('Invalid manipulation order')
    todo=order[:max_objects]

    def obstacle_boxes(index):
        current=state();boxes=[]
        for name,item in current.items():
            p=np.asarray(item['position_m']);r=Rotation.from_quat(np.roll(item['quaternion_wxyz'],-1)).as_matrix()
            if name=='pack_box':
                for part in models[name]['wall_parts']:
                    boxes.append((name+'/'+part['name'],p+r@np.asarray(part['center_m']),np.array(part['extents_m']),r))
            else:
                corners=world_vertices(p,item['quaternion_wxyz'],models[name])
                low,high=corners.min(axis=0),corners.max(axis=0)
                boxes.append((name,(low+high)/2,high-low,np.eye(3)))
        boxes.extend(clutter_boxes)
        # Shared native world already contains the official table. Keep other fixtures.
        cache=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default','render','proxy'])
        for name,obj in env.scene_manager.get_objects(env_ids=[0],object_type='geometry').items():
            if str(obj.instance_config.get('label')) in objects:continue
            bound=cache.ComputeWorldBound(ep.stage.GetPrimAtPath(obj.prim_path)).ComputeAlignedRange()
            if not bound.IsEmpty():
                low,high=np.array(bound.GetMin()),np.array(bound.GetMax());boxes.append(('fixture/'+name,(low+high)/2,high-low,np.eye(3)))
        other=1-index;root=robot_root(manager.robot_key[other],ep.stage)
        for link in ('base_link','link1','link2','link3','link4','link5','link6','link7','link8','camera_base','camera'):
            prim=ep.stage.GetPrimAtPath(root+'/'+link)
            if not prim.IsValid():raise RuntimeError('Missing other-arm collision link '+link)
            bound=cache.ComputeWorldBound(prim).ComputeAlignedRange()
            if bound.IsEmpty():continue
            low,high=np.array(bound.GetMin()),np.array(bound.GetMax())
            # USD gets refreshed at every camera sample. Also transform its bounds
            # by the measured body pose to handle the steps between renders.
            anchor=link if link in manager.robot_key[other].body_names else 'link6'
            old=np.asarray(UsdGeom.Xformable(ep.stage.GetPrimAtPath(root+'/'+anchor)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            pose=arr(manager.get_link_pose(manager.robot_list[other],anchor,env_idx_list=[0],is_relative=False)[0])
            actual=np.eye(4);actual[:3,3]=pose[:3];actual[:3,:3]=Rotation.from_quat(np.roll(pose[3:],-1)).as_matrix()
            corners=np.array(list(itertools.product(*zip(low,high))));corners=(actual@np.linalg.inv(old)@np.column_stack([corners,np.ones(8)]).T).T[:,:3]
            low,high=corners.min(axis=0),corners.max(axis=0)
            boxes.append(('other_arm/'+link,(low+high)/2,high-low,np.eye(3)))
        return boxes

    class Backend(NativeCuroboBackend):
        def __init__(self,episode):
            # Planning guidance only: no physical joints, attachments or robot changes.
            planner=episode.manager.planner[episode.manager.robot_list[0].robot_name]
            cfg=copy.deepcopy(planner.robot_cfg);kin=cfg['robot_cfg']['kinematics'];spheres=kin['collision_spheres']
            original_urdf=Path(kin['urdf_path']);tree=ET.parse(original_urdf)
            for joint in tree.getroot().findall('joint'):
                if joint.attrib['name'] in planning['planner_joint_bounds_rad']:
                    lo,hi=planning['planner_joint_bounds_rad'][joint.attrib['name']];limit=joint.find('limit')
                    limit.set('lower',str(max(float(limit.attrib['lower']),lo)));limit.set('upper',str(min(float(limit.attrib['upper']),hi)))
            for mesh in tree.getroot().iter('mesh'):
                filename=mesh.attrib.get('filename','')
                if filename and not Path(filename).is_absolute() and not filename.startswith('package:'):mesh.set('filename',str(original_urdf.parent/filename))
            bounded=out/'planner_bounds.urdf';tree.write(bounded,encoding='unicode');kin['urdf_path']=str(bounded)
            write(out/'planner_constraints.json',{'profile':planning,'original_urdf_sha256':hashlib.sha256(original_urdf.read_bytes()).hexdigest(),'bounded_urdf_sha256':hashlib.sha256(bounded.read_bytes()).hexdigest(),'physical_robot_unchanged':True})
            if not isinstance(spheres,dict):raise RuntimeError('Expected native inline collision-sphere model')
            added=[]
            for component in open_finger_parts[0]:
                lo,hi=component.min(0),component.max(0);radius=min(.012,float((hi-lo).min())/2-.001)
                axes=[np.linspace(a+radius,b-radius,max(1,int(np.ceil((b-a-2*radius)/(1.6*radius)))+1)) for a,b in zip(lo,hi)]
                for center in itertools.product(*axes):added.append({'center':[float(x) for x in center],'radius':radius})
            added.append({'center':TCP.tolist(),'radius':.010})
            spheres.setdefault('link6',[]).extend(added);planner.robot_cfg=cfg
            episode.result['planner_open_finger_guidance_spheres']=len(added)
            write(out/'planner_gripper_guidance.json',{'physical_robot_unchanged':True,'link':'link6','spheres':added,'full_measured_finger_and_payload_guards_retained':True})
            super().__init__(episode)
        def scene(self,index,carried,phase=None):
            model=copy.deepcopy(self.table);base=ep.arms[index].kine.base
            proxies=[]
            for n,(name,center,dims,rotation) in enumerate(obstacle_boxes(index)):
                contact_target=name==active and phase in ('grasp','trial_lift','lift','retreat')
                excluded=name==carried or contact_target
                local=base[:3,:3].T@(center-base[:3,3]) if not excluded else np.array([100.,100.,100.])
                model.setdefault('cuboid',{})['icl028_'+str(n)]={'dims':np.maximum(dims,.0001).tolist(),
                    'pose':local.tolist()+quaternion(base[:3,:3].T@rotation)}
                proxies.append({'name':name,'center':center.tolist(),'dims':dims.tolist(),'rotation':rotation.tolist(),'excluded_for_contact':excluded})
            result['collision_proxies']=proxies
            return model

        def check_fingers(self,index,path,phase,clutter_only=False):
            boxes=[b for b in obstacle_boxes(index) if not clutter_only or b[0].startswith('clutter/')]
            for q in resample_path(path,120):
                fk=ep.arms[index].kine.fk(q)
                # Keep distinct collision components: the empty gap between the
                # two fingers is not solid geometry.
                for component in open_finger_parts[index]:
                    points=component@fk[:3,:3].T+fk[:3,3]
                    if not clutter_only and points[:,2].min()<.764:raise RuntimeError(phase+': open fingers intersect table')
                    for name,center,dims,rot in boxes:
                        if name==active:continue
                        local=(points-center)@rot;low,high=local.min(axis=0),local.max(axis=0)
                        if np.all(np.minimum(high,dims/2)-np.maximum(low,-dims/2)>.0015):
                            raise RuntimeError(phase+': open finger component intersects '+name)

        def plan_joints(self,index,current,goal,phase):
            path=super().plan_joints(index,current,goal,phase)
            self.check_fingers(index,path,phase)
            return path

        def plan_pose(self,index,current,position,orientation,phase,carried=None):
            try:
                path=super().plan_pose(index,current,position,orientation,phase,carried)
            except RuntimeError:
                if payload is not None and phase in ('transfer','place','retreat') and sum(d['phase']==phase for d in result.get('failed_pose_ik_diagnostics',[]))<4:
                    cfg=ep.configs[index];mount=cfg['default_root_pos']+cfg['default_root_rot']
                    diagnostic={'phase':phase,'goal_position_m':np.asarray(position).tolist(),'goal_quaternion_wxyz':quaternion(orientation)}
                    try:
                        ik=self.planner.solve_ik_to_joint(current,np.asarray(position).tolist()+quaternion(orientation),mount)
                        diagnostic['official_standalone_ik_status']=ik.get('status')
                    except RuntimeError as exc:
                        if any(t in str(exc).lower() for t in ('cuda error','out of memory','illegal memory','device-side')):raise
                        diagnostic['diagnostic_error']=str(exc)
                    result.setdefault('failed_pose_ik_diagnostics',[]).append(diagnostic)
                    write(out/'failed_pose_ik_diagnostics.json',result['failed_pose_ik_diagnostics'])
                raise
            if phase in ('transfer','transfer_high','place','retreat','park_clearance'):self.check_fingers(index,path,phase)
            else:self.check_fingers(index,path,phase,clutter_only=True)
            if carried is not None and payload is not None:
                offset,local_rotation,extents=payload
                checked_boxes=obstacle_boxes(index)
                for q in resample_path(path,120):
                    fk=ep.arms[index].kine.fk(q);p=fk[:3,3]+fk[:3,:3]@offset;r=fk[:3,:3]@local_rotation
                    cs=world_vertices(p,np.roll(Rotation.from_matrix(r).as_quat(),1),models[carried])
                    if cs[:,2].min()<.764:raise RuntimeError(phase+': payload intersects table')
                    for name,center,dims,rot in checked_boxes:
                        if name==carried:continue
                        local=(cs-center)@rot;low,high=local.min(axis=0),local.max(axis=0)
                        if np.all(np.minimum(high,dims/2)-np.maximum(low,-dims/2)>.0015):
                            raise RuntimeError(phase+': payload intersects '+name)
            return path

    def event(phase,name=None,**extra):
        item={'phase':phase,'object':name,'step':ep.step_count,**extra};result['events'].append(item)
        print('[ICL028 EXPERT] '+json.dumps(item),flush=True);write(out/'motion_progress.json',result)

    def final_frame():
        current=state();opens=[];home=[];retreated=[]
        for i,arm in enumerate(ep.arms):
            q=arm.robot.get_joint_positions();opens.append(float(q[arm.grip[0]])>.035)
            home.append(float(np.max(np.abs(q[arm.arm]-homes[i])))<.05)
            tcp=arm.pose()[0]+arm.pose()[1]@TCP
            retreated.append(all(np.linalg.norm(tcp-np.asarray(current[n]['position_m']))>.08 for n in TARGETS))
        return {'timestamp':ep.step_count*dt,'objects':current,'grippers_open':all(opens),'robot_back_to_origin':all(home),'grippers_retreated':all(retreated)}

    def step():
        env.step([MetaControl(copy.deepcopy(ep.pending_controls))])
        env.sim_step(render=False);ep.step_count+=1
        current=state()
        if any(not np.isfinite(s['position_m']).all() or s['position_m'][2]<.745 for s in current.values()):raise RuntimeError('Invalid/dropped object physics')
        if active is not None and payload is not None:
            arm=ep.arms[holding_arm];p,r=arm.pose();offset=payload[0]
            drift=float(np.linalg.norm(r.T@(np.asarray(current[active]['position_m'])-p)-offset))
            if drift>.018:raise RuntimeError(active+': payload slipped '+str(drift)+'m')
        if capture.tick(ep.step_count):
            check_measured_clutter(current)
            frame=final_frame();frames.append(frame)
            if len(frames)>180:frames.pop(0)
            trajectory.write(json.dumps({'frame_idx':capture.frames-1,'step':ep.step_count,**frame})+'\n');trajectory.flush()
        command_log.write(json.dumps({'step':ep.step_count,'control':ep.pending_controls})+'\n')

    def hold(arm,grip,seconds):
        q=arm.commanded[arm.arm].copy()
        for _ in range(round(seconds/dt)):arm.command(q,grip);step()

    def release_grasp(arm):
        # The native generic controller permits ~10 mm finger changes per step.
        # Ramp the requested opening to avoid flinging a rigid bracelet caught
        # around a finger. Only regular motor targets are used.
        q=arm.commanded[arm.arm].copy()
        start=float(arm.robot.get_joint_positions()[arm.grip[0]])
        event('open_gripper_slowly',active,arm=arm.index)
        for grip in np.linspace(start,.044,round(1.0/dt)):
            arm.command(q,float(grip));step()
        hold(arm,.044,.5)

    def execute(arm,path,grip,phase,target=None,orientation=None):
        event(phase,active,arm=arm.index)
        motion=json.loads((Path(__file__).resolve().parents[3]/'configs/motion_profile.json').read_text())
        duration=motion['park_s'] if phase in ('park_between_objects','return_home') else motion['move_s']
        points=resample_path(path,max(1,round(duration/dt)))
        result.setdefault('motion_profile',motion)
        for q in points:arm.command(q,grip);step()
        hold(arm,grip,motion['tracking_hold_s'])
        if target is not None:
            for _ in range(round(planning['additional_tracking_hold_s']/dt)):
                p,r=arm.pose();pe=float(np.linalg.norm(p-target));ae=float(np.degrees(Rotation.from_matrix(orientation@r.T).magnitude()))
                if pe<=.004 and ae<=2.:break
                arm.command(points[-1],grip);step()
        if target is not None:
            p,r=arm.pose();pe=float(np.linalg.norm(p-target));ae=float(np.degrees(Rotation.from_matrix(orientation@r.T).magnitude()))
            result.setdefault('tracking_checks',[]).append({'phase':phase,'position_error_m':pe,'angle_error_deg':ae})
            if pe>.008 or ae>5:raise RuntimeError(f'{phase}: measured tracking {pe}m/{ae}deg')

    def move(arm,tcp,orientation,phase,grip,carried=None):
        target=np.asarray(tcp)-orientation@TCP
        current=arm.robot.get_joint_positions()[arm.arm].copy()
        try:path=backend.plan_pose(arm.index,current,target,orientation,phase,carried)
        except RuntimeError as exc:
            if phase!='transfer' or any(t in str(exc).lower() for t in ('cuda error','out of memory','illegal memory')):raise
            # Removing the optional 10 mm carry margin still keeps the payload
            # above the verified release clearance. The full payload path is checked.
            target=target-np.array([0.,0.,.010])
            path=backend.plan_pose(arm.index,current,target,orientation,phase,carried)
        execute(arm,path,grip,phase,target,orientation)

    def placement_center(name,current,quaternion_override=None):
        from packing import placement_candidates
        if quaternion_override is None:
            quaternion_override=current[name]['quaternion_wxyz']
        candidates=placement_candidates(name,current,manifest,quaternion_override,preserve_future=True)
        if not candidates:raise RuntimeError(name+': no free placement region in measured box')
        return candidates[0]

    def world_box_rotation(current):
        return Rotation.from_quat(np.roll(current['pack_box']['quaternion_wxyz'],-1)).as_matrix()

    def release_clearance(current):
        box_rotation=world_box_rotation(current)
        bp=np.asarray(current['pack_box']['position_m'])
        rim=bp[2]+models['pack_box']['rim_z_m']
        for name in result['completed_objects']:
            cs=world_vertices(current[name]['position_m'],current[name]['quaternion_wxyz'],models[name])
            rim=max(rim,float(cs[:,2].max()))
        return rim

    try:
        event('initialize_full_collision_world')
        backend=Backend(ep);ep.curobo_backend=backend
        event('initialize_five_camera_capture')
        capture=EpisodeRecorder(env,cfg,out,dt,arms=ep.arms)
        event('five_camera_capture_ready')
        trajectory=(out/'trajectory.jsonl').open('w');command_log=(out/'commands.jsonl').open('w')
        first_frame=final_frame();frames.append(first_frame)
        trajectory.write(json.dumps({'frame_idx':0,'step':0,**first_frame})+'\n');trajectory.flush()
        write(out/'initial_robot_joints.json',[a.robot.get_joint_positions().tolist() for a in ep.arms])
        if replay_source is not None:
            source_result=json.loads((replay_source/'result.json').read_text())
            if not source_result.get('success') or not source_result.get('complete_task'):raise RuntimeError('Replay source is not a complete successful episode')
            source_initial=json.loads((replay_source/'settled_inventory.json').read_text())
            initial_errors={n:float(np.linalg.norm(np.asarray(initial[n]['position_m'])-s['position_m'])) for n,s in source_initial.items()}
            write(out/'replay_provenance.json',{'source':str(replay_source.resolve()),
                'command_sha256':hashlib.sha256((replay_source/'commands.jsonl').read_bytes()).hexdigest(),
                'initial_position_errors_m':initial_errors,'physics_attachments_used':False,'object_teleport_used':False})
            if max(initial_errors.values())>.008:raise RuntimeError('Replay initial state differs by more than 8 mm')
            event('replay_recorded_motor_commands')
            for line in (replay_source/'commands.jsonl').open():
                row=json.loads(line)
                if row['step']!=ep.step_count+1:raise RuntimeError('Replay command timeline is not contiguous')
                ep.pending_controls=row['control'];step()
            result['completed_objects']=list(source_result['completed_objects'])
            with (replay_source/'trajectory.jsonl').open() as source_trajectory:
                for line in source_trajectory:source_final=json.loads(line)
            final=state()
            write(out/'replay_final_comparison.json',{
                'position_errors_m':{n:float(np.linalg.norm(np.asarray(final[n]['position_m'])-s['position_m'])) for n,s in source_final['objects'].items()},
                'source_final_step':source_final['step'],'replayed_steps':ep.step_count})
        else:
            for name in todo:
                active=name;payload=None
                current=state();source=np.asarray(current[name]['position_m'])+Rotation.from_quat(np.roll(current[name]['quaternion_wxyz'],-1)).as_matrix()@np.asarray(grasp_specs[name].get('grasp_local_m',[0,0,0]))+np.array([0,0,.002])
                bin_label=TARGETS[name];ext=np.asarray(models[name]['extents_m'])
                # Elongated targets are physically aligned after pickup. Check the intended
                # flat destination orientation now rather than requiring its
                # random initial yaw to fit beside already classified objects.
                desired_initial=world_box_rotation(current)@Rotation.from_euler('z',180. if name=='blue_arch' else 0.,degrees=True).as_matrix()
                destination=placement_center(name,current,quaternion_override=np.roll(Rotation.from_matrix(desired_initial).as_quat(),1))
                local_vertices=world_vertices([0,0,0],current[name]['quaternion_wxyz'],models[name])
                rim=release_clearance(current)
                # Follow T01's verified release above the rim: the fingers never
                # need to open against the container walls. PhysX performs the fall.
                release=destination.copy();release[2]=rim+.003-float(local_vertices[:,2].min())
                carry_z=release[2]+.010
                approach_rise=.08
                yaw=Rotation.from_quat(np.roll(current[name]['quaternion_wxyz'],-1)).as_euler('xyz')[2]
                chosen=None;errors=[]
                ordered=sorted(ep.arms,key=lambda arm:max(np.linalg.norm(source[:2]-arm.kine.base[:2,3]),np.linalg.norm(destination[:2]-arm.kine.base[:2,3])))
                event('search_grasp_and_full_route',name)
                for pitch in (75.,60.,55.,45.,35.,25.,90.):
                    if chosen:break
                    for arm in ordered:
                        if chosen:break
                        for offset_yaw,approach_rise in itertools.product(((90.,-90.,0.,180.,45.,-45.,135.,-135.) if name in ('blue_arch','green_long') else (0.,180.,90.,-90.,45.,-45.,135.,-135.)),planning['approach_rises_m']):
                            orientation=(Rotation.from_euler('z',yaw+np.deg2rad(offset_yaw))*Rotation.from_euler('y',pitch,degrees=True)).as_matrix()
                            object_rotation=Rotation.from_quat(np.roll(current[name]['quaternion_wxyz'],-1)).as_matrix()
                            jaw_width=float(np.abs(object_rotation.T@orientation[:,1])@ext)
                            if jaw_width>.080:
                                errors.append({'arm':arm.index,'pitch':pitch,'yaw':offset_yaw,'reason':'object wider than open jaws','required_jaw_width_m':jaw_width})
                                continue
                            safe_release=release.copy()
                            finger_min=float((open_fingers[arm.index]@orientation.T)[:,2].min())-float((orientation@TCP)[2])
                            safe_release[2]=max(safe_release[2],rim+.003-finger_min)
                            safe_carry=max(safe_release[2]+.010,routing_top+.02+source[2]-float(world_vertices(current[name]['position_m'],current[name]['quaternion_wxyz'],models[name])[:,2].min()))
                            points=[('approach',source+[0,0,approach_rise],None),('grasp',source,None),
                                    ('trial_lift',source+[0,0,.025],name),('lift',np.r_[source[:2],safe_carry],name)]
                            q=arm.robot.get_joint_positions()[arm.arm].copy();first=None
                            nominal_offset=orientation.T@(np.asarray(current[name]['position_m'])-source)+TCP
                            payload=(nominal_offset,orientation.T@object_rotation,ext)
                            try:
                                # Preflight the orientation change needed to put
                                # the block flat in the box, not the source yaw.
                                # Actual execution recomputes this from PhysX.
                                for phase,point,carried in points:
                                    path=backend.plan_pose(arm.index,q,point-orientation@TCP,orientation,phase,carried)
                                    if first is None:first=path
                                    q=path[-1]
                                nominal_offset=orientation.T@(np.asarray(current[name]['position_m'])-source)+TCP
                                nominal_errors=[]
                                for target_yaw in release_bases(name):
                                    try:
                                        desired=world_box_rotation(current)@Rotation.from_euler('z',target_yaw,degrees=True).as_matrix()
                                        place_rotation=desired@object_rotation.T@orientation
                                        quat=np.roll(Rotation.from_matrix(desired).as_quat(),1)
                                        center=placement_center(name,current,quaternion_override=quat)
                                        zero=world_vertices([0,0,0],quat,models[name])
                                        finger_min=float((open_fingers[arm.index]@place_rotation.T)[:,2].min())
                                        center[2]=max(rim+.003-float(zero[:,2].min()),
                                            rim+.003+float((place_rotation@nominal_offset)[2])-finger_min)
                                        endpoint=center-place_rotation@nominal_offset
                                        trial=q.copy()
                                        for phase,goal,carried in (
                                            ('transfer_high',endpoint+[0,0,max(.010,routing_top+.04-float((center+zero)[:,2].min()))],name),
                                            ('transfer',endpoint+[0,0,.010],name),('place',endpoint,name),
                                            ('retreat',endpoint+[0,0,.04],None)):
                                            path=backend.plan_pose(arm.index,trial,goal,place_rotation,phase,carried)
                                            trial=path[-1]
                                        backend.plan_joints(arm.index,trial,homes[arm.index],'preflight_park')
                                        break
                                    except RuntimeError as exc:
                                        if any(t in str(exc).lower() for t in ('cuda error','out of memory','illegal memory','device-side')):raise
                                        nominal_errors.append(str(exc))
                                else:raise RuntimeError('Aligned destination/vertical withdrawal preflight failed: '+str(nominal_errors))
                                chosen=(arm,orientation,first,pitch,offset_yaw,approach_rise)
                            except RuntimeError as exc:
                                if any(s in str(exc).lower() for s in ('cuda error','out of memory','illegal memory','device-side')):raise
                                errors.append({'arm':arm.index,'pitch':pitch,'yaw':offset_yaw,'approach_rise_m':approach_rise,'reason':str(exc)})
                            finally:payload=None
                            if chosen:break
                write(out/(name+'_candidate_diagnostics.json'),errors)
                if chosen is None:raise RuntimeError(name+': no complete collision-aware grasp route')
                arm,orientation,first,pitch,offset_yaw,approach_rise=chosen;holding_arm=arm.index
                result.setdefault('selected_grasps',[]).append({'object':name,'arm':arm.index,'pitch_deg':pitch,'offset_yaw_deg':offset_yaw,'rotation':orientation.tolist(),'source_tcp_m':source.tolist(),'destination_m':destination.tolist()})
                execute(arm,first,.044,'approach',source+[0,0,approach_rise]-orientation@TCP,orientation)
                move(arm,source,orientation,'grasp',.044)
                hold(arm,-.005,.6)
                start=np.asarray(state()[name]['position_m'])
                move(arm,source+[0,0,.025],orientation,'trial_lift',-.005,name)
                lifted=np.asarray(state()[name]['position_m'])
                rise=float(lifted[2]-start[2]);event('verify_lift',name,rise_m=rise)
                if rise<.012:raise RuntimeError(name+': actual object did not lift')
                p,r=arm.pose();objrot=Rotation.from_quat(np.roll(state()[name]['quaternion_wxyz'],-1)).as_matrix()
                payload=(r.T@(lifted-p),r.T@objrot,ext)
                grasp_offset=payload[0].copy()
                write(out/(name+'_measured_grasp.json'),{'offset_m':payload[0].tolist(),'rotation':payload[1].tolist(),'object_rotation':objrot.tolist(),'tool_rotation':r.tolist()})
                # Compute EE targets from the observed held-object transform.
                def object_tcp(center):return np.asarray(center)-orientation@grasp_offset+orientation@TCP
                actual_zero=world_vertices([0,0,0],state()[name]['quaternion_wxyz'],models[name])
                high=max(rim+.015,routing_top+.02)-float(actual_zero[:,2].min())
                move(arm,object_tcp([lifted[0],lifted[1],high]),orientation,'lift',-.005,name)
                # A target can roll/yaw in a real pinch. Align its canonical axes
                # with the box using the observed grasp transform, regular
                # cuRobo wrist motion and the same full payload collision guard.
                poses=[]
                target_yaw_first=release_bases(name)[0]
                for target_yaw,desired,attitude in release_attitudes(name,world_box_rotation(state()),objrot):
                    candidate=desired@payload[1].T
                    quat=np.roll(Rotation.from_matrix(desired).as_quat(),1)
                    zero=world_vertices([0,0,0],quat,models[name])
                    finger_min=float((open_fingers[arm.index]@candidate.T)[:,2].min())
                    height=max(rim+.003-float(zero[:,2].min()),rim+.003+float((candidate@grasp_offset)[2])-finger_min)
                    poses.append((height,abs(target_yaw-target_yaw_first),candidate,attitude))
                poses.sort(key=lambda item:(round(item[0]/.005),item[1],item[0]))
                orientations=[(item[2],item[3]) for item in poses]
                transfer=None;placement_errors=[]
                from packing import placement_candidates
                for candidate,attitude in orientations:
                    expected=candidate@payload[1]
                    quat=np.roll(Rotation.from_matrix(expected).as_quat(),1)
                    destinations=placement_candidates(name,state(),manifest,quat,limit=12,preserve_future=True)
                    for destination,transit_margin in itertools.product(destinations,planning['transfer_margins_m']):
                        try:
                            zero=world_vertices([0,0,0],quat,models[name])
                            release=destination.copy();release[2]=rim+.003-float(zero[:,2].min())
                            finger_min=float((open_fingers[arm.index]@candidate.T)[:,2].min())
                            release[2]=max(release[2],rim+.003+float((candidate@grasp_offset)[2])-finger_min)
                            center=release+np.array([0.,0.,.010])
                            target=center-candidate@grasp_offset
                            hover=center.copy();hover[2]=max(center[2],routing_top+transit_margin-float(zero[:,2].min()))
                            hover_target=hover-candidate@grasp_offset
                            upper=backend.plan_pose(arm.index,arm.robot.get_joint_positions()[arm.arm].copy(),hover_target,candidate,'transfer_high',name)
                            lower=backend.plan_pose(arm.index,np.asarray(upper)[-1],target,candidate,'transfer',name)
                            path=np.vstack([upper,np.asarray(lower)[1:]])
                            place_target=release-candidate@grasp_offset
                            place_path=backend.plan_pose(arm.index,np.asarray(path)[-1],place_target,candidate,'place',name)
                            backend.plan_pose(arm.index,np.asarray(place_path)[-1],place_target+[0.,0.,.04],candidate,'retreat',None)
                            transfer=(candidate,upper,lower,hover_target,target,release,attitude);break
                        except RuntimeError as exc:
                            if any(t in str(exc).lower() for t in ('cuda error','out of memory','illegal memory','device-side')):raise
                            placement_errors.append({'center_m':destination.tolist(),'object_quaternion_wxyz':quat.tolist(),'reason':str(exc)})
                    if transfer is not None:break
                write(out/(name+'_placement_diagnostics.json'),placement_errors)
                if transfer is None:raise RuntimeError(name+': no physically collision-free placement orientation')
                orientation,upper,lower,hover_target,target,release,attitude=transfer
                event('selected_release_pose',name,arm=arm.index,
                      object_center_m=release.tolist(),object_bottom_above_rim_m=float(
                          release[2]+world_vertices([0,0,0],np.roll(Rotation.from_matrix(orientation@payload[1]).as_quat(),1),models[name])[:,2].min()-rim),
                      candidates_rejected=len(placement_errors),release_attitude=attitude)
                execute(arm,upper,-.005,'transfer_high',hover_target,orientation)
                execute(arm,lower,-.005,'transfer',target,orientation)
                move(arm,object_tcp(release),orientation,'place',-.005,name)
                payload=None;release_grasp(arm)
                move(arm,np.asarray(arm.pose()[0])+orientation@TCP+[0,0,.04],orientation,'retreat',.044)
                result['completed_objects'].append(name);active=None
                # Clear the opposite arm's next approach instead of leaving an
                # open gripper parked over the shared classification workspace.
                current_joints=arm.robot.get_joint_positions()[arm.arm].copy()
                parking=None;parking_errors=[]
                try:
                    path=backend.plan_joints(arm.index,current_joints,homes[arm.index],'park_between_objects')
                    parking=[(path,'park_between_objects',None,None)]
                except RuntimeError as exc:
                    if any(token in str(exc).lower() for token in ('cuda error','out of memory','illegal memory','device lost')):raise
                    parking_errors.append(str(exc))
                if parking is None:
                    p,r=arm.pose();tcp=p+r@TCP
                    for rise in sorted(set([.06,.10,.14,max(.14,routing_top+.06-float(tcp[2]))])):
                        try:
                            target=tcp+np.array([0,0,rise])-r@TCP
                            up=backend.plan_pose(arm.index,current_joints,target,r,'park_clearance')
                            home=backend.plan_joints(arm.index,up[-1],homes[arm.index],'park_between_objects')
                            parking=[(up,'park_clearance',target,r),(home,'park_between_objects',None,None)]
                            break
                        except RuntimeError as exc:
                            if any(token in str(exc).lower() for token in ('cuda error','out of memory','illegal memory','device lost')):raise
                            parking_errors.append(str(exc))
                write(out/(name+'_parking_diagnostics.json'),parking_errors)
                if parking is None:raise RuntimeError(name+': no finger-safe parking route after release')
                for path,phase,target,rotation in parking:execute(arm,path,.044,phase,target,rotation)
                error=float(np.max(np.abs(arm.robot.get_joint_positions()[arm.arm]-homes[arm.index])))
                event('verify_parked_arm',None,arm=arm.index,max_joint_error_rad=error)
                if error>.03:raise RuntimeError('Arm did not reach its measured parking configuration')
            for i,arm in enumerate(ep.arms):
                if np.max(np.abs(arm.robot.get_joint_positions()[arm.arm]-homes[i]))<.01:continue
                path=backend.plan_joints(i,arm.robot.get_joint_positions()[arm.arm].copy(),homes[i],'return_home')
                execute(arm,path,.044,'return_home')
            event('final_settle')
            for _ in range(round(2.2/dt)):step()
        result['complete_task']=replay_source is not None or set(result['completed_objects'])==set(default_order)
        contract=evaluate(frames,manifest);result['strict_success']=contract
        if replay_source is None and not result['complete_task']:
            subset=[name for name in TARGETS if models[name]['role']=='already_sorted']+todo
            result['diagnostic_contract']=evaluate(frames,manifest,target_labels=subset)
            result['diagnostic_manipulation_passed']=bool(result['diagnostic_contract']['success'] and result['completed_objects']==todo)
        # Evaluate official RewardManager primitives adapted to the five ICL028 labels.
        env.run_reward();env.reward_manager.step()
        reward=env.reward_manager.get_reward()
        if isinstance(reward,tuple):reward=reward[0]
        result['task_reward_raw']=arr(reward).tolist();result['task_reward_passed']=bool(np.asarray(arr(reward)).astype(bool).all())
        result['success']=bool(result['complete_task'] and contract['success'] and result['task_reward_passed'])
    except BaseException as exc:
        result.update(error=type(exc).__name__+': '+str(exc),traceback=traceback.format_exc());print(result['traceback'],flush=True)
    finally:
        if command_log:command_log.close()
        if trajectory:trajectory.close()
        if capture is not None:
            try:capture.close();result['video_frames']=capture.frames
            except Exception as exc:result.update(success=False,capture_error=str(exc));traceback.print_exc()
        if capture is not None and capture.frames:
            from validate_episode import validate_modalities
            result['modalities']=validate_modalities(out)
            result['success']=bool(result['success'] and result['modalities']['passed'])
        write(out/'expert_result.json',result)
    return result
