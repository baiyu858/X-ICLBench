
"""Source-bound dual-Franka expert with per-X5 duration limit and resident reuse."""
import argparse, copy, hashlib, json, os, sys, time, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(HERE),str(ROOT/'source/snapshot_hard001')]
from franka_config import load_task_bundle,save_task_bundle,apply_native_home,install_native_robot_factory,native_camera_profile,physics_dt
from icl061_scene import tabletop_layout,planner_table
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,x):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v))+'\n');t.replace(p)
def collision_scene(layout,base):
    import numpy as np
    from scipy.spatial.transform import Rotation
    model=planner_table(layout,base)
    bw,bx,by,bz=base[3:];br=Rotation.from_quat([bx,by,bz,bw]).as_matrix()
    item=layout['Geometry']['dustbin'][0];q=item['default_ori'];rot=Rotation.from_quat([*q[1:],q[0]]).as_matrix();scale=np.asarray(item['scale']);center=np.asarray(item['default_pos'])
    walls=[([x,0,0],[.02,.25,.22]) for x in [-.115,.115]]+ [([0,y,0],[.21,.02,.22]) for y in [-.115,.115]]+ [([0,0,-.074],[.25,.25,.072])]
    for i,(offset,dims) in enumerate(walls):
        pos=br.T@(center+rot@(np.asarray(offset)*scale)-np.asarray(base[:3]));q=Rotation.from_matrix(br.T@rot).as_quat()
        model['cuboid']['bin_wall_'+str(i)]={'dims':(np.asarray(dims)*scale).tolist(),'pose':pos.tolist()+[float(q[3]),*map(float,q[:3])]}
    return model
def main(resident_app=None):
    a=argparse.ArgumentParser();a.add_argument('--gpu',type=int,required=True);a.add_argument('--case',type=int,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--preflight',action='store_true');args=a.parse_args()
    plan=json.loads((ROOT/'plan.json').read_text());row=next(x for x in plan['rows'] if x['episode_id']==args.case and x['split']==os.environ.get('ICL060_SPLIT','hard'))
    repair_input=os.environ.get('ICL060_REPAIR_INPUT')
    if repair_input:
        payload=json.loads(Path(repair_input).read_text())
        assert payload['baseline_plan_sha256']==sha(ROOT/'plan.json')
        changed=payload['row']
        assert changed['episode_id']==args.case and changed['assets']==row['assets'] and changed['asset_sha256']==row['asset_sha256']
        assert changed['source_episode']==row['source_episode'] and changed['source_layout_sha256']==row['layout_sha256']
        from repair_layout import validate
        provenance=changed['repair_provenance']
        validate(row,changed,provenance['position_limit_m'],__import__('math').radians(provenance['yaw_limit_deg']))
        row=changed
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    if repair_input:
        atomic(out/'layout_repair.json',payload)
    bundle=load_task_bundle();common=bundle['common'];r=common['robot'];assert common['_sha256']==plan['franka_config_sha256']
    for label,path in row['assets'].items():assert sha(path)==row['asset_sha256'][label],label
    layout=copy.deepcopy(row['layout']);reference=layout.pop('ReferenceClutter',None);layout.get('Geometry',{}).pop('camera_stand',None)
    for section in ['Rigid','Geometry']:
        for group in layout.get(section,{}).values():
            for obj in group:
                if obj.get('label')=='camera_stand':continue
                original=next(x for g in row['layout'].get(section,{}).values() for x in g if x.get('label')==obj.get('label'))
                assert obj['default_pos'][:2]==original['default_pos'][:2] and obj['default_ori']==original['default_ori'] and obj.get('scale')==original.get('scale')
    save_task_bundle(out,bundle);atomic(out/'layout.json',layout);atomic(out/'source_correspondence.json',row)
    resources=bundle['resources']['environment'];REPO=Path(resources['robodojo_root']);SHARED=Path(resources['shared_runtime_python_root']);sys.path[:0]=[str(SHARED),str(REPO)]
    from shared_runtime.asset_paths import asset_root
    import yaml
    assets=asset_root(REPO);planner_source=assets/'Robots/franka/curobo_tmp.yml'
    planner=yaml.safe_load(planner_source.read_text().replace('${ASSETS_PATH}/Assets/Robots/franka',str(assets/'Robots/franka')))
    planner['robot_cfg']['kinematics']['asset_root_path']=str(assets/'Robots/franka')
    planner_path=out/'franka_curobo.yml';planner_path.write_text(yaml.safe_dump(planner))
    head_profile=native_camera_profile(common,'head');wrist_profile=native_camera_profile(common,'wrist');side='left';arm_sides=('left','right')
    config={'robots':{'base_pos':r['arms'][side]['base_pos'],'base_quat_wxyz':r['arms'][side]['base_quat_wxyz']}}
    report={'task':'ICL060_put_bottles_into_dustbin','status':'preflight','source_episode':row['source_episode'],'episode_id':args.case,'robot_task_success':False,'independent_task_success':False,'frames':0,'duration_limit_s':row['duration_limit_s'],'head_video':'video.mp4'}
    def save():atomic(out/'result.json',report)
    report['code_sha256']={str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'code').rglob('*.py')}
    report['source_duration_s']=row['source_duration_s']
    report['fresh_run_started_unix']=time.time()
    save()
    if args.preflight:return 0
    app=env=modalities=None;recorders={};frames=0;passed=False;started=time.monotonic()
    try:
        selection = {'index': int(args.gpu)}
        args.gpu = selection['index']
        report['gpu_selection'] = selection
        save()
        print('[ICL060 GPU SELECT] '+json.dumps(selection), flush=True)
        from sample_admission import gate
        if not gate(renew=True)['passed']:raise RuntimeError('Resource admission lost before application launch')
        from icl061_launch import launch_app
        app = resident_app if resident_app is not None else launch_app(REPO, args.gpu, out/'kit.log')
        globals()['RESIDENT_APP'] = app
        import numpy as np
        from omegaconf import OmegaConf
        from shared_runtime.official_environment import load_official_config, reset_official_environment, register_camera_type, CameraProfile
        from shared_runtime.tiled_video_capture import RGBVideoRecorder
        from shared_runtime.render_sync import configure_render_sync, render_sync_diagnostics
        cfg = configure_render_sync(load_official_config(REPO, 'put_bottles_into_dustbin', 0, 0,
            camera_profile=head_profile, capture_depth=True))
        # Configure asset globals before native modules take wildcard snapshots.
        from icl061_launch import configure_native_asset_paths
        report['native_asset_paths']=configure_native_asset_paths(assets)
        from icl061_control import ICL061MetaControl, install_gripper_name_fix
        from task.RoboDojo.tasks.put_bottles_into_dustbin import put_bottles_into_dustbin as OriginalTask
        class BottleTask(OriginalTask):
            def run_reward(self): return None
        cfg.sim.dt=physics_dt(common)
        cfg.sim.render_interval = round(1/(physics_dt(common)*common['cameras']['fps']))
        OmegaConf.update(cfg, 'sim.frequency_settings',
            {'/app/runLoops/main/rateLimitFrequency':common['cameras']['fps']}, force_add=True)
        arm_sides = ('left','right')
        cfg.robot.robots = OmegaConf.create([{'robot_type':'arm','robot_name':'franka','coupled':False,
            'default_root_pos':r['arms'][name]['base_pos'],
            'default_root_rot':r['arms'][name]['base_quat_wxyz'],
            'need_planner':True, 'grasp_perfect_direction':'top_down'} for name in arm_sides])
        cfg.robot.planner_override_path = str(planner_path)
        cfg.robot.support_surface_z_m=float(layout['Table']['default_pos'][2]+layout['Table']['scale'][2]/2)
        cfg.robot.planner_scene_model = OmegaConf.create(planner_table(layout,
            config['robots']['base_pos']+config['robots']['base_quat_wxyz']))
        # Franka has no native wrist camera declaration.
        for key in ('cam_left_wrist', 'cam_right_wrist'):
            if key in cfg.camera.annotator: del cfg.camera.annotator[key]
        wrist=common['cameras']['wrist']
        register_camera_type(head_profile)
        register_camera_type(wrist_profile)
        for index, name in enumerate(arm_sides):
            camera_name='cam_'+name+'_wrist'
            cfg.camera[camera_name] = OmegaConf.create({'camera': {'type':wrist_profile.camera_type,'mesh':'pinhole',
                'mount_link':f'robot{index}/'+wrist['mount_link'],'pos':wrist['pos'],'ori':wrist['quat_wxyz']}})
            cfg.camera.annotator[camera_name] = OmegaConf.create({'enabled':True,
                'rgb_capture':{'type':'rgb','device':'cpu'},
                'distance_to_image_plane_capture':{'type':'distance_to_image_plane','device':'cpu'}})
        for name, front in common['cameras']['front'].items():
            profile = CameraProfile(position=tuple(front['pos']), quaternion_wxyz=tuple(front['quat_wxyz']),
                resolution=tuple(front['resolution']), focal_length_mm=front['focal_length_mm'],
                horizontal_aperture_mm=front['horizontal_aperture_mm'], vertical_aperture_mm=front['vertical_aperture_mm'],
                clipping_range_m=tuple(front['clipping_range_m']), fps=common['cameras']['fps'], camera_name=name)
            register_camera_type(profile)
            cfg.camera[name] = OmegaConf.create({'camera':{'type':profile.camera_type,'mesh':'pinhole',
                'pos':front['pos'],'ori':front['quat_wxyz']}})
            cfg.camera.annotator[name] = OmegaConf.create({'enabled':True,
                'rgb_capture':{'type':'rgb','device':'cpu'},
                'distance_to_image_plane_capture':{'type':'distance_to_image_plane','device':'cpu'}})
        # Fixtures used during initial setup match the exact saved effective layout.
        cfg.scene.Table = OmegaConf.create({k:v for k,v in layout['Table'].items() if k!='color'})
        for key in ('Room','Ground','Background','Light'):
            if key in layout:cfg.scene[key]=OmegaConf.create(layout[key])

        (out/'native_config_used.yml').write_text(OmegaConf.to_yaml(cfg))
        print('[ICL060] initializing official put_bottles_into_dustbin with Franka', flush=True)
        install_native_robot_factory(common)
        from task_packages.ICL060_put_bottles_into_dustbin.tools.expert.scene import local_asset_loading
        from env.robot_manager.robot_manager import RobotManager
        original_setup = RobotManager._setup_planner
        def arm_planner_setup(manager, arm):
            arm.robot_name='franka_'+str(len(manager.robot_list)-1)
            manager.planner_scene_model = OmegaConf.create(collision_scene(layout, arm.entity_origin_pose))
            return original_setup(manager, arm)
        RobotManager._setup_planner = arm_planner_setup
        import env.scene_manager.layout_manager as layout_module
        native_metadata = layout_module.load_object_metadata
        def task_metadata(modeldir, index):
            value = native_metadata(modeldir, index)
            if value is None and Path(modeldir).name in ['bottle', 'dustbin']:
                category = 'Rigid' if Path(modeldir).name == 'bottle' else 'Geometry'
                original = Path('/autodl-fs/data/ouziyi/Assets/Object/RoboDojo')/category/Path(modeldir).name
                value = native_metadata(str(original), index)
                if value is None: raise RuntimeError('Missing original model metadata: '+str(original))
            return value
        layout_module.load_object_metadata = task_metadata
        from contextlib import nullcontext
        prepared={}
        dynamic_context=nullcontext()
        if reference:
            from tools.quality_scene_runtime import _native_dynamic_setup
            dynamic_context=_native_dynamic_setup(row['layout'],row['dynamic_manifest'],prepared)
        with dynamic_context,local_asset_loading(row['assets']):
            env = BottleTask(cfg, app)
            install_gripper_name_fix(env.robot_manager)
            from pxr import UsdGeom
            if not env.scene_manager.stage.GetPrimAtPath('/OmniverseKit_Persp'):
                UsdGeom.Camera.Define(env.scene_manager.stage,'/OmniverseKit_Persp')
            reset_official_environment(env, layout, 0)
        if reference:
            from pxr import UsdPhysics
            from shared_runtime.official_environment import apply_table_color
            from shared_runtime.hard_lighting import apply_colored_fill_light
            report['source_table_color']=apply_table_color(env.scene_manager.stage,env.scene_manager._tables[0].prim_path,tuple(row['source_visuals']['color_rgb']),table_object=env.scene_manager._tables[0])
            report['source_lighting']=apply_colored_fill_light(env.scene_manager.stage,row['source_assignment']['lighting'])
            env.quality_dynamic_clutter=prepared['handles']
            for record in env.quality_dynamic_clutter:
                UsdPhysics.RigidBodyAPI(env.scene_manager.stage.GetPrimAtPath(record['path'])).CreateKinematicEnabledAttr(False)
            for _ in range(2):env.sim_step(render=False)
            for record in env.quality_dynamic_clutter:record['body'].initialize()
            report['source_dynamic_contacts']=prepared['contacts']
            report['source_clutter_composition']=prepared['records']
        RobotManager._setup_planner = original_setup
        from franka_config.level_table_stand import ensure_level_head_camera_stand
        report['camera_stand'] = ensure_level_head_camera_stand(env.scene_manager.stage, common)
        report['camera_stand']['implementation_sha256'] = hashlib.sha256(
            (Path(bundle['resources_source']).parent/'level_table_stand.py').read_bytes()).hexdigest()
        (out/'camera_stand_used.json').write_text(json.dumps(report['camera_stand'],indent=2)+'\n')
        save()

        def await_resources(phase):
            nonlocal started
            waiting_since=None
            while True:
                proof=gate(renew=True)
                if proof['passed']:
                    stop=ROOT/'runtime/resource_stop.json'
                    if stop.exists():
                        archived=json.loads(stop.read_text());archived.update(resumed_at=time.time(),resume_proof=proof)
                        atomic(ROOT/'reports/last_resource_resume.json',archived);stop.unlink(missing_ok=True)
                    if waiting_since is not None:
                        waited=time.monotonic()-waiting_since
                        report.setdefault('resource_waits',[]).append(dict(phase=phase,wall_s=waited));started+=waited
                    return
                if waiting_since is None:waiting_since=time.monotonic()
                atomic(ROOT/'runtime/worker.json',dict(pid=os.getpid(),status='resource_wait',phase=phase,output=str(out),frames=frames,proof=proof,updated=time.time()))
                time.sleep(10)
        await_resources('scene_boundary')
        apply_native_home(env,common,list(arm_sides))
        from scipy.spatial.transform import Rotation
        from pxr import Usd,UsdGeom
        from icl061_modalities import ICL061Modalities,VIDEO_FILES
        from icl061_synchronization import capture_step
        from icl061_motion import plan_joint_with_graph
        rm=env.robot_manager;robots=dict(zip(arm_sides,rm.robot_list));home={s:rm.get_joint(rob)[0].copy() for s,rob in robots.items()};targets=copy.deepcopy(home);grips={s:r['gripper_open_m'] for s in arm_sides};fps=30
        modalities=ICL061Modalities(out,env,robots,rm,common,fps=fps)
        for cam,filename in VIDEO_FILES.items():
            rec=RGBVideoRecorder(env,out/filename,camera_name=cam,fps=fps,every_steps=1,episode_writer=modalities);recorders[cam]=rec;rec.warmup(render_frames=10 if len(recorders)==1 else 1)
        modalities.arm_after_warmup();origin=int(env.sim.sim.current_time_step_index);report['timeline_origin_sim_step']=origin;recording_step=0
        rigid={str(o.instance_config['label']):o for o in env.scene_manager.get_objects(env_ids=[0],object_type='rigid').values()}
        geometry={str(o.instance_config['label']):o for o in env.scene_manager.get_objects(env_ids=[0],object_type='geometry').values()}
        lm=env.scene_manager.layout_manager
        def pose(label):
            inst=lm.get_instance_name(label=label,env_idx=0);p,q=lm.get_instance_pose(inst_name=inst,env_idx=0);return np.asarray(p),Rotation.from_quat([*q[1:],q[0]]).as_matrix()
        def hand(s):
            p=np.asarray(rm.get_real_endpose(robots[s],is_relative=False)[0]);return p[:3],Rotation.from_quat([*p[4:7],p[3]]).as_matrix()
        def bounds(obj):
            # Fabric moves rigid bodies without updating their USD transforms.
            # Compose original local geometry with the measured physics pose.
            box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default']).ComputeUntransformedBound(env.scene_manager.stage.GetPrimAtPath(obj.prim_path)).ComputeAlignedRange()
            low,high=np.asarray(box.GetMin()),np.asarray(box.GetMax());scale=np.asarray(obj.instance_config.get('scale',[1.,1.,1.]));label=str(obj.instance_config['label']);p,rot=pose(label)
            corners=np.array([[x,y,z] for x in [low[0],high[0]] for y in [low[1],high[1]] for z in [low[2],high[2]]]);world=(corners*scale)@rot.T+p
            return world.min(axis=0),world.max(axis=0)
        evidence=(out/'physical_states.jsonl').open('w',buffering=1)
        def tick(phase):
            nonlocal frames,recording_step
            if frames/30>=row['duration_limit_s']:raise RuntimeError('Per-source X5 duration +4s limit exceeded')
            if frames%30==0 or (ROOT/'runtime/resource_stop.json').exists():await_resources(phase)
            if time.monotonic()-started>1800:raise RuntimeError('Worker wall deadline')
            info={}
            for s,rob in robots.items():
                info[rm.process_name(rob.arm_name)]={'position':targets[s].tolist(),'velocity':[0.]*7};info[rm.process_name(rob.gripper_name)]={'position':[grips[s]]*2,'velocity':[0.,0.]}
            env.step([ICL061MetaControl(info)]);target=capture_step(frames,env.dt,fps)
            while recording_step<target:env.sim_step(render=recording_step+1==target);recording_step+=1
            env.sim.sim.forward();absolute=int(env.sim.sim.current_time_step_index);assert absolute-origin==recording_step
            modalities.set_context(frame=frames,phase=phase,step=recording_step,timestamp=recording_step*env.dt,absolute_step=absolute,targets={s:targets[s].tolist() for s in arm_sides},gripper_targets={s:[grips[s]]*2 for s in arm_sides})
            # All five cameras share the same rendered physics state. Prime
            # it once, then read the other four products without four extra
            # identical render passes. No physics tick is skipped.
            render=env.render
            try:
                for index,rec in enumerate(recorders.values()):
                    if index:env.render=lambda:None
                    rec.capture(force=True)
            finally:env.render=render
            measured={name:dict(position=pose(name)[0].tolist(),rotation=pose(name)[1].tolist()) for name in ['bottle0','bottle1','dustbin']}
            measured.update(frame_idx=frames,step=recording_step,timestamp_s=recording_step*env.dt,phase=phase,joint_positions={s:rm.get_joint(robots[s])[0].tolist() for s in arm_sides},gripper_positions={s:rm.get_end_effector_real_val(robots[s])[0].tolist() for s in arm_sides},clutter={rec['name']:dict(position=rec['body'].get_world_pose()[0].tolist(),linear_velocity=rec['body'].get_linear_velocity().tolist()) for rec in getattr(env,'quality_dynamic_clutter',[])})
            evidence.write(json.dumps(measured)+'\n')
            frames+=1
        def run_path(s,path,phase):
            if path['status']!='Success':raise RuntimeError('Planning failed '+phase+': '+str(path.get('diagnostics')))
            positions=np.asarray(path['position']);start=rm.get_joint(robots[s])[0];positions=np.vstack([start,positions]);times=np.r_[0,np.cumsum(np.max(np.abs(np.diff(positions,axis=0)),axis=1)/1.6)]
            n=max(2,int(np.ceil(times[-1]*fps))+1);ts=np.linspace(0,max(times[-1],1e-6),n)
            for t in ts:
                targets[s]=np.array([np.interp(t,times,positions[:,j]) for j in range(7)]);tick(phase)
            for _ in range(15):
                tick(phase+'_track')
                if np.max(np.abs(rm.get_joint(robots[s])[0]-positions[-1]))<.012:break
        def move(s,pos,rot,phase,tcp=False,preplanned=None):
            rot=np.asarray(rot);pos=np.asarray(pos,dtype=float)
            if tcp:pos=pos-rot@np.array([0,0,r['tcp_offset_m']])
            q=Rotation.from_matrix(rot).as_quat();goal=pos.tolist()+[q[3],*q[:3]];rob=robots[s];planner_obj=rm.planner[rob.robot_name]
            path=preplanned if preplanned is not None else planner_obj.plan_path(rm.get_joint(rob)[0],goal,rob.entity_origin_pose)
            report['current_phase']=phase;report.setdefault('motion_plans',[]).append({'phase':phase,'arm':s,'goal':goal,'status':path['status']});save();run_path(s,path,phase)
            measured,_=hand(s)
            report['motion_plans'][-1].update(measured=measured.tolist(),tracking_error_m=float(np.linalg.norm(measured-pos)),joint_target=targets[s].tolist(),joint_measured=rm.get_joint(rob)[0].tolist(),gripper_measured=rm.get_end_effector_real_val(rob)[0].tolist(),frame=frames);save()
            if np.linalg.norm(measured-pos)>.018:raise RuntimeError('Tracking error '+phase)
        for _ in range(6):tick('initial')
        bin_low,bin_high=bounds(geometry['dustbin']);bin_pos,bin_rot=pose('dustbin');report['bin_bounds']=[bin_low.tolist(),bin_high.tolist()];initial={name:pose(name)[0].tolist() for name in ['bottle0','bottle1']};report['initial_object_positions']=initial;save()
        for index,label in enumerate(['bottle0','bottle1']):
            pos,obj_rot=pose(label);low,high=bounds(rigid[label]);center=(low+high)/2
            s=min(arm_sides,key=lambda k:np.linalg.norm(pos[:2]-np.asarray(r['arms'][k]['base_pos'][:2])))
            axis=obj_rot[:,2].copy();axis[2]=0
            if np.linalg.norm(axis)<.1:axis=np.array([0.,1.,0.])
            axis/=np.linalg.norm(axis);profile=int(os.environ.get('ICL060_GRASP_PROFILE','0'));center[:2]+=axis[:2]*([0.,-.004,.004] if abs(obj_rot[2,2])>.8 else [0.,-.045,.065])[profile%3];jaw=np.array([-axis[1],axis[0],0.])*(-1 if profile%3==1 else 1);down=np.array([0.,0.,-1.]);grasp_rot=np.column_stack([np.cross(jaw,down),jaw,down]);center[2]=max(high[2]-.035 if abs(obj_rot[2,2])>.8 else center[2]-.002,layout['Table']['default_pos'][2]+layout['Table']['scale'][2]/2+.013)
            approach=center.copy();approach[2]+= .13
            move(s,approach,grasp_rot,label+'_approach',tcp=True);move(s,center,grasp_rot,label+'_descend',tcp=True)
            grips[s]=r['gripper_close_m']
            for _ in range(10):tick(label+'_close')
            before=pose(label)[0].copy();lift=center.copy();lift[2]=max(center[2]+.18,bin_high[2]+.16)
            move(s,lift,grasp_rot,label+'_lift',tcp=True)
            now,orot=pose(label)
            if now[2]-before[2]<.06:raise RuntimeError('Physical grasp failed '+label)
            hp,hr=hand(s);relative_rot=hr.T@orot;relative_pos=hr.T@(now-hp)
            upright=np.eye(3);desired_hr=upright@relative_rot.T
            tool_axis=desired_hr[:,2];toward_bin=bin_pos[:2]-np.asarray(r['arms'][s]['base_pos'][:2])
            if np.linalg.norm(tool_axis[:2])>.5:
                yaw=np.arctan2(toward_bin[1],toward_bin[0])-np.arctan2(tool_axis[1],tool_axis[0])
                upright=Rotation.from_euler('z',yaw).as_matrix();desired_hr=upright@relative_rot.T
            carry_clearance=.25 if abs(desired_hr[2,2])<.5 else .14
            slot=np.array([-.044,0.,0.])
            if index:
                occupied,occupied_rotation=pose('bottle0');occupied_local=bin_rot.T@(occupied-bin_pos);axis=bin_rot.T@occupied_rotation[:,2]
                segment=np.asarray([occupied_local+axis*t for t in np.linspace(-.11,.11,25)])
                candidates=[np.array([x,y,0.]) for x,y in [(-.045,-.045),(-.045,.045),(.045,-.045),(.045,.045),(0.,-.05),(0.,.05),(-.05,0.),(.05,0.)]]
                scores=[float(np.min(np.linalg.norm(segment[:,:2]-c[:2],axis=1))) for c in candidates]
                slot=candidates[int(np.argmax(scores))]
                report['second_free_slot']=dict(first_bottle_position=occupied.tolist(),first_bottle_axis_bin=axis.tolist(),candidates=[dict(bin_local=c.tolist(),projected_clearance_m=v) for c,v in zip(candidates,scores)],selected_bin_local=slot.tolist(),policy='farthest opening slot from measured first-bottle axis')
                save()
            offset=bin_rot@slot;desired_object=np.array([bin_pos[0]+offset[0],bin_pos[1]+offset[1],bin_high[2]+carry_clearance])
            planner_obj=rm.planner[robots[s].robot_name];carry_trials=[];selected=None
            for extra_yaw in [0.,np.pi/4,-np.pi/4,np.pi/2,-np.pi/2,np.pi]:
                candidate=Rotation.from_euler('z',extra_yaw).as_matrix()@desired_hr
                lift_hand=np.array([now[0],now[1],bin_high[2]+max(.16,carry_clearance+.02)])-candidate@relative_pos
                bin_hand=desired_object-candidate@relative_pos
                q=Rotation.from_matrix(candidate).as_quat();orientation=[float(q[3]),*map(float,q[:3])]
                first=planner_obj.plan_path(rm.get_joint(robots[s])[0],lift_hand.tolist()+orientation,robots[s].entity_origin_pose)
                second=None
                if first['status']=='Success':second=planner_obj.plan_path(np.asarray(first['position'])[-1],bin_hand.tolist()+orientation,robots[s].entity_origin_pose)
                carry_trials.append({'extra_yaw_rad':float(extra_yaw),'upright_status':first['status'],'above_bin_status':second['status'] if second else None})
                if second is not None and second['status']=='Success':
                    selected=(candidate,lift_hand,bin_hand,first,second);break
            report.setdefault('carry_reachability',{})[label]=carry_trials;save()
            if selected is None:raise RuntimeError('No collision-free upright and bin carry orientation: '+label)
            desired_hr,lift_hand,bin_hand,first,second=selected
            move(s,lift_hand,desired_hr,label+'_upright',preplanned=first)
            move(s,bin_hand,desired_hr,label+'_above_bin',preplanned=second)
            # Keep fingers above the rim; let gravity deposit the unchanged model.
            local_box=UsdGeom.BBoxCache(Usd.TimeCode.Default(),['default']).ComputeUntransformedBound(env.scene_manager.stage.GetPrimAtPath(rigid[label].prim_path)).ComputeAlignedRange();bottom_offset=max(.02,-float(local_box.GetMin()[2]))
            # Correct the accumulated grasp slip from measured object pose,
            # and lower before opening. Fingers remain above the bin rim.
            observed_object,_=pose(label);observed_hand,_=hand(s)
            release_trials=[];release_selected=None
            for clearance in [.12,.15,.18,.21,.25]:
                candidate_object=desired_object.copy();candidate_object[2]=bin_high[2]+max(bottom_offset+.015,clearance)
                candidate_hand=observed_hand+(candidate_object-observed_object)
                q=Rotation.from_matrix(desired_hr).as_quat();goal=candidate_hand.tolist()+[float(q[3]),*map(float,q[:3])]
                candidate_path=planner_obj.plan_path(rm.get_joint(robots[s])[0],goal,robots[s].entity_origin_pose)
                release_trials.append(dict(clearance_m=clearance,status=candidate_path['status'],object_goal=candidate_object.tolist(),hand_goal=candidate_hand.tolist()))
                if candidate_path['status']=='Success':release_selected=(candidate_hand,candidate_path);break
            report.setdefault('release_corrections',{})[label]=dict(observed_object=observed_object.tolist(),trials=release_trials,policy='measured object correction; lowest collision-free release among finite candidates')
            save()
            if release_selected is None:raise RuntimeError('No collision-free measured release correction '+label)
            release_hand,release_path=release_selected
            if np.linalg.norm(observed_hand-release_hand)>.012:
                move(s,release_hand,desired_hr,label+'_release_height',preplanned=release_path)
            for _ in range(8):tick(label+'_pre_release_settle')
            grips[s]=r['gripper_open_m']
            for _ in range(26):tick(label+'_release')
            hp,hr=hand(s);hp[2]+=.12;move(s,hp,hr,label+'_retreat')
            planner_obj=rm.planner[robots[s].robot_name];path=plan_joint_with_graph(planner_obj,rm.get_joint(robots[s])[0],home[s]);run_path(s,path,label+'_home')
        for _ in range(60):tick('final_settle')
        checks={}
        for label in ['bottle0','bottle1']:
            p,_=pose(label);local=bin_rot.T@(p-bin_pos);scale=np.asarray(layout['Geometry']['dustbin'][0]['scale']);inside=bool(abs(local[0])<.105*scale[0] and abs(local[1])<.105*scale[1] and bin_low[2]-.005<p[2]<bin_high[2]+.03);checks[label]={'position':p.tolist(),'bin_local':local.tolist(),'inside':inside}
        home_error=max(float(np.max(np.abs(rm.get_joint(robots[s])[0]-home[s]))) for s in arm_sides)
        passed=all(x['inside'] for x in checks.values()) and home_error<.06 and frames/30<=row['duration_limit_s']
        report.update(status='completed' if passed else 'failed',robot_task_success=passed,independent_task_success=passed,independent_checks=checks,home_joint_max_error=home_error,video_duration_s=frames/30)
        atomic(out/'independent_validation.json',{'passed':passed,'checks':checks,'home_error':home_error,'duration_s':frames/30});save()
    except BaseException as exc:
        traceback.print_exc();report.update(status='failed',error=repr(exc),traceback=traceback.format_exc());passed=False;save()
    finally:
        errors=[]
        try:evidence.close()
        except (NameError,UnboundLocalError):pass
        for cam,rec in recorders.items():
            try:rec.close()
            except Exception as exc:errors.append([cam,repr(exc)])
        if modalities is not None:
            try:report['modalities']=modalities.close(expected_frames=frames)
            except Exception as exc:errors.append(['modalities',repr(exc)])
        if errors:passed=False;report.update(status='failed',cleanup_errors=errors,robot_task_success=False,independent_task_success=False)
        report.update(frames=frames,video_duration_s=frames/30,exit_code=0 if passed else 1,writers_closed=not errors);save();atomic(out/'writers_closed.json',{'all_managed_writers_closed':not errors,'errors':errors,'frames':frames})
        sys.stdout.flush();sys.stderr.flush()
        if env is not None:
            try:env.close()
            except Exception as exc:
                report['environment_close_error']=repr(exc);save()
        if resident_app is None and not os.environ.get('ICL060_RESIDENT') and app is not None:app.close()
    return 0 if passed else 1
if __name__=='__main__':raise SystemExit(main())
