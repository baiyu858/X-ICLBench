
"""ICL028 source-corresponding dual-Franka five-block packing with measured per-source duration limits."""
import argparse, copy, hashlib, json, os, sys, time, traceback
from pathlib import Path

from core.common.franka.collection_tools.frozen_case import load_case, runtime_paths
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path[:0]=[str(HERE),'/autodl-fs/data/kangning']
from franka_config import load_task_bundle,save_task_bundle,apply_native_home,install_native_robot_factory,native_camera_profile,physics_dt
from icl061_scene import tabletop_layout,planner_table
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,x):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v))+'\n');t.replace(p)
def collision_scene(layout,base):
    scene=planner_table(layout,base)
    # Reserve a second collision-cache slot before CUDA graph capture.
    scene['cuboid']['completed_stack']={'dims':[.01,.01,.01],'pose':[0,0,-5,1,0,0,0]}
    for i in range(32):scene['cuboid']['obstacle_%02d'%i]={'dims':[.001]*3,'pose':[0,0,-10-i,1,0,0,0]}
    scene['cuboid'].pop('completed_stack',None)
    return scene

def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--case', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--franka-config', type=Path)
    args = parser.parse_args()
    resident_app = globals().get('RESIDENT_APP')
    plan_path = args.plan or ROOT / ('plan.json' if resident_app is not None else 'configs/clean_sample.json')
    plan, row = load_case(plan_path, args.case, ROOT.parents[1])
    if row['split'] != 'clean':
        parser.error('This worker handles the Clean split')
    if 'manifest' not in row:
        path = plan_path.parent / row['manifest_path']
        row['manifest'] = json.loads(path.read_text())
    profile_path = plan_path.parent / row['source_profile']
    if sha(profile_path) != row['source_files_sha256']['scene_profile.json']:
        raise ValueError('Scene profile differs from the collection record')
    row['source_profile'] = str(profile_path.resolve())
    from franka_config import DEFAULT_PATH
    hardware_path = args.franka_config or (ROOT / 'configs/franka.yml' if resident_app is not None
                                          else DEFAULT_PATH.with_name('nas_collection.yml'))
    bundle = load_task_bundle(config_path=hardware_path)
    common = bundle['common']
    if common['_sha256'] != plan['franka_config_sha256']:
        raise ValueError('Franka hardware YAML differs from the frozen plan')
    r = common['robot']
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    layout=tabletop_layout(row['layout'],common)
    for section in ['Rigid','Geometry','Articulation']:
        for group in layout.get(section,{}).values():
            for obj in group:
                if obj.get('label')=='camera_stand':continue
                original=next(x for g in row['layout'].get(section,{}).values() for x in g if x.get('label')==obj.get('label'))
                assert obj['default_pos'][:2]==original['default_pos'][:2] and obj['default_ori']==original['default_ori'] and obj.get('scale')==original.get('scale')
    save_task_bundle(out,bundle);atomic(out/'layout.json',layout);atomic(out/'source_correspondence.json',row)
    atomic(out/'code_hashes.json',{str(p.relative_to(ROOT)):sha(p) for p in HERE.glob('*.py')})
    REPO = runtime_paths()
    from shared_runtime.asset_paths import asset_root
    from tasks.ICL028_pack_objects_into_box.collection_tools.icl028_asset_view import task_asset_view
    os.environ['ROBODOJO_ASSET_ROOT'] = str(task_asset_view(asset_root(REPO), out / 'Assets'))
    import yaml
    assets=asset_root(REPO);planner_source=assets/'Robots/franka/curobo_tmp.yml'
    planner=yaml.safe_load(planner_source.read_text().replace('${ASSETS_PATH}/Assets/Robots/franka',str(assets/'Robots/franka')))
    planner['robot_cfg']['kinematics']['asset_root_path']=str(assets/'Robots/franka')
    planner_path=out/'franka_curobo.yml';planner_path.write_text(yaml.safe_dump(planner))
    head_profile=native_camera_profile(common,'head');wrist_profile=native_camera_profile(common,'wrist');side='left';arm_sides=('left','right')
    config={'robots':{'base_pos':r['arms'][side]['base_pos'],'base_quat_wxyz':r['arms'][side]['base_quat_wxyz']}}
    report={'task':plan['task'],'status':'preflight','source_episode':row['source_episode'],'episode_id':args.case,'robot_task_success':False,'independent_task_success':False,'frames':0,'duration_limit_s':row['duration_limit_s'],'source_duration_s':row['source_duration_s'],'source_head_video':row['source_head_video'],'head_video':'video.mp4'}
    def save():atomic(out/'result.json',report)
    save()
    if args.preflight:
        return 0
    os.environ.setdefault('ROBODOJO_KIT_PORTABLE_ROOT', str(out / 'kit'))
    app=env=modalities=None;recorders={};frames=0;passed=False;started=time.monotonic()
    try:
        selection = {'index': int(args.gpu)}
        args.gpu = selection['index']
        report['gpu_selection'] = selection
        save()
        print('[ICL028 GPU SELECT] '+json.dumps(selection), flush=True)
        if resident_app is None:
            from icl061_launch import launch_app
            app = launch_app(REPO, args.gpu, out / 'kit.log')
        else:
            app = resident_app
        import numpy as np
        from omegaconf import OmegaConf
        from shared_runtime.official_environment import load_official_config, reset_official_environment, register_camera_type, CameraProfile
        from shared_runtime.tiled_video_capture import RGBVideoRecorder
        from shared_runtime.render_sync import configure_render_sync, render_sync_diagnostics
        native_task='fill_pen_holder' if plan['task'].startswith('ICL035') else plan['native_task']
        cfg = configure_render_sync(load_official_config(REPO, native_task, 0, 0,
            camera_profile=head_profile, capture_depth=True))
        # Configure asset globals before native modules take wildcard snapshots.
        from icl061_control import ICL061MetaControl, install_gripper_name_fix
        import importlib
        from source_task import icl028_pack_objects_into_box as OriginalTask
        cfg.task_env=OmegaConf.create({})
        cfg.scene.Geometry=OmegaConf.create({})
        import env.scene_manager.layout_manager as native_layout_manager
        native_layout_manager.OBJECTS_PATH = str(assets / 'Object/RoboDojo')
        class BottleTask(OriginalTask):
            def run_reward(self):return None
        cfg.sim.use_fabric=True
        cfg.sim.enable_scene_query_support=True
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
        cfg.scene.Table.scale = list(layout['Table']['scale'])
        cfg.scene.Table.default_pos = list(layout['Table']['default_pos'])

        (out/'native_config_used.yml').write_text(OmegaConf.to_yaml(cfg))
        print('[ICL028] initializing source ICL028 five-block packing with Franka', flush=True)
        import carb
        carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
        install_native_robot_factory(common)

        from env.robot_manager.robot_manager import RobotManager
        original_setup = RobotManager._setup_planner
        def arm_planner_setup(manager, arm):
            arm.robot_name='franka_'+str(len(manager.robot_list)-1)
            manager.planner_scene_model = OmegaConf.create(collision_scene(layout, arm.entity_origin_pose))
            return original_setup(manager, arm)
        RobotManager._setup_planner = arm_planner_setup
        from asset_override import local_assets
        from pxr import UsdGeom
        with local_assets(row['assets'],row):
            env = BottleTask(cfg, app)
            install_gripper_name_fix(env.robot_manager)
            if not env.scene_manager.stage.GetPrimAtPath('/OmniverseKit_Persp'):
                UsdGeom.Camera.Define(env.scene_manager.stage,'/OmniverseKit_Persp')
            reset_official_environment(env, {k:v for k,v in layout.items() if k!='ReferenceClutter'}, row['seed'], table_color=None)
        env.sim.sim.get_physics_context().set_physx_update_transformations_settings(update_to_usd=True)
        RobotManager._setup_planner = original_setup
        from franka_config.level_table_stand import ensure_level_head_camera_stand
        report['camera_stand'] = ensure_level_head_camera_stand(env.scene_manager.stage, common)
        report['camera_stand']['implementation_sha256'] = hashlib.sha256(
            Path(__import__('inspect').getfile(ensure_level_head_camera_stand)).read_bytes()).hexdigest()
        (out/'camera_stand_used.json').write_text(json.dumps(report['camera_stand'],indent=2)+'\n')
        save()

        apply_native_home(env,common,list(arm_sides))
        from source_scene import replay_hard,apply_clean_lighting
        if row['split']=='hard':report['hard_scene']=replay_hard(env,row,out)
        else:report['lighting']=apply_clean_lighting(env,row,out)
        from source_scene import setup as setup_evidence
        contact_subscription=setup_evidence(env,row,out,report)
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
        physics_callbacks=[]
        def tick(phase):
            nonlocal frames,recording_step,started
            if (frames+1)/30>row['duration_limit_s']+1e-8:raise RuntimeError('Per-source X5+4 duration limit reached; reject attempt')
            if time.monotonic()-started>1800:raise RuntimeError('Worker wall deadline')
            info={}
            for s,rob in robots.items():
                info[rm.process_name(rob.arm_name)]={'position':targets[s].tolist(),'velocity':[0.]*7};info[rm.process_name(rob.gripper_name)]={'position':[grips[s]]*2,'velocity':[0.,0.]}
            env.step([ICL061MetaControl(info)]);target=capture_step(frames,env.dt,fps)
            while recording_step<target:
                env.sim_step(render=recording_step+1==target);recording_step+=1;[callback() for callback in physics_callbacks]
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
            trace={'frame_idx':frames,'step':recording_step,'timestamp':recording_step*env.dt,'phase':phase,'objects':{k:pose(k)[0].tolist() for k in rigid},'orientations':{k:pose(k)[1].tolist() for k in rigid}}
            with (out/'object_trace.jsonl').open('a') as f:f.write(json.dumps(trace)+'\n')
            full_state={}
            for label,obj in rigid.items():
                pp,qq=obj.get_world_pose()
                full_state[label]=dict(position_m=np.asarray(pp).tolist(),quaternion_wxyz=np.asarray(qq).tolist(),linear_velocity_mps=np.asarray(obj.get_linear_velocity()).tolist(),angular_velocity_radps=np.asarray(obj.get_angular_velocity()).tolist(),body_type='dynamic')
            trace['physics_state']=full_state
            trace['grippers_open']=all(np.min(rm.get_end_effector_real_val(robots[s])[0])>.035 for s in arm_sides)
            trace['robot_back_to_origin']=all(np.max(np.abs(rm.get_joint(robots[s])[0]-home[s]))<.06 for s in arm_sides)
            trace['grippers_retreated']=all(np.linalg.norm((hand(s)[0]+hand(s)[1]@np.array([0,0,r['tcp_offset_m']]))-np.asarray(full_state[k]['position_m']))>.08 for s in arm_sides for k in rigid if k!='pack_box')
            with (out/'physical_trace.jsonl').open('a') as f:f.write(json.dumps(trace)+'\n')
            frames+=1
            if frames % 30 == 0 and resident_app is not None:
                from resource_gate import runtime_guard
                proof=runtime_guard();report['resources_latest']=proof
                wait_started=time.monotonic()
                while not proof['passed']:
                    report['resource_wait']=dict(reasons=proof['errors'],time=time.time());save();time.sleep(30)
                    proof=runtime_guard()
                waited=time.monotonic()-wait_started
                started+=waited
                if waited>1:report['resource_wait_total_s']=report.get('resource_wait_total_s',0)+waited
                report.pop('resource_wait',None)
            if frames%30==0:report.update(frames=frames,video_duration_s=frames/30);save()
        policy_path=ROOT/'inputs/franka'/row['split']/row['delivery_episode']/'task_motion_policy.json'
        motion_policy=json.loads(policy_path.read_text()) if policy_path.exists() else {}
        if motion_policy:
            assert motion_policy['source_episode']==row['source_episode'] and motion_policy['diagnosed_reason']
            assert 1<=motion_policy.get('free_motion_factor',1)<=2.2
            atomic(out/'task_motion_policy.json',motion_policy)
            report['task_motion_policy_sha256']=sha(policy_path)
        def run_path(s,path,phase):
            if path['status']!='Success':raise RuntimeError('Planning failed '+phase+': '+str(path.get('diagnostics')))
            free=phase.startswith(('approach_','carry_','retreat_')) or phase.endswith('_home')
            factor=motion_policy.get('free_motion_factor',1) if free else 1
            positions=np.asarray(path['position']);start=rm.get_joint(robots[s])[0];positions=np.vstack([start,positions]);times=np.r_[0,np.cumsum(np.max(np.abs(np.diff(positions,axis=0)),axis=1)/(1.9*factor))]
            n=max(2,int(np.ceil(times[-1]*fps))+1);ts=np.linspace(0,max(times[-1],1e-6),n)
            for t in ts:
                targets[s]=np.array([np.interp(t,times,positions[:,j]) for j in range(7)]);tick(phase)
            for _ in range(30):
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
        from types import SimpleNamespace
        importlib.invalidate_caches()
        import task_strategy
        importlib.reload(task_strategy)
        from task_strategy import run_task
        ctx=SimpleNamespace(env=env,row=row,plan=plan,report=report,out=out,r=r,common=common,rm=rm,robots=robots,home=home,targets=targets,grips=grips,arm_sides=arm_sides,rigid=rigid,geometry=geometry,pose=pose,hand=hand,bounds=bounds,tick=tick,run_path=run_path,move=move,save=save,callbacks=physics_callbacks,motion_policy=motion_policy)
        globals()['CONTACT_SUBSCRIPTION']=contact_subscription
        globals()['ACTIVE_CONTEXT']=ctx
        atomic(out/'active_scene.json',dict(active=True,out=str(out),source_episode=row['source_episode']))
        from audit_active_scene import audit
        audit(ctx)
        checks=run_task(ctx)
        importlib.invalidate_caches()
        from task_strategy import protect_scene
        report['home_collision_scene']=protect_scene(ctx)
        save()
        for s in arm_sides:
            grips[s]=r['gripper_open_m']
            if report.get('controller_mode')=='fresh_source_bound_motor_replay_free_motion_only_retimed' and np.max(np.abs(targets[s]-home[s]))<1e-5:
                # The replay already includes the full original home target.
                # Keep holding that exact target during all 60 stability frames
                # instead of planning a second, redundant home motion. Final
                # measured home and stability acceptance remain unchanged.
                report.setdefault('already_commanded_home_held',{})[s]=dict(target_max_error_rad=float(np.max(np.abs(targets[s]-home[s]))),measured_error_before_final_hold_rad=float(np.max(np.abs(rm.get_joint(robots[s])[0]-home[s]))),final_hold_frames=60)
                continue
            if np.max(np.abs(rm.get_joint(robots[s])[0]-home[s]))<.01:continue
            run_path(s,plan_joint_with_graph(rm.planner[robots[s].robot_name],rm.get_joint(robots[s])[0],home[s]),s+'_home')
        for _ in range(60):tick('final_settle')
        home_error=max(float(np.max(np.abs(rm.get_joint(robots[s])[0]-home[s]))) for s in arm_sides)
        contact_ok=all(report['contacts']['robot_blocks'].get(k,0)>0 for k in ['blue_arch','green_long','green_small','red_small','cyan_small'])
        from success import evaluate
        physical=[json.loads(line) for line in (out/'physical_trace.jsonl').read_text().splitlines()]
        samples=[dict(timestamp=x['timestamp'],objects=x['physics_state'],**{k:x[k] for k in ['grippers_open','robot_back_to_origin','grippers_retreated']}) for x in physical]
        pack_check=evaluate(samples,row['manifest'])
        atomic(out/'packing_validation.json',pack_check)
        checks.update(full_geometry_contract=pack_check)
        passed=checks['passed'] and pack_check['success'] and home_error<.06 and frames/30<=row['duration_limit_s']+1e-8 and all(report['lift_evidence'].get(k,0)>.025 for k in ['blue_arch','green_long','green_small','red_small','cyan_small'])
        report['contact_passed']=contact_ok
        report.update(status='completed' if passed else 'failed',robot_task_success=bool(checks['passed']),independent_task_success=bool(passed),independent_checks=checks,home_joint_max_error=home_error,video_duration_s=frames/30)
        atomic(out/'independent_validation.json',dict(checks,home_error=home_error,duration_s=frames/30));save()
    except BaseException as exc:
        traceback.print_exc();report.update(status='failed',error=repr(exc),traceback=traceback.format_exc());passed=False;save()
    finally:
        errors=[]
        for cam,rec in recorders.items():
            try:rec.close()
            except Exception as exc:errors.append([cam,repr(exc)])
        if modalities is not None:
            try:report['modalities']=modalities.close(expected_frames=frames)
            except Exception as exc:errors.append(['modalities',repr(exc)])
        if errors:passed=False;report.update(status='failed',cleanup_errors=errors,robot_task_success=False,independent_task_success=False)
        report.update(frames=frames,video_duration_s=frames/30,exit_code=0 if passed else 1,writers_closed=not errors);save();atomic(out/'writers_closed.json',{'all_managed_writers_closed':not errors,'errors':errors,'frames':frames})
        sys.stdout.flush();sys.stderr.flush()
        if resident_app is not None:
            globals()['LAST_ENV'] = env
            globals()['LAST_REPORT'] = report
        elif app is not None:
            app.close()
    return 0 if passed else 1
if __name__=='__main__':raise SystemExit(main())
