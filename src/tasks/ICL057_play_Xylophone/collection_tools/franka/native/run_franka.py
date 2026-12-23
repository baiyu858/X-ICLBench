
"""ICL057 dual-Franka expert for a frozen xylophone plan."""
import argparse, copy, hashlib, json, os, sys, time, traceback
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
SOURCE_ROOT = HERE.parents[4]
sys.path[:0] = [str(HERE), str(SOURCE_ROOT), str(SOURCE_ROOT / 'core/common/franka')]
from core.common.franka.collection_tools.assets import resolve_asset, task_asset_path
from core.common.franka.collection_tools.frozen_case import runtime_paths
from franka_config import load_task_bundle,save_task_bundle,apply_native_home,install_native_robot_factory,native_camera_profile,physics_dt
from icl061_scene import tabletop_layout,planner_table
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,x):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v))+'\n');t.replace(p)
def collision_scene(layout,base):
    return planner_table(layout,base)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--case', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--plan', type=Path, default=ROOT / 'plan.json')
    parser.add_argument('--franka-config', type=Path)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    try:
        plan = json.loads(args.plan.read_text())
    except (OSError, ValueError) as error:
        parser.error(f'Use --plan to supply a readable frozen ICL057 plan: {error}')
    from collection_pipeline.resource_paths import configure, expand_config
    configure('ICL057_play_Xylophone')
    plan = expand_config(plan)
    if plan.get('task') != 'ICL057_play_Xylophone':
        parser.error('The frozen plan must be for ICL057_play_Xylophone')
    rows = [row for row in plan['rows'] if row['case_id'] == args.case]
    if len(rows) != 1:
        parser.error(f'Expected one case {args.case} in {args.plan}, found {len(rows)}')
    row = rows[0]
    source_row=copy.deepcopy(row)
    repair_spec=json.loads(os.environ.get('FRANKA_BOUNDED_REPAIR','null'))
    if repair_spec:
        from bounded_layout_repair import apply
        row=apply(row,repair_spec)
    bundle = load_task_bundle(config_path=args.franka_config)
    common = bundle['common']
    r = common['robot']
    if common['_sha256'] != plan['franka_config_sha256']:
        parser.error('The Franka hardware YAML SHA256 does not match the frozen plan')
    task_root = HERE.parents[2]
    for label, reference in row['assets'].items():
        path = resolve_asset(reference, config_path=args.plan)
        if path is None:
            parts = Path(reference).parts
            asset_start = 0 if parts[:1] == ('assets',) else next(
                (index + 1 for index, pair in enumerate(zip(parts, parts[1:]))
                 if pair == (task_root.name, 'assets')), None
            )
            if asset_start is None:
                parser.error(f'Cannot locate the frozen asset for {label}: {reference}')
            try:
                path = task_asset_path(task_root, Path(*parts[asset_start:]))
            except (OSError, ValueError) as error:
                parser.error(f'Cannot locate the frozen asset for {label}: {error}')
        if sha(path) != row['asset_sha256'][label]:
            parser.error(f'Asset SHA256 mismatch: {label} ({path})')
        row['assets'][label] = str(path)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    layout=tabletop_layout(row['layout'],common)
    for section in ['Rigid','Geometry','Articulation']:
        for group in layout.get(section,{}).values():
            for obj in group:
                if obj.get('label')=='camera_stand':continue
                original=next(x for g in row['layout'].get(section,{}).values() for x in g if x.get('label')==obj.get('label'))
                assert obj['default_pos'][:2]==original['default_pos'][:2] and obj['default_ori']==original['default_ori'] and obj.get('scale')==original.get('scale')
    save_task_bundle(out,bundle);atomic(out/'layout.json',layout);atomic(out/'source_correspondence.json',source_row)
    if repair_spec:atomic(out/'layout_repair.json',repair_spec)
    resources=bundle['resources']['environment'];REPO=runtime_paths()
    from shared_runtime.asset_paths import asset_root
    asset_registry = ROOT / 'asset_registry'
    if asset_registry.is_dir():
        os.environ['ROBODOJO_ASSET_ROOT'] = str(asset_registry)
    else:
        os.environ.setdefault('ROBODOJO_ASSET_ROOT', resources['asset_root'])
    import yaml
    from collection_pipeline.asset_overlay import reference_overlay
    assets=reference_overlay(asset_root(REPO),out/'Assets')
    for section in ('Rigid','Geometry'):
        for category, objects in layout.get(section,{}).items():
            matches={Path(row['assets'][o['label']]).parent.parent for o in objects if o['label'] in row['assets']}
            if not matches:
                continue
            if len(matches)!=1:
                raise ValueError(f'ICL057 {category} uses more than one model directory')
            target=assets/'Object/RoboDojo'/section/category
            if target.is_symlink():
                target.unlink()
            target.symlink_to(matches.pop(),target_is_directory=True)
    os.environ['ROBODOJO_ASSET_ROOT']=str(assets)
    planner_source=assets/'Robots/franka/curobo_tmp.yml'
    planner=yaml.safe_load(planner_source.read_text().replace('${ASSETS_PATH}/Assets/Robots/franka',str(assets/'Robots/franka')))
    planner['robot_cfg']['kinematics']['asset_root_path']=str(assets/'Robots/franka')
    planner_path=out/'franka_curobo.yml';planner_path.write_text(yaml.safe_dump(planner))
    head_profile=native_camera_profile(common,'head');wrist_profile=native_camera_profile(common,'wrist');side='left';arm_sides=('left','right')
    config={'robots':{'base_pos':r['arms'][side]['base_pos'],'base_quat_wxyz':r['arms'][side]['base_quat_wxyz']}}
    report={'task':plan['task'],'status':'preflight','source_episode':row['source_episode'],'episode_id':args.case,'robot_task_success':False,'independent_task_success':False,'frames':0,'duration_limit_s':30,'head_video':'video.mp4'}
    if repair_spec:report['layout_repair']=repair_spec
    def save():atomic(out/'result.json',report)
    save()
    if args.preflight:return 0
    app=env=modalities=None;recorders={};frames=0;passed=False;started=time.monotonic()
    try:
        selection = {'index': int(args.gpu)}
        args.gpu = selection['index']
        report['gpu_selection'] = selection
        save()
        print('[ICL057 GPU SELECT] ' + json.dumps(selection), flush=True)
        from icl061_launch import launch_app
        app = launch_app(REPO, args.gpu, out/'kit.log')
        import numpy as np
        from omegaconf import OmegaConf
        from shared_runtime.official_environment import load_official_config, reset_official_environment, register_camera_type, CameraProfile
        from shared_runtime.tiled_video_capture import RGBVideoRecorder
        from shared_runtime.render_sync import configure_render_sync, render_sync_diagnostics
        native_task='fill_pen_holder' if plan['task'].startswith('ICL035') else plan['native_task']
        import env.scene_manager.layout_manager as native_layout_manager
        native_layout_manager.OBJECTS_PATH = str(assets/'Object/RoboDojo')
        cfg = configure_render_sync(load_official_config(REPO, native_task, 0, 0,
            camera_profile=head_profile, capture_depth=True))
        # Configure asset globals before native modules take wildcard snapshots.
        from icl061_control import ICL061MetaControl, install_gripper_name_fix
        import importlib
        OriginalTask=getattr(importlib.import_module('task.RoboDojo.tasks.'+native_task),native_task)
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
        print(f'[ICL057] initializing {native_task} with Franka', flush=True)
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
            reset_official_environment(env, {k:v for k,v in layout.items() if k!='ReferenceClutter'}, 0)
        env.sim.sim.get_physics_context().set_physx_update_transformations_settings(update_to_usd=True)
        carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
        RobotManager._setup_planner = original_setup
        from franka_config.level_table_stand import ensure_level_head_camera_stand
        report['camera_stand'] = ensure_level_head_camera_stand(env.scene_manager.stage, common)
        report['camera_stand']['implementation_sha256'] = hashlib.sha256(
            (Path(bundle['resources_source']).parent/'level_table_stand.py').read_bytes()).hexdigest()
        (out/'camera_stand_used.json').write_text(json.dumps(report['camera_stand'],indent=2)+'\n')
        save()

        apply_native_home(env,common,list(arm_sides))
        from replay_hard import replay_hard,apply_shared_lighting
        if row['split']=='hard':report['hard_scene']=replay_hard(env,row,out)
        else:report['lighting']=apply_shared_lighting(env,'white',out)
        from scipy.spatial.transform import Rotation
        from pxr import Usd,UsdGeom
        from icl061_modalities import ICL061Modalities,VIDEO_FILES
        from icl061_synchronization import capture_step
        from icl061_motion import plan_joint_with_graph
        rm=env.robot_manager;robots=dict(zip(arm_sides,rm.robot_list));home={s:rm.get_joint(rob)[0].copy() for s,rob in robots.items()};targets=copy.deepcopy(home);grips={s:r['gripper_open_m'] for s in arm_sides};fps=30
        velocities={s:np.zeros(7) for s in arm_sides}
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
            nonlocal frames,recording_step
            if frames>=900:raise RuntimeError('Duration limit: 30s; reject this attempt')
            if time.monotonic()-started>1800:raise RuntimeError('Worker wall deadline')
            info={}
            for s,rob in robots.items():
                info[rm.process_name(rob.arm_name)]={'position':targets[s].tolist(),'velocity':velocities[s].tolist()};info[rm.process_name(rob.gripper_name)]={'position':[grips[s]]*2,'velocity':[0.,0.]}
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
            frames+=1
        def run_path(s,path,phase):
            if path['status']!='Success':raise RuntimeError('Planning failed '+phase+': '+str(path.get('diagnostics')))
            positions=np.asarray(path['position']);start=rm.get_joint(robots[s])[0];positions=np.vstack([start,positions]);times=np.r_[0,np.cumsum(np.max(np.abs(np.diff(positions,axis=0)),axis=1)/1.9)]
            n=max(2,int(np.ceil(times[-1]*fps))+1);ts=np.linspace(0,max(times[-1],1e-6),n)
            previous=start.copy()
            for index,t in enumerate(ts):
                targets[s]=np.array([np.interp(t,times,positions[:,j]) for j in range(7)])
                velocities[s]=np.zeros(7) if index==0 else .8*(targets[s]-previous)*fps
                previous=targets[s].copy();tick(phase)
            velocities[s]=np.zeros(7)
            for _ in range(18):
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
        from task_strategy import run_task
        ctx=SimpleNamespace(env=env,row=row,plan=plan,report=report,out=out,r=r,common=common,rm=rm,robots=robots,home=home,targets=targets,grips=grips,velocities=velocities,arm_sides=arm_sides,rigid=rigid,geometry=geometry,pose=pose,hand=hand,bounds=bounds,tick=tick,run_path=run_path,move=move,save=save,callbacks=physics_callbacks)
        checks=run_task(ctx)
        for s in arm_sides:
            grips[s]=r['gripper_open_m'];run_path(s,plan_joint_with_graph(rm.planner[robots[s].robot_name],rm.get_joint(robots[s])[0],home[s]),s+'_home')
        for _ in range(9):tick('final_settle')
        home_error=max(float(np.max(np.abs(rm.get_joint(robots[s])[0]-home[s]))) for s in arm_sides)
        passed=checks['passed'] and home_error<.06 and frames<=900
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
        if passed and not errors:
            try:
                from icl061_finalize import finalize
                report['video_alignment']=finalize(out, frames)
            except Exception as exc:
                errors.append(['video_alignment',repr(exc)])
        if errors:passed=False;report.update(status='failed',cleanup_errors=errors,robot_task_success=False,independent_task_success=False)
        report.update(frames=frames,video_duration_s=frames/30,exit_code=0 if passed else 1,writers_closed=not errors);save();atomic(out/'writers_closed.json',{'all_managed_writers_closed':not errors,'errors':errors,'frames':frames})
        sys.stdout.flush();sys.stderr.flush()
        if app is not None:os._exit(0 if passed else 1)
    return 0 if passed else 1
if __name__=='__main__':raise SystemExit(main())
