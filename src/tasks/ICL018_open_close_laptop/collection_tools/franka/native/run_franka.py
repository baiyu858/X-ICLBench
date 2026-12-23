"""Collect one frozen Clean episode with the verified physical controller."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import traceback

from core.common.franka.collection_tools.frozen_case import load_case, runtime_paths
from franka_config import (
    DEFAULT_PATH, apply_native_home, apply_native_table, install_native_robot_factory,
    load_task_bundle, native_camera_profile, physics_dt, save_task_bundle,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TASK_ROOT = ROOT.parents[1]
SHARED_RECORDING = TASK_ROOT.parent / 'ICL061_solve_equation/collection_tools/franka/native'
sys.path.insert(1, str(SHARED_RECORDING))

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic(p,x):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v))+'\n');t.replace(p)

class LaptopCollector:
    """Configure and collect one release sample with synchronized cameras."""

    def __init__(self, args):
        self.args = args

    def run(self):
        from icl061_scene import planner_table

        def collision_scene(layout, base):
            return planner_table(layout, base)

        args = self.args
        entered = time.monotonic()
        plan, row = load_case(args.plan, args.case, TASK_ROOT)
        if row['split'] not in ('clean', 'hard'):
            raise ValueError('Unsupported split in frozen plan')
        source_row = copy.deepcopy(row)
        duration_limit = float(row['duration_limit_s'])
        frame_limit = int(duration_limit * 30 + 1e-6)
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=False)
        bundle=load_task_bundle(args.franka_config);common=bundle['common'];r=common['robot'];assert common['_sha256']==plan['franka_config_sha256']
        layout=apply_native_table(row['layout'],common);layout.pop('_icl018',None)
        for section in ['Rigid','Geometry','Articulation']:
            for group in layout.get(section,{}).values():
                for obj in group:
                    if obj.get('label')=='camera_stand':continue
                    original=next(x for g in row['layout'].get(section,{}).values() for x in g if x.get('label')==obj.get('label'))
                    assert obj['default_pos'][:2]==original['default_pos'][:2] and obj['default_ori']==original['default_ori'] and obj.get('scale')==original.get('scale')
        save_task_bundle(out,bundle);atomic(out/'layout.json',layout);atomic(out/'source_correspondence.json',source_row)
        REPO=runtime_paths()
        from shared_runtime.asset_paths import asset_root
        import yaml
        assets=asset_root(REPO);planner_source=assets/'Robots/franka/curobo_tmp.yml'
        planner=yaml.safe_load(planner_source.read_text().replace('${ASSETS_PATH}/Assets/Robots/franka',str(assets/'Robots/franka')))
        planner['robot_cfg']['kinematics']['asset_root_path']=str(assets/'Robots/franka')
        planner_path=out/'franka_curobo.yml';planner_path.write_text(yaml.safe_dump(planner))
        head_profile=native_camera_profile(common,'head');wrist_profile=native_camera_profile(common,'wrist');side='left';arm_sides=('left','right')
        config={'robots':{'base_pos':r['arms'][side]['base_pos'],'base_quat_wxyz':r['arms'][side]['base_quat_wxyz']}}
        report={'task':plan['task'],'status':'preflight','source_episode':row['source_episode'],'episode_id':args.case,'robot_task_success':False,'independent_task_success':False,'frames':0,'duration_limit_s':duration_limit,'head_video':'video.mp4'}
        timing=report['wall_times_s']={'preflight':time.monotonic()-entered}
        def save():atomic(out/'result.json',report)
        save()
        if args.preflight:return 0
        temporary = out / 'tmp'
        temporary.mkdir()
        os.environ['TMPDIR'] = str(temporary)
        tempfile.tempdir = str(temporary)
        os.environ.setdefault('ROBODOJO_KIT_PORTABLE_ROOT', str(out / 'kit-runtime'))
        app=None;env=None;modalities=None;recorders={};frames=0;passed=False;started=time.monotonic()
        try:
            selection = {'index': int(args.gpu)}
            args.gpu = selection['index']
            report['gpu_selection'] = selection
            save()
            print('[ICL018 GPU SELECT] '+json.dumps(selection), flush=True)
            from icl061_launch import launch_app
            if app is None:app = launch_app(REPO, args.gpu, out/'kit.log')
            import numpy as np
            from omegaconf import OmegaConf
            from shared_runtime.official_environment import load_official_config, reset_official_environment, register_camera_type, CameraProfile
            from shared_runtime.tiled_video_capture import RGBVideoRecorder
            from shared_runtime.render_sync import configure_render_sync, render_sync_diagnostics
            native_task=plan['native_task']
            cfg = configure_render_sync(load_official_config(REPO, native_task, 0, 0,
                camera_profile=head_profile, capture_depth=True))
            # Configure asset globals before native modules take wildcard snapshots.
            from icl061_control import ICL061MetaControl, install_gripper_name_fix
            import importlib
            from env.environment.task_env import TaskEnv
            cfg.task_env=OmegaConf.create({})
            class BottleTask(TaskEnv):
                def run_reward(self):return None
                def gen_instruction(self,env_idx):return ['Open and close the laptop.']
            cfg.scene.Rigid=[]
            cfg.scene.Articulation=[]
            cfg.scene.Geometry=[]
            # Native articulation loader requires CPU without Fabric, matching source.
            cfg.sim.use_fabric=False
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
            print('[ICL018] initializing resident open_close_laptop with source table', flush=True)
            import carb
            carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
            install_native_robot_factory(common)

            from env.robot_manager.robot_manager import RobotManager
            method=RobotManager._setup_planner
            while getattr(method,'__name__','')=='arm_planner_setup':
                cells=dict(zip(method.__code__.co_freevars,method.__closure__ or []));method=cells['original_setup'].cell_contents
            RobotManager._setup_planner=method
            original_setup = method
            def arm_planner_setup(manager, arm):
                arm.robot_name='franka_'+str(len(manager.robot_list)-1)
                manager.planner_scene_model = OmegaConf.create(collision_scene(layout, arm.entity_origin_pose))
                return original_setup(manager, arm)
            RobotManager._setup_planner = arm_planner_setup
            import asset_override
            importlib.reload(asset_override)
            from asset_override import local_assets
            from resident_capture import install as install_capture_reuse
            install_capture_reuse()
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

            assert len(env.capture_manager.tiled_render_products)==5
            from shared_runtime.tiled_video_capture import RGBVideoRecorder
            from icl061_control import ICL061MetaControl
            apply_native_home(env,common,list(arm_sides))
            # Match source's unrecorded physical settling, using live rebound rigid views.
            for _ in range(175):env.sim_step(render=False)
            # Load and audit the task lighting and active models.
            import importlib,source_scene
            importlib.reload(source_scene)
            from source_scene import apply_source_lighting,audit_live_scene
            report['source_lighting']=apply_source_lighting(env,row,out)
            report['scene_validation']=audit_live_scene(env,row,layout,common,out)
            import robot_visual_integrity
            importlib.reload(robot_visual_integrity)
            robot_visual_integrity.materialize_visual_instances(env,out)
            robot_visual_integrity.inspect(env,out)
            timing['scene_init_or_switch_and_audit']=time.monotonic()-started
            ready=time.monotonic()
            from scipy.spatial.transform import Rotation
            from pxr import Usd,UsdGeom
            import icl061_modalities
            importlib.reload(icl061_modalities)  # Previous episode writers are closed before this entry.
            from icl061_modalities import ICL061Modalities,VIDEO_FILES
            atomic(out/'storage_encoding.json',dict(depth_codec='zstd',depth_compression_level=9,lossless=True,other_modalities='unchanged zstd default',benchmark='reports/depth_compression_readonly_benchmark.json'))
            from icl061_synchronization import capture_step
            from icl061_motion import plan_joint_with_graph
            rm=env.robot_manager;robots=dict(zip(arm_sides,rm.robot_list));home={s:rm.get_joint(rob)[0].copy() for s,rob in robots.items()};targets=copy.deepcopy(home);grips={s:r['gripper_open_m'] for s in arm_sides};fps=30
            velocities={s:np.zeros(7) for s in arm_sides}
            modalities=ICL061Modalities(out,env,robots,rm,common,fps=fps)
            for cam,filename in VIDEO_FILES.items():
                rec=RGBVideoRecorder(env,out/filename,camera_name=cam,fps=fps,every_steps=1,episode_writer=modalities);recorders[cam]=rec;rec.warmup(render_frames=10 if len(recorders)==1 else 1)
            modalities.arm_after_warmup();origin=int(env.sim.sim.current_time_step_index);report['timeline_origin_sim_step']=origin;recording_step=0
            timing['writer_warmup']=time.monotonic()-ready
            rolling=time.monotonic()
            rigid={str(o.instance_config['label']):o for o in env.scene_manager.get_objects(env_ids=[0],object_type='rigid').values()}
            articulation={str(o.instance_config['label']):o for o in env.scene_manager.get_objects(env_ids=[0],object_type='articulation').values()}
            rigid.update(articulation)
            geometry={str(o.instance_config['label']):o for o in env.scene_manager.get_objects(env_ids=[0],object_type='geometry').values()}
            lm=env.scene_manager.layout_manager
            def pose(label):
                # Articulations are rebound after native soft reset; read the live object.
                obj=rigid.get(label) or geometry.get(label)
                if obj is None:raise KeyError('Missing live scene label '+label)
                p,q=obj.get_world_pose();return np.asarray(p),Rotation.from_quat([*q[1:],q[0]]).as_matrix()
            def hand(s):
                p=np.asarray(rm.get_real_endpose(robots[s],is_relative=False)[0]);return p[:3],Rotation.from_quat([*p[4:7],p[3]]).as_matrix()
            collision_vertices={}
            def bounds(obj):
                # Authored visual extents can be grossly inflated after native/Fabric updates.
                # Enclose actual physical collision vertices in their rigid-body frame once.
                if obj.prim_path not in collision_vertices:
                    from franka_adapter import collision_local_vertices
                    collision_vertices[obj.prim_path]=collision_local_vertices(env.scene_manager.stage,env.scene_manager.stage.GetPrimAtPath(obj.prim_path))
                vertices=collision_vertices[obj.prim_path]*np.asarray(obj.instance_config.get('scale',[1,1,1]));p,rot=pose(str(obj.instance_config['label']));world=vertices@rot.T+p
                return world.min(axis=0),world.max(axis=0)
            physics_callbacks=[];object_trace=[]
            def capture(phase):
                nonlocal frames
                if frames>=frame_limit:raise RuntimeError('Source-specific duration limit exceeded')
                if time.monotonic() - started > 1800:
                    raise RuntimeError('Worker active wall deadline')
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
                object_trace.append({'frame_idx':frames,'timestamp_s':recording_step*env.dt,'phase':phase,'objects':{label:{'position':pose(label)[0].tolist(),'rotation':pose(label)[1].tolist()} for label in ['laptop']}})
                frames+=1

            def physical_tick(phase):
                nonlocal recording_step
                info={}
                for side,rob in robots.items():
                    info[rm.process_name(rob.arm_name)]={'position':targets[side].tolist(),'velocity':velocities[side].tolist()}
                    info[rm.process_name(rob.gripper_name)]={'position':[grips[side]]*2,'velocity':[0.,0.]}
                env.step([ICL061MetaControl(info)])
                target=capture_step(frames,env.dt,fps)
                env.sim_step(render=recording_step+1>=target);recording_step+=1
                for callback in physics_callbacks:callback()
                if recording_step>=target:capture(phase)
            def tick(phase):
                if frames==0 and recording_step==0:capture(phase);return
                wanted=frames+1
                while frames<wanted:physical_tick(phase)
            def run_path(s,path,phase):
                if path['status']!='Success':raise RuntimeError('Planning failed '+phase+': '+str(path.get('diagnostics')))
                positions=np.asarray(path['position']);start=rm.get_joint(robots[s])[0];positions=np.vstack([start,positions]);times=np.r_[0,np.cumsum(np.max(np.abs(np.diff(positions,axis=0)),axis=1)/(.7 if phase in ['upright_pen','insert_pen','align_pen_before_insertion','raise_before_upright'] else 1.9))]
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
            atomic(out/'controller_source_hashes.json', {str(p.relative_to(ROOT)):sha(p) for p in sorted(HERE.glob('*.py'))})
            import importlib,task_strategy
            for name in ['franka_adapter','franka_retime','motion','scene_probe_options','laptop_expert','laptop_task']:
                if name in sys.modules:importlib.reload(sys.modules[name])
            importlib.reload(task_strategy)
            run_task=task_strategy.run_task
            ctx=SimpleNamespace(env=env,robot_urdf=assets/'Robots/franka/panda.urdf',runtime_repo=REPO,row=row,plan=plan,report=report,out=out,r=r,common=common,rm=rm,robots=robots,home=home,targets=targets,grips=grips,velocities=velocities,arm_sides=arm_sides,rigid=rigid,geometry=geometry,pose=pose,hand=hand,bounds=bounds,tick=tick,run_path=run_path,move=move,save=save,callbacks=physics_callbacks,physical_tick=physical_tick,articulation=articulation)
            checks=run_task(ctx)
            # Task adapter already records the complete 2 s released stability window.
            home_error=max(float(np.max(np.abs(rm.get_joint(robots[s])[0]-home[s]))) for s in arm_sides)
            passed=checks['passed'] and home_error<.06 and frames<=frame_limit
            report.update(status='completed' if passed else 'failed',robot_task_success=bool(checks['passed']),independent_task_success=bool(passed),independent_checks=checks,home_joint_max_error=home_error,video_duration_s=frames/30)
            atomic(out/'independent_validation.json',dict(checks,home_error=home_error,duration_s=frames/30));save()
        except BaseException as exc:
            traceback.print_exc();report.update(status='failed',error=repr(exc),traceback=traceback.format_exc());passed=False;save()
        finally:
            closing=time.monotonic()
            if 'rolling' in locals():timing['planning_capture']=closing-rolling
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
                    report['video_alignment']=finalize(out,frames)
                except Exception as exc:errors.append(['video_alignment',repr(exc)])
            if errors:passed=False;report.update(status='failed',cleanup_errors=errors,robot_task_success=False,independent_task_success=False)
            if 'object_trace' in locals():
                with (out/'object_trace.jsonl').open('w') as trace:
                    for record in object_trace:trace.write(json.dumps(record)+'\n')
            timing['writer_close_and_trace']=time.monotonic()-closing
            report.update(frames=frames,video_duration_s=frames/30,exit_code=0 if passed else 1,writers_closed=not errors);save();atomic(out/'writers_closed.json',{'all_managed_writers_closed':not errors,'errors':errors,'frames':frames})
            sys.stdout.flush();sys.stderr.flush()
            if env is not None:
                report['active_scene_count']=1;save()
            if app is not None:
                app.close(wait_for_replicator=False,skip_cleanup=True)
        return 0 if passed else 1

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--case', type=int, required=True)
    parser.add_argument('--plan', type=Path, default=ROOT / 'configs/clean_sample.json')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--franka-config', type=Path, default=DEFAULT_PATH.with_name('nas_collection.yml'))
    return LaptopCollector(parser.parse_args()).run()


if __name__ == '__main__':
    raise SystemExit(main())
