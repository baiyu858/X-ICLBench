"""Franka physical push-T collection. --preflight does not start simulation.
Dual Franka pilot; GPU validation required before dataset acceptance.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

HERE = Path(__file__).resolve().parent
from collection_pipeline.resource_paths import configure as configure_resources

configure_resources(HERE.parents[2].name)
REPO = Path(os.environ['ROBODOJO_ROOT']).expanduser().resolve()
SHARED = os.environ.get('ROBODOJO_TASK_ROOT')
sys.path.insert(0,str(HERE.parent))
from franka_config import load_task_bundle, save_task_bundle, apply_scene_config, native_camera_profile, apply_native_home, install_native_robot_factory, physics_dt
sys.path[:0] = [str(HERE), str(REPO)]
if SHARED:
    sys.path.insert(0, str(Path(SHARED).expanduser().resolve()))
from icl059_reporting import json_default



def main():
    import yaml
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--gpu', default='auto', help='auto (default) or a physical GPU index')
    parser.add_argument('--layout', type=Path, default=HERE/'configs/demo_centered.json')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--franka-config',type=Path,default=None)
    parser.add_argument('--plan',type=Path,help='Frozen plan.json with layout hashes')
    parser.add_argument('--case',help='Registered case ID or legacy split:index value')
    args = parser.parse_args()
    plan_row=None
    frozen_plan=frozen_case=None
    if args.plan:
        if not args.case:parser.error('--plan requires --case')
        if args.case.isdecimal():
            from core.common.franka.collection_tools.frozen_case import load_case
            frozen_plan, frozen_case = load_case(args.plan.resolve(), int(args.case), HERE.parents[2])
        else:
            split,index=args.case.split(':')
            plan=json.loads(args.plan.read_text())
            plan_row=next(row for row in plan['entries'] if row['split']==split and row['episode_id']==int(index))
            args.layout=Path(plan_row['layout'])
            if hashlib.sha256(args.layout.read_bytes()).hexdigest()!=plan_row['layout_sha256']:
                raise ValueError('Frozen layout hash differs; regenerate the plan')

    grasp_profile = yaml.safe_load((HERE/'configs/motion.yml').read_text())
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    bundle=load_task_bundle(config_path=args.franka_config, resources_path=HERE/'configs/resources.json')
    common=bundle['common']
    if frozen_plan and common['_sha256'] != frozen_plan['franka_config_sha256']:
        raise ValueError('Shared Franka hardware changed since the registered Hard sample')
    grasp_profile['physics_dt_s']=common['physics']['dt_s']  # Public hardware clock is authoritative.
    if plan_row and common['_sha256']!=plan['franka_config_sha256']:
        raise ValueError('Shared Franka config changed; regenerate the layout plan or explicitly replay its snapshot')
    # Construct both profiles during preflight, before any GPU/Isaac startup.
    head_profile = native_camera_profile(common, 'head')
    wrist_profile = native_camera_profile(common, 'wrist')
    save_task_bundle(out,bundle)
    print('[FRANKA CONFIG] '+common['_source']+' sha256='+common['_sha256'],flush=True)
    r=common['robot'];side=plan_row.get('arm',r['single_arm']) if plan_row else r['single_arm']
    grasp_profile.update(tcp_offset=r['tcp_offset_m'],fingertip_offset=r['fingertip_offset_m'],gripper_open=r['gripper_open_m'],gripper_close=r['gripper_close_m'],wrist_camera=common['cameras']['wrist'])
    scratch = out/'tmp'; scratch.mkdir()
    os.environ['TMPDIR'] = str(scratch)
    import tempfile
    tempfile.tempdir = None
    os.environ['SETUPTOOLS_SCM_PRETEND_VERSION'] = '0.0.0'
    from shared_runtime.asset_paths import asset_root, official_object_paths
    root = asset_root(REPO)
    from icl059_scene import tabletop_layout, planner_table, validate_token_support
    from icl059_grasp import world_bbox
    from icl059_scene_binding import task_assets
    if frozen_case:
        args.layout = args.plan
    source_layout = frozen_case['layout'] if frozen_case else json.loads(args.layout.read_text())
    reference = source_layout.get('icl059_layout', {}).get('exact_reference_file')
    if reference and not Path(reference).is_absolute():
        source_layout['icl059_layout']['exact_reference_file'] = str(args.layout.resolve().parent / reference)
    from icl059_layout_policy import effective_layout,validate_layout
    layout=effective_layout(source_layout,common)
    visibility=validate_layout(layout,common)
    task_assets(layout)
    appearance=layout['icl059_layout'].get('appearance',{'table_style':'clean','light_color':'native','seed':0})
    seed=int(layout['icl059_layout'].get('seed',0))
    objects = {o['label']:o for section in ('Rigid','Geometry') for group in layout.get(section,{}).values() for o in group if o.get('label')}
    answer = {'selected_label':'t','missing_mat':'target_t'}
    planner_source = root/'Robots/franka/curobo_tmp.yml'
    planner_text = planner_source.read_text().replace('${ASSETS_PATH}/Assets/Robots/franka', str(root/'Robots/franka'))
    planner = yaml.safe_load(planner_text)
    planner['robot_cfg']['kinematics']['asset_root_path'] = str(root/'Robots/franka')
    planner['robot_cfg']['kinematics']['self_collision_buffer'].update(grasp_profile.get('planner_self_collision_buffer_m',{}))
    planner_path = out/'franka_curobo.yml'
    planner_path.write_text(yaml.safe_dump(planner, sort_keys=False))
    for name in ('Franka.usd', 'panda.urdf', 'robot_config.yml'):
        if not (root/'Robots/franka'/name).is_file():
            raise FileNotFoundError(name)
    for section in ('Rigid', 'Geometry'):
        for group in layout.get(section, {}).values():
            for obj in group:
                official_object_paths(REPO, obj['category'], obj['category_idx'], object_type=section)
    # Keep task XY and height above support; table/robot/cameras come from common config.
    support_bounds = {}
    for group in layout.get('Rigid', {}).values():
        for obj in group:
            asset = official_object_paths(REPO, obj['category'], obj['category_idx'])
            vertices = json.loads(asset['metadata'].read_text())['geometry']['aligned_bbox']['vertices']
            support_bounds[obj['label']] = world_bbox(vertices, obj.get('scale',[1,1,1]), obj['default_pos'], obj['default_ori'])
    validate_token_support(layout, support_bounds)
    config = {}
    config=apply_scene_config(config,common)
    config['robots']={**r,'type':'dual_franka','base_pos':r['arms'][side]['base_pos'],
        'base_quat_wxyz':r['arms'][side]['base_quat_wxyz']}
    config.pop('objects', None)
    config['franka_grasp'] = grasp_profile
    config['task'] = {'id': 'ICL059', 'official_task': 'push_T', 'layout': str(args.layout), **answer}
    (out/'scene_config_used.yml').write_text(yaml.safe_dump(config, sort_keys=False))
    (out/'layout.json').write_text(json.dumps(layout, indent=2))
    report = {'task': 'ICL059', 'robot': 'franka', 'accepted': False, 'robot_task_success': False,
              'status': 'preflight_passed', 'answer': answer, 'robot_count':2,
              'active_arm':side,'arm_bases':r['arms'],
              'table_configuration':{'size_m':layout['Table']['scale'], 'center_m':layout['Table']['default_pos'],
                  'object_support_checked':True, 'source':common['_source']},
              'physics_dt_s':physics_dt(common), 'fps':common['cameras']['fps'],
              'sim_seed':seed,'layout_visibility':visibility,'collection_plan':plan_row,'appearance_requested':appearance,
              'forbidden_regions_xy_m':None,
              'camera_types': {'head':head_profile.camera_type, 'wrist':wrist_profile.camera_type}, 'layout_sha256': hashlib.sha256(args.layout.read_bytes()).hexdigest(),
              'limitations': ['dual Franka scene; one arm pushes the green T toward the black goal with closed fingers, the other holds home', 'wrist mount requires visual calibration',
                              'planner covers self and table; hard distractors are exact-source visual geometry']}
    result_path = out/'result.json'
    def save(): result_path.write_text(json.dumps(report, indent=2, default=json_default)+'\n')
    save()
    print(json.dumps(report, indent=2), flush=True)
    if args.preflight:
        return 0
    app = env = recorder = wrist_recorder = modalities = None
    front_recorders = {}
    trace = []
    try:
        report['status'] = 'starting'; save()
        from icl059_gpu import select_gpu
        selection = select_gpu(args.gpu)
        args.gpu = selection['index']
        report['gpu_selection'] = selection
        save()
        print('[ICL059 GPU SELECT] '+json.dumps(selection), flush=True)
        from icl059_launch import launch_app
        app = launch_app(REPO, args.gpu, out/'kit.log')
        from icl059_launch import configure_native_asset_paths
        report['native_asset_path_binding']=configure_native_asset_paths(root)
        save()
        import numpy as np
        import h5py
        from omegaconf import OmegaConf
        from shared_runtime.official_environment import load_official_config, reset_official_environment, register_camera_type, CameraProfile
        from shared_runtime.tiled_video_capture import RGBVideoRecorder
        from icl059_control import ICL059MetaControl, install_gripper_name_fix
        from icl059_task import PickPlaceBlock
        from shared_runtime.render_sync import configure_render_sync, render_sync_diagnostics
        cfg = configure_render_sync(load_official_config(REPO, 'push_T', 0, seed,
            camera_profile=head_profile, capture_depth=True))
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
        print('[ICL059] initializing physical push-T with Franka', flush=True)
        install_native_robot_factory(common)
        from icl059_scene_binding import local_assets
        with local_assets(layout):
            env = PickPlaceBlock(cfg, app)
        install_gripper_name_fix(env.robot_manager)
        from icl059_exact_reference import verify_input,reset_with_initial_readback
        report['exact_source_validation']=verify_input(layout)
        report['exact_stage_validation']=reset_with_initial_readback(env,layout,out,
            lambda:reset_official_environment(env, {key:value for key,value in layout.items() if key!='icl059_layout' and not key.startswith('_')}, seed))
        apply_native_home(env,common,list(arm_sides))
        from franka_config.icl010_head_stand import ensure_icl010_head_camera_stand
        report['head_camera_stand']=ensure_icl010_head_camera_stand(env.scene_manager.stage,common)
        layout['icl059_layout']['head_stand_instance']=report['head_camera_stand']
        (out/'layout.json').write_text(json.dumps(layout,indent=2)+'\n')
        if False:
            from icl059_shared_clutter import apply as apply_shared_clutter
            report['shared_clutter']=apply_shared_clutter(env.scene_manager.stage,layout,out)
        from icl059_scene_binding import appearance_from_reference
        report['reference_appearance']=appearance_from_reference(env,layout,out)

        report['render_sync'] = render_sync_diagnostics(env)
        report['status'] = 'running'
        save()
        env.reward_manager.init_state()
        rm = env.robot_manager
        robots = dict(zip(arm_sides, rm.robot_list))
        robot = robots[side]
        home_by_side = {name:rm.get_joint(arm)[0].copy() for name,arm in robots.items()}
        report['robot_count'] = len(robots)
        report['active_arm'] = side
        report['arm_order'] = list(arm_sides)
        report['arm_bases'] = {name:r['arms'][name] for name in arm_sides}
        report['limitations'].append('planner covers active-arm self and table; inactive arm collision planning pending')
        save()
        home = rm.get_joint(robot)[0].copy()
        grip = r['gripper_close_m']
        fps = int(config['cameras']['fps'])
        from icl059_synchronization import capture_step
        recording_step=0
        from icl059_modalities import ICL059Modalities, VIDEO_FILES
        modalities = ICL059Modalities(out, env, robots, rm, common, fps=fps)
        recorder = RGBVideoRecorder(env, out/VIDEO_FILES['cam_head'], camera_name='cam_head',
            fps=fps, every_steps=1, episode_writer=modalities)
        recorder.warmup()
        wrist_recorder = RGBVideoRecorder(env, out/VIDEO_FILES['cam_'+side+'_wrist'],
            camera_name='cam_'+side+'_wrist', fps=fps, every_steps=1,
            episode_writer=modalities)
        wrist_recorder.warmup()
        extra_camera_names = list(common['cameras']['front']) + ['cam_'+name+'_wrist' for name in arm_sides if name!=side]
        for name in extra_camera_names:
            front_recorders[name] = RGBVideoRecorder(env, out/VIDEO_FILES[name],
                camera_name=name, fps=fps, every_steps=1, episode_writer=modalities)
            front_recorders[name].warmup()
        from PIL import Image
        Image.fromarray(recorder._previous_frame).save(out/'initial_head.png')
        for name,front_recorder in front_recorders.items():
            Image.fromarray(front_recorder._previous_frame).save(out/('initial_'+name+'.png'))
        modalities.arm_after_warmup()
        report['timeline_origin_sim_time_s']=float(env.sim.sim.current_time)
        report['timeline_origin_sim_step']=int(env.sim.sim.current_time_step_index)
        save()
        from icl059_motion import action_targets
        from icl059_grasp import world_bbox, grasp_center, release_tcp
        tcp_offset = float(grasp_profile['tcp_offset'])
        report['phases'] = []
        trace_path = out/'action_trace.jsonl'
        def execute(q, phase):
            nonlocal recording_step
            if not report['phases'] or report['phases'][-1] != phase:
                report['phases'].append(phase)
                report['current_phase'] = phase
                save()
                print('[ICL059 PHASE] '+phase, flush=True)
            info = {}
            for name,arm in robots.items():
                arm_target = q if name==side else home_by_side[name]
                finger_target = grip if name==side else r['gripper_close_m']
                info[rm.process_name(arm.arm_name)] = {'position':arm_target.tolist(),'velocity':[0.0]*7}
                info[rm.process_name(arm.gripper_name)] = {'position':[finger_target,finger_target],'velocity':[0.,0.]}

            env.step([ICL059MetaControl(info)])
            target_step=capture_step(len(trace),env.dt,fps)
            while recording_step<target_step:
                env.sim_step(render=recording_step+1==target_step)
                recording_step+=1
            timestamp=recording_step*env.dt
            absolute_step=int(env.sim.sim.current_time_step_index)
            if absolute_step-report['timeline_origin_sim_step']!=recording_step:raise RuntimeError('Recorded physics step disagrees with simulator step index')
            # Flush measured articulation/rigid poses into Hydra before RGB reads.
            env.sim.sim.forward()
            modalities.set_context(frame=len(trace),phase=phase,step=recording_step,timestamp=timestamp,absolute_step=absolute_step,
                targets={name:info[rm.process_name(robots[name].arm_name)]['position']
                         for name in arm_sides},
                gripper_targets={name:info[rm.process_name(robots[name].gripper_name)]['position']
                                 for name in arm_sides})
            recorder.capture(force=True)
            wrist_recorder.capture(force=True)
            for front_recorder in front_recorders.values():
                front_recorder.capture(force=True)
            if int(env.sim.sim.current_time_step_index)!=absolute_step:raise RuntimeError('Camera capture advanced physics unexpectedly')
            state = rm.get_joint(robot)[0].copy()
            gripper_state = rm.get_end_effector_real_val(robot)[0].copy()
            entry = {'frame':len(trace), 'step':recording_step,'absolute_step':absolute_step,'timestamp_s':timestamp, 'phase':phase,
                     'state':state, 'action':q.copy(), 'gripper':grip, 'gripper_state':gripper_state}
            entry['both_arm_joint_positions'] = [rm.get_joint(robots[name])[0].tolist() for name in arm_sides]
            entry['both_gripper_positions'] = [rm.get_end_effector_real_val(robots[name])[0].tolist() for name in arm_sides]
            entry['both_arm_targets'] = [info[rm.process_name(robots[name].arm_name)]['position'] for name in arm_sides]
            trace.append(entry)
            with trace_path.open('a') as stream:
                stream.write(json.dumps(entry, default=json_default)+'\n')
            if False:
                from icl059_vertical import rotation,pose_quality
                hand=np.asarray(rm.get_real_endpose(robot,is_relative=False)[0]);tcp=hand[:3]+rotation(hand[3:])[:,2]*tcp_offset
                metrics=pose_quality(tcp[None,:],hand[None,3:],grasp[:2],active_quaternion)
                report.setdefault('vertical_descent_actual',[]).append({'frame':entry['frame'],'tcp_world':tcp.tolist(),**metrics})
                if metrics['max_xy_error_m']>.003 or metrics['max_orientation_error_deg']>2.5:
                    save();raise RuntimeError('Measured grasp descent departed from vertical constraint: '+str(metrics))

        from icl059_rollout import rollout
        report['evaluation']=rollout(env,rm,robots,home_by_side,side,common,layout,report,execute,save,planner,fps)
        passed=report['evaluation']['success']
        report.update(status='completed',robot_task_success=passed,accepted=passed,frames=len(trace))
        save()
        return 0 if passed else 2
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        traceback.print_exc()
        return 1
    finally:
        # Persist outcome before native shutdown, which may block in Kit.
        report['shutdown_started'] = True
        save()
        cleanup_errors = []
        for name, resource in [('head_video', recorder), ('wrist_video', wrist_recorder),*front_recorders.items()]:
            if resource is not None:
                try:
                    resource.close()
                except Exception as exc:
                    cleanup_errors.append({'resource':name, 'error':repr(exc)})
        if trace:
            try:
                report['modalities'] = modalities.close(expected_frames=len(trace))
                report['dataset_schema_version'] = report['modalities']['dataset_schema_version']
                report['frames'] = len(trace)
            except Exception as exc:
                cleanup_errors.append({'resource':'parquet_modalities', 'error':repr(exc)})
        elif modalities is not None:
            try:
                modalities.close()
            except Exception as exc:
                cleanup_errors.append({'resource':'parquet_modalities', 'error':repr(exc)})
        if cleanup_errors:
            report['output_complete'] = False
            report['cleanup_errors'] = cleanup_errors
            print('[ICL059 CLEANUP] '+json.dumps(cleanup_errors), flush=True)
        if any(e['resource'] in ('head_video', 'wrist_video', 'parquet_modalities', *front_recorders) for e in cleanup_errors):
            report['status'] = 'failed_output_finalization'
        if trace and not cleanup_errors:
            try:
                from icl059_finalize import finalize
                report['video_alignment']=finalize(out,len(trace))
                save()
                from icl059_t32_json import align_episode
                align_episode(out)
                report=json.loads((out/'result.json').read_text())
                from validate_output import validate
                validation=validate(out)
                report['output_complete']=bool(validation['passed'])
                report['accepted']=bool(report['robot_task_success'] and validation['passed'])
                report['independent_task_success'] = bool(validation['passed'])
                report['writers_closed'] = True
            except Exception as exc:
                report.update(status='failed_output_finalization',accepted=False,output_complete=False,
                              finalization_error=repr(exc))
                save()
                raise
        elif cleanup_errors:
            report['accepted']=False
        save()
        (out/('ICL059_episode_%03d.json'%(plan_row['episode_id'] if plan_row else 0))).write_text(json.dumps(report, indent=2, default=json_default)+'\n')
        (out/'writers_closed.json').write_text(json.dumps({'frames':len(trace),'errors':cleanup_errors})+'\n')
        # Preserve the original failure if native environment shutdown also fails.
        for name, resource in [('environment', env), ('application', app)]:
            if resource is not None:
                try:
                    resource.close()
                except Exception as exc:
                    cleanup_errors.append({'resource':name, 'error':repr(exc)})
        if report.get('output_complete') is False:
            raise RuntimeError('ICL059 output finalization failed; see result.json')


if __name__ == '__main__':
    raise SystemExit(main())
