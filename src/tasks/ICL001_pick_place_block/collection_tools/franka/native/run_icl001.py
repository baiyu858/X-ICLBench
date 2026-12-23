"""Franka pick/place block pilot. --preflight does not start simulation.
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
FRANKA_ROOT = HERE.parent
TASK_ROOT = FRANKA_ROOT.parents[1]
sys.path.insert(0, str(TASK_ROOT.parents[1] / 'core/common/franka'))
from core.common.franka.collection_tools.frozen_case import load_case, runtime_paths
from franka_config import DEFAULT_PATH, load_task_bundle, save_task_bundle, apply_scene_config, native_camera_profile, apply_native_home, install_native_robot_factory, physics_dt
from icl001_reporting import json_default



def main():
    import yaml
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--gpu', default='auto', help='auto (default) or a physical GPU index')
    parser.add_argument('--layout', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--franka-config',type=Path,default=DEFAULT_PATH.with_name('nas_collection.yml'))
    parser.add_argument('--plan',type=Path,help='Frozen plan.json with layout hashes')
    parser.add_argument('--case',help='clean:000 or hard:000')
    args = parser.parse_args()
    REPO = runtime_paths()
    if args.layout is None and args.plan is None:
        args.plan = FRANKA_ROOT / 'configs/clean_sample.json'
        args.case = args.case or '0'
    plan_row = None
    if args.plan is not None:
        if args.case is None:
            parser.error('--plan requires --case')
        plan = json.loads(args.plan.read_text())
        if 'rows' in plan:
            case_id = int(args.case.split(':')[-1])
            plan, plan_row = load_case(args.plan, case_id, TASK_ROOT)
            if plan_row['split'] not in ('clean', 'hard'):
                parser.error('Use a frozen Clean or Hard case')
            args.layout = args.plan.resolve().parent / plan_row['layout']
        else:
            split, index = args.case.split(':')
            plan_row = next(row for row in plan['entries'] if row['split'] == split and row['episode_id'] == int(index))
            args.layout = Path(plan_row['layout'])
        if hashlib.sha256(args.layout.read_bytes()).hexdigest() != plan_row['layout_sha256']:
            raise ValueError('Frozen layout hash differs; regenerate the plan')

    source_layout = json.loads(args.layout.read_text())
    source_metadata = source_layout['icl001_layout']
    source_case = source_metadata['reference_source']['case']
    if (args.layout.parent / 'source_layout.json').is_file():
        source_metadata['exact_reference_file'] = str(args.layout.resolve().parent / 'source_layout.json')
    if globals().get('RESIDENT_APP') is not None:
        from reuse_policy import assert_missing
        assert_missing(source_case, refresh=not args.preflight)
    grasp_profile = yaml.safe_load((HERE / 'configs/motion.yml').read_text())
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    bundle=load_task_bundle(config_path=args.franka_config)
    common=bundle['common']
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
    scratch = out / 'tmp'
    scratch.mkdir()
    os.environ['TMPDIR'] = str(scratch)
    import tempfile
    tempfile.tempdir = str(scratch)
    os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')
    os.environ.setdefault('ROBODOJO_KIT_PORTABLE_ROOT', str(out / 'kit-runtime'))
    from shared_runtime.asset_paths import asset_root, official_object_paths
    root = asset_root(REPO)
    from icl001_scene import tabletop_layout, planner_table, validate_token_support
    from icl001_grasp import world_bbox
    from icl001_layout_policy import effective_layout,validate_layout
    layout=effective_layout(source_layout,common)
    visibility=validate_layout(layout,common)
    appearance=layout['icl001_layout'].get('appearance',{'table_style':'clean','light_color':'native','seed':0})
    seed=int(layout['icl001_layout'].get('seed',0))
    objects = {o['label']:o for section in ('Rigid','Geometry') for group in layout.get(section,{}).values() for o in group if o.get('label')}
    answer = {'selected_label':'target','missing_mat':'green_plate'}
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
    config['table']={'size':list(layout['Table']['scale']),'center':list(layout['Table']['default_pos'])}
    config['table_config_source']={'path':str(args.layout),'source':'shared Franka configuration'}
    config['task'] = {'id': 'ICL001', 'official_task': 'pick_place_object_twin', 'layout': str(args.layout), **answer}
    (out/'scene_config_used.yml').write_text(yaml.safe_dump(config, sort_keys=False))
    (out/'layout.json').write_text(json.dumps(layout, indent=2))
    report = {'task': 'ICL001', 'robot': 'franka', 'source_episode':source_case, 'accepted': False, 'robot_task_success': False,
              'status': 'preflight_passed', 'answer': answer, 'robot_count':2,
              'active_arm':side,'arm_bases':r['arms'],
              'table_configuration':{'size_m':layout['Table']['scale'], 'center_m':layout['Table']['default_pos'],
                  'object_support_checked':True, 'source':str(args.layout)},
              'physics_dt_s':physics_dt(common), 'fps':common['cameras']['fps'],
              'sim_seed':seed,'layout_visibility':visibility,'collection_plan':plan_row,'appearance_requested':appearance,
              'forbidden_regions_xy_m':None,
              'camera_types': {'head':head_profile.camera_type, 'wrist':wrist_profile.camera_type}, 'layout_sha256': hashlib.sha256(args.layout.read_bytes()).hexdigest(),
              'limitations': ['dual Franka scene; one arm places the red block in the green plate, the other holds home', 'wrist mount requires visual calibration',
                              'planner covers self and table; full scene/carried-object collision planning pending']}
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
        from icl001_gpu import select_gpu
        if globals().get('RESIDENT_APP') is not None:
            # Kit and the sole environment already own their GPU allocations.
            # Only require incremental headroom; never select another device.
            resident_gpu = int(os.environ['ICL001_GPU'])
            if args.gpu != 'auto' and int(args.gpu) != resident_gpu:
                raise RuntimeError('Requested GPU differs from the active resident')
            from resource_gate import episode_gate
            proof = episode_gate()
            if not proof['passed']:
                raise RuntimeError('Recoverable admission wait: '+json.dumps(proof))
            selection = select_gpu(resident_gpu, min_free_mib=1024)
            selection['mode'] = 'existing_resident_incremental_headroom'
            selection['resident_pid'] = os.getpid()
        else:
            selection = select_gpu(args.gpu)
        args.gpu = selection['index']
        report['gpu_selection'] = selection
        save()
        print('[ICL001 GPU SELECT] '+json.dumps(selection), flush=True)
        from icl001_launch import launch_app
        app = globals().get('RESIDENT_APP')
        if app is None: app = launch_app(REPO, args.gpu, out/'kit.log')
        from icl001_launch import configure_native_asset_paths
        report['native_asset_path_binding']=configure_native_asset_paths(root)
        save()
        import numpy as np
        from omegaconf import OmegaConf
        from shared_runtime.official_environment import load_official_config, reset_official_environment, register_camera_type, CameraProfile
        from shared_runtime.tiled_video_capture import RGBVideoRecorder
        from icl001_control import ICL001MetaControl, install_gripper_name_fix
        from icl001_task import PickPlaceBlock
        from shared_runtime.render_sync import configure_render_sync, render_sync_diagnostics
        cfg = configure_render_sync(load_official_config(REPO, 'pick_place_object_twin', 0, seed,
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
        print('[ICL001] initializing native pick/place with Franka', flush=True)
        install_native_robot_factory(common)
        env = globals().get('RESIDENT_ENV')
        if env is None:
            env = PickPlaceBlock(cfg, app)
            globals()['RESIDENT_ENV']=env
        report['resident_scene_reused']=bool(getattr(env,'_icl001_used',False))
        env._icl001_used=True
        import runpy
        install_resident_cameras = runpy.run_path(str(HERE/'resident_cameras.py'))['install']
        report['resident_camera_lifecycle'] = install_resident_cameras(env)
        install_gripper_name_fix(env.robot_manager)
        from icl001_exact_reference import verify_input,reset_with_initial_readback
        report['exact_source_validation']=verify_input(layout)
        report['native_reset_preparation']=runpy.run_path(str(HERE/'hardware_readback.py'))['prepare_native_reset'](env,common)
        source_table_color = None
        if source_case.startswith('clean/'):
            from source_appearance import clean_table_appearance
            appearance_file = args.layout.resolve().parent / 'randomization.json'
            report['source_effective_appearance'] = clean_table_appearance(
                source_case, plan_row.get('source_randomization_sha256') if plan_row else None,
                source_file=appearance_file if appearance_file.is_file() else None)
            source_table_color = report['source_effective_appearance']['color_rgb']
            (out / 'source_effective_appearance.json').write_text(
                json.dumps(report['source_effective_appearance'], indent=2) + '\n')
        report['exact_stage_validation']=reset_with_initial_readback(env,layout,out,
            lambda:reset_official_environment(env, {key:value for key,value in layout.items() if key!='icl001_layout'}, seed,table_color=source_table_color))
        apply_native_home(env,common,list(arm_sides))
        # Kit's fast importer caches directory contents from initial startup.
        # Load the task-local helper explicitly so live repairs are discoverable.
        import runpy
        ensure_stand = runpy.run_path(str(HERE/'resident_hardware.py'))['ensure_stand']
        report['head_camera_stand']=ensure_stand(env.scene_manager.stage,common)
        layout['icl001_layout']['head_stand_instance']=report['head_camera_stand']
        (out/'layout.json').write_text(json.dumps(layout,indent=2)+'\n')
        if layout['icl001_layout'].get('shared_clutter'):
            from icl001_shared_clutter import apply as apply_shared_clutter
            report['shared_clutter']=apply_shared_clutter(env.scene_manager.stage,layout,out)
        if appearance['table_style']!='clean':
            from shared_runtime.table_appearance import sample_table_appearance,apply_table_appearance
            table_appearance=sample_table_appearance(seed,{'styles':[appearance['table_style']]})
            report['table_appearance']=apply_table_appearance(env.scene_manager.stage,
                env.scene_manager._tables[0].prim_path,table_appearance,out)
        if appearance.get('light_color','native')!='native':
            from pxr import Gf,UsdLux
            light_records=[]
            for prim in env.scene_manager.stage.Traverse():
                if not prim.HasAPI(UsdLux.LightAPI):continue
                light=UsdLux.LightAPI(prim)
                if float(light.GetIntensityAttr().Get() or 0.)<=0:continue
                light.CreateColorAttr(Gf.Vec3f(*appearance['light_color_rgb']))
                actual=list(light.GetColorAttr().Get())
                if not np.allclose(actual,appearance['light_color_rgb']):raise RuntimeError('Light color readback differs')
                light_records.append({'path':str(prim.GetPath()),'color_rgb':actual,'intensity':float(light.GetIntensityAttr().Get())})
            if not light_records:raise RuntimeError('No native lights to tint')
            report['scene_lighting']={'color':appearance['light_color'],'stage_readback':light_records}
            if appearance['table_style']!='clean':report['hard_lighting']=report['scene_lighting']

        import scene_evidence,importlib
        importlib.reload(scene_evidence)
        from scene_evidence import apply_and_readback
        report['source_scene_readback']=apply_and_readback(env,layout,out,report.get('source_effective_appearance'))
        report['hardware_readback']=runpy.run_path(str(HERE/'hardware_readback.py'))['inspect'](env,common,out)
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
        grip = r['gripper_open_m']
        # The resident render products retain temporal history from the prior
        # episode. Flush it at the restored source state, without physics steps,
        # before opening any recorder. Otherwise the last cube can ghost in the
        # plate although the physical source readback is correct.
        preroll_tick=int(env.sim.sim.current_time_step_index)
        for _ in range(64):
            env.render()
        assert int(env.sim.sim.current_time_step_index)==preroll_tick
        report['resident_render_history_flush']={'render_only_frames':64,
            'physics_tick_before':preroll_tick,'physics_tick_after':int(env.sim.sim.current_time_step_index),
            'recorded_frames_removed':0,'camera_configuration_changed':False}
        fps = int(config['cameras']['fps'])
        from icl001_synchronization import capture_step
        recording_step=0
        from icl001_modalities import ICL001Modalities, VIDEO_FILES
        modalities = ICL001Modalities(out, env, robots, rm, common, fps=fps)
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
        from coherent_capture import capture_group
        report['camera_capture_strategy'] = 'one_explicit_render_five_views_same_physics_tick_v1'
        report['timeline_origin_sim_time_s']=float(env.sim.sim.current_time)
        report['timeline_origin_sim_step']=int(env.sim.sim.current_time_step_index)
        save()
        from icl001_motion import action_targets
        from icl001_grasp import world_bbox, grasp_center, release_tcp
        tcp_offset = float(grasp_profile['tcp_offset'])
        report['phases'] = []
        trace_path = out/'action_trace.jsonl'
        def execute(q, phase):
            pause=HERE.parent.parent/'runtime/resource_pause.json'
            if pause.exists():raise RuntimeError('Recoverable resource pressure: writers will close before resident pauses')
            nonlocal recording_step
            if not report['phases'] or report['phases'][-1] != phase:
                report['phases'].append(phase)
                report['current_phase'] = phase
                save()
                print('[ICL001 PHASE] '+phase, flush=True)
            info = {}
            for name,arm in robots.items():
                arm_target = q if name==side else home_by_side[name]
                finger_target = grip if name==side else r['gripper_open_m']
                info[rm.process_name(arm.arm_name)] = {'position':arm_target.tolist(),'velocity':[0.0]*7}
                info[rm.process_name(arm.gripper_name)] = {'position':[finger_target,finger_target],'velocity':[0.,0.]}

            env.step([ICL001MetaControl(info)])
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
            capture_group(env, [recorder, wrist_recorder, *front_recorders.values()])
            if int(env.sim.sim.current_time_step_index)!=absolute_step:raise RuntimeError('Camera capture advanced physics unexpectedly')
            state = rm.get_joint(robot)[0].copy()
            gripper_state = rm.get_end_effector_real_val(robot)[0].copy()
            entry = {'frame':len(trace), 'step':recording_step,'absolute_step':absolute_step,'timestamp_s':timestamp, 'phase':phase,
                     'state':state, 'action':q.copy(), 'gripper':grip, 'gripper_state':gripper_state}
            entry['both_arm_joint_positions'] = [rm.get_joint(robots[name])[0].tolist() for name in arm_sides]
            entry['both_gripper_positions'] = [rm.get_end_effector_real_val(robots[name])[0].tolist() for name in arm_sides]
            entry['object_poses_world'] = {label:np.concatenate(lm.get_instance_pose(inst_name=lm.get_instance_name(label=label,env_idx=0),env_idx=0)).tolist() for label in objects}
            entry['measured_hand_pose_world'] = np.asarray(rm.get_real_endpose(robot,is_relative=False)[0]).tolist()
            entry['both_arm_targets'] = [info[rm.process_name(robots[name].arm_name)]['position'] for name in arm_sides]
            trace.append(entry)
            with trace_path.open('a') as stream:
                stream.write(json.dumps(entry, default=json_default)+'\n')
            if phase in ('grasp','grasp_settle'):
                from icl001_vertical import rotation,pose_quality
                hand=np.asarray(rm.get_real_endpose(robot,is_relative=False)[0]);tcp=hand[:3]+rotation(hand[3:])[:,2]*tcp_offset
                metrics=pose_quality(tcp[None,:],hand[None,3:],grasp[:2],active_quaternion)
                report.setdefault('vertical_descent_actual',[]).append({'frame':entry['frame'],'tcp_world':tcp.tolist(),**metrics})
                if metrics['max_xy_error_m']>.003 or metrics['max_orientation_error_deg']>2.5:
                    save();raise RuntimeError('Measured grasp descent departed from vertical constraint: '+str(metrics))

        def current(): return rm.get_joint(robot)[0]
        active_quaternion = [0.,1.,0.,0.]
        def move(position, phase, preplanned=None):
            # panda_hand +Z points down; TCP follows the referenced Franka profile.
            goal = list(position) + active_quaternion
            goal[2] += tcp_offset
            planner_obj = rm.planner[robot.robot_name]
            path = preplanned if preplanned is not None else planner_obj.plan_path(current(), goal, robot.entity_origin_pose)
            report.setdefault('motion_plans', []).append({'phase':phase,'goal_hand_world':goal,
                'start_joint_pos':current().tolist(),'status':path['status'],'diagnostics':path.get('diagnostics')})
            save()
            if path['status'] != 'Success':
                raise RuntimeError('Planning failed at '+phase+'; see motion_plans in result.json')
            positions = np.asarray(path['position'])
            scale=float(grasp_profile.get('time_scale_by_phase',{}).get(phase,grasp_profile['time_scale']))
            sample_dt=env.dt*scale
            if phase=='grasp':
                max_speed=float(grasp_profile['vertical_descent_max_command_speed_mps'])
                if not 0 < max_speed <= .04:raise ValueError('Unvalidated grasp descent speed')
                sample_dt=max(sample_dt,float(grasp_profile['pregrasp_height'])/(max_speed*max(1,len(positions)-1)),path['vertical_validation']['max_z_step_m']/max_speed)
                report['vertical_descent_max_command_speed_mps']=max_speed
                report['vertical_descent_plan_validation']=path.get('vertical_validation')
            report.setdefault('motion_timing',[]).append({'phase':phase,'planner_samples':len(positions),'sample_dt_s':sample_dt,'trajectory_duration_s':max(0,len(positions)-1)*sample_dt,'settle_frames':3})
            for q in action_targets(positions, sample_dt, fps):
                execute(q, phase)
            for _ in range(3): execute(positions[-1], phase+'_settle')
            measured = rm.get_real_endpose(robot, is_relative=False)[0]
            for convergence_frame in range(25):
                error_m=float(np.linalg.norm(np.asarray(measured[:3])-goal[:3]))
                if error_m <= .010:break
                execute(positions[-1],phase+'_converge')
                measured=rm.get_real_endpose(robot,is_relative=False)[0]
            report.setdefault('measured_convergence',[]).append(dict(phase=phase,error_m=error_m,extra_frames=convergence_frame))
            if np.linalg.norm(np.asarray(measured[:3])-goal[:3]) > .015: raise RuntimeError('Tracking failed at '+phase)
        lm = env.scene_manager.layout_manager
        def pose(label):
            name = lm.get_instance_name(label=label, env_idx=0)
            return np.asarray(lm.get_instance_pose(inst_name=name, env_idx=0)[0])
        selected = answer['selected_label']
        def bounds(label):
            spec = objects[label]
            kind = 'Geometry' if label.startswith('mat') else 'Rigid'
            asset = official_object_paths(REPO, spec['category'], spec['category_idx'], object_type=kind)
            metadata = json.loads(asset['metadata'].read_text())
            vertices = metadata['geometry']['aligned_bbox']['vertices']
            inst = lm.get_instance_name(label=label, env_idx=0)
            pos, quat = lm.get_instance_pose(inst_name=inst, env_idx=0)
            return world_bbox(vertices, spec.get('scale',[1,1,1]), pos, quat)
        for _ in range(15): execute(home, 'start')
        # Recheck full footprints after physics settling; grasp-time occlusion is expected.
        import copy
        settled=copy.deepcopy(layout)
        for group in settled['Rigid'].values():
            for obj in group:
                inst=lm.get_instance_name(label=obj['label'],env_idx=0)
                pos,quat=lm.get_instance_pose(inst_name=inst,env_idx=0)
                obj['default_pos']=np.asarray(pos).tolist();obj['default_ori']=np.asarray(quat).tolist()
        (out/'settled_layout.json').write_text(json.dumps(settled,indent=2)+'\n')
        # Preserve actual physics poses even when a visibility gate rejects them.
        report['settled_layout_visibility']=validate_layout(settled,common,check_gap=False)
        initial = pose(selected).copy()
        distractor_initial={label:pose(label).copy() for label in objects if label.startswith('distractor_')}
        low, high = bounds(selected)
        mat_low, mat_high = bounds(answer['missing_mat'])
        destination = (mat_low+mat_high)/2
        table_z = float(layout['Table']['default_pos'][2]+layout['Table']['scale'][2]/2)
        # URDF hand-to-finger origin 0.0584 m plus the enclosing tip sphere.
        # Common TCP remains authoritative; collision geometry limits table descent.
        finger_envelope = .0584+max(sphere['center'][2]+sphere['radius']
            for link in ('panda_leftfinger','panda_rightfinger')
            for sphere in planner['robot_cfg']['kinematics']['collision_spheres'][link])
        report['finger_table_clearance_envelope_m'] = finger_envelope
        grasp = grasp_center(low, high, table_z, tcp_offset, max(grasp_profile['fingertip_offset'],finger_envelope),
                             grasp_profile['grasp_depth'], grasp_profile['table_clearance'])
        carry_z = max(grasp[2]+float(grasp_profile['lift_height']), mat_high[2]+.10)
        report['grasp_geometry'] = {'token_bounds':[low.tolist(),high.tolist()],
            'support_top_z_m':float(mat_high[2]), 'tcp_target':grasp.tolist(),
            'tcp_offset_m':tcp_offset,'table_z_m':table_z}
        save()
        from icl001_planning import plan_grasp_candidates
        approach = grasp+[0,0,float(grasp_profile['pregrasp_height'])]
        planner_obj = rm.planner[robot.robot_name]
        planner_obj.use_graph_planner = True
        report.update(current_phase='preplan_grasp', status='planning')
        report['planning_context'] = {'base_pose':robot.entity_origin_pose, 'start_joint_pos':current().tolist(),
            'tcp_offset_m':tcp_offset, 'table_top_z_m':table_z,
            'scene_model':planner_obj.scene_model}
        save()
        print('[ICL001 PHASE] preplan_grasp: testing approach and descent orientations', flush=True)
        retry_ordinal = int(os.environ.get('ICL001_GRASP_RETRY_ORDINAL','0'))
        if retry_ordinal < 0:raise ValueError('Invalid physical grasp retry ordinal')
        grasp_yaws = grasp_profile.get('grasp_yaw_degrees_by_case',{}).get(args.case,[0,90,180,-90])
        offset = retry_ordinal % len(grasp_yaws)
        grasp_yaws = grasp_yaws[offset:]+grasp_yaws[:offset]
        report['grasp_control_revision'] = 'fixed_xy_vertical_descent_faster_phases_v3'
        report['physical_grasp_retry'] = {'ordinal':retry_ordinal,'candidate_yaw_degrees':grasp_yaws}
        from icl001_vertical import plan_vertical_descent
        active_quaternion, grasp_paths, attempts = plan_grasp_candidates(
            lambda seed, goal: planner_obj.plan_path(seed, goal, robot.entity_origin_pose),
            current(), approach, grasp, tcp_offset,
            yaws=[float(np.deg2rad(v)) for v in grasp_yaws],
            descent_plan=lambda seed,goal:plan_vertical_descent(planner_obj,seed,goal,robot.entity_origin_pose,tcp_offset))
        report['grasp_plan_candidates'] = attempts
        save()
        if grasp_paths is None:
            raise RuntimeError('No feasible approach/descent orientation; see grasp_plan_candidates in result.json')
        report['selected_grasp_quaternion_wxyz'] = active_quaternion
        report['status'] = 'running'
        save()
        move(approach, 'approach', preplanned=grasp_paths[0])
        # Preserve the screened approach/descent IK branch after measured approach tracking passes.
        # A planned vertical path assumes the measured approach has converged.
        # Keep the target at full pregrasp height; never descend while laterally offset.
        from icl001_vertical import rotation, pose_quality
        aligned_frames=0
        alignment=[]
        for alignment_frame in range(61):
            hand=np.asarray(rm.get_real_endpose(robot,is_relative=False)[0])
            tcp=hand[:3]+rotation(hand[3:])[:,2]*tcp_offset
            quality=pose_quality(tcp[None,:],hand[None,3:],grasp[:2],active_quaternion)
            quality['height_error_m']=float(abs(tcp[2]-approach[2]))
            alignment.append(quality)
            aligned=quality['max_xy_error_m']<=.002 and quality['max_orientation_error_deg']<=1.0 and quality['height_error_m']<=.003
            aligned_frames=aligned_frames+1 if aligned else 0
            if aligned_frames>=3:break
            if alignment_frame==60:
                report['pregrasp_alignment']={'passed':False,'samples':alignment};save()
                raise RuntimeError('Measured pregrasp did not align before vertical descent: '+str(quality))
            execute(np.asarray(grasp_paths[0]['position'])[-1],'approach_align')
        report['pregrasp_alignment']={'passed':True,'revision':'measured_pregrasp_convergence_v1','samples':alignment}
        save()
        move(grasp, 'grasp',preplanned=grasp_paths[1])
        report['preclose_grasp_observation'] = {
            'target_pose_world':pose(selected).tolist(),
            'measured_hand_pose_world':np.asarray(rm.get_real_endpose(robot,is_relative=False)[0]).tolist(),
            'finger_positions_m':np.asarray(rm.get_end_effector_real_val(robot)[0]).tolist()}
        grip = r['gripper_close_m']
        for _ in range(20): execute(current(), 'close')
        finger_positions = np.asarray(rm.get_end_effector_real_val(robot)[0])
        report['closed_grasp_observation'] = {
            'target_pose_world':pose(selected).tolist(),
            'measured_hand_pose_world':np.asarray(rm.get_real_endpose(robot,is_relative=False)[0]).tolist(),
            'finger_positions_m':finger_positions.tolist(),
            'empty_closure':bool(np.max(np.abs(finger_positions)) < .002)}
        save()
        # This rejects an empty gripper; all original physical success thresholds remain below.
        if report['closed_grasp_observation']['empty_closure']:
            raise RuntimeError('Empty grasp: both fingers closed without holding the target')
        move([grasp[0],grasp[1],carry_z], 'lift')
        report['lift_m'] = float(pose(selected)[2]-initial[2])
        if report['lift_m'] < .04: raise RuntimeError('Target did not lift')
        carried_low, _ = bounds(selected)
        hand_position = rm.get_real_endpose(robot, is_relative=False)[0][:3]
        release = release_tcp(pose(selected), carried_low[2], hand_position, destination[:2],
                              mat_high[2], tcp_offset, grasp_profile['release_clearance'])
        report['release_tcp_target'] = release.tolist()
        save()
        move([release[0],release[1],carry_z], 'carry')
        # Keep the released cube bottom above the rim; gravity settles it into the plate.
        move(release, 'place')
        grip = r['gripper_open_m']
        for _ in range(20): execute(current(), 'release')
        move([release[0],release[1],carry_z], 'retreat')
        path = rm.planner[robot.robot_name].plan_joint(current(), home)
        if path['status'] != 'Success': raise RuntimeError('Home planning failed')
        # Home uses the same time resampling as Cartesian plans.
        positions = np.asarray(path['position'])
        for q in action_targets(positions, env.dt*float(grasp_profile.get('time_scale_by_phase',{}).get('home',grasp_profile['time_scale'])), fps):
            execute(q, 'home')
        for _ in range(45): execute(home, 'final_settle')
        report.update(status='checking_reward', current_phase='reward_check')
        report['video_motion'] = {name: {'frames': rec.frame_count, 'changed_frames':rec.changed_frame_count,
            'identical_frames':rec.identical_frame_count} for name,rec in [('head',recorder),('wrist',wrist_recorder),*front_recorders.items()]}
        save()
        print('[ICL001 PHASE] reward_check', flush=True)
        if recorder.changed_frame_count == 0:
            raise RuntimeError('Head video remained frozen during the rollout; see render_sync diagnostics')
        final = pose(selected)
        plate = pose('green_plate')
        target_low, target_high = bounds(selected)
        radial = float(np.linalg.norm(final[:2]-plate[:2]))
        home_error = float(np.max(np.abs(current()-home)))
        # Source oracle contract: lift >25mm, radial <85mm, released and stable.
        samples=[]
        for _ in range(15):
            execute(home, 'verify_stability')
            samples.append(pose(selected).copy())
        speed=float(np.linalg.norm(samples[-1]-samples[-2])*fps)
        drift=float(np.max(np.linalg.norm(np.asarray(samples)-samples[0],axis=1)))
        fingers=rm.get_end_effector_real_val(robot)[0]
        stable = speed < .08 and drift < .005
        contained = radial < .085 and target_low[2] >= table_z-.005 and target_high[2] < mat_high[2]+.10
        released = bool(np.min(fingers) > r['gripper_open_m']*.8)
        distractor_motion={label:float(np.linalg.norm(pose(label)-value)) for label,value in distractor_initial.items()}
        distractors_clear=all(np.linalg.norm(pose(label)[:2]-plate[:2])>.085 for label in distractor_initial)
        inactive_home_error=max(float(np.max(np.abs(rm.get_joint(robots[name])[0]-home_by_side[name]))) for name in arm_sides if name!=side)
        passed=bool(report['lift_m']>.025 and contained and stable and released and home_error<.03 and inactive_home_error<.03 and distractors_clear)
        report['evaluation']={'success':passed,'lift_m':report['lift_m'],'radial_error_m':radial,
            'distractors_outside_plate':bool(distractors_clear),'distractor_displacement_m':distractor_motion,'inactive_home_joint_max_error':inactive_home_error,
            'contained':bool(contained),'stable':bool(stable),'linear_speed_mps':speed,
            'settle_drift_m':drift,'released':released,'home_joint_max_error':home_error,
            'target_final_xyz_m':final.tolist(),'plate_xyz_m':plate.tolist()}
        report.update(status='completed',robot_task_success=passed,accepted=passed,frames=len(trace))
        save()
        print('[ICL001 RESULT] '+json.dumps(report['evaluation']),flush=True)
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
            print('[ICL001 CLEANUP] '+json.dumps(cleanup_errors), flush=True)
        if any(e['resource'] in ('head_video', 'wrist_video', 'parquet_modalities', *front_recorders) for e in cleanup_errors):
            report['status'] = 'failed_output_finalization'
        if trace and not cleanup_errors:
            try:
                from icl001_finalize import finalize
                report['video_alignment']=finalize(out,len(trace))
                save()
                from icl001_t32_json import align_episode
                align_episode(out)
                report=json.loads((out/'result.json').read_text())
                from validate_output import validate
                validation=validate(out)
                report['output_complete']=bool(validation['passed'])
                duration_limit = plan_row.get('max_video_duration_s') if plan_row else None
                report['duration_limit_s'] = duration_limit
                duration_ok = duration_limit is None or len(trace) / report['fps'] <= duration_limit + 1e-6
                report['accepted'] = bool(report['robot_task_success'] and validation['passed'] and duration_ok)
                if not duration_ok:
                    report.update(status='failed', error='Source duration limit exceeded')
            except Exception as exc:
                report.update(status='failed_output_finalization',accepted=False,output_complete=False,
                              finalization_error=repr(exc))
                save()
                raise
        elif cleanup_errors:
            report['accepted']=False
        report['independent_task_success'] = bool(report.get('accepted'))
        report['writers_closed'] = not cleanup_errors
        save()
        (out/'ICL001_episode_000.json').write_text(json.dumps(report, indent=2, default=json_default)+'\n')
        (out/'writers_closed.json').write_text(json.dumps({'frames':len(trace),'errors':cleanup_errors})+'\n')
        # Retain one environment and one SimulationContext across source layouts.
        # Native reset loads each saved layout; only episode writers are closed.
        if env is not None:
            globals()['RESIDENT_ENV']=env
            report['resident_pid']=os.getpid()
            report['active_scene_count']=1
            save()
        sys.stdout.flush()
        sys.stderr.flush()
        if app is not None and globals().get('RESIDENT_APP') is None:
            app.close(wait_for_replicator=False, skip_cleanup=True)
        if report.get('output_complete') is False:
            raise RuntimeError('ICL001 output finalization failed; see result.json')


if __name__ == '__main__':
    raise SystemExit(main())
