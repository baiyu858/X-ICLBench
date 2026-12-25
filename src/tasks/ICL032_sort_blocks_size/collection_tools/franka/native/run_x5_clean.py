"""Franka exact X5 clean layout replay with ascending size sorting. --preflight does not start simulation.
Dual Franka pilot; GPU validation required before dataset acceptance.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import traceback

HERE = Path(__file__).resolve().parent
from core.common.franka.collection_tools.frozen_case import runtime_paths
from franka_config import load_task_bundle, save_task_bundle, apply_scene_config, native_camera_profile, apply_native_home, install_native_robot_factory, physics_dt

REPO = runtime_paths()
from icl032_reporting import json_default



def main():
    import yaml
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--gpu', default='auto', help='auto (default) or a physical GPU index')
    parser.add_argument('--layout', type=Path, default=HERE/'configs/x5_clean_episode_000.json')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--direct-first', action='store_true', help='Screen both same-arm routes; defer blocked objects before tabletop handoff')
    parser.add_argument('--grasp-yaw-quarter-turns',type=int,default=None)
    parser.add_argument('--franka-config',type=Path,default=None)
    parser.add_argument('--plan',type=Path,help='Frozen plan.json with layout hashes')
    parser.add_argument('--case',help='clean:000 or hard:000')
    args = parser.parse_args()
    plan_row=None
    if args.plan:
        if not args.case:parser.error('--plan requires --case clean:000 or hard:000')
        plan=json.loads(args.plan.read_text())
        if 'rows' in plan:
            from core.common.franka.collection_tools.frozen_case import load_case
            plan,plan_row=load_case(args.plan,int(args.case.split(':')[-1]),HERE.parents[2])
        else:
            split,index=args.case.split(':')
            plan_row=next(row for row in plan['entries'] if row['split']==split and row['episode_id']==int(index))
        args.layout=Path(plan_row['layout'])
        if hashlib.sha256(args.layout.read_bytes()).hexdigest()!=plan_row['layout_sha256']:
            raise ValueError('Frozen layout hash differs; regenerate the plan')

    grasp_profile = yaml.safe_load((HERE/'configs/motion.yml').read_text())
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    bundle=load_task_bundle(config_path=args.franka_config)
    common=bundle['common']
    collection_profile=bundle['collection_profile']
    if collection_profile['resolution']!=[640,480] or collection_profile['schema']!='franka_shared_synchronized_v2':raise ValueError('Unsupported shared collection protocol')
    pass  # hardware values come from the central franka.yml
    pass  # hardware values come from the central franka.yml
    common['_collection_profile_applied']={'source':bundle['collection_profile_source'],'sha256':bundle['collection_profile_sha256']}
    if plan_row:
        from icl032_collection import verify_frozen
        verify_frozen(plan,bundle)
    if plan_row and common['_sha256']!=plan['franka_config_sha256']:
        raise ValueError('Shared Franka config changed; regenerate the layout plan or explicitly replay its snapshot')
    # Construct both profiles during preflight, before any GPU/Isaac startup.
    head_profile = native_camera_profile(common, 'head')
    wrist_profile = native_camera_profile(common, 'wrist')
    save_task_bundle(out,bundle)
    print('[FRANKA CONFIG] '+common['_source']+' sha256='+common['_sha256'],flush=True)
    r=common['robot'];side=r['single_arm']
    grasp_profile.update(tcp_offset=r['tcp_offset_m'],fingertip_offset=r['fingertip_offset_m'],gripper_open=r['gripper_open_m'],gripper_close=r['gripper_close_m'],wrist_camera=common['cameras']['wrist'])
    scratch = out/'tmp'; scratch.mkdir()
    os.environ['TMPDIR'] = str(scratch)
    import tempfile
    tempfile.tempdir = None
    os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')
    from shared_runtime.asset_paths import asset_root, official_object_paths
    root = asset_root(REPO)
    from icl032_scene import tabletop_layout, planner_table, validate_token_support
    from icl032_grasp import world_bbox
    from collection_pipeline.resource_paths import expand_config
    source_layout = expand_config(json.loads(args.layout.read_text()))
    from icl032_layout_policy import effective_layout,validate_layout
    source_layout.setdefault('icl032_layout',{})['coordinate_frame']='world';layout=effective_layout(source_layout,common)
    visibility=validate_layout(layout,common)
    appearance=layout['icl032_layout'].get('appearance',{'table_style':'clean','light_color':'native','seed':0})
    from x5_layout import verify_x5_layout
    x5_audit=verify_x5_layout(layout,out,args.layout)
    seed=int(layout['icl032_layout'].get('seed',0))
    objects = {o['label']:o for section in ('Rigid','Geometry') for group in layout.get(section,{}).values() for o in group if o.get('label')}
    answer = layout['sort_goal']
    order=answer['order_left_to_right']
    if len(order)!=5 or set(order)!=set(objects):raise ValueError('Sorting goal must contain all five blocks exactly once')
    import copy
    goal_layout=copy.deepcopy(layout)
    from icl032_layout_policy import set_position,object_bounds
    extents=[]
    for label in order:
        low,high=object_bounds(objects[label]);extents.append(float(max(high-low)))
        target=next(o for o in goal_layout['Rigid']['block'] if o['label']==label)
        set_position(target,answer['target_xy'][label])
    if not all(a<b for a,b in zip(extents[:-1],extents[1:])):raise ValueError('X5 goal must be strictly ascending by measured model size')
    goal_visibility=validate_layout(goal_layout,common)
    if not all(answer['target_xy'][a][0]<answer['target_xy'][b][0] for a,b in zip(order[:-1],order[1:])):raise ValueError('Target slots must increase along world X')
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
    dependencies={}
    for obj in objects.values():
        files=official_object_paths(REPO,obj['category'],obj['category_idx'])
        dependencies[obj['label']]={key:{'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()} for key,path in files.items()}
    (out/'task_asset_dependencies.json').write_text(json.dumps(dependencies,indent=2)+'\n')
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
    config['task'] = {'id': 'ICL032', 'official_task': 'sort_blocks_size', 'layout': str(args.layout), **answer}
    (out/'scene_config_used.yml').write_text(yaml.safe_dump(config, sort_keys=False))
    (out/'layout.json').write_text(json.dumps(layout, indent=2))
    report = {'task': 'ICL032', 'robot': 'franka', 'accepted': False, 'robot_task_success': False,
              'status': 'preflight_passed', 'answer': answer, 'robot_count':2,
              'active_arm':side,'arm_bases':r['arms'],
              'direct_first_requested':args.direct_first,
              'strategy_revision':'direct_first_complete_route_v1' if args.direct_first else 'fixed_tabletop_handoff',
              'table_configuration':{'size_m':layout['Table']['scale'], 'center_m':layout['Table']['default_pos'],
                  'object_support_checked':True, 'source':common['_source']},
              'physics_dt_s':physics_dt(common), 'fps':common['cameras']['fps'],'collection_profile_sha256':bundle['collection_profile_sha256'],'resources_sha256':bundle['resources_sha256'],
              'x5_layout_audit':x5_audit,'sim_seed':seed,'goal_visibility':goal_visibility,'layout_visibility':visibility,'collection_plan':plan_row,'appearance_requested':appearance,
              'forbidden_regions_xy_m':None,
              'camera_types': {'head':head_profile.camera_type, 'wrist':wrist_profile.camera_type}, 'layout_sha256': hashlib.sha256(args.layout.read_bytes()).hexdigest(),
              'limitations': ['Exact X5 clean initial poses and ascending goals; dual Franka with sequential tabletop handoff', 'wrist mount requires visual calibration',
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
        from icl032_gpu import select_gpu
        selection = select_gpu(args.gpu)
        args.gpu = selection['index']
        report['gpu_selection'] = selection
        save()
        print('[ICL032 GPU SELECT] '+json.dumps(selection), flush=True)
        from icl032_launch import launch_app
        app = launch_app(REPO, args.gpu, out/'kit.log')
        import numpy as np
        import h5py
        from omegaconf import OmegaConf
        from shared_runtime.official_environment import load_official_config, reset_official_environment, register_camera_type, CameraProfile
        from shared_runtime.tiled_video_capture import RGBVideoRecorder
        from icl032_control import ICL032MetaControl, install_gripper_name_fix
        from native_asset_paths import configure
        report['native_asset_paths']=configure(root)
        from icl032_task import SortBlocksSize
        from shared_runtime.render_sync import configure_render_sync, render_sync_diagnostics
        cfg = configure_render_sync(load_official_config(REPO, 'stack_blocks', 0, seed,
            camera_profile=head_profile, capture_depth=True))
        cfg.sim.dt=physics_dt(common)
        cfg.sim.render_interval = 1
        OmegaConf.update(cfg, 'sim.frequency_settings',
            {'/app/runLoops/main/rateLimitFrequency':common['cameras']['fps']}, force_add=True)
        arm_sides = ('left','right')
        cfg.robot.robots = OmegaConf.create([{'robot_type':'arm','robot_name':'franka','coupled':False,
            'default_root_pos':r['arms'][name]['base_pos'],
            'default_root_rot':r['arms'][name]['base_quat_wxyz'],
            'need_planner':name==side, 'grasp_perfect_direction':'top_down'} for name in arm_sides])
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
        cfg.scene.Geometry = OmegaConf.create({})
        cfg.scene.Table.scale = list(layout['Table']['scale'])
        cfg.scene.Table.default_pos = list(layout['Table']['default_pos'])

        (out/'native_config_used.yml').write_text(OmegaConf.to_yaml(cfg))
        print('[ICL032] initializing exact X5 ascending size sorting with Franka', flush=True)
        install_native_robot_factory(common)
        env = SortBlocksSize(cfg, app)
        env.sort_order=answer['order_left_to_right']
        install_gripper_name_fix(env.robot_manager)
        reset_official_environment(env, {key:value for key,value in layout.items() if key in ('Room','Ground','Background','Table','Rigid','Geometry','Light')}, seed,table_color=appearance['table_color_rgb'])
        apply_native_home(env,common,list(arm_sides))
        import isaaclab.sim as sim_utils
        from franka_config.icl010_head_stand import ensure_icl010_head_camera_stand
        report['camera_stand']=ensure_icl010_head_camera_stand(env.scene_manager.stage,common,sim_utils)
        if appearance.get('hard_source'):
            from hard_replay import apply_exact_hard
            report['hard_scene']=apply_exact_hard(env,appearance['hard_source'],out)
            report['table_appearance']=report['hard_scene']['applied_table']
        elif appearance['table_style']!='clean':
            from shared_runtime.table_appearance import sample_table_appearance,apply_table_appearance
            table_appearance=sample_table_appearance(seed,{'styles':[appearance['table_style']]})
            report['table_appearance']=apply_table_appearance(env.scene_manager.stage,
                env.scene_manager._tables[0].prim_path,table_appearance,out)
        from icl032_lighting import apply_shared_lighting
        if appearance.get('hard_source'):
            report['lighting']={'preset':appearance['light_color'],'source':'frozen_source_hard_scene','lights':report['hard_scene']['lighting']}
            (out/'lighting.json').write_text(json.dumps(report['lighting'],indent=2))
        else:
            report['lighting']=apply_shared_lighting(env.scene_manager.stage,collection_profile,appearance['light_color'],out)

        report['render_sync'] = render_sync_diagnostics(env)
        report['status'] = 'running'
        save()
        env.reward_manager.init_state()
        rm = env.robot_manager
        robots = dict(zip(arm_sides, rm.robot_list))
        # Each arm needs its own table geometry expressed in that arm's base frame.
        from env.planner_manager.curobo_planner import CuroboPlanner
        arm_planners={'left':rm.planner[robots['left'].robot_name]}
        right=robots['right']
        arm_planners['right']=CuroboPlanner(
            robot_origin_pose=[0.,0.,0.,1.,0.,0.,0.],
            active_joints_name=right.arm_joints_name,all_joints=right.arm_joints_name,
            dt=rm.dt,yml_path=str(planner_path),compute_device=rm.planner_device,
            table_height=float(layout['Table']['default_pos'][2]+layout['Table']['scale'][2]/2-right.entity_origin_pose[2]),
            scene_model=planner_table(layout,right.entity_origin_pose))
        report['arm_planner_scenes']={name:planner.scene_model for name,planner in arm_planners.items()}
        save()
        robot = robots[side]
        home_by_side = {name:rm.get_joint(arm)[0].copy() for name,arm in robots.items()}
        from motion_fast import PhaseGains
        phase_gains=PhaseGains(rm,robots,travel_gain=4.4,precision_gain=2.8)
        report['motion_speed_policy']={'travel_gain':4.4,'precision_gain':2.8,'travel_time_scale':grasp_profile['time_scale'],'precision_time_scale':grasp_profile['grasp_time_scale'],'native_fps_unchanged':fps if 'fps' in locals() else common['cameras']['fps']}
        report['robot_count'] = len(robots)
        report['active_arm'] = side
        report['arm_order'] = list(arm_sides)
        report['arm_bases'] = {name:r['arms'][name] for name in arm_sides}
        report['limitations'].append('planner covers active-arm self and table; inactive arm collision planning pending')
        save()
        home = rm.get_joint(robot)[0].copy()
        grip = r['gripper_open_m']
        fps = int(config['cameras']['fps'])
        from icl032_synchronization import capture_step
        recording_step=0
        from icl032_modalities import ICL032Modalities, VIDEO_FILES
        modalities = ICL032Modalities(out, env, robots, rm, common, fps=fps)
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
        modalities.arm_after_warmup()
        report['timeline_origin_sim_time_s']=float(env.sim.sim.current_time)
        report['timeline_origin_sim_step']=int(env.sim.sim.current_time_step_index)
        save()
        from icl032_motion import action_targets
        from icl032_grasp import world_bbox, grasp_center, release_tcp
        tcp_offset = float(grasp_profile['tcp_offset'])
        report['phases'] = []
        trace_path = out/'action_trace.jsonl'
        def execute(q, phase):
            nonlocal recording_step
            phase_gains.apply(side,phase)
            if not report['phases'] or report['phases'][-1] != phase:
                report['phases'].append(phase)
                report['current_phase'] = phase
                save()
                print('[ICL032 PHASE] '+phase, flush=True)
            info = {}
            for name,arm in robots.items():
                arm_target = q if name==side else home_by_side[name]
                finger_target = grip if name==side else r['gripper_open_m']
                info[rm.process_name(arm.arm_name)] = {'position':arm_target.tolist(),'velocity':[0.0]*7}
                info[rm.process_name(arm.gripper_name)] = {'position':[finger_target,finger_target],'velocity':[0.,0.]}

            env.step([ICL032MetaControl(info)])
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
            if not trace:
                import imageio.v2 as imageio
                for camera_name,rec in [('cam_head',recorder),('cam_'+side+'_wrist',wrist_recorder),*front_recorders.items()]:
                    imageio.imwrite(out/('initial_'+camera_name+'.png'),rec._previous_frame)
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
        def current(): return rm.get_joint(robot)[0]
        active_quaternion = [0.,1.,0.,0.]
        def move(position, phase, preplanned=None):
            # panda_hand +Z points down; TCP follows the referenced Franka profile.
            goal = list(position) + active_quaternion
            goal[2] += tcp_offset
            planner_obj = arm_planners[side]
            if phase=='grasp':
                from icl032_vertical import plan_vertical
                path=plan_vertical(planner_obj,current(),goal,robot.entity_origin_pose)
            else:
                path=preplanned if preplanned is not None else planner_obj.plan_path(current(),goal,robot.entity_origin_pose)
            report.setdefault('motion_plans', []).append({'phase':phase,'goal_hand_world':goal,
                'start_joint_pos':current().tolist(),'status':path['status'],'diagnostics':path.get('diagnostics')})
            save()
            if path['status'] != 'Success':
                if phase=='carry':
                    # Lower the payload only within measured clearance before retrying a far reach.
                    hand_now=np.asarray(rm.get_real_endpose(robot,is_relative=False)[0][:3])
                    payload_low,_=bounds(selected)
                    lower_by=min(.06,float(payload_low[2]-table_z-.06))
                    if lower_by>.01:
                        low_start=hand_now.copy();low_start[2]-=tcp_offset+lower_by
                        low_goal=np.asarray(position,dtype=float).copy();low_goal[2]-=lower_by
                        start_hand=list(low_start)+active_quaternion;start_hand[2]+=tcp_offset
                        goal_hand=list(low_goal)+active_quaternion;goal_hand[2]+=tcp_offset
                        descent_path=planner_obj.plan_path(current(),start_hand,robot.entity_origin_pose)
                        carry_path=None
                        if descent_path['status']=='Success':
                            carry_path=planner_obj.plan_path(np.asarray(descent_path['position'])[-1],goal_hand,robot.entity_origin_pose)
                        report.setdefault('carry_recovery',[]).append({'lower_by_m':lower_by,'minimum_payload_clearance_m':.06,'descent_status':descent_path['status'],'carry_status':None if carry_path is None else carry_path['status']})
                        save()
                        if carry_path is not None and carry_path['status']=='Success':
                            move(low_start,'carry_lower',preplanned=descent_path)
                            move(low_goal,'carry_recovery',preplanned=carry_path)
                            report['last_carry_recovery']={'block':selected,'tcp_z_m':float(low_goal[2])}
                            save()
                            return
                raise RuntimeError('Planning failed at '+phase+'; see motion_plans in result.json')
            positions = np.asarray(path['position'])
            segment_scale=float(grasp_profile.get('grasp_time_scale',.65)) if phase in ('grasp','place','approach') else float(grasp_profile['time_scale'])
            for q in action_targets(positions,env.dt*segment_scale,fps):
                execute(q,phase)
            for _ in range(int(grasp_profile.get('path_settle_frames',6))): execute(positions[-1], phase+'_settle')
            measured = rm.get_real_endpose(robot, is_relative=False)[0]
            from scipy.spatial.transform import Rotation
            position_limit=float(grasp_profile.get('pregrasp_position_tolerance_m',.0015)) if phase=='approach' else .002 if phase=='grasp' else .008
            rotation_limit=float(grasp_profile.get('pregrasp_rotation_tolerance_rad',.02))
            def rotation_error():return float((Rotation.from_quat(np.asarray(measured)[[4,5,6,3]])*Rotation.from_quat(np.asarray(goal)[[4,5,6,3]]).inv()).magnitude())
            extra_settle=0
            settle_limit=int(grasp_profile.get('pregrasp_max_settle_frames',60)) if phase in ['approach','grasp'] else int(grasp_profile.get('max_extra_settle_frames',24))
            while (np.linalg.norm(np.asarray(measured[:3])-goal[:3])>position_limit or (phase=='approach' and rotation_error()>rotation_limit)) and extra_settle<settle_limit:
                execute(positions[-1],phase+'_converge')
                extra_settle+=1
                measured=rm.get_real_endpose(robot,is_relative=False)[0]
            report['motion_plans'][-1].update(tracking_error_m=float(np.linalg.norm(np.asarray(measured[:3])-goal[:3])),extra_settle_frames=extra_settle)
            save()
            if phase=='approach' and (np.linalg.norm(np.asarray(measured[:3])-goal[:3])>position_limit or rotation_error()>rotation_limit):raise RuntimeError('Pregrasp centering failed')
            if np.linalg.norm(np.asarray(measured[:3])-goal[:3]) > .015: raise RuntimeError('Tracking failed at '+phase)
        lm = env.scene_manager.layout_manager
        def pose(label):
            name = lm.get_instance_name(label=label, env_idx=0)
            return np.asarray(lm.get_instance_pose(inst_name=name, env_idx=0)[0])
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
        report['settled_layout_visibility']=validate_layout(settled,common,check_gap=False)
        (out/'settled_layout.json').write_text(json.dumps(settled,indent=2)+'\n')
        table_z = float(layout['Table']['default_pos'][2]+layout['Table']['scale'][2]/2)
        # URDF hand-to-finger origin 0.0584 m plus the enclosing tip sphere.
        # Common TCP remains authoritative; collision geometry limits table descent.
        finger_envelope = .0584+max(sphere['center'][2]+sphere['radius']
            for link in ('panda_leftfinger','panda_rightfinger')
            for sphere in planner['robot_cfg']['kinematics']['collision_spheres'][link])
        report['finger_table_clearance_envelope_m'] = finger_envelope
        if args.direct_first:
            report['limitations'][0]='Exact X5 clean initial poses and ascending goals; direct arm choice and conditional measured tabletop transfer'
        report['sort_steps']=[]
        report['handoff_policy']={'type':'sequential_tabletop_handoff','handoff_xy_m':[0.,-.14],'right_arm_target_x_above_m':.15,'inactive_arm':'home; switch only after prior arm is measured at home'}
        if args.direct_first:
            report['handoff_policy']={'type':'complete_same_arm_route_first_then_other_pending_objects_then_tabletop_handoff',
                'handoff_xy_m':[0.,-.14], 'inactive_arm':'home; measured parking required before arm switch',
                'nominal_full_route_preflight':True}
        report['transfer_steps']=[]
        def park_active_arm():
            if float(np.max(np.abs(current()-home)))<.015:return
            park=arm_planners[side].plan_joint(current(),home)
            if park['status']!='Success':raise RuntimeError('Cannot park '+side+' before handoff')
            positions=np.asarray(park['position'])
            for q in action_targets(positions,env.dt*float(grasp_profile['time_scale']),fps):execute(q,'park_'+side)
            for _ in range(3):execute(home,'park_'+side+'_settle')
            for _ in range(27):
                if float(np.max(np.abs(current()-home)))<.025:break
                execute(home,'park_'+side+'_converge')
            error=float(np.max(np.abs(current()-home)))
            if error>=.03:raise RuntimeError('Arm not at home before handoff: '+side)
            report.setdefault('handoff_parking',[]).append({'arm':side,'joint_error_rad':error})
            save()
        from icl032_direct_first import plan_complete_route, defer_before_handoff
        pending=list(answer['order_left_to_right'])
        blocked_since_progress=set()
        def screen_leg(arm_side, label, target_xy, virtual_xy=None):
            active=robots[arm_side]
            initial=pose(label).copy()
            low,high=bounds(label)
            if virtual_xy is not None:
                shift=np.r_[np.asarray(virtual_xy)-initial[:2],0.]
                initial+=shift;low+=shift;high+=shift
            grasp=grasp_center(low,high,table_z,tcp_offset,
                max(grasp_profile['fingertip_offset'],finger_envelope),
                grasp_profile['grasp_depth'],grasp_profile['table_clearance'])
            carry_z=max(grasp[2]+float(grasp_profile['lift_height']),table_z+.10)
            release=release_tcp(initial,low[2],grasp+[0,0,tcp_offset],target_xy,
                table_z,tcp_offset,grasp_profile['release_clearance'])
            planner_obj=arm_planners[arm_side];planner_obj.use_graph_planner=True
            from icl032_vertical import plan_vertical
            def solve(seed,goal,phase):
                if phase=='grasp':return plan_vertical(planner_obj,seed,goal,active.entity_origin_pose)
                return planner_obj.plan_path(seed,goal,active.entity_origin_pose)
            yaws=([(args.grasp_yaw_quarter_turns+i)*np.pi/2 for i in range(4)]
                if args.grasp_yaw_quarter_turns is not None else None)
            return plan_complete_route(solve,rm.get_joint(active)[0],
                grasp+[0,0,float(grasp_profile['pregrasp_height'])],grasp,carry_z,
                release,tcp_offset,yaws=yaws,
                park=lambda seed:planner_obj.plan_joint(seed,home_by_side[arm_side]))
        while pending:
            selected=pending.pop(0)
            final_destination=answer['target_xy'][selected]
            legs=[('left',final_destination)]
            if final_destination[0]>.15:
                legs=[('left',[0.,-.14]),('right',final_destination)]
            if args.direct_first:
                initial=pose(selected)
                ordered_arms=sorted(arm_sides,key=lambda candidate: (
                    max(np.linalg.norm(initial[:2]-np.asarray(r['arms'][candidate]['base_pos'])[:2]),
                        np.linalg.norm(np.asarray(final_destination)-np.asarray(r['arms'][candidate]['base_pos'])[:2])),
                    candidate!=side))
                direct=None
                for candidate in ordered_arms:
                    quat,paths,trials=screen_leg(candidate,selected,final_destination)
                    report.setdefault('direct_route_search',[]).append(dict(block=selected,arm=candidate,
                        passed=paths is not None,attempts=trials))
                    save()
                    if paths is not None:
                        direct=candidate;break
                if direct is not None:
                    legs=[(direct,final_destination)]
                elif defer_before_handoff(selected,pending,blocked_since_progress):
                    report.setdefault('object_deferrals',[]).append(dict(block=selected,
                        reason='both complete same-arm routes failed before contact',pending=list(pending)))
                    save();continue
                else:
                    # This is a measured tabletop transfer, never a gripper attachment.
                    # Verify both nominal legs before physically touching the object.
                    legs=[('left',[0.,-.14]),('right',final_destination)]
                    for donor,receiver in [('left','right'),('right','left')]:
                        q1,p1,t1=screen_leg(donor,selected,[0.,-.14])
                        q2,p2,t2=screen_leg(receiver,selected,final_destination,virtual_xy=[0.,-.14])
                        report.setdefault('handoff_route_search',[]).append(dict(block=selected,
                            donor=donor,receiver=receiver,donor_passed=p1 is not None,
                            receiver_passed=p2 is not None,donor_attempts=t1,receiver_attempts=t2))
                        save()
                        if p1 is not None and p2 is not None:
                            legs=[(donor,[0.,-.14]),(receiver,final_destination)];break
                    else:raise RuntimeError('No complete single-arm or tabletop-transfer route after trying other pending objects')
                report.setdefault('execution_order',[]).append(selected)
                save()
            block_legs=[]
            for leg_index,(leg_side,leg_destination) in enumerate(legs):
                if side!=leg_side:
                    park_active_arm()
                    side=leg_side;robot=robots[side];home=home_by_side[side].copy()
                    grip=r['gripper_open_m']
                    report['active_arm']=side
                    save()
                step_result={'block':selected,'arm':side,'target_xy':leg_destination,'leg':leg_index}
                initial=pose(selected).copy()
                low,high=bounds(selected)
                mat_high=np.array([0.,0.,table_z])
                destination=np.array([*leg_destination,table_z])
                grasp = grasp_center(low, high, table_z, tcp_offset, max(grasp_profile['fingertip_offset'],finger_envelope),
                                     grasp_profile['grasp_depth'], grasp_profile['table_clearance'])
                carry_z = max(grasp[2]+float(grasp_profile['lift_height']), mat_high[2]+.10)
                report['grasp_geometry'] = {'token_bounds':[low.tolist(),high.tolist()],
                    'support_top_z_m':float(mat_high[2]), 'tcp_target':grasp.tolist(),
                    'tcp_offset_m':tcp_offset,'table_z_m':table_z}
                save()
                from icl032_planning import plan_grasp_candidates
                approach = grasp+[0,0,float(grasp_profile['pregrasp_height'])]
                planner_obj = arm_planners[side]
                planner_obj.use_graph_planner = True
                report.update(current_phase='preplan_grasp', status='planning')
                report['planning_context'] = {'base_pose':robot.entity_origin_pose, 'start_joint_pos':current().tolist(),
                    'tcp_offset_m':tcp_offset, 'table_top_z_m':table_z,
                    'scene_model':planner_obj.scene_model}
                save()
                print('[ICL032 PHASE] preplan_grasp: testing approach and descent orientations', flush=True)
                if args.direct_first:
                    # Recheck from the measured state after parking/switching; never
                    # execute a path solved from another arm's or an old joint state.
                    active_quaternion,complete_paths,attempts=screen_leg(side,selected,leg_destination)
                    grasp_paths=([complete_paths['approach'],complete_paths['grasp']]
                        if complete_paths is not None else None)
                else:
                    active_quaternion, grasp_paths, attempts = plan_grasp_candidates(
                        lambda seed, goal: planner_obj.plan_path(seed, goal, robot.entity_origin_pose),
                        current(), approach, grasp, tcp_offset,
                        yaws=([(args.grasp_yaw_quarter_turns+i)*np.pi/2 for i in range(4)] if args.grasp_yaw_quarter_turns is not None else (np.pi/2,0.,np.pi,-np.pi/2) if high[0]-low[0]>.07 and initial[0]<0 else None))
                report['grasp_plan_candidates'] = attempts
                save()
                if grasp_paths is None:
                    raise RuntimeError('No feasible approach/descent orientation; see grasp_plan_candidates in result.json')
                report['selected_grasp_quaternion_wxyz'] = active_quaternion
                report['status'] = 'running'
                save()
                move(approach, 'approach', preplanned=grasp_paths[0])
                # Replan descent from measured joints after approaching; cached path served the continuity precheck.
                for descent_z in np.linspace(approach[2],grasp[2],int(grasp_profile.get('descent_segments',4))+1)[1:]:
                    move([grasp[0],grasp[1],float(descent_z)],'grasp')
                grip = r['gripper_close_m']
                for _ in range(int(grasp_profile.get('grip_frames',10))): execute(current(), 'close')
                move([grasp[0],grasp[1],carry_z], 'lift')
                step_result['lift_m'] = float(pose(selected)[2]-initial[2])
                if step_result['lift_m'] < .04: raise RuntimeError('Target did not lift')
                carried_low, _ = bounds(selected)
                hand_position = rm.get_real_endpose(robot, is_relative=False)[0][:3]
                release = release_tcp(pose(selected), carried_low[2], hand_position, destination[:2],
                                      mat_high[2], tcp_offset, grasp_profile['release_clearance'])
                step_result['release_tcp_target'] = release.tolist()
                save()
                move([release[0],release[1],carry_z], 'carry')
                if report.get('last_carry_recovery',{}).get('block')==selected:
                    carry_z=report['last_carry_recovery']['tcp_z_m']
                # Lower to the measured support surface before releasing.
                move(release, 'place')
                grip = r['gripper_open_m']
                for _ in range(int(grasp_profile.get('grip_frames',10))): execute(current(), 'release')
                move([release[0],release[1],carry_z], 'retreat')
                for _ in range(int(grasp_profile.get('place_settle_frames',10))): execute(current(), 'place_settle')
                step_result['final_position']=pose(selected).tolist()
                low_after,_=bounds(selected)
                landing_error=float(np.linalg.norm(pose(selected)[:2]-leg_destination))
                if landing_error>=.02 or abs(float(low_after[2]-table_z))>=.008:
                    raise RuntimeError('Transfer landing verification failed before arm switch')
                block_legs.append(step_result)
                report['transfer_steps'].append(step_result)
                save()
            report['sort_steps'].append({'block':selected,'target_xy':final_destination,'lift_m':min(leg['lift_m'] for leg in block_legs),'legs':block_legs,'final_position':pose(selected).tolist()})
            blocked_since_progress.clear()
            save()
        path = arm_planners[side].plan_joint(current(), home)
        if path['status'] != 'Success': raise RuntimeError('Home planning failed')
        # Home uses the same time resampling as Cartesian plans.
        positions = np.asarray(path['position'])
        for q in action_targets(positions, env.dt*float(grasp_profile['time_scale']), fps):
            execute(q, 'home')
        for _ in range(25): execute(home, 'final_settle')
        report.update(status='checking_reward', current_phase='reward_check')
        report['video_motion'] = {name: {'frames': rec.frame_count, 'changed_frames':rec.changed_frame_count,
            'identical_frames':rec.identical_frame_count} for name,rec in [('head',recorder),('wrist',wrist_recorder),*front_recorders.items()]}
        save()
        print('[ICL032 PHASE] reward_check', flush=True)
        if recorder.changed_frame_count == 0:
            raise RuntimeError('Head video remained frozen during the rollout; see render_sync diagnostics')
        samples=[]
        for _ in range(30):
            execute(home, 'verify_stability')
            samples.append([pose(label).copy() for label in answer['order_left_to_right']])
        samples=np.asarray(samples)
        drift=float(np.max(np.linalg.norm(samples-samples[0],axis=2)))
        speed=float(np.max(np.linalg.norm(samples[-1]-samples[-2],axis=1))/(trace[-1]['timestamp_s']-trace[-2]['timestamp_s']))
        pairs=[]
        for label in answer['order_left_to_right']:
            low,high=bounds(label)
            xy=float(np.linalg.norm(pose(label)[:2]-answer['target_xy'][label]))
            gap=float(low[2]-table_z)
            pairs.append({'block':label,'xy_error_m':xy,'support_gap_m':gap,
                          'passed':bool(xy<.02 and abs(gap)<.008)})
        ordered=all(pose(a)[0]+.03<pose(b)[0] for a,b in zip(answer['order_left_to_right'][:-1],answer['order_left_to_right'][1:]))
        home_errors={name:float(np.max(np.abs(rm.get_joint(arm)[0]-home_by_side[name]))) for name,arm in robots.items()}
        released=all(float(np.min(rm.get_end_effector_real_val(arm)[0]))>r['gripper_open_m']*.8 for arm in robots.values())
        stable=drift<.005 and speed<.03
        passed=bool(ordered and all(p['passed'] for p in pairs) and stable and released and max(home_errors.values())<.03 and all(step['lift_m']>.04 for step in report['sort_steps']))
        report['evaluation']={'success':passed,'order_left_to_right':answer['order_left_to_right'],
            'pairs':pairs,'stable':bool(stable),'settle_drift_m':drift,'linear_speed_mps':speed,
            'released':bool(released),'home_joint_max_errors':home_errors,
            'final_positions':{label:pose(label).tolist() for label in answer['order_left_to_right']}}
        if appearance.get('hard_source'):
            from hard_replay import verify_exact_table_material
            report['table_material_validation']=verify_exact_table_material(env,appearance['hard_source'],out,checkpoint='final')
        report.update(status='completed',robot_task_success=passed,accepted=passed,frames=len(trace),recorded_video_duration_s=len(trace)/fps,under_60_seconds=len(trace)/fps<=60)
        save()
        print('[ICL032 RESULT] '+json.dumps(report['evaluation']),flush=True)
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
            print('[ICL032 CLEANUP] '+json.dumps(cleanup_errors), flush=True)
        if any(e['resource'] in ('head_video', 'wrist_video', 'parquet_modalities', *front_recorders) for e in cleanup_errors):
            report['status'] = 'failed_output_finalization'
        if trace and not cleanup_errors:
            try:
                from icl032_finalize import finalize
                report['video_alignment']=finalize(out,len(trace))
                save()
                from validate_output import validate
                validation=validate(out)
                from validate_storage_v2 import validate_storage
                storage_validation=validate_storage(out)
                report['storage_validation']=storage_validation
                report['output_complete']=bool(validation['passed'] and storage_validation['passed'])
                report['accepted']=bool(report['robot_task_success'] and validation['passed'] and storage_validation['passed'])
            except Exception as exc:
                report.update(status='failed_output_finalization',accepted=False,output_complete=False,
                              finalization_error=repr(exc))
                save()
        elif cleanup_errors:
            report['accepted']=False
        report['independent_task_success'] = bool(report.get('accepted'))
        report['writers_closed'] = not cleanup_errors and bool(report.get('output_complete'))
        (out/'writers_closed.json').write_text(json.dumps(
            dict(frames=report.get('frames',0),errors=cleanup_errors,
                 all_managed_writers_closed=not cleanup_errors))+'\n')
        save()
        (out/'ICL032_episode_000.json').write_text(json.dumps(report, indent=2, default=json_default)+'\n')
        # Kit fast shutdown may exit the interpreter; persist and verify outputs first.
        for name, resource in [('environment', env), ('application', app)]:
            if resource is not None:
                try:
                    if name == 'application':
                        resource.close(wait_for_replicator=False, skip_cleanup=True)
                    else:
                        resource.close()
                except Exception as exc:
                    cleanup_errors.append({'resource':name, 'error':repr(exc)})
        if cleanup_errors:
            report.update(cleanup_errors=cleanup_errors,accepted=False)
            save()
        if report.get('output_complete') is False:
            raise RuntimeError('ICL032 output finalization failed; see result.json')


if __name__ == '__main__':
    raise SystemExit(main())
