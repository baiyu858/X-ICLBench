"""Franka three-bowl nesting. --preflight does not start simulation.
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
FRANKA_ROOT = HERE.parents[1]
TASK_ROOT = FRANKA_ROOT.parents[1]
sys.path.insert(0, str(TASK_ROOT.parents[1] / 'core/common/franka'))
from core.common.franka.collection_tools.frozen_case import load_case, runtime_paths
from franka_config import load_task_bundle, save_task_bundle, apply_scene_config, native_camera_profile, apply_native_home, install_native_robot_factory, physics_dt
sys.path.insert(0,str(HERE))
from icl062_reporting import json_default
import icl062_tolerances as T



def main():
    import yaml
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--order',nargs=3,default=['bowl1','bowl0','bowl2'],help='Bottom to top; permutation of the three labels')
    parser.add_argument('--gpu', default='auto', help='auto (default) or a physical GPU index')
    parser.add_argument('--layout', type=Path, default=HERE/'configs/reference_layout.json')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--motion-config',type=Path,default=HERE/'motion.yml')
    parser.add_argument('--franka-config',type=Path,default=None)
    parser.add_argument('--plan',type=Path,help='Frozen plan.json with layout hashes')
    parser.add_argument('--case',help='clean:000 or hard:000')
    args = parser.parse_args()
    plan_row = None
    if args.plan:
        if not args.case:
            parser.error('--plan requires --case')
        plan = json.loads(args.plan.read_text())
        if 'rows' in plan:
            plan, plan_row = load_case(args.plan, int(args.case.removeprefix('hard:')), TASK_ROOT)
            if plan_row['split'] != 'hard':
                parser.error('This collector requires a frozen Hard case')
            args.layout = args.plan.resolve().parent / plan_row['layout']
            args.order = plan_row['order_bottom_to_top']
        else:
            split, index = args.case.split(':')
            plan_row = next(row for row in plan['entries'] if row['split'] == split and row['episode_id'] == int(index))
            args.layout = Path(plan_row['layout'])
        if hashlib.sha256(args.layout.read_bytes()).hexdigest() != plan_row['layout_sha256']:
            raise ValueError('Frozen layout hash differs; regenerate the plan')

    if plan_row:
        for filename,key in [('icl062_tolerances.py','threshold_policy_sha256'),
                             ('validate_physics.py','physics_validator_sha256')]:
            if hashlib.sha256((HERE/filename).read_bytes()).hexdigest()!=plan[key]:
                raise ValueError('Frozen threshold/validator hash differs: '+filename)
    motion_path=args.motion_config.resolve()
    grasp_profile = yaml.safe_load(motion_path.read_text())
    if float(grasp_profile['time_scale'])<=0:raise ValueError('time_scale must be positive')
    for key in ('minimum_tracking_settle_frames','grasp_hold_frames','release_hold_frames','stack_settle_frames','park_settle_frames','initial_hold_frames','final_settle_frames'):
        if key in grasp_profile and (not isinstance(grasp_profile[key],int) or grasp_profile[key]<1):raise ValueError('Invalid frame count: '+key)
    if plan_row and plan.get('motion_config_sha256')!=hashlib.sha256(motion_path.read_bytes()).hexdigest():
        raise ValueError('Frozen plan motion/protocol config changed; use a matching version')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    bundle=load_task_bundle(config_path=args.franka_config)
    common=bundle['common']
    REPO = runtime_paths()
    if plan_row and common['_sha256']!=plan['franka_config_sha256']:
        raise ValueError('Shared Franka config changed; regenerate the layout plan or explicitly replay its snapshot')
    # Construct both profiles during preflight, before any GPU/Isaac startup.
    head_profile = native_camera_profile(common, 'head')
    wrist_profile = native_camera_profile(common, 'wrist')
    save_task_bundle(out,bundle)
    import shutil
    source=out/'source';source.mkdir()
    for file in HERE.glob('*.py'):shutil.copy2(file,source/file.name)
    shutil.copy2(motion_path,source/'motion.yml')
    print('[FRANKA CONFIG] '+common['_source']+' sha256='+common['_sha256'],flush=True)
    r=common['robot'];side=r['single_arm']
    grasp_profile.update(tcp_offset=r['tcp_offset_m'],fingertip_offset=r['fingertip_offset_m'],gripper_open=r['gripper_open_m'],gripper_close=r['gripper_close_m'],wrist_camera=common['cameras']['wrist'])
    scratch = Path(os.environ['ICL062_RUNTIME_TMP']) if os.environ.get('ICL062_RUNTIME_TMP') else out/'tmp'; scratch.mkdir(parents=True, exist_ok=True)
    os.environ['TMPDIR'] = str(scratch)
    import tempfile
    tempfile.tempdir = None
    os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')
    os.environ.setdefault('ROBODOJO_KIT_PORTABLE_ROOT', str(out / 'kit-runtime'))
    from shared_runtime.asset_paths import asset_root, official_object_paths
    root = asset_root(REPO)
    from icl062_scene import tabletop_layout, planner_table, validate_token_support
    from icl062_grasp import world_bbox
    source_layout = json.loads(args.layout.read_text())
    if plan_row and 'reference_root' in plan_row:
        from icl062_hard_replay import resolve_frozen_reference
        resolve_frozen_reference(source_layout, plan_row)
    from icl062_layout_policy import effective_layout,validate_layout
    source_layout.setdefault('icl062_layout',{})['coordinate_frame']='world';layout=effective_layout(source_layout,common)
    visibility=validate_layout(layout,common)
    appearance=layout['icl062_layout'].get('appearance',{'table_style':'clean','light_color':'native','seed':0})
    seed=int(layout['icl062_layout'].get('seed',0))
    objects = {o['label']:o for section in ('Rigid','Geometry') for group in layout.get(section,{}).values() for o in group if o.get('label')}
    if set(args.order)!={'bowl1','bowl0','bowl2'}: raise ValueError('--order must contain each bowl once')
    answer = {'order_bottom_to_top':args.order}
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
            from icl062_layout_policy import vertices as asset_vertices
            vertices = asset_vertices(obj['category'],obj['category_idx'])
            support_bounds[obj['label']] = world_bbox(vertices, obj.get('scale',[1,1,1]), obj['default_pos'], obj['default_ori'])
    validate_token_support(layout, support_bounds)
    config = {}
    config=apply_scene_config(config,common)
    config['robots']={**r,'type':'dual_franka','base_pos':r['arms'][side]['base_pos'],
        'base_quat_wxyz':r['arms'][side]['base_quat_wxyz']}
    config.pop('objects', None)
    config['franka_grasp'] = grasp_profile
    config['task'] = {'id': 'ICL062', 'official_task': 'stack_bowls', 'layout': str(args.layout), **answer}
    (out/'scene_config_used.yml').write_text(yaml.safe_dump(config, sort_keys=False))
    (out/'layout.json').write_text(json.dumps(layout, indent=2))
    from icl062_assets import snapshot_dependencies
    snapshot_dependencies(out,layout,common,REPO)
    report = {'task': 'ICL062', 'robot': 'franka', 'accepted': False, 'robot_task_success': False,
              'status': 'preflight_passed', 'answer': answer, 'robot_count':2,
              'active_arm':side,'arm_bases':r['arms'],
              'table_configuration':{'size_m':layout['Table']['scale'], 'center_m':layout['Table']['default_pos'],
                  'object_support_checked':True, 'source':common['_source']},
              'recording_protocol':'t32_nearest_tick_250hz_v1','physics_dt_s':physics_dt(common), 'fps':common['cameras']['fps'],
              'sim_seed':seed,'layout_visibility':visibility,'collection_plan':plan_row,'appearance_requested':appearance,
              'forbidden_regions_xy_m':None,
              'camera_types': {'head':head_profile.camera_type, 'wrist':wrist_profile.camera_type}, 'layout_sha256': hashlib.sha256(args.layout.read_bytes()).hexdigest(),
              'limitations': ['dual Franka scene; nearest arm nests each bowl; left rim for left arm and right rim for right arm; other arm parked', 'wrist mount requires visual calibration',
                              'planner covers self and table; full scene/carried-object collision planning pending']}
    if source_layout.get('icl062_layout',{}).get('hard_reference'):
        from icl062_hard_replay import verify as verify_hard
        report['hard_reference']=verify_hard(layout)
        shutil.copy2(args.layout,out/'layout_input.json')
        if args.plan:shutil.copy2(args.plan,out/'collection_plan.json')
    if source_layout.get('icl062_layout', {}).get('layout_variant'):
        report['layout_variant'] = source_layout['icl062_layout']['layout_variant']
        report['original_x5_layout_exact'] = False
        shutil.copy2(args.layout, out/'layout_input.json')
        shutil.copy2(report['layout_variant']['original_layout'], out/'layout_original_x5.json')
        if args.plan:
            shutil.copy2(args.plan, out/'collection_plan.json')
    report['motion_profile']={'source':str(motion_path),'sha256':hashlib.sha256(motion_path.read_bytes()).hexdigest(),'time_scale':grasp_profile['time_scale']}
    report['threshold_policy'] = T.as_dict()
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
        from icl062_gpu import select_gpu
        selection = select_gpu(args.gpu)
        args.gpu = selection['index']
        report['gpu_selection'] = selection
        save()
        print('[ICL062 GPU SELECT] '+json.dumps(selection), flush=True)
        from icl062_launch import launch_app
        app = launch_app(REPO, args.gpu, out/'kit.log')
        import numpy as np
        import h5py
        from omegaconf import OmegaConf
        from shared_runtime.official_environment import load_official_config, reset_official_environment, register_camera_type, CameraProfile
        from shared_runtime.tiled_video_capture import RGBVideoRecorder
        from icl062_control import ICL062MetaControl, install_gripper_name_fix
        from native_asset_paths import configure
        report['native_asset_paths']=configure(root)
        from icl062_task import StackBowlsThree
        from shared_runtime.render_sync import configure_render_sync, render_sync_diagnostics
        cfg = configure_render_sync(load_official_config(REPO, 'stack_bowls', 0, seed,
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
        print('[ICL062] initializing bowl rim pinching and nesting with Franka', flush=True)
        install_native_robot_factory(common)
        from env.robot_manager.robot_manager import RobotManager
        from icl062_dual_planners import independent_planners
        with independent_planners(RobotManager,layout):
            env = StackBowlsThree(cfg, app)
        env.stack_order=answer['order_bottom_to_top']
        install_gripper_name_fix(env.robot_manager)
        native_layout={key:value for key,value in layout.items() if key in ('Rigid','Geometry','Light','Room','Ground','Background','Table')}
        from icl062_task import local_asset_loading
        with local_asset_loading({k:v['asset_override'] for k,v in objects.items() if 'asset_override' in v}) as loaded_assets:
            reset_official_environment(env, native_layout, seed)
        report['loaded_asset_overrides']=loaded_assets
        from icl062_camera_stand import spawn_stand
        report['camera_stand']=spawn_stand(env.scene_manager.stage,common)
        (out/'camera_stand_used.json').write_text(json.dumps(report['camera_stand'],indent=2))
        (out/'layout.json').write_text(json.dumps(layout,indent=2))
        from icl062_contacts import configure_contacts
        report['grasp_contacts']=configure_contacts(env,common,grasp_profile,out)
        apply_native_home(env,common,list(arm_sides))
        if layout['icl062_layout'].get('hard_reference'):
            from icl062_hard_replay import apply as replay_hard
            report['hard_replay']=replay_hard(env.scene_manager.stage,env.scene_manager._tables[0].prim_path,layout,out)
        else:
            if appearance['table_style']!='clean':
                from shared_runtime.table_appearance import sample_table_appearance,apply_table_appearance
                table_appearance=sample_table_appearance(seed,{'styles':[appearance['table_style']]})
                report['table_appearance']=apply_table_appearance(env.scene_manager.stage,
                    env.scene_manager._tables[0].prim_path,table_appearance,out)
            if appearance.get('light_color') not in (None,'native'):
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
                report['lighting']={'color':appearance['light_color'],'stage_readback':light_records}

            if layout['icl062_layout'].get('shared_clutter'):
                from icl062_shared_clutter import apply as apply_shared_clutter
                report['shared_clutter']=apply_shared_clutter(env.scene_manager.stage,layout,out)
        report['render_sync'] = render_sync_diagnostics(env)
        report['status'] = 'running'
        save()
        env.reward_manager.init_state()
        rm = env.robot_manager
        robots = dict(zip(arm_sides, rm.robot_list))
        robot = robots[side]
        if len({arm.robot_name for arm in robots.values()})!=2:raise RuntimeError('Dual arm planner identities collide')
        if rm.planner[robots['left'].robot_name] is rm.planner[robots['right'].robot_name]:raise RuntimeError('Shared planner instance for dual arms')
        report['planner_scene_models']={name:rm.planner[arm.robot_name].scene_model for name,arm in robots.items()}
        for name,arm in robots.items():
            if report['planner_scene_models'][name]!=planner_table(layout,arm.entity_origin_pose):raise RuntimeError('Planner base frame mismatch: '+name)
        report['planner_identity_check']={'passed':True,'ids':{name:arm.robot_name for name,arm in robots.items()}}
        report['arm_selection_policy']='nearest_base; left arm pinches left rim, right arm pinches right rim'
        home_by_side = {name:rm.get_joint(arm)[0].copy() for name,arm in robots.items()}
        report['robot_count'] = len(robots)
        report['active_arm'] = side
        report['arm_order'] = list(arm_sides)
        report['arm_bases'] = {name:r['arms'][name] for name in arm_sides}
        report['limitations'].append('planner covers active-arm self and table; inactive arm collision planning pending')
        save()
        home = rm.get_joint(robot)[0].copy()
        grip = r['gripper_open_m']
        fps = int(config['cameras']['fps'])
        from icl062_synchronization import capture_step
        recording_step=0
        from icl062_modalities import ICL062Modalities, VIDEO_FILES
        modalities = ICL062Modalities(out, env, robots, rm, common, fps=fps)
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
        from icl062_motion import action_targets
        from icl062_grasp import world_bbox, grasp_center, release_tcp
        tcp_offset = float(grasp_profile['tcp_offset'])
        report['phases'] = []
        from icl062_vertical_motion import PLAN_XY_M, PLAN_ANGLE_DEG, MEASURED_XY_M, MEASURED_ANGLE_DEG
        report['contact_motion_policy'] = {'version':T.VERSION,
            'phases':['grasp','lift','place','retreat'],
            'grasp_orientation':'top_down_only; no tilted fallback',
            'planned_xy_tolerance_m':PLAN_XY_M,'measured_xy_tolerance_m':MEASURED_XY_M,
            'planned_orientation_tolerance_deg':PLAN_ANGLE_DEG,
            'measured_orientation_tolerance_deg':MEASURED_ANGLE_DEG,
            'placement_center_offset_m':{'left':0.,'right':0.}}
        trace_path = out/'action_trace.jsonl'
        vertical_context = None
        def execute(q, phase):
            nonlocal recording_step
            new_phase=not report['phases'] or report['phases'][-1]!=phase
            if new_phase:
                report['phases'].append(phase)
                report['current_phase'] = phase
                save()
                print('[ICL062 PHASE] '+phase, flush=True)
            info = {}
            for name,arm in robots.items():
                arm_target = q if name==side else home_by_side[name]
                finger_target = grip if name==side else r['gripper_open_m']
                info[rm.process_name(arm.arm_name)] = {'position':arm_target.tolist(),'velocity':[0.0]*7}
                info[rm.process_name(arm.gripper_name)] = {'position':[finger_target,finger_target],'velocity':[0.,0.]}

            env.step([ICL062MetaControl(info)])
            target_step=capture_step(len(trace),env.dt,fps)
            while recording_step<target_step:
                env.sim_step(render=recording_step+1==target_step)
                recording_step+=1
            timestamp=recording_step*env.dt
            absolute_step=int(env.sim.sim.current_time_step_index)
            if absolute_step-report['timeline_origin_sim_step']!=recording_step:raise RuntimeError('Recorded step disagrees with simulator integer step')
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
            if int(env.sim.sim.current_time_step_index)!=absolute_step:raise RuntimeError('Camera capture advanced physics')
            if new_phase and grasp_profile.get('save_phase_previews',True):
                import imageio.v2 as imageio
                previews=out/'phase_previews';previews.mkdir(exist_ok=True)
                for camera,rec in [('head',recorder),*front_recorders.items()]:
                    if rec._previous_frame is not None:imageio.imwrite(previews/f'{len(trace):05d}_{phase}_{camera}.jpg',rec._previous_frame)
            state = rm.get_joint(robot)[0].copy()
            gripper_state = rm.get_end_effector_real_val(robot)[0].copy()
            entry = {'frame':len(trace), 'step':recording_step,'absolute_step':absolute_step,'timestamp_s':timestamp, 'phase':phase,
                     'state':state, 'action':q.copy(), 'gripper':grip, 'gripper_state':gripper_state, 'active_arm':side}
            entry['both_arm_joint_positions'] = [rm.get_joint(robots[name])[0].tolist() for name in arm_sides]
            entry['both_gripper_positions'] = [rm.get_end_effector_real_val(robots[name])[0].tolist() for name in arm_sides]
            entry['both_arm_targets'] = [info[rm.process_name(robots[name].arm_name)]['position'] for name in arm_sides]
            entry['objects']={}
            for label in answer['order_bottom_to_top']:
                obj_lm=env.scene_manager.layout_manager
                obj_pos,obj_quat=obj_lm.get_instance_pose(env_idx=0,label=label)
                entry['objects'][label]={'position_m':np.asarray(obj_pos).tolist(),'quaternion_wxyz':np.asarray(obj_quat).tolist()}
            trace.append(entry)
            with trace_path.open('a') as stream:
                stream.write(json.dumps(entry, default=json_default)+'\n')
            if vertical_context is not None:
                from icl062_vertical_motion import measured_guard
                hand=np.asarray(rm.get_real_endpose(robot,is_relative=False)[0])
                try:
                    check=measured_guard(hand,vertical_context['goal'])
                    reverse=max(0.,-vertical_context['direction']*(hand[2]-vertical_context['previous_z']))
                    vertical_context['previous_z']=float(hand[2])
                    vertical_context['z_reverse_total_m']+=reverse
                    vertical_context['max_xy_error_m']=max(vertical_context['max_xy_error_m'],check['max_xy_error_m'])
                    vertical_context['max_orientation_error_deg']=max(vertical_context['max_orientation_error_deg'],check['max_orientation_error_deg'])
                    if reverse>T.MEASURED_Z_REVERSE_STEP_M or vertical_context['z_reverse_total_m']>T.MEASURED_Z_REVERSE_TOTAL_M:
                        raise RuntimeError('Measured vertical motion reversed Z direction: '+str(dict(step_m=reverse,total_m=vertical_context['z_reverse_total_m'],step_limit_m=T.MEASURED_Z_REVERSE_STEP_M,total_limit_m=T.MEASURED_Z_REVERSE_TOTAL_M)))
                except Exception:
                    vertical_context['passed']=False
                    vertical_context['failed_frame']=len(trace)-1
                    vertical_context['measured_hand_world']=hand.tolist()
                    save()
                    raise
        def current(): return rm.get_joint(robot)[0]
        active_quaternion = [0.,1.,0.,0.]
        def move(position, phase, preplanned=None):
            nonlocal vertical_context
            # panda_hand +Z points down; TCP follows the referenced Franka profile.
            from scipy.spatial.transform import Rotation
            tool_rotation=Rotation.from_quat(np.asarray(active_quaternion)[[1,2,3,0]])
            goal=(np.asarray(position)-tool_rotation.apply([0,0,tcp_offset])).tolist()+list(active_quaternion)
            planner_obj = rm.planner[robot.robot_name]
            strict=phase in ('grasp','lift','place','retreat')
            from icl062_vertical_motion import plan_vertical, HandKinematics, path_metrics, anchor_vertical_departure
            requested_goal=list(goal)
            if strict:
                # Verify the FK coordinate convention against actual simulator pose.
                actual=np.asarray(rm.get_real_endpose(robot,is_relative=False)[0])
                predicted=HandKinematics(planner_obj).poses([current()],robot.entity_origin_pose)[0]
                fk_check=path_metrics([predicted],actual)
                if fk_check['endpoint_error_m']>.002 or fk_check['max_orientation_error_deg']>1.:
                    raise RuntimeError('Vertical FK/readback convention mismatch: '+str(fk_check))
                goal=anchor_vertical_departure(goal,actual,phase).tolist()
            planning=lambda: (plan_vertical(planner_obj,current(),goal,robot.entity_origin_pose) if strict
                               else planner_obj.plan_path(current(),goal,robot.entity_origin_pose))
            path = preplanned if preplanned is not None else planning()
            if preplanned is None:
                for retry in range(2):
                    if path['status']=='Success':break
                    path=planning()
            report.setdefault('motion_plans', []).append({'phase':phase,'goal_hand_world':goal,
                'requested_goal_hand_world':requested_goal,
                'vertical_reference':'measured_departure' if phase in ('lift','retreat') else 'nominal_target',
                'start_joint_pos':current().tolist(),'status':path['status'],'diagnostics':path.get('diagnostics'),
                'strict_world_z':strict,'vertical_validation':path.get('vertical_validation')})
            save()
            if path['status'] != 'Success':
                raise RuntimeError('Planning failed at '+phase+'; see motion_plans in result.json')
            positions = np.asarray(path['position'])
            if strict:
                vertical_context=dict(phase=phase,arm=side,goal=goal,
                    direction=float(np.sign(goal[2]-actual[2])),previous_z=float(actual[2]),
                    z_reverse_total_m=0.,max_xy_error_m=0.,max_orientation_error_deg=0.,passed=True)
                report.setdefault('measured_vertical_checks',[]).append(vertical_context)
            for q in action_targets(positions, env.dt*float(grasp_profile['time_scale']), fps):
                execute(q, phase)
            # Wait for measured convergence, not a fixed ten-frame delay.
            tracking=[];consecutive=0
            limits=T.tracking_limits(phase)
            position_tolerance=limits['position_m']
            for _ in range(max(10,int(T.SETTLE_TIMEOUT_S*fps))):
                execute(positions[-1], phase+'_settle')
                measured=np.asarray(rm.get_real_endpose(robot,is_relative=False)[0])
                error=float(np.linalg.norm(measured[:3]-np.asarray(goal[:3])))
                joint_error=float(np.max(np.abs(current()-positions[-1])))
                angle_error=path_metrics([measured],goal)['max_orientation_error_deg']
                tracking.append({'position_error_m':error,'joint_error_rad':joint_error,
                                 'orientation_error_deg':angle_error,
                                 'measured_hand_world':measured.tolist()})
                consecutive=consecutive+1 if T.tracking_passed(phase,error,joint_error,angle_error) else 0
                if len(tracking)>=int(grasp_profile.get('minimum_tracking_settle_frames',10)) and consecutive>=T.CONSECUTIVE_SAMPLES:break
            report.setdefault('tracking_checks',[]).append({'phase':phase,'goal':goal,
                'position_tolerance_m':position_tolerance,'limits':limits,'required_consecutive':T.CONSECUTIVE_SAMPLES,
                'samples':tracking,'passed':consecutive>=T.CONSECUTIVE_SAMPLES})
            save()
            if consecutive<T.CONSECUTIVE_SAMPLES:raise RuntimeError(f'Tracking failed at {phase}: {error:.6f}m; joint error {joint_error:.6f}rad; angle {angle_error:.3f}deg; limits {limits}')
            vertical_context=None
            return positions[-1].copy()
        lm = env.scene_manager.layout_manager
        def pose(label):
            name = lm.get_instance_name(label=label, env_idx=0)
            return np.asarray(lm.get_instance_pose(inst_name=name, env_idx=0)[0])
        def bounds(label):
            spec = objects[label]
            kind = 'Geometry' if label.startswith('mat') else 'Rigid'
            asset = official_object_paths(REPO, spec['category'], spec['category_idx'], object_type=kind)
            from icl062_layout_policy import vertices as asset_vertices
            vertices = asset_vertices(spec['category'],spec['category_idx'])
            inst = lm.get_instance_name(label=label, env_idx=0)
            pos, quat = lm.get_instance_pose(inst_name=inst, env_idx=0)
            return world_bbox(vertices, spec.get('scale',[1,1,1]), pos, quat)
        for _ in range(int(grasp_profile.get('initial_hold_frames',15))): execute(home, 'start')
        # Recheck full footprints after physics settling; grasp-time occlusion is expected.
        import copy
        settled=copy.deepcopy(layout)
        for group in settled['Rigid'].values():
            for obj in group:
                inst=lm.get_instance_name(label=obj['label'],env_idx=0)
                pos,quat=lm.get_instance_pose(inst_name=inst,env_idx=0)
                obj['default_pos']=np.asarray(pos).tolist();obj['default_ori']=np.asarray(quat).tolist()
        report['settled_layout_visibility']=validate_layout(settled,common,check_gap=False,check_provenance=False)
        (out/'settled_layout.json').write_text(json.dumps(settled,indent=2)+'\n')
        table_z = float(layout['Table']['default_pos'][2]+layout['Table']['scale'][2]/2)
        # URDF hand-to-finger origin 0.0584 m plus the enclosing tip sphere.
        # Common TCP remains authoritative; collision geometry limits table descent.
        finger_envelope = .0584+max(sphere['center'][2]+sphere['radius']
            for link in ('panda_leftfinger','panda_rightfinger')
            for sphere in planner['robot_cfg']['kinematics']['collision_spheres'][link])
        report['finger_table_clearance_envelope_m'] = finger_envelope
        report['stack_steps']=[]
        for selected, support in zip(answer['order_bottom_to_top'][1:],answer['order_bottom_to_top'][:-1]):
            from icl062_arm_policy import choose_arm_and_rim
            side,radial=choose_arm_and_rim(pose(selected),r['arms'])
            robot=robots[side]
            home=home_by_side[side]
            grip=r['gripper_open_m']
            report['active_arm']=side
            step_result={'bowl':selected,'support':support,'arm':side,'rim_side':side,'radial_world':radial.tolist()}
            save()
            initial=pose(selected).copy()
            low,high=bounds(selected)
            mat_low,mat_high=bounds(support)
            destination=(mat_low+mat_high)/2
            grasp=pose(selected)+grasp_profile['rim_radius_m']*radial+[0,0,grasp_profile['rim_height_m']]
            carry_z = max(grasp[2]+float(grasp_profile['lift_height']), mat_high[2]+.10)
            report['grasp_geometry'] = {'token_bounds':[low.tolist(),high.tolist()],
                'support_top_z_m':float(mat_high[2]), 'tcp_target':grasp.tolist(),
                'tcp_offset_m':tcp_offset,'table_z_m':table_z}
            save()
            from icl062_planning_safe import plan_grasp_candidates
            from icl062_vertical_motion import plan_vertical
            approach = grasp+[0,0,float(grasp_profile['pregrasp_height'])]
            planner_obj = rm.planner[robot.robot_name]
            planner_obj.use_graph_planner = True
            report.update(current_phase='preplan_grasp', status='planning')
            report['planning_context'] = {'base_pose':robot.entity_origin_pose, 'start_joint_pos':current().tolist(),
                'tcp_offset_m':tcp_offset, 'table_top_z_m':table_z,
                'scene_model':planner_obj.scene_model}
            save()
            print('[ICL062 PHASE] preplan_grasp: testing approach and descent orientations', flush=True)
            from scipy.spatial.transform import Rotation
            theta=np.deg2rad(grasp_profile['rim_normal_tilt_deg'])
            normal=np.cos(theta)*radial+np.array([0.,0.,np.sin(theta)])
            forward=np.sin(theta)*radial+np.array([0.,0.,-np.cos(theta)])
            tangent=np.cross(normal,forward)
            rotations=[]
            # Tilt only along the rim tangent; keep the selected arm's own-side pinch point.
            radial_tangent=np.cross(normal,forward)
            if abs(float(grasp_profile['rim_normal_tilt_deg']))>1e-9:
                raise RuntimeError('Strict vertical grasp forbids a tilted rim profile')
            for beta in (0.,):
                angled_forward=np.cos(np.deg2rad(beta))*forward+np.sin(np.deg2rad(beta))*radial_tangent
                angled_tangent=np.cross(normal,angled_forward)
                for sign in (1,-1):rotations.append(np.column_stack([sign*angled_tangent,sign*normal,angled_forward]))
            import xml.etree.ElementTree as ET
            urdf=ET.parse(root/'Robots/franka/panda.urdf').getroot()
            limits={j.attrib['name']:[float(j.find('limit').attrib[k]) for k in ('lower','upper')]
                    for j in urdf.findall('joint') if j.find('limit') is not None and 'lower' in j.find('limit').attrib}
            joint_limits=[limits[name] for name in r['arm_joint_names']]
            quaternions=[Rotation.from_matrix(rot).as_quat()[[3,0,1,2]].tolist() for rot in rotations]
            active_quaternion, grasp_paths, attempts = plan_grasp_candidates(
                lambda seed, goal: planner_obj.plan_path(seed, goal, robot.entity_origin_pose),
                current(), approach, grasp, tcp_offset, quaternions=quaternions,
                lift=[grasp[0],grasp[1],carry_z],joint_limits=joint_limits,
                vertical_plan=lambda seed,goal: plan_vertical(
                    planner_obj,seed,goal,robot.entity_origin_pose))
            report['grasp_plan_candidates'] = attempts
            save()
            if grasp_paths is None:
                raise RuntimeError('No feasible approach/descent orientation; see grasp_plan_candidates in result.json')
            report['selected_grasp_quaternion_wxyz'] = active_quaternion
            report['status'] = 'running'
            save()
            move(approach, 'approach', preplanned=grasp_paths[0])
            # Replan descent from measured joints after approaching; cached path served the continuity precheck.
            grasp_hold_q=move(grasp, 'grasp')
            grip = r['gripper_close_m']
            # Hold one planned target; feeding back current() each tick accumulates gravity sag.
            for _ in range(int(grasp_profile.get('grasp_hold_frames',20))): execute(grasp_hold_q, 'close')
            move([grasp[0],grasp[1],carry_z], 'lift')
            step_result['lift_m'] = float(pose(selected)[2]-initial[2])
            report.setdefault('grasp_lift_checks',[]).append(step_result.copy());save()
            if step_result['lift_m'] < T.MIN_LIFT_M: raise RuntimeError('Target did not lift')
            # Recover the actual rigid grasp transform, then keep the bowl upright.
            inst=lm.get_instance_name(label=selected,env_idx=0)
            object_pos,object_quat=lm.get_instance_pose(inst_name=inst,env_idx=0)
            hand=np.asarray(rm.get_real_endpose(robot,is_relative=False)[0])
            hand_rotation=Rotation.from_quat(hand[[4,5,6,3]])
            bowl_rotation=Rotation.from_quat(np.asarray(object_quat)[[1,2,3,0]])
            payload_local=hand_rotation.inv().apply(np.asarray(object_pos)-hand[:3])
            payload_rotation=hand_rotation.inv()*bowl_rotation
            yaw=bowl_rotation.as_euler('xyz')[2]
            desired_rotation=Rotation.from_euler('z',yaw)*payload_rotation.inv()
            active_quaternion=desired_rotation.as_quat()[[3,0,1,2]].tolist()
            def object_tcp(center):
                return np.asarray(center)-desired_rotation.apply(payload_local)+desired_rotation.apply([0,0,tcp_offset])
            high=max(float(object_pos[2]),float(pose(support)[2])+.13)
            move(object_tcp([object_pos[0],object_pos[1],high]),'upright_bowl')
            # Use measured hand-to-object translation after the correction settles.
            hand=np.asarray(rm.get_real_endpose(robot,is_relative=False)[0])
            payload_local=desired_rotation.inv().apply(pose(selected)-hand[:3])
            destination=pose(support)+[0,0,grasp_profile['nest_release_pitch_m']]
            release=object_tcp(destination)
            step_result['release_tcp_target']=release.tolist()
            step_result['payload_local_m']=payload_local.tolist()
            save()
            move(object_tcp([destination[0],destination[1],high]),'carry')
            if pose(selected)[2]<table_z+T.PREPLACE_MIN_HEIGHT_M:raise RuntimeError('Bowl slipped before placement')
            release_hold_q=move(release,'place')
            grip = r['gripper_open_m']
            for _ in range(int(grasp_profile.get('release_hold_frames',20))): execute(release_hold_q, 'release')
            move(release+[0,0,.12], 'retreat')
            for _ in range(int(grasp_profile.get('stack_settle_frames',20))): execute(current(), 'stack_settle')
            step_result['final_position']=pose(selected).tolist()
            report['stack_steps'].append(step_result)
            save()
            # Park this arm before switching to the other arm.
            parked_path=rm.planner[robot.robot_name].plan_joint(current(),home)
            if parked_path['status']!='Success':raise RuntimeError('Cannot park '+side+' after nesting')
            for q in action_targets(np.asarray(parked_path['position']),env.dt*float(grasp_profile['time_scale']),fps):
                execute(q,'park_'+side)
            for _ in range(int(grasp_profile.get('park_settle_frames',30))):execute(home,'park_'+side+'_settle')
            park_error=float(np.max(np.abs(current()-home)))
            if park_error>T.HOME_JOINT_RAD:raise RuntimeError('Arm did not return home before switching: '+side)
        path = ({'status':'Success','position':np.asarray([home])} if float(np.max(np.abs(current()-home)))<.01
                else rm.planner[robot.robot_name].plan_joint(current(), home))
        if path['status'] != 'Success': raise RuntimeError('Home planning failed')
        # Home uses the same time resampling as Cartesian plans.
        positions = np.asarray(path['position'])
        for q in action_targets(positions, env.dt*float(grasp_profile['time_scale']), fps):
            execute(q, 'home')
        for _ in range(int(grasp_profile.get('final_settle_frames',25))): execute(home, 'final_settle')
        report.update(status='checking_reward', current_phase='reward_check')
        report['video_motion'] = {name: {'frames': rec.frame_count, 'changed_frames':rec.changed_frame_count,
            'identical_frames':rec.identical_frame_count} for name,rec in [('head',recorder),('wrist',wrist_recorder),*front_recorders.items()]}
        save()
        print('[ICL062 PHASE] reward_check', flush=True)
        if recorder.changed_frame_count == 0:
            raise RuntimeError('Head video remained frozen during the rollout; see render_sync diagnostics')
        samples=[]
        for _ in range(fps+1):
            execute(home, 'verify_stability')
            samples.append([pose(label).copy() for label in answer['order_bottom_to_top']])
        samples=np.asarray(samples)
        drift=float(np.max(np.linalg.norm(samples-samples[0],axis=2)))
        sample_dt=trace[-1]['timestamp_s']-trace[-2]['timestamp_s']
        speed=float(np.max(np.linalg.norm(samples[-1]-samples[-2],axis=1))/sample_dt)
        pairs=[]
        for lower,upper in zip(answer['order_bottom_to_top'][:-1],answer['order_bottom_to_top'][1:]):
            lo,hi=bounds(lower);ulo,uhi=bounds(upper)
            xy=float(np.linalg.norm(pose(lower)[:2]-pose(upper)[:2]))
            gap=float(pose(upper)[2]-pose(lower)[2])
            pairs.append({'lower':lower,'upper':upper,'xy_error_m':xy,'nesting_pitch_m':gap,
                          'passed':bool(T.nesting_pair_passed(xy,gap))})
        home_errors={name:float(np.max(np.abs(rm.get_joint(arm)[0]-home_by_side[name]))) for name,arm in robots.items()}
        released=all(float(np.min(rm.get_end_effector_real_val(arm)[0]))>r['gripper_open_m']*T.GRIPPER_OPEN_FRACTION for arm in robots.values())
        from scipy.spatial.transform import Rotation
        upright=all(Rotation.from_quat(np.asarray(lm.get_instance_pose(inst_name=lm.get_instance_name(label=label,env_idx=0),env_idx=0)[1])[[1,2,3,0]]).as_matrix()[2,2]>np.cos(np.deg2rad(T.UPRIGHT_DEG)) for label in answer['order_bottom_to_top'])
        bottom_low,_=bounds(answer['order_bottom_to_top'][0])
        supported=abs(bottom_low[2]-table_z)<=T.SUPPORT_ERROR_M
        stable=drift<=T.DRIFT_M and speed<=T.LINEAR_SPEED_MPS
        contact_checks=report.get('measured_vertical_checks',[])
        strict_vertical_passed=len(contact_checks)==8 and all(c['passed'] for c in contact_checks)
        passed=bool(strict_vertical_passed and all(p['passed'] for p in pairs) and upright and supported and stable and released and max(home_errors.values())<=T.HOME_JOINT_RAD and all(step['lift_m']>=T.MIN_LIFT_M for step in report['stack_steps']))
        report['evaluation']={'success':passed,'order_bottom_to_top':answer['order_bottom_to_top'],
            'upright':bool(upright),'supported':bool(supported),'pairs':pairs,'stable':bool(stable),'settle_drift_m':drift,'linear_speed_mps':speed,
            'released':bool(released),'strict_vertical_motion':bool(strict_vertical_passed),'home_joint_max_errors':home_errors,
            'final_positions':{label:pose(label).tolist() for label in answer['order_bottom_to_top']}}
        report.update(status='completed',robot_task_success=passed,accepted=passed,frames=len(trace))
        save()
        print('[ICL062 RESULT] '+json.dumps(report['evaluation']),flush=True)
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
            print('[ICL062 CLEANUP] '+json.dumps(cleanup_errors), flush=True)
        if any(e['resource'] in ('head_video', 'wrist_video', 'parquet_modalities', *front_recorders) for e in cleanup_errors):
            report['status'] = 'failed_output_finalization'
        if trace and not cleanup_errors:
            try:
                from icl062_finalize import finalize
                report['video_alignment']=finalize(out,len(trace))
                save()
                from validate_output import validate
                from validate_storage_v2 import validate_storage
                report['storage_validation']=validate_storage(out)
                validation=validate(out)
                report['output_complete']=bool(validation['passed'])
                report['accepted']=bool(report['robot_task_success'] and validation['passed'])
            except Exception as exc:
                report.update(status='failed_output_finalization',accepted=False,output_complete=False,
                              finalization_error=repr(exc))
                save()
                raise
        elif cleanup_errors:
            report['accepted']=False
        save()
        if trace and not cleanup_errors:
            from franka_config.t32_json import align_episode,validate_json
            align_episode(out)
            report=json.loads(result_path.read_text())
            report['public_json_validation']=validate_json(out)
            save()
        (out/'ICL062_episode_000.json').write_text(json.dumps(report, indent=2, default=json_default)+'\n')
        report['writers_closed']=not cleanup_errors
        report['independent_task_success']=bool(report.get('accepted'))
        save()
        (out/'writers_closed.json').write_text(json.dumps({
            'frames':len(trace),'errors':cleanup_errors,
            'all_managed_writers_closed':not cleanup_errors,
        })+'\n')
        sys.stdout.flush()
        sys.stderr.flush()
        if app is not None:
            app.close(wait_for_replicator=False, skip_cleanup=True)
        if report.get('output_complete') is False:
            raise RuntimeError('ICL062 output finalization failed; see result.json')


if __name__ == '__main__':
    raise SystemExit(main())
