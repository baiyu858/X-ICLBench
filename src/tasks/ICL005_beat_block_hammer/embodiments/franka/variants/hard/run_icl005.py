"""Franka hammer working-face strike. --preflight does not start simulation.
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
REPO = Path('/autodl-fs/data/ouziyi/workspace/RoboDojo')
SHARED = Path('/autodl-fs/data/ouziyi/workspace/robodojo')
sys.path.insert(0,'/autodl-fs/data/kangning')
from franka_config import load_task_bundle, save_task_bundle, apply_scene_config, native_camera_profile, apply_native_home, install_native_robot_factory, physics_dt
sys.path[:0] = [str(HERE), str(SHARED), str(REPO)]
from icl005_reporting import json_default



def main():
    if globals().get('RESIDENT_APP') is not None:
        # Prior scenes are closed before returning. Release Python cycles and
        # unused allocator blocks before building the next scene in the same Kit.
        import gc,torch
        from icl005_resident_cleanup import memory_snapshot
        memory_snapshot('before_scene_gc')
        gc.collect()
        if torch.cuda.is_initialized():torch.cuda.empty_cache()
        for _ in range(3):RESIDENT_APP.update()
        memory_snapshot('after_scene_gc')
    import yaml
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--gpu', default='auto', help='auto (default) or a physical GPU index')
    parser.add_argument('--layout', type=Path, default=HERE/'configs/demo_centered.json')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--preflight', action='store_true')
    parser.add_argument('--preview-only',action='store_true',help='Render home scene without manipulation')
    parser.add_argument('--franka-config',type=Path,default=None)
    parser.add_argument('--plan',type=Path,help='Frozen plan.json with layout hashes')
    parser.add_argument('--case',help='clean:000 or hard:000')
    args = parser.parse_args()
    plan_row=None
    if args.plan:
        if not args.case:parser.error('--plan requires --case clean:000 or hard:000')
        split,index=args.case.split(':')
        plan=json.loads(args.plan.read_text())
        plan_row=next(row for row in plan['entries'] if row['split']==split and row['episode_id']==int(index))
        args.layout=Path(plan_row['layout'])
        if hashlib.sha256(args.layout.read_bytes()).hexdigest()!=plan_row['layout_sha256']:
            raise ValueError('Frozen layout hash differs; regenerate the plan')

    grasp_profile = yaml.safe_load((HERE/'configs/motion.yml').read_text())
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    # Freeze code BEFORE this attempt so later diagnosed fixes cannot make its
    # published source archive disagree with the code actually executed.
    import tarfile
    with tarfile.open(out/'source_code.tar.gz','w:gz') as archive:
        for source_file in sorted(HERE.glob('*.py')):
            archive.add(source_file,arcname='code/'+source_file.name)
        archive.add(HERE/'configs/motion.yml',arcname='code/configs/motion.yml')
    revision_files=('run_icl005.py','icl005_manipulation.py','icl005_franka_planning.py','icl005_attached_planning.py')
    (out/'task_code_revision.json').write_text(json.dumps({'revision':'distance_dual_collision_vertical_v3_20261114',
        'code_sha256':{name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in revision_files}},indent=2)+'\n')
    bundle=load_task_bundle(config_path=args.franka_config)
    common=bundle['common']
    pass  # hardware values come from the central franka.yml
    common['_task_physics_override']={'source':bundle['collection_profile'].get('_source',str(HERE.parent/'franka_config/collection_profile.yml')),'dt_s':common['physics']['dt_s'],'reason':'User requested T32/ICL032 250 Hz synchronization; shared input unchanged'}
    from icl005_assets import prepare_assets
    prepare_assets(REPO)
    if plan_row and common['_sha256']!=plan['franka_config_sha256']:
        raise ValueError('Shared Franka config changed; regenerate the layout plan or explicitly replay its snapshot')
    # Construct both profiles during preflight, before any GPU/Isaac startup.
    head_profile = native_camera_profile(common, 'head')
    wrist_profile = native_camera_profile(common, 'wrist')
    print('[FRANKA CONFIG] '+common['_source']+' sha256='+common['_sha256'],flush=True)
    r=common['robot'];side=r['single_arm']
    grasp_profile.update(tcp_offset=r['tcp_offset_m'],fingertip_offset=r['fingertip_offset_m'],gripper_open=r['gripper_open_m'],gripper_close=r['gripper_close_m'],wrist_camera=common['cameras']['wrist'])
    scratch = out/'tmp'; scratch.mkdir()
    os.environ['TMPDIR'] = str(scratch)
    import tempfile
    tempfile.tempdir = None
    os.environ['SETUPTOOLS_SCM_PRETEND_VERSION'] = '0.0.0'
    from shared_runtime.asset_paths import asset_root, official_object_paths
    root = asset_root(REPO)
    from icl005_scene import tabletop_layout, planner_table, validate_token_support
    from icl005_grasp import world_bbox
    source_layout = json.loads(args.layout.read_text())
    import copy
    common['_task_table_override']={'source_episode':source_layout['icl005_layout']['source_episode'],
        'reason':'Explicit user requirement: preserve this exact X5 source tabletop',
        'shared_default':copy.deepcopy(common['table']),'source_Table':copy.deepcopy(source_layout['Table'])}
    common['table']={'size_m':list(source_layout['Table']['scale']),'center_m':list(source_layout['Table']['default_pos'])}
    save_task_bundle(out,bundle)
    from icl005_layout_policy import effective_layout,validate_layout
    source_layout.setdefault('icl005_layout',{}).update(coordinate_frame='world');layout=effective_layout(source_layout,common)
    from icl005_config_audit import static_audit
    static_audit(out,common,layout)
    visibility=validate_layout(layout,common)
    appearance=layout['icl005_layout'].get('appearance',{'table_style':'clean','light_color':'native','seed':0})
    if appearance['light_color']!='native':
        appearance['light_color_rgb']=bundle['collection_profile']['lighting']['colors'][appearance['light_color']]
    seed=int(layout['icl005_layout'].get('seed',0))
    objects = {o['label']:o for section in ('Rigid','Geometry') for group in layout.get(section,{}).values() for o in group if o.get('label')}
    answer = {'tool':'hammer','target':'block','working_face':'calibrated +X head end'}
    planner_source = root/'Robots/franka/curobo_tmp.yml'
    planner_text = planner_source.read_text().replace('${ASSETS_PATH}/Assets/Robots/franka', str(root/'Robots/franka'))
    planner = yaml.safe_load(planner_text)
    planner['robot_cfg']['kinematics']['asset_root_path'] = str(root/'Robots/franka')
    planner['robot_cfg']['kinematics']['self_collision_buffer'].update(grasp_profile.get('planner_self_collision_buffer_m',{}))
    planner['robot_cfg']['kinematics']['extra_collision_spheres']['attached_object'] = 128
    planner_path = out/'franka_curobo.yml'
    planner_path.write_text(yaml.safe_dump(planner, sort_keys=False))
    for name in ('Franka.usd', 'panda.urdf', 'robot_config.yml'):
        if not (root/'Robots/franka'/name).is_file():
            raise FileNotFoundError(name)
    for section in ('Rigid', 'Geometry'):
        for group in layout.get(section, {}).values():
            for obj in group:
                official_object_paths(REPO, obj['category'], obj['category_idx'], object_type=section)
    from icl005_franka_planning import Panda, select_strategy, inactive_arm_scene, straight_path, vertical_path_metrics, vertical_postures
    panda = Panda(root/'Robots/franka/panda.urdf', r['arms'], planner['robot_cfg']['kinematics'])
    strategy = select_strategy(panda, objects, r,
        float(layout['Table']['default_pos'][2]+layout['Table']['scale'][2]/2),approach_height=layout['icl005_layout'].get('motion_overrides',{}).get('approach_height_m',.12))
    side = strategy['side']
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
    config['task'] = {'id': 'ICL005', 'official_task': 'beat_block_hammer', 'layout': str(args.layout), **answer}
    (out/'scene_config_used.yml').write_text(yaml.safe_dump(config, sort_keys=False))
    (out/'layout.json').write_text(json.dumps(layout, indent=2))
    report = {'task': 'ICL005', 'robot': 'franka', 'accepted': False, 'robot_task_success': False,
              'status': 'preflight_passed', 'answer': answer, 'robot_count':2,
              'active_arm':side,'arm_bases':r['arms'],
              'motion_repair_revision':'distance_dual_collision_vertical_v3_20261114',
              'task_strategy':strategy,
              'table_configuration':{'size_m':layout['Table']['scale'], 'center_m':layout['Table']['default_pos'],
                  'object_support_checked':True, 'source':str(HERE.parent/'source/x5'/layout['icl005_layout']['source_episode']/'official_layout.json')},
              'physics_dt_s':physics_dt(common), 'fps':common['cameras']['fps'],
              'sim_seed':seed,'layout_visibility':visibility,'collection_plan':plan_row,'appearance_requested':appearance,
              'forbidden_regions_xy_m':None,
              'camera_types': {'head':head_profile.camera_type, 'wrist':wrist_profile.camera_type}, 'layout_sha256': hashlib.sha256(args.layout.read_bytes()).hexdigest(),
              'limitations': ['dual Franka scene; active arm grasps and strikes; other arm holds home', 'wrist mount requires visual calibration',
                              'other-arm and carried-hammer collision geometry uses sphere approximations']}
    from icl005_camera_stand import stand_spec
    report['camera_stand_requested']=stand_spec(common)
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
        from icl005_gpu import select_gpu
        if globals().get('RESIDENT_APP') is not None:
            # The live Kit already owns its GPU allocation. Check incremental
            # scene headroom through the shared reservation, not startup memory.
            from resource_episode import gate
            proof=gate(renew=False)
            if not proof['passed']:raise RuntimeError('Resident incremental resource admission pending: '+json.dumps(proof))
            reservation=json.loads((HERE.parent/'reports/resource_reservation.json').read_text())
            assert reservation['status']=='active' and any(p['pid']==os.getpid() and str(p['start_ticks'])==Path('/proc/self/stat').read_text().split()[21] for p in reservation['processes'])
            selection=dict(index=reservation['gpu_index'],mode='resident_reserved',resource_gate=proof)
        else:
            selection = select_gpu(args.gpu)
        args.gpu = selection['index']
        report['gpu_selection'] = selection
        save()
        print('[ICL005 GPU SELECT] '+json.dumps(selection), flush=True)
        from icl005_launch import launch_app
        app = RESIDENT_APP if globals().get('RESIDENT_APP') is not None else launch_app(REPO, args.gpu, out/'kit.log')
        import numpy as np
        import h5py
        from omegaconf import OmegaConf
        from shared_runtime.official_environment import load_official_config, reset_official_environment, register_camera_type, CameraProfile
        from shared_runtime.tiled_video_capture import RGBVideoRecorder
        from icl005_control import ICL005MetaControl, install_gripper_name_fix
        from native_asset_paths import configure
        report['native_asset_paths']=configure(root)
        from icl005_task import BeatBlockHammer
        from icl005_contact import install_contact_reporting, ContactAudit
        install_contact_reporting()
        from shared_runtime.render_sync import configure_render_sync, render_sync_diagnostics
        cfg = configure_render_sync(load_official_config(REPO, 'sort_nesting_dolls_by_size', 0, seed,
            camera_profile=head_profile, capture_depth=True))
        cfg.sim.dt=physics_dt(common)
        cfg.sim.render_interval = round(1/(physics_dt(common)*common['cameras']['fps']))
        OmegaConf.update(cfg, 'sim.frequency_settings',
            {'/app/runLoops/main/rateLimitFrequency':common['cameras']['fps']}, force_add=True)
        arm_sides = ('left','right')
        cfg.robot.robots = OmegaConf.create([{'robot_type':'arm','robot_name':'franka','coupled':False,
            'default_root_pos':r['arms'][name]['base_pos'],
            'default_root_rot':r['arms'][name]['base_quat_wxyz'],
            'need_planner':name==side, 'grasp_perfect_direction':'top_down'} for name in arm_sides])
        cfg.robot.planner_override_path = str(planner_path)
        cfg.robot.support_surface_z_m=float(layout['Table']['default_pos'][2]+layout['Table']['scale'][2]/2)
        cfg.robot.planner_scene_model = OmegaConf.create(inactive_arm_scene(panda, side, planner_table(layout,
            config['robots']['base_pos']+config['robots']['base_quat_wxyz'])))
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
        cfg.scene.Table.default_ori = list(layout['Table']['default_ori'])

        (out/'native_config_used.yml').write_text(OmegaConf.to_yaml(cfg))
        print('[ICL005] initializing hammer task with Franka', flush=True)
        install_native_robot_factory(common)
        env = BeatBlockHammer(cfg, app)
        import carb.settings
        carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
        install_gripper_name_fix(env.robot_manager)
        native_layout={k:v for k,v in layout.items() if k in ('Rigid','Geometry','Light','Room','Ground','Background','Table')}
        reset_official_environment(env, native_layout, seed)
        hard_appearance=layout.get('icl005_layout',{}).get('appearance',{})
        dome=hard_appearance.get('dome_light')
        if dome:
            from pxr import Gf,Sdf,UsdLux
            bg=env.scene_manager.stage.GetPrimAtPath('/World/background')
            if bg.IsValid():bg.SetActive(False)
            light=UsdLux.DomeLight.Define(env.scene_manager.stage,dome['prim_path'])
            light.CreateIntensityAttr().Set(float(dome['actual_intensity']))
            light.CreateExposureAttr().Set(float(dome['actual_exposure_ev']))
            light.CreateColorAttr().Set(Gf.Vec3f(*dome['actual_color_rgb']))
            light.CreateEnableColorTemperatureAttr().Set(bool(dome['actual_enable_color_temperature']))
            texture=light.CreateTextureFileAttr()
            texture.Set(Sdf.AssetPath(dome['texture']))
            report['hard_lighting']={'path':dome['prim_path'],'texture':dome['texture'],
                'color_rgb':list(dome['actual_color_rgb']),'intensity':float(dome['actual_intensity']),
                'exposure_ev':float(dome['actual_exposure_ev']),'background_disabled':not bg.IsValid() or not bg.IsActive()}
        from icl005_camera_stand import spawn_stand
        import isaaclab.sim as sim_utils
        report['camera_stand']=spawn_stand(env.scene_manager.stage,sim_utils,common)
        (out/'layout.json').write_text(json.dumps(layout,indent=2))
        apply_native_home(env,common,list(arm_sides))
        if layout.get('icl005_layout',{}).get('shared_clutter'):
            from icl005_shared_clutter import apply as apply_clutter
            report['shared_clutter']=apply_clutter(env.scene_manager.stage,layout,out)
        carb.settings.get_settings().set_bool('/physics/disableContactProcessing',False)
        if appearance['table_style']!='clean':
            from shared_runtime.table_appearance import sample_table_appearance,apply_table_appearance
            table_appearance=hard_appearance.get('table_appearance') or sample_table_appearance(seed,{'styles':[appearance['table_style']]})
            report['table_appearance']=apply_table_appearance(env.scene_manager.stage,
                env.scene_manager._tables[0].prim_path,table_appearance,out,texture_path=hard_appearance.get('table_texture_path'))
            from pxr import Gf,UsdLux
            if not dome:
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
                report['hard_lighting']={'color':appearance['light_color'],'stage_readback':light_records}

        report['render_sync'] = render_sync_diagnostics(env)
        if dome:
            from icl005_lighting_audit import snapshot
            lighting_readback=snapshot(env,out)
            actual_lights={v['path']:v for v in lighting_readback['lights']}
            a=actual_lights[dome['prim_path']]
            if not (a['type']=='DomeLight' and a['active'] and np.allclose(a['color_rgb'],dome['actual_color_rgb']) and abs(a['intensity']-dome['actual_intensity'])<.001 and abs(a['exposure']-dome['actual_exposure_ev'])<.001 and a['enable_color_temperature']==dome['actual_enable_color_temperature']):raise ValueError('Source dome light readback differs')
            if hashlib.sha256(Path(dome['texture']).read_bytes()).hexdigest()!=dome['texture_sha256']:raise ValueError('Source HDR checksum differs')
            for expected in dome['preserved_native_lights']:
                a=actual_lights[expected['prim_path']]
                if not (a['type']==expected['type'] and a['active'] and np.allclose(a['color_rgb'],expected['color_rgb']) and abs(a['intensity']-expected['intensity'])<.001 and abs(a['exposure']-expected['exposure_ev'])<.001):raise ValueError('Preserved source room light differs')
            from pxr import UsdShade
            table_path=report['table_appearance']['table_path']
            shader=UsdShade.Shader(env.scene_manager.stage.GetPrimAtPath(table_path+'/Ego2SimTableAppearance/Surface'))
            roughness=shader.GetInput('roughness').Get()
            if not np.isclose(roughness,hard_appearance['table_appearance']['roughness']):raise ValueError('Source table roughness differs')
            table_readback={'roughness':roughness,'source':hard_appearance['table_appearance'],'texture_sha256':None,'diffuse_color_linear':list(shader.GetInput('diffuseColor').Get())}
            texture_path=hard_appearance.get('table_texture_path')
            if texture_path:
                table_readback['texture_sha256']=hashlib.sha256(Path(texture_path).read_bytes()).hexdigest()
                expected=json.loads(Path(layout['icl005_layout']['source_hard_scene']).read_text())['applied_table']['texture_sha256']
                if table_readback['texture_sha256']!=expected:raise ValueError('Source table texture differs')
            else:
                srgb=np.asarray(hard_appearance['table_appearance']['base_color_rgb']);linear=np.where(srgb<=.04045,srgb/12.92,((srgb+.055)/1.055)**2.4)
                if not np.allclose(table_readback['diffuse_color_linear'],linear,atol=1e-6):raise ValueError('Source table color differs')
            (out/'source_scene_readback.json').write_text(json.dumps({'passed':True,'table':table_readback,'lighting':lighting_readback,'clutter':report['shared_clutter']},indent=2)+'\n')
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
        report['collision_policy']={'inactive_arm_in_native_world':True,'inactive_arm_padding_m':.010,
                                    'carried_hammer':'measured-attachment collision-hull spheres',
                                    'straight_path':'dense continuous IK plus sphere collision checks'}
        save()
        audit = ContactAudit(env, robots, side, common, out)
        home = rm.get_joint(robot)[0].copy()
        grip = r['gripper_open_m']
        fps = int(config['cameras']['fps'])
        from icl005_synchronization import capture_step
        recording_step=0
        from icl005_modalities import ICL005Modalities, VIDEO_FILES
        modalities = ICL005Modalities(out, env, robots, rm, common, fps=fps)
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
        from icl005_config_audit import runtime_audit
        report['runtime_config_readback']=runtime_audit(out,env,common,layout,modalities)
        report['timeline_origin_sim_time_s']=float(env.sim.sim.current_time)
        report['timeline_origin_sim_step']=int(env.sim.sim.current_time_step_index)
        save()
        from icl005_motion import action_targets
        from icl005_grasp import world_bbox, grasp_center, release_tcp
        tcp_offset = float(grasp_profile['tcp_offset'])
        report['phases'] = []
        trace_path = out/'action_trace.jsonl'
        def execute(q, phase, velocity=None):
            nonlocal recording_step
            if not report['phases'] or report['phases'][-1] != phase:
                report['phases'].append(phase)
                report['current_phase'] = phase
                save()
                print('[ICL005 PHASE] '+phase, flush=True)
            info = {}
            for name,arm in robots.items():
                arm_target = q if name==side else home_by_side[name]
                finger_target = grip if name==side else r['gripper_open_m']
                arm_velocity = np.asarray(velocity).tolist() if name==side and velocity is not None else [0.0]*7
                info[rm.process_name(arm.arm_name)] = {'position':arm_target.tolist(),'velocity':arm_velocity}
                info[rm.process_name(arm.gripper_name)] = {'position':[finger_target,finger_target],'velocity':[0.,0.]}

            env.step([ICL005MetaControl(info)])
            target_step=capture_step(len(trace),env.dt,fps)
            while recording_step<target_step:
                env.sim_step(render=recording_step+1==target_step)
                recording_step+=1
                audit.sample(phase)
            timestamp=recording_step*env.dt
            absolute_step=int(env.sim.sim.current_time_step_index)
            if absolute_step-report['timeline_origin_sim_step']!=recording_step:raise RuntimeError('Recording step differs from native physics step')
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
            if len(trace)==0:
                import imageio.v2 as imageio
                cameras={'cam_head':recorder,'cam_'+side+'_wrist':wrist_recorder,**front_recorders}
                for camera_name,video in cameras.items():
                    imageio.imwrite(out/('initial_'+camera_name+'.png'),video._previous_frame)
                report['initial_camera_frames']=list(cameras)
                save()
            state = rm.get_joint(robot)[0].copy()
            gripper_state = rm.get_end_effector_real_val(robot)[0].copy()
            entry = {'frame':len(trace), 'timestamp_s':timestamp, 'step':recording_step, 'absolute_step':absolute_step, 'phase':phase,
                     'state':state, 'action':q.copy(), 'gripper':grip, 'gripper_state':gripper_state}
            entry['hammer_pose'] = audit.object_pose('hammer')
            entry['block_pose'] = audit.object_pose('block')
            entry['both_arm_joint_positions'] = [rm.get_joint(robots[name])[0].tolist() for name in arm_sides]
            entry['both_gripper_positions'] = [rm.get_end_effector_real_val(robots[name])[0].tolist() for name in arm_sides]
            entry['both_arm_targets'] = [info[rm.process_name(robots[name].arm_name)]['position'] for name in arm_sides]
            trace.append(entry)
            with trace_path.open('a') as stream:
                stream.write(json.dumps(entry, default=json_default)+'\n')
        def current(): return rm.get_joint(robot)[0]
        active_quaternion = [0.,1.,0.,0.]
        def move(position, phase, preplanned=None, linear=False, vertical_to=None):
            # panda_hand +Z points down; TCP follows the referenced Franka profile.
            goal = list(position) + active_quaternion
            goal[2] += tcp_offset
            planner_obj = rm.planner[robot.robot_name]
            if vertical_to is not None:
                lower=list(vertical_to)+active_quaternion;lower[2]+=tcp_offset
                from icl005_franka_planning import rotation
                upper_seed=panda.ik(goal[:3],rotation(active_quaternion),side,current(),trials=5)
                if not upper_seed['success']:raise RuntimeError('No upper vertical approach pose at '+phase)
                table_z=float(layout['Table']['default_pos'][2]+layout['Table']['scale'][2]/2)
                candidates=vertical_postures(panda,side,upper_seed['q'],lower,fps,grip,table_z)
                screening={'phase':phase,'candidates':[]}
                report.setdefault('vertical_posture_screen',[]).append(screening);save()
                for candidate in candidates:
                    candidate_path=planner_obj.plan_joint(current(),candidate['top_joint'])
                    item={'timing':candidate['metrics'],'native_status':candidate_path['status']}
                    screening['candidates'].append(item);save()
                    if candidate_path['status']=='Success':
                        preplanned=candidate_path;screening['selected_timing']=candidate['metrics'];save();break
                if preplanned is None:
                    # hard034 demonstrated that a fast, collision-free DESCENT
                    # branch need not be reachable from home. Enumerate bounded
                    # redundant IK alternatives only after native entry fails.
                    alternatives=vertical_postures(panda,side,upper_seed['q'],lower,fps,grip,table_z,max_candidates=8)
                    tried=[np.asarray(c['top_joint']) for c in candidates]
                    for candidate in alternatives:
                        if any(np.linalg.norm(np.asarray(candidate['top_joint'])-q)<.01 for q in tried):continue
                        candidate_path=planner_obj.plan_joint(current(),candidate['top_joint'])
                        item={'timing':candidate['metrics'],'native_status':candidate_path['status'],'fallback':'bounded_alternate_descent_branch'}
                        screening['candidates'].append(item);save()
                        if candidate_path['status']=='Success':
                            preplanned=candidate_path;screening['selected_timing']=candidate['metrics'];save();break
                if preplanned is None:raise RuntimeError('No collision-aware upper posture for vertical descent at '+phase)
            if linear:
                line = straight_path(panda,side,current(),goal,fps,grip,
                                     float(layout['Table']['default_pos'][2]+layout['Table']['scale'][2]/2))
                timing=vertical_path_metrics(panda,line,fps)
                path={'status':'Success','position':line,'diagnostics':{'fixed_orientation_cartesian_line':True,'samples':len(line),'joint_timing':timing}}
            else:
                path = preplanned if preplanned is not None else planner_obj.plan_path(current(), goal, robot.entity_origin_pose)
            report.setdefault('motion_plans', []).append({'phase':phase,'goal_hand_world':goal,
                'start_joint_pos':current().tolist(),'status':path['status'],'diagnostics':path.get('diagnostics')})
            save()
            if path['status'] != 'Success':
                raise RuntimeError('Planning failed at '+phase+'; see motion_plans in result.json')
            positions = np.asarray(path['position'])
            effective_time_scale=float(grasp_profile['time_scale'])*(float(grasp_profile['strike_time_scale_multiplier']) if phase.startswith('strike') else 1.)
            targets=positions if linear else action_targets(positions, env.dt*effective_time_scale, fps)
            for index,q in enumerate(targets):
                velocity=(targets[min(index+1,len(targets)-1)]-targets[max(index-1,0)])*fps/(2 if 0<index<len(targets)-1 else 1)
                execute(q,phase,velocity=velocity if linear else None)
                if linear:
                    ee=rm.get_real_endpose(robot,is_relative=False)[0]
                    if np.linalg.norm(np.asarray(ee[:2])-np.asarray(goal[:2]))>.050:
                        raise RuntimeError('Vertical tracking lateral error exceeds 50 mm at '+phase)
            for _ in range(int(grasp_profile['motion_settle_frames'])): execute(positions[-1], phase+'_settle')
            measured = rm.get_real_endpose(robot, is_relative=False)[0]
            error=float(np.linalg.norm(np.asarray(measured[:3])-goal[:3]))
            from icl005_franka_planning import rotation
            def orientation_error():
                relative=rotation(active_quaternion).T@rotation(measured[3:7])
                return float(np.arccos(np.clip((np.trace(relative)-1.)/2.,-1.,1.)))
            angle_error=orientation_error()
            initial_error=error
            initial_angle_error=angle_error
            extra_settle_frames=0
            tracking_tolerance=.009 if vertical_to is not None else .045
            # Descent requires the measured orientation to converge too. A
            # position-only test previously advanced with 0.121 rad residual
            # wrist rotation, failing the unchanged 0.105 rad descent guard.
            angle_tolerance=.035 if vertical_to is not None else None
            settle_limit=int((1. if vertical_to is not None else .5)*fps)
            while (error>tracking_tolerance or (angle_tolerance is not None and angle_error>angle_tolerance)) and extra_settle_frames<settle_limit:
                execute(positions[-1],phase+'_tracking_settle')
                extra_settle_frames+=1
                measured=rm.get_real_endpose(robot,is_relative=False)[0]
                error=float(np.linalg.norm(np.asarray(measured[:3])-goal[:3]))
                angle_error=orientation_error()
            tracking={'phase':phase,'goal_world':goal[:3],
                      'measured_world':np.asarray(measured[:3]).tolist(),
                      'initial_error_m':initial_error,'final_error_m':error,
                      'initial_orientation_error_rad':initial_angle_error,'final_orientation_error_rad':angle_error,
                      'orientation_tolerance_rad':angle_tolerance,
                      'joint_error_rad':(np.asarray(current())-positions[-1]).tolist(),
                      'extra_settle_frames':extra_settle_frames,'tolerance_m':tracking_tolerance}
            report.setdefault('tracking_diagnostics',[]).append(tracking)
            save()
            print('[TRACKING] '+json.dumps(tracking),flush=True)
            if error>tracking_tolerance: raise RuntimeError(f'Tracking failed at {phase}: position error {error:.6f} m after {extra_settle_frames} additional frames; tolerance {tracking_tolerance:.6f} m')
            if angle_tolerance is not None and angle_error>angle_tolerance:
                raise RuntimeError(f'Tracking failed at {phase}: orientation error {angle_error:.6f} rad after {extra_settle_frames} additional frames; tolerance {angle_tolerance:.6f} rad')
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
        for _ in range(int(grasp_profile['start_frames'])): execute(home, 'start')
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
        if args.preview_only:
            report.update(status='preview_completed',frames=len(trace),accepted=False)
            save()
            return 0
        table_z = float(layout['Table']['default_pos'][2]+layout['Table']['scale'][2]/2)
        from icl005_manipulation import perform_hammer_task
        def set_grip(value):
            nonlocal grip
            grip=value
        def set_orientation(value):
            nonlocal active_quaternion
            active_quaternion=value
        perform_hammer_task(audit, rm, robot, r, move, execute, current,
                            set_grip, set_orientation, report, save, table_z, panda=panda, side=side)
        path = rm.planner[robot.robot_name].plan_joint(current(), home)
        if path['status'] != 'Success': raise RuntimeError('Home planning failed')
        # Home uses the same time resampling as Cartesian plans.
        positions = np.asarray(path['position'])
        for q in action_targets(positions, env.dt*float(grasp_profile['time_scale']), fps):
            execute(q, 'home')
        for _ in range(max(60,int(grasp_profile['final_settle_frames']))): execute(home, 'final_settle')
        report.update(status='checking_reward', current_phase='reward_check')
        report['video_motion'] = {name: {'frames': rec.frame_count, 'changed_frames':rec.changed_frame_count,
            'identical_frames':rec.identical_frame_count} for name,rec in [('head',recorder),('wrist',wrist_recorder),*front_recorders.items()]}
        save()
        print('[ICL005 PHASE] reward_check', flush=True)
        if recorder.changed_frame_count == 0:
            raise RuntimeError('Head video remained frozen during the rollout; see render_sync diagnostics')
        home_errors={name:float(np.max(np.abs(rm.get_joint(arm)[0]-home_by_side[name]))) for name,arm in robots.items()}
        passed=bool(audit.impact_passed and report['hammer_lift_m']>.04 and max(home_errors.values())<.09)
        report['evaluation']={'success':passed,'impact':audit.best_impact,'home_joint_max_errors':home_errors,
                              'grasp_contact':audit.grasp_validation,'placement':report.get('placement')}
        report.update(status='completed',robot_task_success=passed,accepted=passed,frames=len(trace))
        save()
        print('[ICL005 RESULT] '+json.dumps(report['evaluation']),flush=True)
        return 0 if passed else 2
    except Exception as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc())
        traceback.print_exc()
        return 1
    finally:
        # Persist outcome before native shutdown, which may block in Kit.
        report['shutdown_started'] = True
        report['resident_pid'] = os.getpid()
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
            print('[ICL005 CLEANUP] '+json.dumps(cleanup_errors), flush=True)
        if any(e['resource'] in ('head_video', 'wrist_video', 'parquet_modalities', *front_recorders) for e in cleanup_errors):
            report['status'] = 'failed_output_finalization'
        if trace and not cleanup_errors:
            try:
                from icl005_finalize import finalize
                report['video_alignment']=finalize(out,len(trace))
                save()
                from franka_config.t32_json import align_episode,validate_json
                align_episode(out)
                report.update(json.loads((out/'result.json').read_text()))
                report['json_validation']=validate_json(out)
                from validate_output import validate
                validation={'passed':True,'scope':'visual preview only'} if args.preview_only else validate(out)
                if not args.preview_only:
                    from validate_storage_v2 import validate_storage
                    report['storage_validation']=validate_storage(out)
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
        (out/f"ICL005_episode_{plan_row['episode_id'] if plan_row else 0:03d}.json").write_text(json.dumps(report, indent=2, default=json_default)+'\n')
        # Save alignment and validation before Kit fast shutdown can exit Python.
        # Preserve the original failure if native environment shutdown also fails.
        if env is not None and globals().get('RESIDENT_APP') is not None:
            from icl005_resident_cleanup import release_finished_scene
            report['resident_scene_release']=release_finished_scene(env)
            print('[ICL005 SCENE RELEASE] '+json.dumps(report['resident_scene_release']),flush=True)
            save()
        for name, resource in [('environment', env), ('application', None if globals().get('RESIDENT_APP') is not None else app)]:
            if resource is not None:
                try:
                    resource.close()
                except Exception as exc:
                    cleanup_errors.append({'resource':name, 'error':repr(exc)})
        if globals().get('RESIDENT_APP') is not None:
            from icl005_resident_cleanup import memory_snapshot
            memory_snapshot('after_environment_close')
        if report.get('output_complete') is False:
            raise RuntimeError('ICL005 output finalization failed; see result.json')


if __name__ == '__main__':
    raise SystemExit(main())
