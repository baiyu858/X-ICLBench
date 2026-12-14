"""Native RoboDojo desktop with bowl/cup replacements and shared Franka config."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import shutil

ROOT = Path(__file__).resolve().parents[1]
REPO = Path('/data0/ouziyi/workspace/RoboDojo')
FRANKA = Path('/data0/kangning/workspace/ICL036_organize_table_v13_fixedanchors_50mm_20261115/runtime/deps/t01_franka')
sys.path.insert(0,str(ROOT))
from native_tableware_spec import INSTRUCTION, task_factory, prepare_layout
from franka_config import load_config,save_snapshot,load_task_bundle,save_task_bundle,native_camera_profile,apply_native_home,install_native_robot_factory,physics_dt,table_top_z
sys.path.insert(0, str(FRANKA))
sys.path.insert(1, str(REPO))
sys.path.insert(2, str(ROOT / 'native_tasks'))


def prepare_robot_overlay(repo, destination, camera, curobo, common):
    """Link the native assets, overriding only Franka camera/planner config."""
    import yaml
    from shared_runtime.asset_paths import asset_root
    source = asset_root(repo)
    destination.mkdir(parents=True, exist_ok=False)
    for child in source.iterdir():
        if child.name != 'Robots':
            (destination / child.name).symlink_to(child, target_is_directory=child.is_dir())
    robots = destination / 'Robots'
    robots.mkdir()
    for child in (source / 'Robots').iterdir():
        if child.name != 'franka':
            (robots / child.name).symlink_to(child, target_is_directory=child.is_dir())
    franka = robots / 'franka'
    franka.mkdir()
    for child in (source / 'Robots/franka').iterdir():
        if child.name not in ('robot_config.yml', 'curobo.yml'):
            (franka / child.name).symlink_to(child, target_is_directory=child.is_dir())
    robot_config = yaml.safe_load((source / 'Robots/franka/robot_config.yml').read_text())
    robot_config['camera'] = [dict(camera)]
    robot_config['gripper_scale']=[common['robot']['gripper_close_m'],common['robot']['gripper_open_m']]
    (franka / 'robot_config.yml').write_text(yaml.safe_dump(robot_config, sort_keys=False))
    planner_config=yaml.safe_load(curobo.read_text())
    planner_config['robot_cfg']['kinematics']['self_collision_buffer']['panda_link1']=.035
    (franka / 'curobo.yml').write_text(yaml.safe_dump(planner_config,sort_keys=False))
    robot_usd=franka/'Franka.usd'
    if robot_usd.is_symlink():robot_usd.unlink()
    robot_usd.symlink_to(Path(common['robot']['usd_path']))
    os.environ['ROBODOJO_ASSET_ROOT'] = str(destination)
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, required=True, help='physical GPU index')
    parser.add_argument('--franka-config',type=Path,default=None)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--layout-id', type=int, default=0)
    parser.add_argument('--interactive-retry',action='store_true',help='Keep the initialized scene alive for local controller fixes')
    parser.add_argument('--preview',action='store_true',help='Render initial head.png without robot task motion')
    parser.add_argument('--execute', action='store_true', help='Execute the fixed-layout expert pilot')
    parser.add_argument('--items', default='mouse,garage,alarm,keyboard', help='Comma-separated pilot items')
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'out' / 'scene_smoke')
    parser.add_argument('--episode-spec',type=Path,default=None,help='Task layout and appearance specification for collection')
    args = parser.parse_args()
    if args.gpu < 0 or args.seed < 0 or args.layout_id < 0:
        parser.error('gpu, seed and layout-id must be nonnegative')
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f'Output already exists: {out}')
    from shared_runtime.asset_paths import asset_root
    layout_path = asset_root(REPO) / f'Eval_Layout/RoboDojo/arx_x5/0/organize_table_{args.layout_id}.json'
    bundle=load_task_bundle(args.franka_config)
    common=bundle['common']
    episode_spec=json.loads(args.episode_spec.read_text()) if args.episode_spec else None
    layout = prepare_layout(json.loads(layout_path.read_text()),common,REPO,settings=episode_spec['layout_settings'] if episode_spec else None)
    if common['cameras']['fps']*physics_dt(common)>1:
        raise SystemExit('Capture FPS exceeds physics frequency')
    # Preflight before creating any output or launching Kit.
    free = subprocess.check_output(['nvidia-smi', '-i', str(args.gpu),
        '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True)
    if int(free.strip()) < 12288:
        raise SystemExit('GPU has less than 12288 MiB free')
    # Resource admission and runtime monitoring belong to robodojo-resource-run.
    if shutil.disk_usage(out.parent if out.parent.exists() else ROOT).free < 20*1024**3:
        raise SystemExit('Less than 20 GiB free for synchronized collection')
    out.mkdir(parents=True)
    import tempfile
    for key,subdir in [('TMPDIR','tmp'),('XDG_CACHE_HOME','cache'),('XDG_CONFIG_HOME','config')]:
        directory=(ROOT/'.runtime_cache') if key=='XDG_CACHE_HOME' else out/subdir
        directory.mkdir(parents=True,exist_ok=True);os.environ[key]=str(directory)
    tempfile.tempdir=str(out/'tmp')
    save_task_bundle(out,bundle)
    source_dir = Path(__file__).resolve().parent
    (out / 'code').mkdir()
    for name in ('native_tableware_demo.py', 'native_tableware_expert.py', 'native_tableware_spec.py', 'native_tableware_capture.py', 'native_support_surface.py', 'native_franka_dataset.py'):
        shutil.copy2(source_dir / name, out / 'code' / name)
    shutil.copy2(ROOT/'franka_config/camera_stand.py',out/'code/camera_stand.py')
    (out/'native_initial_layout_used.json').write_text(json.dumps(episode_spec['layout_settings'],indent=2)+'\n') if episode_spec else shutil.copy2(source_dir/'configs/native_initial_layout.json',out/'native_initial_layout_used.json')
    if episode_spec:
        shutil.copy2(args.episode_spec,out/'episode_spec_used.json')
        shutil.copy2(source_dir/'native_collection_variation.py',out/'code/native_collection_variation.py')
    shutil.copy2(source_dir/'configs/collection_protocol.json',out/'task_collection_protocol_used.json')
    (out / 'run_args.json').write_text(json.dumps(vars(args), indent=2, default=str) + '\n')
    (out / 'layout.json').write_text(json.dumps(layout, indent=2) + '\n')
    (out / 'source_layout.json').write_text(json.dumps(layout, indent=2) + '\n')
    import hashlib
    (out/'provenance.json').write_text(json.dumps(dict(seed=args.seed,layout_id=args.layout_id,
        profile=episode_spec['split'] if episode_spec else 'clean',robot='dual_franka',layout_sha256=hashlib.sha256((out/'layout.json').read_bytes()).hexdigest(),
        shared_runtime=str(Path(__import__('shared_runtime').__file__).parent),
        franka_config_sha256=hashlib.sha256((out/'franka_config_used.yml').read_bytes()).hexdigest()),indent=2)+'\n')
    def git_revision(path):
        result=subprocess.run(['git','-C',str(path),'rev-parse','HEAD'],capture_output=True,text=True)
        return result.stdout.strip() if result.returncode==0 else None
    provenance_path=out/'provenance.json'
    provenance=json.loads(provenance_path.read_text())
    provenance.update(robodojo_root=str(REPO),robodojo_commit=git_revision(REPO),
        ego2sim_commit=git_revision(Path('/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo')),
        code_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in (out/'code').glob('*.py')})
    provenance_path.write_text(json.dumps(provenance,indent=2)+'\n')
    report = {'task': 'organize_table', 'robot': 'dual_franka', 'seed': args.seed,
              'layout_id': args.layout_id, 'source_layout': str(layout_path),
              'instruction': INSTRUCTION,
              'scene_initialized': False, 'task_executed': False,
              'task_success': False, 'stage': 'starting'}
    app = None
    try:
        from task_packages.T01_pick_place_object.tools.expert.scene import (
            FRANKA_CONFIG_DIR, FRANKA_ENV_PRESET, FRANKA_CUROBO_YML,
            franka_planner_scene_model)
        overlay = out / 'asset_overlay' / 'Assets'
        wrist=common['cameras']['wrist']
        from shared_runtime.official_environment import register_camera_type
        wrist_profile=native_camera_profile(common,'wrist')
        common_wrist=dict(link=wrist['mount_link'],name='cam_wrist',type=wrist_profile.camera_type,mesh='pinhole',pos=wrist['pos'],ori=wrist['quat_wxyz'])
        prepare_robot_overlay(REPO, overlay, common_wrist, FRANKA_CUROBO_YML, common)
        report['asset_overlay'] = str(overlay)
        from t04_launch import launch_app
        os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')
        os.environ.setdefault('FRANKA_TIME_SCALE','1.25')
        report['stage'] = 'launching_kit'
        app = launch_app(REPO, args.gpu, out / 'kit.log')
        import carb
        carb.settings.get_settings().set_bool('/physics/updateToUsd', True)
        carb.settings.get_settings().set_bool('/isaaclab/render/rtx_sensors', True)
        import yaml
        from omegaconf import OmegaConf
        import env.global_configs as paths
        from shared_runtime.asset_paths import asset_root
        assets = asset_root(REPO)
        paths.ASSETS_PATH = str(assets)
        paths.OBJECTS_PATH = str(assets / 'Object/RoboDojo')
        paths.ROBOTS_PATH = str(assets / 'Robots')
        from utils.pipeline_utils import process_config
        from task.RoboDojo.tasks.organize_table import organize_table
        from shared_runtime.official_scene import create_official_scene, OfficialSceneProfile
        from task_packages.T01_pick_place_object.tools.expert.planner_compat import planner_compatibility
        read = lambda path: yaml.safe_load(Path(path).read_text())
        preset = read(FRANKA_ENV_PRESET)
        config = {section: read((FRANKA_CONFIG_DIR if section == 'robot' else REPO / 'env_cfg' / section) / f'{name}.yml')
                  for section, name in preset['config'].items()}
        config['scene']['Table'].update(scale=common['table']['size_m'], default_pos=common['table']['center_m'])
        config['sim']['dt']=physics_dt(common)
        config['sim']['render_interval']=round(1/(physics_dt(common)*common['cameras']['fps']))
        config['sim']['frequency_settings']={'/app/runLoops/main/rateLimitFrequency':round(1/physics_dt(common))}
        config.update(task_env=read(REPO / 'task/RoboDojo/config/organize_table.yml'), eval_cfg=preset)
        cfg, _ = process_config(OmegaConf.create(config), task_name='organize_table')
        cfg.sim.scene.num_envs = 1
        cfg.sim.seed = [args.seed]
        cfg.robot.robots=OmegaConf.create([dict(robot_type='arm',robot_name='franka',coupled=False,
            default_root_pos=common['robot']['arms'][side]['base_pos'],default_root_rot=common['robot']['arms'][side]['base_quat_wxyz'],
            grasp_perfect_direction='top_down') for side in ('left','right')])
        install_native_robot_factory(common)
        register_camera_type(wrist_profile)
        cfg.robot.planner_device = 'cuda:0'
        cfg.robot.planner_override_path = str(overlay/'Robots/franka/curobo.yml')
        cfg.robot.planner_scene_model = franka_planner_scene_model(
            OmegaConf.to_container(cfg.robot.robots, resolve=True),
            table_top_z(common))
        # Size the cache before planner warmup/CUDA graph capture. The aligned
        # stand contributes one obstacle per actual mesh plus three mount parts.
        from pxr import Usd,UsdGeom
        stand_stage=Usd.Stage.Open(str(assets/'Object/RoboDojo/Geometry/camera_stand/00000/object.usd'))
        stand_meshes=sum(1 for prim in Usd.PrimRange(stand_stage.GetPseudoRoot(),Usd.TraverseInstanceProxies()) if prim.IsA(UsdGeom.Mesh))
        scene_objects=sum(len(items) for kind in ('Rigid','Geometry') for category,items in layout[kind].items() if category!='camera_stand')
        required=1+scene_objects+stand_meshes+3+(len(episode_spec.get('clutter',[])) if episode_spec else 0)  # table + objects + stand + mount
        capacity=1 << (max(64,required+32)-1).bit_length()
        report['collision_capacity']=dict(capacity=capacity,estimated_required=required,
            stand_meshes=stand_meshes,head_mount_parts=3,scene_objects=scene_objects,spare_slots=capacity-required)
        (out/'collision_capacity.json').write_text(json.dumps(report['collision_capacity'],indent=2)+'\n')
        print('[ICL036 COLLISION CAPACITY] '+json.dumps(report['collision_capacity']),flush=True)
        for index in range(capacity-len(cfg.robot.planner_scene_model['cuboid'])):
            cfg.robot.planner_scene_model['cuboid'][f'reserved_{index}'] = {
                'dims': [.001, .001, .001],
                'pose': [100. + index, 100., 100., 1., 0., 0., 0.],
            }
        cfg.camera.annotator.capture_device = 'cuda:0'
        for camera_name in ('cam_head','cam_left_wrist','cam_right_wrist'):
            cfg.camera.annotator[camera_name].distance_to_image_plane_capture = OmegaConf.create(
                dict(type='distance_to_image_plane',device='cpu'))
        report['stage'] = 'creating_scene'
        with planner_compatibility(out):
            env, used_config, visuals = create_official_scene(
                REPO, 'organize_table', 0, args.seed, app, layout,
                native_config=cfg, task_factory=task_factory(organize_table),
                # The recorder schedules 30 FPS at nearest physics ticks. Let the
                # native sensors follow explicit renders instead of imposing a
                # sensor frequency that must divide the app rate (e.g. 250 Hz).
                profile=OfficialSceneProfile(embodiment='dual_franka',camera=replace(native_camera_profile(common),fps=None)))
        from franka_config.camera_stand import align_camera_stand
        report['camera_stand']=align_camera_stand(env.scene_manager.stage,layout,common)
        (out/'camera_stand_used.json').write_text(json.dumps(report['camera_stand'],indent=2)+'\n')
        for filename in ('layout.json','source_layout.json'):
            (out/filename).write_text(json.dumps(layout,indent=2)+'\n')
        provenance['layout_sha256']=hashlib.sha256((out/'layout.json').read_bytes()).hexdigest()
        provenance_path.write_text(json.dumps(provenance,indent=2)+'\n')
        if episode_spec:
            from native_collection_variation import apply_variation
            report['collection_variation']=apply_variation(env,common,episode_spec,out,visuals)
        apply_native_home(env,common,['left','right'])
        env.robot_manager.set_origin_endpose()
        env.robot_manager.set_robot_init_state()
        env.reward_manager.init_state()
        for _ in range(round(1.0 / float(used_config.sim.dt))):
            env.sim_step(render=False)
        report['stage'] = 'checking_scene'
        robots = env.robot_manager.robot_list
        if len(robots) != 2 or any(robot.robot_name != 'franka' for robot in robots):
            raise RuntimeError('Expected exactly two active Franka robots')
        report['robots'] = [{'robot_name': robot.robot_name,
                             'arm_joints': list(robot.arm_joints_name)} for robot in robots]
        if any(len(r['arm_joints']) != 7 for r in report['robots']):
            raise RuntimeError('Franka arm must have seven joints')
        env.run_reward()
        checks = env.reward_manager.check_list
        if not checks or not checks[0]:
            raise RuntimeError('Original organize_table reward did not register checks')
        report.update(scene_initialized=True, reward_check_count=len(checks[0]),
                      scene_categories=list(layout.keys()), visuals=visuals, stage='complete')
        (out / 'scene_config.json').write_text(json.dumps(
            OmegaConf.to_container(used_config, resolve=True), indent=2, default=str) + '\n')
        print('[ICL036] scene initialized; original reward checks registered', flush=True)
        if args.preview:
            from native_tableware_capture import RGBVideoRecorder
            preview=RGBVideoRecorder(env,out/'video.mp4',camera_name='cam_head',
                fps=common['cameras']['fps'],every_steps=1,all_cameras=True,
                include_third_person=True,common=common,preview_only=True)
            try:
                preview.warmup(render_frames=10)
                preview._imageio.imwrite(out/'head.png',preview._previous_frame)
                report['preview_image']=str(out/'head.png')
                report['camera_videos']=preview.camera_videos
            finally:preview.close()
        if args.execute and not args.preview:
            import importlib,time
            import native_tableware_expert
            report['task_executed'] = True
            trial=0
            while True:
                trial+=1
                trial_out=out/f'attempt_{trial:03d}'
                trial_out.mkdir()
                save_task_bundle(trial_out,bundle)
                for filename in ('layout.json','source_layout.json','provenance.json'):
                    shutil.copy2(out/filename,trial_out/filename)
                shutil.copy2(source_dir/'native_tableware_expert.py',trial_out/'native_tableware_expert.py')
                exec(compile((source_dir/'native_tableware_expert.py').read_text(),str(source_dir/'native_tableware_expert.py'),'exec'),native_tableware_expert.__dict__)
                try:
                    report['stage']='executing'
                    with planner_compatibility(trial_out):
                        outcome=native_tableware_expert.run_expert(env,REPO,trial_out,args.items.split(','),common)
                    report.update(outcome,stage='complete',episode_directory=str(trial_out))
                    break
                except Exception:
                    failure=traceback.format_exc()
                    (trial_out/'error.txt').write_text(failure)
                    print(failure,flush=True)
                    if not args.interactive_retry:raise
                    (out/'retry_status.json').write_text(json.dumps(dict(stage='waiting_for_retry',attempt=trial,error=failure),indent=2))
                    print('[ICL036 RETRY] waiting for '+str(out/'retry'),flush=True)
                    deadline=time.monotonic()+900
                    while not (out/'retry').exists():
                        if time.monotonic()>deadline:raise RuntimeError('Controller retry timed out')
                        time.sleep(1)
                    (out/'retry').unlink()
                    env.scene_manager.apply_saved_poses(env_idx_list=[0])
                    apply_native_home(env,common,['left','right'])
                    env.reward_manager.reset();env.reward_manager.init_state()
                    for _ in range(round(1/physics_dt(common))):env.sim_step(render=False)
                    (out/'retry_status.json').write_text(json.dumps(dict(stage='executing',attempt=trial+1)))
    except Exception:
        report['error'] = traceback.format_exc()
        print(report['error'], flush=True)
    (out / 'result.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
    print('[ICL036] report:', out / 'result.json', flush=True)
    sys.stdout.flush()
    # Some Kit builds hang while closing in this environment. All diagnostics
    # are flushed first; the smoke test runs in a dedicated process.
    passed = report.get('pilot_success', False) if args.execute and not args.preview else report['scene_initialized']
    os._exit(0 if passed and 'error' not in report else 1)


if __name__ == '__main__':
    main()
