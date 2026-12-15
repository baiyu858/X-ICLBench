"""Load the native organize_table task with two Frankas and audit initialization.

This is a scene smoke test; it does not execute the sorting task or record an
expert episode. It never modifies the RoboDojo checkout or the source layout.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
import shutil
from task_spec import INSTRUCTION, task_factory

ROOT = Path(__file__).resolve().parents[1]
REPO = Path('/data0/ouziyi/workspace/RoboDojo')
FRANKA = Path('/data0/kangning/icl036_pilot196_20261115/runtime/deps/t01_franka')
sys.path.insert(0,str(ROOT))
from franka_config import load_config,save_snapshot,native_camera_profile,apply_native_home,install_native_robot_factory
sys.path.insert(0, str(FRANKA))
sys.path.insert(1, str(REPO))
sys.path.insert(2, str(ROOT / 'native_tasks'))


def prepare_robot_overlay(repo, destination, camera, curobo, common):
    """Link the native assets, overriding only Franka camera/planner config."""
    import yaml
    source = (repo / 'Assets').resolve(strict=True)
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
    (franka / 'curobo.yml').write_text(curobo.read_text())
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
    parser.add_argument('--execute', action='store_true', help='Execute the fixed-layout expert pilot')
    parser.add_argument('--items', default='mouse,garage,alarm,keyboard', help='Comma-separated pilot items')
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'out' / 'scene_smoke')
    args = parser.parse_args()
    if args.gpu < 0 or args.seed < 0 or args.layout_id < 0:
        parser.error('gpu, seed and layout-id must be nonnegative')
    out = args.out.resolve()
    if out.exists():
        raise SystemExit(f'Output already exists: {out}')
    layout_path = REPO / f'Assets/Eval_Layout/RoboDojo/arx_x5/0/organize_table_{args.layout_id}.json'
    layout = json.loads(layout_path.read_text())
    # Preflight before creating any output or launching Kit.
    free = subprocess.check_output(['nvidia-smi', '-i', str(args.gpu),
        '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True)
    if int(free.strip()) < 12288:
        raise SystemExit('GPU has less than 12288 MiB free')
    out.mkdir(parents=True)
    common=load_config(args.franka_config);save_snapshot(out,common)
    source_dir = Path(__file__).resolve().parent
    (out / 'code').mkdir()
    for name in ('smoke_scene.py', 'expert.py', 'task_spec.py'):
        shutil.copy2(source_dir / name, out / 'code' / name)
    (out / 'run_args.json').write_text(json.dumps(vars(args), indent=2, default=str) + '\n')
    (out / 'layout.json').write_text(json.dumps(layout, indent=2) + '\n')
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
        cfg.robot.planner_override_path = str(FRANKA_CUROBO_YML)
        cfg.robot.planner_scene_model = franka_planner_scene_model(
            OmegaConf.to_container(cfg.robot.robots, resolve=True),
            float(cfg.robot.get('support_surface_z_m', 0.74)))
        # cuRobo sizes its primitive cache from the initial scene. Reserve
        # slots for later measured furniture/object updates before warmup.
        for index in range(16):
            cfg.robot.planner_scene_model['cuboid'][f'reserved_{index}'] = {
                'dims': [.001, .001, .001],
                'pose': [100. + index, 100., 100., 1., 0., 0., 0.],
            }
        cfg.camera.annotator.capture_device = 'cuda:0'
        report['stage'] = 'creating_scene'
        with planner_compatibility(out):
            env, used_config, visuals = create_official_scene(
                REPO, 'organize_table', 0, args.seed, app, layout,
                native_config=cfg, task_factory=task_factory(organize_table),
                profile=OfficialSceneProfile(embodiment='dual_franka',camera=native_camera_profile(common)))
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
        if args.execute:
            from expert import run_expert
            report['stage'] = 'executing'
            report['task_executed'] = True
            with planner_compatibility(out):
                outcome = run_expert(env, REPO, out, args.items.split(','),common)
            report.update(outcome, stage='complete')
    except Exception:
        report['error'] = traceback.format_exc()
        print(report['error'], flush=True)
    (out / 'result.json').write_text(json.dumps(report, indent=2, default=str) + '\n')
    print('[ICL036] report:', out / 'result.json', flush=True)
    sys.stdout.flush()
    # Some Kit builds hang while closing in this environment. All diagnostics
    # are flushed first; the smoke test runs in a dedicated process.
    passed = report.get('pilot_success', False) if args.execute else report['scene_initialized']
    os._exit(0 if passed and 'error' not in report else 1)


if __name__ == '__main__':
    main()
