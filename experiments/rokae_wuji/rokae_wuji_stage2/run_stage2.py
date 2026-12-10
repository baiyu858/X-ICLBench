#!/usr/bin/env python3
"""Serial real-Isaac-Sim stage-2 runner. Never mutates stage 1 or shared code."""
import argparse
import datetime
import fcntl
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parent
STAGE1 = ROOT.parent/'rokae_wuji_stage1'
sys.path[:0] = [str(ROOT/'src'), str(STAGE1/'src')]


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--suite', choices=['smoke', 'full'], required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT/'configs/control.json')
    parser.add_argument('--smoke-result', type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(ROOT/'runs'):
        raise ValueError('Choose a NEW output directory under stage2/runs/')
    config = json.loads(args.config.read_text())
    if args.suite == 'full':
        if args.smoke_result is None:
            raise RuntimeError('A successful smoke run must precede the full suite')
        smoke = json.loads(args.smoke_result.read_text())
        if not smoke.get('success') or smoke.get('suite') != 'smoke' or smoke['limits'] != config:
            raise RuntimeError('Smoke run failed or used different control limits')
    lock = (ROOT/'runs/simulator.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # Do not open stage-1's lock or create any artifact inside its directory.
    process_table = subprocess.check_output(['ps', '-eo', 'pid,comm,args'], text=True)
    for line in process_table.splitlines():
        fields = line.strip().split(None, 2)
        if len(fields) == 3 and fields[1].startswith('python') and 'run_stage1.py' in fields[2]:
            raise RuntimeError('A stage-1 simulation is still active: '+line)
    output.mkdir(parents=True)
    snapshot = output/'code_snapshot'
    snapshot.mkdir()
    for p in [ROOT/'run_stage2.py', ROOT/'run.sh', ROOT/'configs/control.json', *ROOT.joinpath('src').rglob('*.py')]:
        dest = snapshot/p.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
    result = {'success': False, 'suite': args.suite, 'started': datetime.datetime.now().astimezone().isoformat(),
              'physics_device': 'cpu', 'rendering_gpu': args.gpu, 'dt': config['dt'], 'limits': config,
              'initialization_joint_state_writes': 0, 'execution_state_writes': 0,
              'task_objects': 0, 'policy_calls': 0, 'planner_constructions': 0,
              'contacts': {'headers': 0, 'robot_contact_headers': 0, 'min_robot_contact_separation_m': None},
              'scope': 'empty-space IK/basic hand control; no cuRobo, BODex, grasp or self-collision avoidance'}
    app, experiment = None, None
    try:
        gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
        (output/'gpu_before.csv').write_text(gpu)
        selected = next([x.strip() for x in row.split(',')] for row in gpu.splitlines() if int(row.split(',')[0]) == args.gpu)
        if int(selected[2]) < 16000 or int(selected[3]) > 30:
            raise RuntimeError('GPU resource guard refused launch: '+str(selected))
        available = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
        if available < 24*1024*1024:
            raise RuntimeError('Less than 24 GiB host memory available')
        result.update(gpu_before=selected, host_available_kib_before=available)
        os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
        os.environ['CUDA_VISIBLE_DEVICES'] = selected[1]
        os.environ['HANDSON_ISAACLAB_CACHE'] = str(ROOT/'cache/handson')
        os.environ['GIT_OPTIONAL_LOCKS'] = '0'
        os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', metadata.version('nvidia-curobo'))
        result['existing_curobo_eager_import_metadata_fallback'] = os.environ['SETUPTOOLS_SCM_PRETEND_VERSION']
        from rokae_wuji_stage1.contract import HANDSON, source_contract
        contracts = {s: source_contract(s) for s in ('left', 'right')}  # Read-only; never call write_provenance().
        save(output/'source_contract.json', contracts)
        sys.path[:0] = [str(HANDSON/'handson'), os.environ['ROBODOJO_ROOT']]
        from core.common.gpu_identity import resolve_gpu_selection
        from core.common.official_launch import official_app_config
        from isaaclab.app import AppLauncher
        selection = resolve_gpu_selection(args.gpu, graphics_order='kit_pci')
        result['gpu_selection'] = selection
        launch = official_app_config(Path(os.environ['ROBODOJO_ROOT']), args.gpu, isolate_cuda=True,
                                     graphics_gpu=selection['graphics_gpu'], extra_extensions=('isaacsim.asset.importer.mjcf',),
                                     extra_kit_args=f'--/log/file={output/"kit.log"} --/app/window/width=1280 --/app/window/height=720')
        launch['fast_shutdown'] = True
        app = AppLauncher(**launch).app
        import numpy as np
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.scene import InteractiveScene
        from isaaclab.assets import AssetBaseCfg
        from isaaclab.sensors import CameraCfg
        from rokae_wuji_stage1.robodojo_adapter import build_manager, bind_manager
        from rokae_wuji_stage1.physics_compat import fix_bases_before_play
        from env.robot_manager.robot_manager import ROBOT_CLASS_REGISTRY, ROBOT_CONFIG_REGISTRY
        from pxr import Usd, UsdPhysics, PhysxSchema, PhysicsSchemaTools
        import omni.physx
        original_registry = json.loads(json.dumps([ROBOT_CLASS_REGISTRY, ROBOT_CONFIG_REGISTRY]))
        physx = sim_utils.PhysxCfg(solver_type=1, enable_enhanced_determinism=True,
                                  max_position_iteration_count=64, max_velocity_iteration_count=4,
                                  bounce_threshold_velocity=.2, friction_offset_threshold=.01, friction_correlation_distance=.00625)
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=config['dt'], device='cpu', use_fabric=True, physx=physx,
                          physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1., dynamic_friction=.8)))
        sim.carb_settings.set_bool('/physics/disableContactProcessing', False)
        manager, manager_config = build_manager(dt=config['dt'], device='cpu')
        # Stage 2 records a true 20D hand vector; this instance-only metadata
        # does not alter the accepted stage-1 class or any shared file.
        for robot in manager.robot_list:
            robot.save_gripper_joints_name = contracts[robot.side]['hand_names']
        scene_cfg = manager._get_SceneCfg(1, 4, replicate_physics=False)
        scene_cfg.ground = AssetBaseCfg(prim_path='/World/Ground', spawn=sim_utils.CuboidCfg(
            size=(20., 20., .02), collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.25, .28, .33), roughness=.9)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0., 0., -.01)))
        scene_cfg.light = AssetBaseCfg(prim_path='/World/Light', spawn=sim_utils.DomeLightCfg(intensity=900))
        scene_cfg.inspection_camera = CameraCfg(prim_path='{ENV_REGEX_NS}/InspectionCamera', update_period=0.,
            height=720, width=1280, data_types=['rgb'], spawn=sim_utils.PinholeCameraCfg(focal_length=24., clipping_range=(.03, 20.)))
        scene = InteractiveScene(scene_cfg)
        robots = {s: scene[f'robot{i}'] for i, s in enumerate(('left', 'right'))}
        stage = sim.stage
        prefixes = {s: f'/World/envs/env_0/robot{i}' for i, s in enumerate(('left', 'right'))}
        root_paths, overrides = fix_bases_before_play(stage, prefixes)
        save(output/'base_anchor_compatibility.json', overrides)
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.)
        def contacts(headers, points):
            for header in headers:
                result['contacts']['headers'] += 1
                a = str(PhysicsSchemaTools.intToSdfPath(header.actor0))
                b = str(PhysicsSchemaTools.intToSdfPath(header.actor1))
                if any(a.startswith(x) or b.startswith(x) for x in prefixes.values()):
                    result['contacts']['robot_contact_headers'] += 1
                    for point in points[header.contact_data_offset:header.contact_data_offset+header.num_contact_data]:
                        previous = result['contacts']['min_robot_contact_separation_m']
                        result['contacts']['min_robot_contact_separation_m'] = min(float(point.separation), previous if previous is not None else float('inf'))
        subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(contacts)
        sim.reset()
        for robot in robots.values():
            robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), robot.data.default_joint_vel.clone())
            robot.set_joint_position_target(robot.data.default_joint_pos.clone())
            robot.set_joint_velocity_target(robot.data.default_joint_vel.clone())
            result['initialization_joint_state_writes'] += 1
        scene.reset()
        bind_manager(manager, scene, sim)
        assert not manager.planner and not manager.ik_solver
        assert original_registry == json.loads(json.dumps([ROBOT_CLASS_REGISTRY, ROBOT_CONFIG_REGISTRY]))
        result['global_x5_registries_unchanged'] = True
        def forbidden(*unused, **kwargs):
            result['execution_state_writes'] += 1
            raise RuntimeError('Direct actual-state write prohibited after reset')
        guarded = []
        for robot in robots.values():
            for name in dir(robot):
                if name.startswith('write_') and any(x in name for x in ('state', 'pose', 'velocity_to_sim', 'position_to_sim')):
                    if callable(getattr(robot, name)):
                        setattr(robot, name, forbidden)
                        guarded.append(name)
        result['guarded_actual_state_setters'] = sorted(set(guarded))
        sim.forward()
        scene.update(config['dt'])
        original_mapping = json.loads((STAGE1/'runs/robodojo/joint_mapping.json').read_text())
        mapping = {}
        for i, side in enumerate(('left', 'right')):
            r = robots[side]
            ids, names = r.find_joints(contracts[side]['canonical_names'], preserve_order=True)
            assert names == contracts[side]['canonical_names'] and len(r.joint_names) == 27
            assert list(r.joint_names) == original_mapping[side]['physics_joint_names']
            assert ids == original_mapping[side]['canonical_to_physics_indices']
            assert np.allclose(r.data.joint_pos_limits[0].cpu().numpy(), original_mapping[side]['joint_limits_rad'], atol=1e-6)
            mapping[side] = {'physics_joint_names': list(r.joint_names), 'canonical_names': names,
                             'canonical_to_physics_indices': ids, 'position_limits_rad': r.data.joint_pos_limits[0].tolist(),
                             'home_physics_order_rad': r.data.default_joint_pos[0].tolist(),
                             'arm_indices': list(manager.robot_list[i].arm_joint_indices),
                             'hand_indices': list(manager.robot_list[i].gripper_joint_indices),
                             'root_path': root_paths[i], 'generated_mjcf': manager.robot_list[i].SceneCfg.spawn.asset_path,
                             'usd_cache_dir': manager.robot_list[i].SceneCfg.spawn.usd_dir}
        save(output/'joint_mapping.json', mapping)
        colliders, anchors = [], []
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                colliders.append({'path': str(prim.GetPath()), 'enabled': UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False})
            if prim.IsA(UsdPhysics.FixedJoint):
                joint = UsdPhysics.FixedJoint(prim)
                b0, b1 = list(joint.GetBody0Rel().GetTargets()), list(joint.GetBody1Rel().GetTargets())
                if bool(b0) != bool(b1):
                    anchors.append({'path': str(prim.GetPath()), 'enabled': joint.GetJointEnabledAttr().Get() is not False})
        assert sum(x['enabled'] for x in anchors) == 2
        assert sum(x['enabled'] for x in colliders) == 61
        save(output/'physics_structure.json', {'colliders': colliders, 'world_fixed_joints': anchors,
                                               'robot_gravity_disabled': True, 'self_collision_enabled': False})
        from rokae_wuji_stage2.experiment import Stage2Experiment
        experiment = Stage2Experiment(sim, scene, manager, contracts, config, output, result)
        with torch.inference_mode():
            experiment.run(args.suite)
        assert not manager.planner and not manager.ik_solver
        assert original_registry == json.loads(json.dumps([ROBOT_CLASS_REGISTRY, ROBOT_CONFIG_REGISTRY]))
        stage.Export(str(output/'scene.usdc'))
        result['success'] = True
    except Exception:
        result['error'] = traceback.format_exc()
        (output/'failure.txt').write_text(result['error'])
        print(result['error'], flush=True)
    finally:
        if experiment is not None:
            try:
                experiment.finalize()
            except Exception:
                result['success'] = False
                result['finalization_error'] = traceback.format_exc()
        result['finished'] = datetime.datetime.now().astimezone().isoformat()
        try:
            save(output/'result.json', result)
            print('STAGE2_RESULT '+json.dumps({k: result.get(k) for k in ('success', 'suite', 'physics_steps', 'simulated_seconds', 'ik_successes', 'ik_total', 'error')}), flush=True)
        finally:
            if app is not None:
                app.close(skip_cleanup=True)
        fcntl.flock(lock, fcntl.LOCK_UN)
    return 0 if result['success'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
