#!/usr/bin/env python3
"""One serial, real PhysX embodiment verification run; no policy or planner."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import shutil
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from rokae_wuji_stage1.contract import HANDSON, SHA, write_provenance


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("minimal", "robodojo"), required=True)
    parser.add_argument("--gpu", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hold-seconds", type=float, default=20.0)
    parser.add_argument("--control-probe", action="store_true")
    parser.add_argument("--minimal-result", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to(ROOT / "runs") or output.exists():
        raise ValueError("Use a new output directory below this project's runs/")
    if args.mode == "robodojo":
        if args.minimal_result is None or not json.loads(args.minimal_result.read_text()).get("success"):
            raise RuntimeError("A successful minimal-scene result is required before RoboDojo integration")
    lock = (ROOT / "runs/simulator.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    output.mkdir(parents=True)
    snapshot_dir = output / 'code_snapshot'
    snapshot_dir.mkdir()
    for file in [ROOT / 'run_stage1.py', ROOT / 'run.sh', *ROOT.joinpath('src').rglob('*.py')]:
        destination = snapshot_dir / file.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(file, destination)
    result = {"success": False, "mode": args.mode, "commit": SHA, "args": vars(args) | {"output": str(output)},
              "started": datetime.datetime.now().astimezone().isoformat(), "physics_device": "cpu",
              "dt": 0.004, "policy_calls": 0, "planner_constructions": 0,
              "execution_state_writes": 0, "task_objects": 0}
    result["args"] = {k: str(v) if isinstance(v, Path) else v for k, v in result["args"].items()}
    app = None
    state_log = None
    try:
        snapshot = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.free,utilization.gpu",
                                            "--format=csv,noheader,nounits"], text=True)
        (output / "gpu_before.csv").write_text(snapshot)
        rows = [[v.strip() for v in row.split(",")] for row in snapshot.splitlines()]
        selected = next(r for r in rows if int(r[0]) == args.gpu)
        if int(selected[2]) < 16000 or int(selected[3]) > 30:
            raise RuntimeError(f"Selected GPU does not meet the conservative launch budget: {selected}")
        available = int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))
        if available < 24 * 1024 * 1024:
            raise RuntimeError("Less than 24 GiB host memory available")
        result["host_available_kib_before"] = available
        result["gpu_before"] = selected
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = selected[1]
        os.environ["HANDSON_ISAACLAB_CACHE"] = str(ROOT / "cache/handson")
        os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
        sys.path[:0] = [str(HANDSON / "handson"), os.environ['ROBODOJO_ROOT']]
        contracts = write_provenance()
        from core.common.gpu_identity import resolve_gpu_selection
        from core.common.official_launch import official_app_config
        selection = resolve_gpu_selection(args.gpu, graphics_order="kit_pci")
        result["gpu_selection"] = selection
        from isaaclab.app import AppLauncher
        launch_config = official_app_config(
            Path(os.environ['ROBODOJO_ROOT']), args.gpu, isolate_cuda=True,
            graphics_gpu=selection['graphics_gpu'], extra_extensions=('isaacsim.asset.importer.mjcf',),
            extra_kit_args=f'--/log/file={output / "kit.log"} --/app/window/width=1280 --/app/window/height=720')
        # Existing RoboDojo uses Kit fast shutdown. The shell wrapper verifies result.json.
        launch_config['fast_shutdown'] = True
        app = AppLauncher(**launch_config).app
        import numpy as np
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sensors import CameraCfg
        from isaaclab.assets import AssetBaseCfg
        from handson.sim.isaaclab import bimanual_assembly_scene as official
        from handson.sim.isaaclab.compat import mjcf_robot_root_link_path
        from pxr import Usd, UsdPhysics, PhysxSchema, PhysicsSchemaTools
        from PIL import Image

        # Native bimanual_assembly_env.py:2320-2334; GPU-only capacities are irrelevant on CPU PhysX.
        physx = sim_utils.PhysxCfg(solver_type=1, enable_enhanced_determinism=True,
            max_position_iteration_count=64, max_velocity_iteration_count=4,
            bounce_threshold_velocity=.2, friction_offset_threshold=.01, friction_correlation_distance=.00625)
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(
            dt=result["dt"], device="cpu", use_fabric=True, physx=physx,
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1., dynamic_friction=.8)))
        result['native_physx_settings'] = {k: getattr(physx, k) for k in (
            'solver_type', 'enable_enhanced_determinism', 'max_position_iteration_count',
            'max_velocity_iteration_count', 'bounce_threshold_velocity',
            'friction_offset_threshold', 'friction_correlation_distance')}
        result['use_fabric'] = True
        # CPU contact reporting needs this enabled (ContactSensor does the same).
        sim.carb_settings.set_bool('/physics/disableContactProcessing', False)
        sim.set_camera_view((1.15, -1.65, 1.85), (-0.50, 0.0, 1.1))
        manager = None
        if args.mode == "minimal":
            scene_cfg = InteractiveSceneCfg(num_envs=1, env_spacing=4, replicate_physics=False)
            cfgs = {}
            for side in ("left", "right"):
                cfg = official._robot_cfg(side, physics_backend="physx", hand_type="wuji1")
                setattr(scene_cfg, side, cfg)
                cfgs[side] = cfg
        else:
            # Match the existing RoboDojo replay launcher: its eager cuRobo
            # import requires SCM metadata absent from the shared source tree.
            # This process-only fallback uses installed distribution metadata;
            # it neither upgrades cuRobo nor constructs a planner.
            from importlib.metadata import version
            os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', version('nvidia-curobo'))
            result['curobo_scm_import_fallback'] = os.environ['SETUPTOOLS_SCM_PRETEND_VERSION']
            from rokae_wuji_stage1.robodojo_adapter import build_manager
            from env.robot_manager.robot_manager import ROBOT_CLASS_REGISTRY, ROBOT_CONFIG_REGISTRY
            original_registry = json.loads(json.dumps([ROBOT_CLASS_REGISTRY, ROBOT_CONFIG_REGISTRY]))
            manager, config = build_manager(dt=result["dt"], device="cpu")
            from omegaconf import OmegaConf
            (output / 'embodiment_config.yml').write_text(OmegaConf.to_yaml(config))
            scene_cfg = manager._get_SceneCfg(1, 4, replicate_physics=False)
            cfgs = {robot.side: robot.SceneCfg for robot in manager.robot_list}
        scene_cfg.ground = AssetBaseCfg(
            prim_path="/World/Ground", spawn=sim_utils.CuboidCfg(
                size=(20., 20., .02), collision_props=sim_utils.CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.35, .38, .42), roughness=.9)),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0., 0., -.01)))
        scene_cfg.light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2500))
        scene_cfg.inspection_camera = CameraCfg(
            prim_path="{ENV_REGEX_NS}/InspectionCamera", update_period=0.0, height=720, width=1280,
            data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=24.0, clipping_range=(0.05, 20.0)))
        scene = InteractiveScene(scene_cfg)
        robots = {side: scene[side if manager is None else f"robot{i}"] for i, side in enumerate(("left", "right"))}
        def concrete_path(cfg):
            return cfg.prim_path.replace("{ENV_REGEX_NS}", "/World/envs/env_0").replace(".*", "0")
        stage = sim.stage
        from rokae_wuji_stage1.physics_compat import fix_bases_before_play
        root_paths, overrides = fix_bases_before_play(stage, {s: concrete_path(cfgs[s]) for s in robots})
        save(output / 'base_anchor_compatibility.json', overrides)
        reports = []
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                report = PhysxSchema.PhysxContactReportAPI.Apply(prim)
                report.CreateThresholdAttr(0.0)
                reports.append(str(prim.GetPath()))
        contacts = {"headers": 0, "inter_arm_headers": 0, "min_inter_arm_separation_m": 0.0, "errors": []}
        def contact_report(headers, data):
            try:
                for header in headers:
                    contacts["headers"] += 1
                    a = str(PhysicsSchemaTools.intToSdfPath(header.actor0))
                    b = str(PhysicsSchemaTools.intToSdfPath(header.actor1))
                    lp, rp = (concrete_path(cfgs[s]) for s in ('left', 'right'))
                    if (a.startswith(lp) and b.startswith(rp)) or (a.startswith(rp) and b.startswith(lp)):
                        contacts["inter_arm_headers"] += 1
                        for point in data[header.contact_data_offset:header.contact_data_offset + header.num_contact_data]:
                            sep = float(point.separation)
                            contacts["min_inter_arm_separation_m"] = min(contacts["min_inter_arm_separation_m"], sep)
            except Exception as exc:
                if len(contacts["errors"]) < 5:
                    contacts["errors"].append(repr(exc))
        import omni.physx
        subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(contact_report)
        sim.reset()
        # Standard, one-time reset initialization. No state setter is used in the test loop.
        for robot in robots.values():
            robot.write_joint_state_to_sim(robot.data.default_joint_pos.clone(), robot.data.default_joint_vel.clone())
            robot.set_joint_position_target(robot.data.default_joint_pos.clone())
            robot.set_joint_velocity_target(robot.data.default_joint_vel.clone())
        scene.reset()
        result["initialization_joint_state_writes"] = len(robots)
        if manager is not None:
            from rokae_wuji_stage1.robodojo_adapter import bind_manager
            bind_manager(manager, scene, sim)
            assert not manager.planner and not manager.ik_solver
            assert original_registry == json.loads(json.dumps([ROBOT_CLASS_REGISTRY, ROBOT_CONFIG_REGISTRY]))
            result["global_x5_registries_unchanged"] = True
            result["adapter"] = {r.side: {"arm_indices": r.arm_joint_indices, "hand_indices": r.gripper_joint_indices,
                                           "observation_keys": [manager.process_name(r.arm_name), manager.process_name(r.gripper_name)]}
                                 for r in manager.robot_list}
        def forbidden_state_write(*unused, **kwargs):
            result["execution_state_writes"] += 1
            raise RuntimeError("State writes are prohibited after reset initialization")
        for robot in robots.values():
            for name in ("write_joint_state_to_sim", "write_joint_position_to_sim", "write_joint_velocity_to_sim",
                         "write_root_state_to_sim", "write_root_pose_to_sim", "write_root_velocity_to_sim"):
                if hasattr(robot, name):
                    setattr(robot, name, forbidden_state_write)

        canonical_indices = {}
        home = {}
        mapping = {}
        for side, robot in robots.items():
            expected = contracts[side]["canonical_names"]
            indices, names = robot.find_joints(expected, preserve_order=True)
            assert names == expected and len(robot.joint_names) == 27
            canonical_indices[side] = indices
            home[side] = robot.data.default_joint_pos.clone()
            limits = robot.data.joint_pos_limits[0].cpu().numpy()
            assert np.isfinite(limits).all() and np.all(limits[:, 0] < limits[:, 1])
            by_name = {n: i for i, n in enumerate(robot.joint_names)}
            comparisons = []
            for name in expected:
                raw = contracts[side]["xml_joint_attributes"][name]
                if "range" in raw:
                    want = np.fromstring(raw["range"], sep=" ")
                    assert np.allclose(want, limits[by_name[name]], atol=2e-5), (name, want, limits[by_name[name]])
                    comparisons.append(name)
            assert np.all(home[side][0].cpu().numpy() >= limits[:, 0] - 1e-6)
            assert np.all(home[side][0].cpu().numpy() <= limits[:, 1] + 1e-6)
            masses = robot.data.default_mass.cpu().numpy()
            assert np.isfinite(masses).all() and (masses > 0).all()
            inertias = robot.data.default_inertia.cpu().numpy().reshape(-1, 3, 3)
            assert np.isfinite(inertias).all() and (np.linalg.eigvalsh(inertias) > 0).all()
            expected_drives = {
                "joint_stiffness": [380., 380., 300., 300., 105., 105., 105.] + [8.] * 20,
                "joint_damping": [52., 52., 44., 44., 18., 18., 18.] + [.12] * 20,
                "joint_effort_limits": [140., 140., 90., 90., 35., 35., 35.] + [6.] * 20,
            }
            for key, expected_values in expected_drives.items():
                assert np.allclose(getattr(robot.data, key)[0, indices].cpu().numpy(), expected_values, atol=1e-5), key
            mapping[side] = {"physics_joint_names": list(robot.joint_names), "canonical_names": expected,
                             "canonical_to_physics_indices": indices, "joint_limits_rad": limits.tolist(),
                             "source_limit_comparisons": comparisons, "home_physics_order_rad": home[side][0].tolist(),
                             "body_names": list(robot.body_names), "masses_kg": masses.tolist(),
                             "inertias_kg_m2": inertias.tolist(),
                             "velocity_limits_rad_s": robot.data.joint_vel_limits.cpu().tolist(),
                             "stiffness": robot.data.joint_stiffness.cpu().tolist(),
                             "damping": robot.data.joint_damping.cpu().tolist(),
                             "effort_limits": robot.data.joint_effort_limits.cpu().tolist(),
                             "usd_path": cfgs[side].spawn.usd_dir,
                             "generated_mjcf": cfgs[side].spawn.asset_path,
                             "articulation_root": cfgs[side].articulation_root_prim_path}
        save(output / "joint_mapping.json", mapping)
        colliders = []
        anchors = []
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies()):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                colliders.append({"path": str(prim.GetPath()), "enabled": UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is not False})
            if prim.IsA(UsdPhysics.FixedJoint):
                joint = UsdPhysics.FixedJoint(prim)
                b0 = [str(x) for x in joint.GetBody0Rel().GetTargets()]
                b1 = [str(x) for x in joint.GetBody1Rel().GetTargets()]
                if bool(b0) != bool(b1):
                    anchors.append({"path": str(prim.GetPath()), "body0": b0, "body1": b1,
                                    "enabled": joint.GetJointEnabledAttr().Get() is not False})
        assert sum(a['enabled'] for a in anchors) == 2, anchors
        save(output / "physics_structure.json", {"world_fixed_joints": anchors, "colliders": colliders,
                                                  "contact_report_bodies": reports,
                                                  "official_self_collision_enabled": False})
        for side in robots:
            prefix = concrete_path(cfgs[side])
            count = sum(x['enabled'] and x['path'].startswith(prefix) for x in colliders)
            assert count >= 20, (side, count)
        sim.forward()
        scene.update(result['dt'])
        initial_bodies = {s: r.data.body_link_pose_w.clone() for s, r in robots.items()}
        initial_roots = {s: r.data.root_pose_w.clone() for s, r in robots.items()}
        metrics = {s: {"max_abs_joint_velocity_rad_s": 0.0, "max_home_error_rad_during_hold": 0.0,
                       "max_root_translation_drift_m": 0.0, "max_limit_violation_rad": 0.0,
                       "max_hold_body_translation_drift_m": 0.0,
                       "max_body_linear_velocity_m_s": 0.0} for s in robots}
        targets = {s: q.clone() for s, q in home.items()}
        step = 0
        phase = "hold"
        state_log = (output / "states.jsonl").open('w')

        def command_and_step():
            nonlocal step
            if manager is None:
                for s, robot in robots.items():
                    robot.set_joint_position_target(targets[s])
            else:
                from env.robot_manager.control_manager import MetaControl
                command = {}
                for r in manager.robot_list:
                    command[manager.process_name(r.arm_name)] = {"position": targets[r.side][0, r.arm_joint_indices].tolist(), "velocity": [0.] * 7}
                    command[manager.process_name(r.gripper_name)] = {"position": targets[r.side][0, r.gripper_joint_indices].tolist(), "velocity": [0.] * 20}
                manager.control_robot([MetaControl(command)])
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(result['dt'])
            step += 1
            row = {"step": step, "time_s": step * result['dt'], "phase": phase, "robots": {}}
            for s, robot in robots.items():
                q, v = robot.data.joint_pos, robot.data.joint_vel
                body = robot.data.body_link_pose_w
                body_velocity = robot.data.body_vel_w
                assert torch.isfinite(q).all() and torch.isfinite(v).all() and torch.isfinite(body).all() and torch.isfinite(body_velocity).all()
                drift = float(torch.linalg.vector_norm(robot.data.root_pos_w - initial_roots[s][:, :3], dim=-1).max())
                lim = robot.data.joint_pos_limits
                violation = float(torch.maximum(lim[..., 0] - q, q - lim[..., 1]).clamp_min(0).max())
                m = metrics[s]
                m['max_abs_joint_velocity_rad_s'] = max(m['max_abs_joint_velocity_rad_s'], float(v.abs().max()))
                m['max_root_translation_drift_m'] = max(m['max_root_translation_drift_m'], drift)
                m['max_limit_violation_rad'] = max(m['max_limit_violation_rad'], violation)
                m['max_body_linear_velocity_m_s'] = max(m['max_body_linear_velocity_m_s'], float(body_velocity[..., :3].norm(dim=-1).max()))
                if phase == 'hold':
                    m['max_home_error_rad_during_hold'] = max(m['max_home_error_rad_during_hold'], float((q-home[s]).abs().max()))
                    body_drift = float((body[..., :3]-initial_bodies[s][..., :3]).norm(dim=-1).max())
                    m['max_hold_body_translation_drift_m'] = max(m['max_hold_body_translation_drift_m'], body_drift)
                    assert body_drift < .01, (s, m)
                assert drift < .001 and violation < .002 and float(v.abs().max()) < 10.0, (s, m)
                row['robots'][s] = {'positions_rad': q[0].tolist(), 'velocities_rad_s': v[0].tolist(),
                                    'targets_rad': targets[s][0].tolist()}
            if step % 25 == 0:
                state_log.write(json.dumps(row, allow_nan=False) + '\n')

        camera = scene['inspection_camera']
        def screenshot(name, eye):
            camera.set_world_poses_from_view(torch.tensor([eye], device='cpu'), torch.tensor([[-.50, 0., 1.10]], device='cpu'))
            for _ in range(10):
                sim.render()
                camera.update(result['dt'], force_recompute=True)
            rgb = camera.data.output['rgb'][0].detach().cpu().numpy()[..., :3]
            assert rgb.shape == (720, 1280, 3) and np.std(rgb) > 3
            Image.fromarray(rgb.astype(np.uint8)).save(output / name)

        def verify_fk(filename):
            from rokae_wuji_stage1.contract import source_fk
            from scipy.spatial.transform import Rotation
            report = {}
            for s, robot in robots.items():
                source = source_fk(s, dict(zip(robot.joint_names, robot.data.joint_pos[0].tolist())))
                poses = robot.data.body_link_pose_w[0].cpu().numpy()
                errors = []
                for name, pose in zip(robot.body_names, poses):
                    expected = source[name]
                    position_error = float(np.linalg.norm(expected[:3, 3] - pose[:3]))
                    actual_rotation = Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
                    rotation_error = float(Rotation.from_matrix(expected[:3, :3].T @ actual_rotation).magnitude())
                    errors.append({'body': name, 'position_error_m': position_error, 'orientation_error_rad': rotation_error})
                report[s] = {'errors': errors, 'measured_link_poses_xyz_wxyz': poses.tolist()}
                assert max(x['position_error_m'] for x in errors) < 2e-4, report[s]
                assert max(x['orientation_error_rad'] for x in errors) < 2e-3, report[s]
            save(output / filename, report)

        for _ in range(round(args.hold_seconds / result['dt'])):
            command_and_step()
        for s in robots:
            assert metrics[s]['max_home_error_rad_during_hold'] < .03, metrics[s]
        verify_fk('initial_fk_validation.json')
        screenshot('model_front.png', (1.15, -1.65, 1.85))
        screenshot('model_reverse.png', (.55, 1.65, 1.85))
        save(output / 'initial_hold_metrics.json', metrics)
        result['control_probes'] = []
        if args.control_probe:
            phase = 'small_joint_target_probe'
            for s, robot in robots.items():
                for name, idx in zip(contracts[s]['canonical_names'], canonical_indices[s]):
                    start = float(robot.data.joint_pos[0, idx])
                    nominal = float(home[s][0, idx])
                    lo, hi = robot.data.joint_pos_limits[0, idx].tolist()
                    offset = .01 if nominal + .01 < hi - .001 else -.01
                    assert lo + .001 < nominal + offset < hi - .001
                    targets[s][0, idx] = nominal + offset
                    peak = 0.0
                    for _ in range(100):
                        command_and_step()
                        peak = max(peak, abs(float(robot.data.joint_pos[0, idx]) - start))
                    passed = peak >= .002
                    result['control_probes'].append({'side': s, 'joint': name, 'physics_index': idx,
                                                     'target_offset_rad': offset, 'measured_peak_motion_rad': peak, 'passed': passed})
                    targets[s][0, idx] = nominal
                    for _ in range(100):
                        command_and_step()
                    if not passed:
                        raise RuntimeError(f'Joint did not respond to a real motor target: {s}/{name}, motion={peak}')
        phase = 'final_hold'
        for _ in range(500):
            command_and_step()
        result['final_home_error_rad'] = {s: float((r.data.joint_pos-home[s]).abs().max()) for s, r in robots.items()}
        assert max(result['final_home_error_rad'].values()) < .03
        assert not contacts['errors'], contacts
        assert contacts['min_inter_arm_separation_m'] > -.003, contacts
        verify_fk('final_fk_validation.json')
        screenshot('model_final.png', (1.15, -1.65, 1.85))
        stage.Export(str(output / 'scene.usda'))
        state_log.close()
        result.update(success=True, physics_steps=step, simulated_seconds=step*result['dt'],
                      metrics=metrics, contacts=contacts, joint_count=sum(len(r.joint_names) for r in robots.values()),
                      runtime_state_write_guard=True, robot_root_paths=root_paths,
                      notes=['Official PhysX gravity-disabled robot drives retained.',
                             'Official default self-collision=False retained; no general self-collision certification.',
                             'No task object or grasp attachment is present.'])
        save(output / 'result.json', result)
        print('STAGE1_RESULT ' + json.dumps(result), flush=True)
    except Exception:
        result['error'] = traceback.format_exc()
        (output / 'failure.txt').write_text(result['error'])
        save(output / 'result.json', result)
        print(result['error'], flush=True)
        raise
    finally:
        if state_log is not None:
            state_log.close()
        if app is not None:
            # Supported Kit immediate shutdown avoids a headless Replicator cleanup hang.
            # The test results and all recording streams have already been written and closed.
            app.close(skip_cleanup=True)
        fcntl.flock(lock, fcntl.LOCK_UN)


if __name__ == '__main__':
    main()
