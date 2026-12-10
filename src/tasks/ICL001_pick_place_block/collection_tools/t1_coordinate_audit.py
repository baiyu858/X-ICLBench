"""Compare live PhysX, USD, URDF and planner coordinate frames before motion."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import sys as _shared_sys
from pathlib import Path as _SharedPath
_shared_sys.path.insert(0, str(_SharedPath(__file__).resolve().parents[3]))
import importlib.util
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from oracle.embodiment import GRIPPER_CENTER_IN_LINK6_M, FINGER_COLLISION_X_LINK6_M
from smoke_scene import _jsonable, _numeric_vector
from scene_helpers.pick_place_t12_scene import load_profile
ROOT = Path(__file__).resolve().parents[1]

def pose_matrix(pose):
    values = np.asarray(_jsonable(pose), dtype=float).reshape(-1)
    if values.size != 7 or not np.isfinite(values).all():
        raise ValueError('Expected finite xyz+wxyz pose')
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat(np.roll(values[3:], -1)).as_matrix()
    result[:3, 3] = values[:3]
    return result

def pose_error(actual, expected):
    return {'position_error_m': float(np.linalg.norm(actual[:3, 3] - expected[:3, 3])), 'rotation_error_rad': float(Rotation.from_matrix(actual[:3, :3] @ expected[:3, :3].T).magnitude())}

def audit_runtime_coordinates(task, pose_report, output):
    from pxr import UsdGeom
    (profile, mounts) = load_profile()
    manager = task.robot_manager
    scene = task.scene_manager
    stage = scene.stage
    cache = UsdGeom.XformCache()
    origin = np.asarray(pose_report['environment']['origin_world_xyz'])
    (checks, errors) = ({}, [])

    def compare(name, actual, expected, position_tolerance=0.002, rotation_tolerance=0.02):
        value = pose_error(actual, expected)
        value['passed'] = value['position_error_m'] <= position_tolerance and value['rotation_error_rad'] <= rotation_tolerance
        checks[name] = value
        if not value['passed']:
            errors.append(name)

    def scalar(name, actual, expected, tolerance=1e-05):
        passed = bool(np.allclose(actual, expected, atol=tolerance, rtol=0))
        checks[name] = {'actual': _jsonable(actual), 'expected': _jsonable(expected), 'passed': passed}
        if not passed:
            errors.append(name)

    def usd_pose(path):
        return np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path))).T
    for (label, obj) in pose_report['objects'].items():
        world = pose_matrix(obj['actual_pose_world_xyz_wxyz'])
        env = pose_matrix(obj['actual_pose_env_xyz_wxyz'])
        expected = world.copy()
        expected[:3, 3] -= origin
        compare(f'object/{label}/world_to_env', env, expected, 1e-06, 1e-06)
        compare(f'object/{label}/physics_to_usd', world, usd_pose(obj['prim_path']))
        compare(f'object/{label}/local_to_env', pose_matrix(obj['actual_pose_prim_local_xyz_wxyz']), env)
        declared = obj.get('declared_pose_env_xyz_wxyz')
        if declared is not None:
            compare(f'object/{label}/position_to_layout', env, pose_matrix(declared), 0.02, np.pi)
    helper_path = _PublicPath(_public_path('${XICLBENCH_TASK_ROOT}/runtime/shared_runtime/x5_kinematics.py'))
    spec = importlib.util.spec_from_file_location('t1_audit_kinematics', helper_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    robots = {}
    for (index, arm) in enumerate(('left', 'right')):
        try:
            robot = manager.get_robot_by_arm_name(arm + '_arm')
            base = _numeric_vector(manager.get_link_pose(robot, robot.base_link, env_idx_list=[0], is_relative=True)[0], expected_length=7, name=arm + ' base')
            ee = _numeric_vector(manager.get_real_endpose(robot, env_idx_list=[0], is_relative=True)[0], expected_length=7, name=arm + ' EE')
            entity = _numeric_vector(robot.entity_origin_pose, expected_length=7, name=arm + ' entity')
            expected = mounts[index]['default_root_pos'] + mounts[index]['default_root_rot']
            scalar(f'robot/{arm}/policy_to_physical_rotation', robot.delta_matrix, np.eye(3))
            compare(f'robot/{arm}/base_to_official_mount', pose_matrix(base), pose_matrix(expected))
            compare(f'robot/{arm}/entity_to_actual_base', pose_matrix(entity), pose_matrix(base))
            joint_values = _numeric_vector(manager.get_joint(robot, env_idx_list=[0])[0], expected_length=6, name=arm + ' joints')
            joints = dict(zip(robot.arm_joints_name, joint_values))
            q = [joints[f'joint{i}'] for i in range(1, 7)]
            kine = module.X5Kinematics(robot.urdf_path, base[:3], base[3:])
            compare(f'robot/{arm}/urdf_fk_to_actual_ee', kine.fk(q), pose_matrix(ee))
            planner = manager.ik_solver[robot.robot_name]
            current = planner._build_joint_state(joint_values)
            kin = planner.motion_planner.compute_kinematics(current)
            tool = kin.tool_poses.to_dict()[planner.ee_link]
            planned_pose = np.asarray(_jsonable(tool.position)).reshape(-1).tolist() + np.asarray(_jsonable(tool.quaternion)).reshape(-1).tolist()
            expected_planner = np.linalg.inv(pose_matrix(entity)) @ pose_matrix(ee)
            expected_planner[:3, 3] += np.asarray(planner.frame_bias)
            compare(f'robot/{arm}/planner_fk_to_actual_ee', pose_matrix(planned_pose), expected_planner)
            robots[arm] = {'actual_base_pose_env': base, 'configured_entity_pose_env': entity, 'actual_ee_pose_env': ee, 'joint_positions_by_name': joints, 'planner_config': str(planner.yml_path), 'planner_scene': _jsonable(planner.scene_model)}
        except Exception as exc:
            errors.append(f'robot/{arm}/audit_exception')
            robots[arm] = {'error': f'{type(exc).__name__}: {exc}'}
    try:
        names = list(task.camera_manager.camera_names[0])
        camera = task.camera_manager.cameras[0][names.index('cam_head')]
        prim = camera.prim
        usd_camera = UsdGeom.Camera(prim)
        expected_camera = pose_matrix(profile['camera']['position'] + profile['camera']['quaternion_wxyz'])
        expected_camera[:3, 3] += origin
        compare('camera/world_pose_to_current_official_profile', usd_pose(prim.GetPath()), expected_camera)
        scalar('camera/focal_length_to_current_official_profile', usd_camera.GetFocalLengthAttr().Get(), profile['camera']['focal_length_mm'])
        scalar('camera/horizontal_aperture_to_current_official_profile', usd_camera.GetHorizontalApertureAttr().Get(), profile['horizontal_aperture_mm'])
        scalar('camera/vertical_aperture_to_current_official_profile', usd_camera.GetVerticalApertureAttr().Get(), profile['vertical_aperture_mm'])
        scalar('camera/resolution_to_current_official_profile', camera.get_resolution(), profile['camera']['resolution'])
        scalar('camera/clipping_to_current_official_profile', usd_camera.GetClippingRangeAttr().Get(), [0.03, 10])
    except Exception as exc:
        errors.append('camera/audit_exception')
        checks['camera/audit_exception'] = str(exc)
    table = stage.GetPrimAtPath(f'{scene.env_roots[0]}/Table')
    bounds = UsdGeom.BBoxCache(0, ['default', 'render']).ComputeWorldBound(table).ComputeAlignedRange()
    scalar('support/native_official_table_top', bounds.GetMax()[2] - origin[2], 0.765)
    scalar('stage/metres_per_unit', UsdGeom.GetStageMetersPerUnit(stage), 1.0)
    target_z = pose_report['objects']['target']['actual_pose_env_xyz_wxyz'][2]
    clearance = target_z + GRIPPER_CENTER_IN_LINK6_M[0] - FINGER_COLLISION_X_LINK6_M[1] - 0.765
    checks['grasp/finger_clearance'] = {'clearance_m': clearance, 'tcp_in_link6_m': GRIPPER_CENTER_IN_LINK6_M, 'passed': clearance > 0.005}
    if clearance <= 0.005:
        errors.append('grasp/finger_clearance')
    result = {'passed': not errors, 'errors': errors, 'checks': checks, 'robots': robots, 'objects': pose_report['objects'], 'units': 'metres; xyz+wxyz', 'physical_pick_place_verified': False}
    Path(output).write_text(json.dumps(result, indent=2) + '\n')
    print('[T1 COORDINATE AUDIT] ' + json.dumps({'passed': result['passed'], 'errors': errors, 'report': str(output)}), flush=True)
    if errors:
        raise RuntimeError(f'T1 coordinate audit failed: {errors}; report: {output}')
    return result
