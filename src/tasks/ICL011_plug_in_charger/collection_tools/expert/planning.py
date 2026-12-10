"""Body pinch and blade insertion using measured slot profiles and shared X5 IK."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import itertools
import json
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT.parents[1]))
PARKING = [[-np.pi / 2, 0, 0, 0, 0, 0], [np.pi / 2, 0, 0, 0, 0, 0]]

def robot_configs(metadata):
    configs = metadata.get('robot_configs')
    if not configs or len(configs) != 2:
        raise ValueError('Official scene metadata must provide both robot_configs')
    return configs
from core.common.x5_kinematics import X5Kinematics

class T11Kinematics(X5Kinematics):

    def solve(self, position, rotation, seed, max_joint_step=None):
        q = super().solve(position, rotation, seed, max_joint_step=max_joint_step)
        from scipy.optimize import least_squares
        bounds = np.array(self.bounds, dtype=float).T.copy()
        if max_joint_step is not None:
            bounds[0] = np.maximum(bounds[0], np.asarray(seed) - max_joint_step)
            bounds[1] = np.minimum(bounds[1], np.asarray(seed) + max_joint_step)

        def residual(value):
            transform = self.fk(value)
            return np.r_[transform[:3, 3] - position, 0.15 * Rotation.from_matrix(rotation @ transform[:3, :3].T).as_rotvec()]
        actual = self.fk(q)
        position_error = np.linalg.norm(actual[:3, 3] - position)
        angle_error = np.linalg.norm(Rotation.from_matrix(rotation @ actual[:3, :3].T).as_rotvec())
        max_position_error = 8e-05
        max_angle_error = np.radians(0.05)
        if position_error > max_position_error or angle_error > max_angle_error:
            q = least_squares(residual, np.clip(q, bounds[0] + 1e-10, bounds[1] - 1e-10), bounds=bounds, max_nfev=300, ftol=1e-13, xtol=1e-13, gtol=1e-13).x
            actual = self.fk(q)
            position_error = np.linalg.norm(actual[:3, 3] - position)
            angle_error = np.linalg.norm(Rotation.from_matrix(rotation @ actual[:3, :3].T).as_rotvec())
        if position_error > max_position_error or angle_error > max_angle_error:
            raise RuntimeError(f'T11 IK accuracy insufficient: {position_error:.6f} m / {np.degrees(angle_error):.4f} deg')
        return q

def rotation(q):
    return Rotation.from_quat(np.roll(q, -1)).as_matrix()

def quaternion(r):
    return np.roll(Rotation.from_matrix(r).as_quat(), 1).tolist()

def catalog():
    return _public_loads((ROOT / 'assets/geometry/charger_socket.json').read_text())

def corners(bounds):
    return np.array(list(itertools.product(*zip(*np.asarray(bounds)))))

def seated_pose(socket, pair, flip, geometry, above=0.0):
    sr = rotation(socket['quaternion_wxyz'])
    sp = np.asarray(socket['position_m'])
    relative = Rotation.from_euler('z', flip * np.pi).as_matrix() @ Rotation.from_euler('x', np.pi / 2).as_matrix()
    local = np.r_[pair['center_xy_m'], geometry['socket_surface_z_m'] + above]
    return (sp + sr @ local, sr @ relative)

def candidate(metadata, arm, pair, flip, sign, geometry, repo, free_transport=False):
    (charger, socket) = (metadata['objects'][name] for name in ('charger', 'socket'))
    (p0, r0) = (np.asarray(charger['position_m']), rotation(charger['quaternion_wxyz']))
    (grasp, tcp) = (np.asarray(geometry['grasp_local_m']), np.asarray(geometry['tcp_link6_m']))
    down = np.array([0.0, 0.0, -1.0])
    close = np.array([sign, 0.0, 0.0])
    local_tool = np.column_stack([down, close, np.cross(down, close)])
    er0 = r0 @ local_tool
    ep0 = p0 + r0 @ grasp - er0 @ tcp
    (pf, rf) = seated_pose(socket, pair, flip, geometry)
    reference = metadata.get('route_reference', {})
    high = max(reference.get('clearance_height_m', 0.96), p0[2] + reference.get('pickup_clearance_m', 0.18), pf[2] + reference.get('socket_clearance_m', 0.16))
    lift = p0 + [0, 0, reference.get('lift_height_m', 0.12)]
    free = p0.copy()
    free[2] = high
    (entry, _) = seated_pose(socket, pair, flip, geometry, above=0.035)
    (mouth, _) = seated_pose(socket, pair, flip, geometry, above=0.0155)
    tool = rf @ local_tool
    tool_relative = tool_mesh_vertices(str(repo), 0.021) @ tool.T + rf @ grasp - tool @ tcp
    charger_relative = corners(geometry['charger_bounds_m']) @ rf.T
    shell_top = np.max((corners(geometry['socket_bounds_m']) @ rotation(socket['quaternion_wxyz']).T + socket['position_m'])[:, 2])
    low_z = max(entry[2] + 0.01, shell_top + 0.015 - min(tool_relative[:, 2].min(), charger_relative[:, 2].min()))
    lowered = free.copy()
    lowered[2] = low_z
    mount = robot_configs(metadata)[arm]
    free_ee = free + rf @ grasp - tool @ tcp
    shift_y = max(0.0, mount['default_root_pos'][1] + 0.2 - free_ee[1])
    clear_base = free.copy()
    clear_base[1] += shift_y
    lowered[1] += shift_y
    pre = entry.copy()
    pre[2] = low_z
    targets = [('lift', lift, r0), ('raise_clear', free, r0), ('orient_pins_down', free, rf), ('clear_pickup_base', clear_base, rf), ('lower_beside_socket', lowered, rf), ('transfer_low_above_socket', pre, rf), ('align_socket', entry, rf), ('approach_holes', mouth, rf), ('insert', pf, rf)]
    if free_transport:
        over_socket = entry.copy()
        over_socket[2] = high
        targets = [('lift', lift, r0), ('raise_clear', free, r0), ('orient_pins_down', free, rf), ('transfer_above_socket', over_socket, rf), ('align_socket', entry, rf), ('approach_holes', mouth, rf), ('insert', pf, rf)]
    points = [{'phase': 'enter_frame', 'ee_position_m': (ep0 + [0, 0, 0.1]).tolist(), 'ee_quaternion_wxyz': quaternion(er0), 'cartesian': False, 'grip_m': 0.044}, {'phase': 'approach_body', 'ee_position_m': ep0.tolist(), 'ee_quaternion_wxyz': quaternion(er0), 'cartesian': True, 'grip_m': 0.044}]
    for (phase, p, r) in targets:
        er = r @ local_tool
        points.append({'phase': phase, 'object_position_m': p.tolist(), 'object_quaternion_wxyz': quaternion(r), 'ee_position_m': (p + r @ grasp - er @ tcp).tolist(), 'ee_quaternion_wxyz': quaternion(er), 'cartesian': True, 'grip_m': geometry['grip_closed_command_m']})
    return {'arm': arm, 'socket_pair': pair['name'], 'pair': pair, 'flip': flip, 'grasp_sign': sign, 'grasp_local_m': grasp.tolist(), 'tool_rotation_in_object': local_tool.tolist(), 'planning_socket_state': {key: list(socket[key]) for key in ('position_m', 'quaternion_wxyz')}, 'waypoints': points}

@lru_cache(maxsize=2)
def tool_mesh_vertices(repo, grip):
    from core.common.asset_paths import asset_root
    import trimesh
    vertices = [trimesh.load(asset_root(Path(repo)) / 'Robots/x5/meshes/link6.STL').vertices]
    for (name, side) in (('link7', 1), ('link8', -1)):
        mesh = trimesh.load(asset_root(Path(repo)) / f'Robots/x5/meshes/{name}.STL')
        vertices.append(mesh.vertices + [0.08657, (0.024896 if side == 1 else -0.0249) + side * grip, -0.0002436])
    return np.concatenate(vertices)

def clearance_check(plan, geometry, repo, check_linear_sweep=True):
    body = corners(geometry['charger_bounds_m'])
    old = None
    for point in plan['waypoints']:
        (ep, er) = (np.asarray(point['ee_position_m']), rotation(point['ee_quaternion_wxyz']))
        tool = tool_mesh_vertices(str(repo), 0.044 if point['phase'] in ('enter_frame', 'approach_body') else 0.021)
        if np.min((tool @ er.T + ep)[:, 2]) < 0.767:
            raise ValueError('Finger or palm table collision: ' + point['phase'])
        if 'object_position_m' not in point:
            continue
        (p, r) = (np.asarray(point['object_position_m']), rotation(point['object_quaternion_wxyz']))
        minimum = 0.7648 if point['phase'] == 'place_socket' else 0.766
        if np.min((body @ r.T + p)[:, 2]) < minimum:
            raise ValueError('Charger table collision: ' + point['phase'])
        if old is not None and check_linear_sweep:
            (oldp, oldr) = old
            slerp = Slerp([0, 1], Rotation.from_matrix([oldr, r]))
            for u in np.linspace(0, 1, 17):
                if np.min((body @ slerp(u).as_matrix().T + oldp * (1 - u) + p * u)[:, 2]) < minimum:
                    raise ValueError('Charger swept table collision')
        old = (p, r)

def solve_candidate(plan, kine, geometry, repo, continuous):
    from core.common.x5_kinematics import cartesian_joint_path
    seed = np.array([-0.64, 1.4, 1.24, -1.41, 0.0, 0.93])
    if plan['arm'] == 1:
        seed *= [-1, 1, 1, 1, -1, -1]
    endpoints = []
    segments = []
    for (index, point) in enumerate(plan['waypoints']):
        (p, r) = (np.asarray(point['ee_position_m']), rotation(point['ee_quaternion_wxyz']))
        if index and continuous:
            t = kine.fk(seed)
            try:
                path = cartesian_joint_path(kine, t[:3, 3], t[:3, :3], p, r, seed, seconds=0.4)
            except RuntimeError as exc:
                raise RuntimeError(point['phase'] + ': ' + str(exc)) from exc
            tool = tool_mesh_vertices(str(repo), 0.044 if index == 1 else 0.0178 if plan.get('object') == 'socket' else 0.021)
            for q in path[::max(1, len(path) // 20)] + [path[-1]]:
                transform = kine.fk(q)
                if np.min((tool @ transform[:3, :3].T + transform[:3, 3])[:, 2]) < 0.766:
                    raise ValueError('Swept tool table collision: ' + point['phase'])
            increments = np.diff(np.vstack([seed, *path]), axis=0)
            segments.append({'phase': point['phase'], 'samples': len(path), 'max_joint_increment_rad': float(np.max(np.abs(increments)))})
            seed = path[-1]
        else:
            seed = kine.solve(p, r, seed)
        endpoints.append(seed.tolist())
    plan['endpoint_joints_rad'] = endpoints
    plan['continuous_paths'] = segments
    return plan

def plan_episode(metadata, repo, continuous=True, route_solver=None):
    from core.common.asset_paths import asset_root
    from core.common.x5_kinematics import X5Kinematics
    geometry = catalog()
    configs = robot_configs(metadata)
    kines = [T11Kinematics(asset_root(Path(repo)) / 'Robots/x5/X5A.urdf', c['default_root_pos'], c['default_root_rot']) for c in configs]
    options = []
    charger = metadata['objects']['charger']
    socket = metadata['objects']['socket']
    for (arm, pair, flip, sign) in itertools.product(range(2), geometry['socket_pairs'], range(2), (1, -1)):
        (p, _) = seated_pose(socket, pair, flip, geometry)
        base = np.asarray(configs[arm]['default_root_pos'])
        cost = np.linalg.norm(p - base) + np.linalg.norm(np.asarray(charger['position_m']) - base)
        options.append((float(cost), arm, pair, flip, sign))
    preferred = metadata.get('route_reference', {}).get('charger')
    if preferred:
        options.sort(key=lambda option: (option[1] != preferred['arm'], option[4] != preferred['grasp_sign'], option[3] != preferred['flip'], option[2]['name'] != preferred['socket_pair'], option[0]))
    else:
        options.sort(key=lambda option: option[0])
    diagnostics = []
    for (_, arm, pair, flip, sign) in options:
        try:
            plan = candidate(metadata, arm, pair, flip, sign, geometry, repo, free_transport=route_solver is not None)
            clearance_check(plan, geometry, repo, check_linear_sweep=route_solver is None)
            (route_solver or solve_candidate)(plan, kines[arm], geometry, repo, continuous)
            return {'status': 'planned', 'source_layout': metadata['source_layout'], 'seed': metadata.get('seed'), 'plan': plan, 'diagnostics': diagnostics, 'continuous_ik_checked': continuous, 'layout_resampled': False, 'physical_execution': 'not_run', 'collision_scope': 'sampled charger/table and native finger+palm meshes/table; no full robot collision certification'}
        except (RuntimeError, ValueError) as exc:
            diagnostics.append({'arm': arm, 'pair': pair['name'], 'flip': flip, 'grasp_sign': sign, 'reason': str(exc)})
    return {'status': 'planning_failed', 'failure': 'No continuous body-grasp-to-socket path', 'source_layout': metadata['source_layout'], 'layout_resampled': False, 'diagnostics': diagnostics}

def socket_transfer_targets(metadata, geometry):
    """Try the historical center, then placements relative to the native mounts."""
    height = 0.765 - geometry['socket_bounds_m'][0][2]
    targets = [np.array([0.0, -0.02, height])]
    center = np.mean([config['default_root_pos'] for config in robot_configs(metadata)], axis=0)
    reference = metadata.get('route_reference') or {}
    if reference.get('socket_transfer'):
        target = np.array(reference['socket_transfer']['target_position_m'], float)
        target[2] = height
        targets = [target]
        adapted = target.copy()
        adapted[:2] += center[:2] - np.asarray(reference['source_mount_center_m'])[:2]
        if not np.allclose(adapted, target, atol=1e-09, rtol=0.0):
            targets.append(adapted)
    for forward_distance in (0.35, 0.3, 0.25):
        target = np.array([center[0], center[1] + forward_distance, height])
        if not any((np.allclose(target, previous, atol=1e-09, rtol=0.0) for previous in targets)):
            targets.append(target)
    return targets

def plan_socket_transfer(metadata, repo, continuous=True, route_solver=None, targets=None):
    """Grasp the dynamic power strip and place it centrally using the nearer arm."""
    from core.common.asset_paths import asset_root
    from core.common.x5_kinematics import X5Kinematics
    import copy
    geometry = catalog()
    socket = metadata['objects']['socket']
    (p0, r0) = (np.asarray(socket['position_m']), rotation(socket['quaternion_wxyz']))
    configs = robot_configs(metadata)
    arms = sorted(range(2), key=lambda i: np.linalg.norm(p0 - np.asarray(configs[i]['default_root_pos'])))
    preferred = metadata.get('route_reference', {}).get('socket_transfer')
    signs = (1, -1)
    target_rotation = r0
    if preferred:
        arms.sort(key=lambda arm: arm != preferred['arm'])
        signs = (preferred['grasp_sign'], -preferred['grasp_sign'])
        target_rotation = rotation(preferred['target_quaternion_wxyz'])
    targets = socket_transfer_targets(metadata, geometry) if targets is None else targets
    grasp = np.array([0.01, 0.0, 0.0125])
    tcp = np.asarray(geometry['tcp_link6_m'])
    diagnostics = []
    for (target, arm, sign) in itertools.product(targets, arms, signs):
        clearance = metadata.get('route_reference', {}).get('initial_charger_clearance_m', 0.0)
        if clearance:
            charger = metadata['objects']['charger']
            cb = corners(geometry['charger_bounds_m']) @ rotation(charger['quaternion_wxyz']).T + np.asarray(charger['position_m'])
            sb = corners(geometry['socket_bounds_m']) @ target_rotation.T + target
            separation = np.maximum(cb.min(0)[:2] - sb.max(0)[:2], sb.min(0)[:2] - cb.max(0)[:2])
            if not np.any(separation >= clearance):
                diagnostics.append({'stage': 'socket_staging_clearance', 'target_position_m': target.tolist(), 'required_xy_gap_m': clearance})
                continue
        down = np.array([0.0, 0.0, -1.0])
        close = np.array([0.0, float(sign), 0.0])
        local_tool = np.column_stack([down, close, np.cross(down, close)])
        tool0 = r0 @ local_tool
        ep0 = p0 + r0 @ grasp - tool0 @ tcp
        high = p0 + [0, 0, 0.08]
        over = target + [0, 0, 0.08]
        points = [{'phase': 'enter_frame', 'ee_position_m': (ep0 + [0, 0, 0.1]).tolist(), 'ee_quaternion_wxyz': quaternion(tool0), 'cartesian': False, 'grip_m': 0.044}, {'phase': 'approach_socket_body', 'ee_position_m': ep0.tolist(), 'ee_quaternion_wxyz': quaternion(tool0), 'cartesian': True, 'grip_m': 0.044}]
        transport = [('lift_socket', high, r0)]
        if np.linalg.norm(Rotation.from_matrix(target_rotation @ r0.T).as_rotvec()) > 1e-06:
            transport.append(('orient_socket', high, target_rotation))
        transport.extend([('transfer_socket', over, target_rotation), ('place_socket', target, target_rotation)])
        for (phase, p, r) in transport:
            tool = r @ local_tool
            points.append({'phase': phase, 'object_position_m': p.tolist(), 'object_quaternion_wxyz': quaternion(r), 'ee_position_m': (p + r @ grasp - tool @ tcp).tolist(), 'ee_quaternion_wxyz': quaternion(tool), 'cartesian': True, 'grip_m': 0.0165})
        plan = {'arm': arm, 'grasp_sign': sign, 'object': 'socket', 'grasp_local_m': grasp.tolist(), 'tool_rotation_in_object': local_tool.tolist(), 'waypoints': points, 'closed_command_m': 0.0165, 'target_position_m': target.tolist(), 'target_quaternion_wxyz': quaternion(target_rotation)}
        try:
            geo = copy.deepcopy(geometry)
            geo['charger_bounds_m'] = geometry['socket_bounds_m']
            clearance_check(plan, geo, repo, check_linear_sweep=route_solver is None)
            kine = T11Kinematics(asset_root(Path(repo)) / 'Robots/x5/X5A.urdf', configs[arm]['default_root_pos'], configs[arm]['default_root_rot'])
            (route_solver or solve_candidate)(plan, kine, geo, repo, continuous)
            return {'status': 'planned', 'plan': plan, 'diagnostics': diagnostics}
        except (RuntimeError, ValueError) as exc:
            diagnostics.append({'arm': arm, 'grasp_sign': sign, 'target_position_m': target.tolist(), 'reason': str(exc)})
    return {'status': 'planning_failed', 'failure': 'No physical socket-transfer route', 'diagnostics': diagnostics}
plan_charger = plan_episode

def plan_episode(metadata, repo, continuous=True, route_solver=None):
    import copy
    objects = metadata['objects']
    needs_transfer = not metadata.get('direct_route_first', False) and (bool(metadata.get('route_reference', {}).get('socket_transfer')) or abs(objects['charger']['position_m'][0] - objects['socket']['position_m'][0]) > 0.55)
    direct_diagnostics = []
    if not needs_transfer:
        direct = plan_charger(metadata, repo, continuous, route_solver=route_solver)
        if direct['status'] == 'planned':
            direct['socket_transfer'] = None
            return direct
        direct_diagnostics = direct['diagnostics']
    attempts = []
    last_charger_failure = None
    transfer_diagnostics = []
    for target in socket_transfer_targets(metadata, catalog()):
        transfer = plan_socket_transfer(metadata, repo, continuous, route_solver=route_solver, targets=[target])
        transfer_diagnostics.extend(transfer['diagnostics'])
        attempt = {'target_position_m': target.tolist(), 'transfer_status': transfer['status'], 'transfer_diagnostics': transfer['diagnostics']}
        attempts.append(attempt)
        if transfer['status'] != 'planned':
            continue
        adapted = copy.deepcopy(metadata)
        adapted['objects']['socket'].update(position_m=transfer['plan']['target_position_m'], quaternion_wxyz=transfer['plan']['target_quaternion_wxyz'])
        result = plan_charger(adapted, repo, continuous, route_solver=route_solver)
        attempt.update(charger_status=result['status'], charger_diagnostics=result['diagnostics'])
        result['socket_transfer'] = transfer['plan']
        result['direct_route_diagnostics'] = direct_diagnostics
        result['socket_transfer_diagnostics'] = transfer_diagnostics.copy()
        result['initial_layout_preserved_until_motor_execution'] = True
        result['combined_route_attempts'] = copy.deepcopy(attempts)
        if result['status'] == 'planned':
            return result
        last_charger_failure = result
    if last_charger_failure is not None:
        last_charger_failure['combined_route_attempts'] = attempts
        return last_charger_failure
    return {'status': 'planning_failed', 'failure': 'No physical socket-transfer route', 'source_layout': metadata['source_layout'], 'diagnostics': transfer_diagnostics, 'direct_route_diagnostics': direct_diagnostics, 'combined_route_attempts': attempts, 'layout_resampled': False}
