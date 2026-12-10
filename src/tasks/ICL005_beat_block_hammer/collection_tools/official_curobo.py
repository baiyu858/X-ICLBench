"""Official RoboDojo cuRobo route planning for T05 hammer strikes.

The module is deliberately scene-agnostic: a T05 episode supplies the native
RoboDojo environment, the hammer and block world poses, and the selected arm.
Every motion segment is planned through the native RobotManager planner; there
is no IK or Cartesian interpolation fallback.
"""
from __future__ import annotations
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from contextlib import contextmanager
from core.common.native_curobo import NativeCuroboBackend
from core.common.curobo_planning import resample_path
from .attempt_diagnostics import checkpoint
from .motion_profile import duration, motion_profile

@contextmanager
def single_episode_planner_initialization():
    """Defer unused batch/alternate-mode warmup in this process only.

    T05 calls the single pose planner, which retains its native warmup and
    collision configuration. Other modes can still initialize on first use.
    """
    from env.planner_manager.curobo_planner import BatchMotionPlanner, CuroboPlanner
    batch_warmup = BatchMotionPlanner.warmup
    alternate_warmup = CuroboPlanner._prewarm_alternate_modes
    build_config = CuroboPlanner._build_motion_planner_cfg

    def eager_config(self, *args, **kwargs):
        self.use_cuda_graph = False
        import os
        if os.environ.get('T05_NATIVE_GRAPH') == '1':
            self.use_graph_planner = True
        return build_config(self, *args, **kwargs)
    CuroboPlanner._build_motion_planner_cfg = eager_config
    BatchMotionPlanner.warmup = lambda *args, **kwargs: None
    CuroboPlanner._prewarm_alternate_modes = lambda self: None
    try:
        yield
    finally:
        BatchMotionPlanner.warmup = batch_warmup
        CuroboPlanner._prewarm_alternate_modes = alternate_warmup
        CuroboPlanner._build_motion_planner_cfg = build_config

class T05CuroboBackend(NativeCuroboBackend):
    """Native planner with the intended hammer/block contact exceptions."""

    def initialize_motion_scene(self):
        super().initialize_motion_scene()
        self.env.result['native_graph_planner'] = bool(self.planner.use_graph_planner)
        if self.planner.use_graph_planner:
            self.env.result['planner_scene_initialization'].update(native_planner_parameters_preserved=False, task_local_override='enable native graph seeding; collision gates preserved')
        import json
        solver = self.planner.motion_planner.trajopt_solver
        original = solver._get_result

        def record_result(*args, **kwargs):
            result = original(*args, **kwargs)
            record = {'phase': getattr(self, '_diagnostic_phase', None)}
            for (field, metrics) in zip(('optimized', 'interpolated'), args[1:3]):
                groups = {}
                collection = metrics.costs_and_constraints
                for group in ('constraints', 'hybrid_costs_constraints'):
                    terms = getattr(collection, group, None)
                    if terms is None:
                        continue
                    groups[group] = {}
                    for (name, value) in zip(terms.names, terms.values):
                        a = value.detach().cpu().numpy()
                        groups[group][name] = dict(shape=list(a.shape), minimum=float(a.min()), maximum=float(a.max()), start_max=float(a[:, 0].max()), end_max=float(a[:, -1].max()))
                record[field] = groups
            with (self.env.args.output_dir / 'curobo_constraint_metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(record) + '\n')
            return result
        solver._get_result = record_result

    def scene(self, index, carried, phase=None):
        from .hard_visuals import planner_scene
        return planner_scene(self.env, index, super().scene(index, carried, phase))

    def refresh(self, index, carried, phase=None):
        self._diagnostic_phase = phase
        if phase is None and carried is None and getattr(self, 'joint_carried', None):
            (carried, phase) = (self.joint_carried, 'return_to_origin_after_strike')
        return super().refresh(index, carried, phase)

    def exclude_obstacle(self, name, carried, phase):
        phase = phase or ''
        if carried and name == carried:
            return True
        if name.startswith('other_arm/'):
            if phase in ('approach_hammer_grasp', 'grasp_hammer'):
                return True
            if carried == 'hammer' and 'camera' in name:
                return True
        if name == 'hammer' and phase in ('approach_hammer_grasp', 'grasp_hammer', 'retreat_after_release'):
            return True
        target = getattr(self.env, 'active_target_name', None)
        if target and name == target and phase.startswith(('approach_', 'strike_', 'retreat_')):
            return True
        return False
from .strike_contract import strike_contact_metrics

def _route(env, arm_index, current, position, rotation, phase, carried, relative=None, seconds=None, max_hammer_center_z=None):
    if seconds is None:
        seconds = duration(env, 'smooth_segment_s')
    quality = None
    subdivision = None
    if max_hammer_center_z is not None and relative is not None:
        from .route_quality import bounded_native_route, validate_center_path
        fk = env.arms[arm_index].kine.fk
        (path, quality) = bounded_native_route(lambda q, p, r: env.curobo_backend.plan_pose(arm_index, q, p, r, phase, carried), fk, current, position, rotation, relative, lambda path: validate_path_clearance(env, arm_index, path, phase, relative, max_hammer_center_z=max_hammer_center_z))
        start_pose = fk(current)
        quality.update(start_center_m=(start_pose[:3, 3] + start_pose[:3, :3] @ relative[0]).tolist(), goal_center_m=(np.asarray(position) + np.asarray(rotation) @ relative[0]).tolist(), corridor_m=0.03)
    else:
        try:
            path = env.curobo_backend.plan_pose(arm_index, current, position, rotation, phase, carried)
            validate_path_clearance(env, arm_index, path, phase, relative)
        except RuntimeError:
            if relative is None or phase not in ('lift_hammer', 'transfer_hammer', 'reorient_hammer', 'approach_block'):
                raise
            from .route_quality import bounded_native_route
            try:
                (path, subdivision) = bounded_native_route(lambda q, p, r: env.curobo_backend.plan_pose(arm_index, q, p, r, phase, carried), env.arms[arm_index].kine.fk, current, position, rotation, relative, lambda values: validate_path_clearance(env, arm_index, values, phase, relative), max_depth=2)
            except RuntimeError as exc:
                raise RuntimeError(f'{phase}: native subdivision failed: {exc}') from exc
    path = resample_path(path, max(1, int(np.ceil(seconds / env.physics_dt))))
    validate_path_clearance(env, arm_index, path, phase, relative, max_hammer_center_z=max_hammer_center_z)
    if quality is not None:
        centers = np.asarray([pose[:3, 3] + pose[:3, :3] @ relative[0] for pose in (fk(q) for q in path)])
        quality.update(validate_center_path(centers, quality['start_center_m'], quality['goal_center_m']))
    return dict(phase=phase, samples=len(path), path=path, return_quality=quality, native_subdivision=subdivision, max_hammer_center_z_m=max_hammer_center_z, goal_position_m=np.asarray(position).tolist(), planner='native RobotManager cuRobo')

def validate_path_clearance(env, arm_index, path, phase, relative=None, max_hammer_center_z=None):
    """Check the tool and held hammer against the table at every native knot.

    Native cuRobo still checks the arm, static fixtures and the other arm.
    These mesh/envelope checks add the previously missing held-tool table gate.
    """
    from .hard_visuals import validate_path
    validate_path(env, arm_index, path, phase, relative)
    from core.common.asset_paths import asset_root
    from .manipulation_geometry import clearance_at_pose, tool_vertices, TABLE_Z, MAX_HELD_GRIP_M
    from .rack_collision import validate_rack_pose
    arm = env.arms[arm_index]
    grip = 0.044 if phase in ('approach_hammer_grasp', 'grasp_hammer', 'retreat_after_release', 'return_to_origin_after_release') else getattr(env, 'held_grip', MAX_HELD_GRIP_M)
    tool = tool_vertices(str(asset_root(env.repo)), grip)
    for joints in path:
        pose = arm.kine.fk(joints)
        (bottom, hammer_bottom) = clearance_at_pose(pose[:3, 3], pose[:3, :3], tool, relative)
        if bottom < TABLE_Z + 0.001:
            raise RuntimeError(f'{phase}: tool/table clearance failed at z={bottom:.6f}')
        if hammer_bottom is not None and hammer_bottom < TABLE_Z - 0.001:
            raise RuntimeError(f'{phase}: held hammer/table clearance failed at z={hammer_bottom:.6f}')
        if max_hammer_center_z is not None and relative is not None:
            (rp, rr) = relative
            hammer_center = pose[:3, 3] + pose[:3, :3] @ rp
            if float(hammer_center[2]) > max_hammer_center_z:
                raise RuntimeError(f'{phase}: held hammer route rose to z={hammer_center[2]:.6f}; limit={max_hammer_center_z:.6f}')
        validate_rack_pose(env.layout, pose[:3, 3], pose[:3, :3], tool, relative, phase)

def hammer_strike_targets(block_position, block_rotation=None, *, approach_height_m=0.08, strike_depth_m=0.001, tcp_offset=None, held_transform=None, heading_deg=90.0):
    from .manipulation_geometry import strike_targets
    if held_transform is None:
        raise ValueError('A measured link6-to-hammer transform is required')
    br = np.eye(3) if block_rotation is None else np.asarray(block_rotation, float)
    return strike_targets(block_position, br, held_transform, heading_deg, approach_height_m, strike_depth_m)

def plan_empty_return(env, arm_index, current, position, rotation, minimum_raise_m):
    """Preflight both empty-hand segments, retaining released-tool clearance."""
    minimum_raise_m = float(minimum_raise_m)
    if not np.isfinite(minimum_raise_m) or not 0 <= minimum_raise_m <= 0.16:
        raise RuntimeError('Released hammer requires an unsupported empty-hand retreat height')
    heights = [height for height in (0.12, 0.1, 0.08, 0.06, 0.04) if height + 1e-09 >= minimum_raise_m]
    if not heights:
        heights = [minimum_raise_m]
    attempts = []
    for height in heights:
        try:
            retreat = _route(env, arm_index, current, np.asarray(position) + [0.0, 0.0, height], rotation, 'retreat_after_release', None, seconds=duration(env, 'empty_retreat_s'))
            phase = 'return_to_origin_after_release'
            home = env.curobo_backend.plan_joints(arm_index, retreat['path'][-1], env.parking[arm_index], phase)
            home = resample_path(home, int(np.ceil(duration(env, 'home_target_s') / env.physics_dt)))
            validate_path_clearance(env, arm_index, home, phase)
        except RuntimeError as exc:
            attempts.append(dict(retreat_height_m=height, passed=False, reason=str(exc)))
            continue
        attempts.append(dict(retreat_height_m=height, passed=True))
        return (retreat, home, height, attempts)
    raise RuntimeError('No complete empty-hand retreat/return-to-origin route: ' + str(attempts))

def _strike_routes(env, arm_index, current, hp, hr, bp, br, relative, heading):
    from .manipulation_geometry import transport_targets, strike_approach_height
    targets = hammer_strike_targets(bp, br, held_transform=relative, heading_deg=heading, approach_height_m=strike_approach_height(env.layout['manipulation']))
    poses = transport_targets(hp, hr, relative, targets, env.layout['manipulation'].get('lift_height_m', 0.18), transport_xy=env.layout['manipulation'].get('transport_center_xy'))
    if 'rack' in env.layout:
        from scipy.spatial.transform import Rotation, Slerp
        lift_center = np.asarray(hp) + [0.0, 0.0, env.layout['manipulation'].get('lift_height_m', 0.18)]
        block_transfer_center = np.r_[np.asarray(bp)[:2], lift_center[2]]
        start_hr = np.asarray(hr)
        final_er = targets['approach'][1]
        final_hr = final_er @ relative[1]
        rotations = Rotation.from_matrix(np.stack((start_hr, final_hr)))
        slerp = Slerp([0.0, 1.0], rotations)
        poses = [poses[0]]
        high_center = lift_center.copy()
        high_center[2] += 0.1
        lift_tool_rotation = start_hr @ relative[1].T
        poses.append(('lift_clear_of_cradle', high_center - lift_tool_rotation @ relative[0], lift_tool_rotation))
        block_transfer_center[2] = high_center[2]
        transfer_tool_rotation = start_hr @ relative[1].T
        poses.append(('transfer_above_block', block_transfer_center - transfer_tool_rotation @ relative[0], transfer_tool_rotation))
        for i in range(1, 4):
            hammer_rotation = slerp(i / 3).as_matrix()
            tool_rotation = hammer_rotation @ relative[1].T
            tool_position = block_transfer_center - tool_rotation @ relative[0]
            poses.append((f'reorient_hammer_{i * 30:02d}_deg', tool_position, tool_rotation))
    poses += [(phase, *targets[key]) for (phase, key) in [('approach_block', 'approach'), ('strike_block', 'contact'), ('retreat_block', 'retreat')]]
    paths = []
    env.active_target_name = 'block'
    for (phase, p, r) in poses:
        route = _route(env, arm_index, current, p, r, phase, 'hammer', relative)
        paths.append(route)
        current = route['path'][-1]
    if 'place_xy' in env.layout['manipulation']:
        from .manipulation_geometry import table_placement_targets, table_return_targets
        policy = env.layout['manipulation']
        endpoint_targets = table_placement_targets(policy, relative)
        current_tool = env.arms[arm_index].kine.fk(current)
        hp_current = current_tool[:3, 3] + current_tool[:3, :3] @ relative[0]
        hr_current = current_tool[:3, :3] @ relative[1]
        for (phase, p, place_er) in table_return_targets(hp_current, hr_current, endpoint_targets, relative, max_segment_m=motion_profile(env.args)['return_segment_m'], max_rotation_deg=motion_profile(env.args)['return_rotation_deg']):
            target_hammer_z = float((np.asarray(p) + np.asarray(place_er) @ relative[0])[2])
            segment_start = env.arms[arm_index].kine.fk(current)
            start_hammer_z = float((segment_start[:3, 3] + segment_start[:3, :3] @ relative[0])[2])
            route = _route(env, arm_index, current, p, place_er, phase, 'hammer', relative, seconds=duration(env, 'table_return_segment_s'), max_hammer_center_z=max(start_hammer_z, target_hammer_z) + 0.03)
            paths.append(route)
            current = route['path'][-1]
        return paths
    env.curobo_backend.joint_carried = 'hammer'
    try:
        park = env.curobo_backend.plan_joints(arm_index, current, np.asarray(env.parking[arm_index]), 'return_to_origin_after_strike')
    finally:
        env.curobo_backend.joint_carried = None
    park = resample_path(park, max(1, int(np.ceil(2.0 / env.physics_dt))))
    validate_path_clearance(env, arm_index, park, 'return_to_origin_after_strike', relative)
    paths.append(dict(phase='return_to_origin_after_strike', samples=len(park), path=park, planner='native RobotManager cuRobo'))
    return paths

def preflight_episode(env, arm_index, hp, hr, bp, br):
    """Plan pickup AND all held-tool routes before issuing the first command."""
    from .manipulation_geometry import grasp_target, top_grasp_target, attachment_from_grasp, GRIP_ANGLES_DEG
    from scipy.spatial.transform import Rotation
    policy = env.layout['manipulation']
    rack_mode = policy.get('mode') in ('upright_rack', 'head_cradle')
    upright = rack_mode and policy.get('grasp_style') != 'top'
    preferred = policy['grip_angle_deg']
    alternatives = (0.0,) if policy.get('grasp_style') == 'top' else (-25.0, -15.0, -35.0) if policy.get('mode') == 'head_cradle' else (15.0, 10.0, 20.0) if upright else GRIP_ANGLES_DEG
    angles = list(dict.fromkeys([preferred, *alternatives]))
    base_direction = np.array([np.cos(np.deg2rad(policy['strike_heading_world_deg'])), np.sin(np.deg2rad(policy['strike_heading_world_deg'])), 0.0]) if rack_mode else np.array([-hr[1, 0], hr[0, 0], 0.0])
    local_direction = br.T @ base_direction
    base_heading = np.degrees(np.arctan2(local_direction[1], local_direction[0]))
    attempts = env.result.setdefault('route_preflight_attempts', [])
    arm_candidates = [int(arm_index)]
    if len(env.arms) > 1:
        arm_candidates.append(1 - int(arm_index))
    for candidate_arm_index in arm_candidates:
        arm = env.arms[candidate_arm_index]
        current = np.asarray(arm.robot.get_joint_positions()[arm.arm], float).copy()
        (actual_p, actual_r) = arm.pose()
        model = arm.kine.fk(current)
        if np.linalg.norm(model[:3, 3] - actual_p) > 0.002 or Rotation.from_matrix(model[:3, :3].T @ actual_r).magnitude() > 0.01:
            attempts.append(dict(arm_index=candidate_arm_index, passed=False, reason='T05 native link6/URDF frame mismatch'))
            continue
        for angle in angles:
            if upright:
                from .design_upright_rack import side_grasp
                (ep, er) = side_grasp(hp, hr, angle)
            elif policy.get('grasp_style') == 'top':
                (ep, er) = top_grasp_target(hp, hr, flip=policy.get('top_grasp_flip', False))
            else:
                (ep, er) = grasp_target(hp, hr, angle)
            relative = attachment_from_grasp(hp, hr, ep, er)
            for heading in (base_heading, base_heading - 15.0, base_heading + 15.0):
                attempt = dict(arm_index=candidate_arm_index, grip_angle_deg=angle, strike_heading_deg=heading)
                try:
                    approach = ep - er[:, 0] * 0.07 if upright else ep + [0, 0, 0.07]
                    first = _route(env, candidate_arm_index, current, approach, er, 'approach_hammer_grasp', None)
                    second = _route(env, candidate_arm_index, first['path'][-1], ep, er, 'grasp_hammer', None, seconds=duration(env, 'grasp_approach_s'))
                    strike = _strike_routes(env, candidate_arm_index, second['path'][-1], hp, hr, bp, br, relative, heading)
                except RuntimeError as exc:
                    attempt.update(passed=False, reason=str(exc))
                    attempts.append(attempt)
                    checkpoint(env, 'native_route_rejected', phase=str(exc).split(':', 1)[0])
                    if any((f'{prefix}:' in str(exc) for prefix in ('approach_hammer_grasp', 'grasp_hammer', 'lift_hammer', 'transfer_hammer'))):
                        break
                    continue
                attempt['passed'] = True
                attempts.append(attempt)
                env.result['complete_route_preflight'] = dict(passed=True, arm_index=candidate_arm_index, before_first_command=True, grip_angle_deg=angle, strike_heading_deg=heading, phases=[x['phase'] for x in [first, second, *strike]], scope='native cuRobo plus tool mesh and held-hammer table clearance at all route knots')
                env.strike_heading_deg = heading
                chosen_direction = br @ np.array([np.cos(np.deg2rad(heading)), np.sin(np.deg2rad(heading)), 0.0])
                policy.update(arm_index=candidate_arm_index, grip_angle_deg=angle, strike_heading_world_deg=float(np.degrees(np.arctan2(chosen_direction[1], chosen_direction[0]))))
                env.result['complete_route_preflight']['strike_heading_world_deg'] = policy['strike_heading_world_deg']
                checkpoint(env, 'complete_route_planned', arm_index=candidate_arm_index)
                return dict(arm_index=candidate_arm_index, pickup=[first, second], grip_angle_deg=angle, strike_paths=strike)
    raise RuntimeError('No complete T05 pickup/lift/reorient/strike/return route; no arm motion executed')

def preflight_human_episode(env, arm_index, hp, hr, bp, br):
    """Try equivalent grasps and lower lifts before changing human object poses."""
    import copy
    import json
    from .manipulation_geometry import LayoutReachabilityScreen
    original = copy.deepcopy(env.layout['manipulation'])
    base_lift = original.get('lift_height_m', 0.2)
    base_flip = original.get('top_grasp_flip', False)
    screen = LayoutReachabilityScreen(env.repo)
    attempts = env.result.setdefault('human_policy_preflight_attempts', [])
    policies = []
    for lift in dict.fromkeys((base_lift, min(base_lift, 0.14), min(base_lift, 0.1))):
        for flip in (base_flip, not base_flip):
            policy = copy.deepcopy(original)
            policy.update(lift_height_m=lift, top_grasp_flip=flip)
            policies.append(policy)
    for fraction in (0.5,):
        for offset in (0.0, -30.0, 30.0):
            policy = copy.deepcopy(original)
            policy.update(lift_height_m=min(base_lift, 0.14), transport_center_xy=(np.asarray(hp)[:2] * (1 - fraction) + np.asarray(bp)[:2] * fraction).tolist())
            policy['strike_heading_world_deg'] += offset
            policies.append(policy)
    seen_policies = set()
    while policies:
        policy = policies.pop(0)
        key = json.dumps(policy, sort_keys=True)
        if key in seen_policies:
            continue
        seen_policies.add(key)
        lift = policy['lift_height_m']
        flip = policy.get('top_grasp_flip', False)
        approach_height = policy.get('strike_approach_height_m', 0.08)
        candidate = copy.deepcopy(env.layout)
        candidate['manipulation'] = policy
        if policy == original and env.layout.get('reachability', {}).get('passed'):
            check = env.layout['reachability']
            env.result['base_cpu_preflight_reused'] = True
        else:
            check = screen(candidate)
        if not check.get('passed') and len(env.arms) > 1:
            candidate['manipulation']['arm_index'] = 1 - arm_index
            check = screen(candidate)
        if not check.get('passed'):
            attempts.append(dict(lift_height_m=lift, top_grasp_flip=flip, strike_approach_height_m=approach_height, passed=False, stage='cpu', result=check))
            checkpoint(env, 'policy_cpu_rejected', lift_height_m=lift)
            continue
        env.layout['manipulation'] = policy
        route_start = len(env.result.get('route_preflight_attempts', []))
        try:
            plan = preflight_episode(env, arm_index, hp, hr, bp, br)
        except RuntimeError as exc:
            if 'No complete T05 pickup/lift/reorient/strike/return route' not in str(exc):
                env.layout['manipulation'] = original
                raise
            attempts.append(dict(lift_height_m=lift, top_grasp_flip=flip, strike_approach_height_m=approach_height, passed=False, stage='native', reason=str(exc)))
            rejected = env.result.get('route_preflight_attempts', [])[route_start:]
            if any((str(row.get('reason', '')).startswith('approach_block:') for row in rejected)):
                lower = []
                for height in (0.06, 0.04):
                    if height < approach_height - 1e-09:
                        alternative = copy.deepcopy(policy)
                        alternative['strike_approach_height_m'] = height
                        lower.append(alternative)
                policies[0:0] = lower
            checkpoint(env, 'policy_native_rejected', lift_height_m=lift)
            continue
        attempts.append(dict(lift_height_m=lift, top_grasp_flip=flip, strike_approach_height_m=approach_height, passed=True, stage='native'))
        env.result['human_correspondence']['runtime_policy'] = dict(lift_height_m=lift, top_grasp_flip=flip, arm_index=plan['arm_index'], strike_approach_height_m=approach_height)
        (env.args.output_dir / 'planned_layout.json').write_text(json.dumps(env.layout, indent=2) + '\n')
        checkpoint(env, 'human_policy_planned', arm_index=plan['arm_index'])
        return plan
    env.layout['manipulation'] = original
    raise RuntimeError('No complete T05 pickup/lift/reorient/strike/return route after human-layout policy alternatives')

def execute_hammer_grasp(env, arm_index, hammer_position, hammer_rotation, *, hammer_name='hammer', preflight=None):
    if preflight is None:
        raise ValueError('T05 requires a complete episode preflight before pickup')
    arm = env.arms[arm_index]
    for route in preflight['pickup']:
        arm.phase = route['phase']
        env._run_path(arm, route['path'], 0.044)
    grip = env.close_hammer_grasp(arm_index, preflight['pickup'][-1]['path'][-1])
    if not env.attach_held_object(arm_index, hammer_name):
        raise RuntimeError('T05 hammer grasp did not establish a native attachment')
    env.held_grip = grip
    arm.target = hammer_name
    env.result.setdefault('grasp_events', []).append(dict(arm_index=arm_index, object=hammer_name, planner='native RobotManager cuRobo', gripper_position_m=grip, grip_angle_deg=preflight['grip_angle_deg'], bilateral_finger_contact=True))
    return True

def preflight_hammer_strike(env, arm_index, block_position, block_rotation=None, *, hammer_name='hammer', seconds_per_segment=2.0):
    """Revalidate the whole held route against the actual attachment after pickup."""
    arm = env.arms[arm_index]
    current = np.asarray(arm.robot.get_joint_positions()[arm.arm], float).copy()
    (hp, hr) = env._pose(hammer_name)
    br = np.eye(3) if block_rotation is None else np.asarray(block_rotation, float)
    paths = _strike_routes(env, arm_index, current, hp, hr, block_position, br, env.held_hammer_transform, env.strike_heading_deg)
    env.result.setdefault('motion_routes', []).append(dict(task='beat_block_hammer', arm_index=arm_index, hammer=hammer_name, planner='cuRobo', phases=[x['phase'] for x in paths], measured_attachment_revalidated=True))
    return paths
