"""Physical pinch, ordered contact strikes and reachable tabletop release."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from contextlib import contextmanager
import json, copy, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from .runtime import Episode
from .scene import ROOT
from .retry_strategy import strategy_for
from .route_priority import rank_pickup_pairs, rank_release_candidates, rank_strike_candidates
from .hard_obstacle_route import add_reference_proxies, finger_boxes, check_held_clutter
from .preflight_budget import PreflightBudget, PreflightBudgetExceeded, CandidateBudgetExceeded
from .grip_stability import GripStability
from .repair_policy import validate_bounded_path, gentle_timed_path, pinch_timed_path, local_pose_estimate, corridor_orientation_ranking, release_motion_seconds, planned_motion_seconds
from .semantics import StrikeSequence
from core.common.native_curobo import NativeCuroboBackend
from core.common.native_x5 import numpy_value
from core.common.motion_quality import timed_path
from core.common.x5_grasp_geometry import load_x5_gripper
from core.common.asset_paths import asset_root
STRIKE_TEMPOS = {'standard': dict(approach_s=0.7, down_s=0.35, lift_s=0.4), 'brisk': dict(approach_s=0.5, down_s=0.25, lift_s=0.3)}

@contextmanager
def contact_reports():
    from env.robot_manager.robot_config import x5
    from env.scene_manager.objects.rigid import RigidObject
    from pxr import PhysxSchema
    old = x5.get_robot_config
    setup = RigidObject._setup_physics

    def cfg():
        c = old()
        c.spawn.activate_contact_sensors = True
        c.spawn.articulation_props.solver_position_iteration_count = 32
        c.spawn.articulation_props.solver_velocity_iteration_count = 4
        return c

    def spawn(obj):
        setup(obj)
        PhysxSchema.PhysxContactReportAPI.Apply(obj.stage.GetPrimAtPath(obj.usd_prim_path)).CreateThresholdAttr().Set(0.0)
    x5.get_robot_config = cfg
    RigidObject._setup_physics = spawn
    try:
        yield
    finally:
        x5.get_robot_config = old
        RigidObject._setup_physics = setup

class Backend(NativeCuroboBackend):

    def scene(self, index, carried, phase=None):
        model = super().scene(index, carried, phase)
        records = self.env.result.get('reference_clutter', {}).get('objects', [])
        if records:
            from pxr import Usd, UsdGeom
            cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
            measured = []
            for item in records:
                prim = self.stage.GetPrimAtPath(item['prim_path'])
                if not prim.IsValid():
                    raise RuntimeError('Missing reference-clutter planner obstacle: ' + item['name'])
                bound = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                measured.append(dict(item, world_bounds_m=[list(bound.GetMin()), list(bound.GetMax())]))
            proxies = self.env.result['native_collision_proxies'][str(index)]
            add_reference_proxies(model, proxies, measured, self.env.arms[index].kine.base)
            self.env.result['reference_clutter_planning_obstacles'] = measured
        return model

    def plan_pose(self, index, current, position, orientation, phase, carried=None):
        checker = getattr(self.env, 'validate_mallet_path', None)
        if carried == 'mallet' and checker is not None:
            goal = np.eye(4)
            goal[:3, :3] = orientation
            goal[:3, 3] = position
            checker(index, np.zeros((1, 6)), phase, goal_pose=goal)
        try:
            path = self._direct_plan_pose(index, current, position, orientation, phase, carried)
            if carried == 'mallet' and getattr(self.env, 'holding', False) and (not phase.startswith('route_probe_')):
                from .native_branch import prefer_checked_native_branch
                path = prefer_checked_native_branch(self, index, np.asarray(current), np.asarray(position), orientation, phase, path, checker)
                args = getattr(self.env, 'args', None)
                if args is not None and hasattr(args, 'output_dir'):
                    from core.common.collection_guard import atomic_json
                    atomic_json(args.output_dir / 'native_branch_progress.json', dict(records=self.env.result.get('native_branch_search', [])[-12:]))
            return path
        except RuntimeError as exc:
            if any((t in str(exc).lower() for t in ('out of memory', 'cuda error', 'illegal memory'))):
                raise
            allowed = phase.removeprefix('route_probe_').startswith(('approach_key_', 'place_above', 'place_mallet_above'))
            if carried != 'mallet' or checker is None or (not allowed):
                raise
            from .clearance_route import plan_held_clearance
            records = self.env.result.setdefault('native_clearance_reroutes', [])
            records.append(dict(phase=phase, stage='direct_rejection', error=str(exc)[:700]))
            try:
                return plan_held_clearance(super().plan_pose, self.env.arms[index].kine.fk, checker, index, current, np.asarray(position), orientation, phase, records)
            finally:
                args = getattr(self.env, 'args', None)
                if args is not None and hasattr(args, 'output_dir'):
                    from core.common.collection_guard import atomic_json
                    atomic_json(args.output_dir / 'clearance_progress.json', dict(records=records[-16:]))

    def _direct_plan_pose(self, index, current, position, orientation, phase, carried=None):
        checker = getattr(self.env, 'validate_mallet_path', None)
        if carried == 'mallet' and checker is not None:
            goal = np.eye(4)
            goal[:3, :3] = orientation
            goal[:3, 3] = position
            checker(index, np.zeros((1, 6)), phase, goal_pose=goal)
        try:
            path = super().plan_pose(index, current, position, orientation, phase, carried)
        except RuntimeError as exc:
            if not getattr(self.env, 'holding', False) or 'pose planning failed' not in str(exc):
                raise
            self.refresh(index, carried, phase)
            import json
            scene = json.dumps(self.active_scene, sort_keys=True, separators=(',', ':'))
            references = [x for x in reversed(getattr(self, '_pose_cache', [])) if x['arm'] == index and x['carried'] == carried and (x['scene'] == scene) and (np.linalg.norm(x['position'] - position) <= 0.002) and (Rotation.from_matrix(orientation @ x['orientation'].T).magnitude() <= np.deg2rad(1.0))]
            path = None
            for reference in references[:3]:
                goal = reference['path'][-1]
                pose = self.env.arms[index].kine.fk(goal)
                if np.linalg.norm(pose[:3, 3] - position) > 0.001:
                    continue
                if Rotation.from_matrix(orientation @ pose[:3, :3].T).magnitude() > np.deg2rad(0.5):
                    continue
                try:
                    path = super().plan_joints(index, current, goal, phase)
                except RuntimeError as retry:
                    if any((x in str(retry).lower() for x in ('cuda', 'out of memory', 'illegal memory'))):
                        raise
                    continue
                self.env.result.setdefault('native_joint_retargets', []).append(dict(phase=phase, arm=index, position_residual_m=float(np.linalg.norm(pose[:3, 3] - position))))
                break
            if path is None:
                raise exc
        path = validate_bounded_path(path, phase)
        if carried == 'mallet' and checker is not None:
            checker(index, path, phase)
        return path

    def exclude_obstacle(self, name, carried, phase):
        raw_phase = phase or ''
        phase = raw_phase.removeprefix('route_probe_')
        target_phase = phase.startswith(('approach_key_', 'strike_', 'lift_after_', 'recover_key_'))
        if 'xylophone' in name.lower() and target_phase:
            return True
        if name == 'mallet' and (phase.startswith(('approach_mallet', 'pregrasp_mallet', 'grasp_mallet')) or phase == 'release_retreat'):
            return True
        return super().exclude_obstacle(name, carried, phase)

class ExpertEpisode(Episode):

    def validate_mallet_path(self, index, path, phase, goal_pose=None):
        from .carried_geometry import check_table_clearance, collision_vertices
        if self.holding:
            (head, object_rotation) = self.pose()
            (tool, rotation) = self.arms[index].pose()
            relative = rotation.T @ (head - tool)
            object_to_tool = rotation.T @ object_rotation
        else:
            (relative, object_to_tool) = self.preflight_mallet_transform
        if not hasattr(self, '_mallet_collision_vertices'):
            self._mallet_collision_vertices = collision_vertices(ROOT / 'assets/objects/mallet/00000/object.usdz') * self.scale
        fk = self.arms[index].kine.fk if goal_pose is None else lambda q: goal_pose
        evidence = check_table_clearance(path, fk, relative, object_to_tool, self._mallet_collision_vertices, float(self.layout_item['default_pos'][2]), phase)
        evidence.update(geometry='enabled_native_mallet_collision_vertices', vertices=len(self._mallet_collision_vertices), stage='path' if goal_pose is None else 'goal')
        self.result.setdefault('held_mallet_table_clearance', []).append(evidence)
        clutter = self.result.get('reference_clutter_planning_obstacles', self.result.get('reference_clutter', {}).get('objects', []))
        clutter_evidence = check_held_clutter(path, fk, relative, object_to_tool, self._mallet_collision_vertices, clutter, phase)
        self.result.setdefault('held_mallet_clutter_clearance', []).append(clutter_evidence)

    def __init__(self, *args, **kwargs):
        self.contact_stream = None
        self.sensor = None
        self.holding = False
        self.tracking_position_tolerance_m = 0.005
        with contact_reports():
            super().__init__(*args, **kwargs)
        self.layout_item = _public_loads((self.args.output_dir / 'layout.json').read_text())['Geometry']['xylophone'][0]
        self.scale = float(np.asarray(self.native_objects['mallet'].scale)[0])
        self.active_arm = self.arms[0]
        import carb
        carb.settings.get_settings().set_bool('/physics/disableContactProcessing', False)
        from isaacsim.core.prims import RigidPrim
        self.sensor = RigidPrim(prim_paths_expr=self.native_objects['mallet'].usd_prim_path, name='mallet_key_contacts', track_contact_forces=True, contact_filter_prim_paths_expr=[self.xylophone.prim_path], max_contact_count=256, reset_xform_properties=False, disable_stablization=False)
        self.sensor.initialize()
        self.grasp_sensors = {}
        for arm in self.arms:
            views = []
            for link in ('link7', 'link8'):
                v = RigidPrim(prim_paths_expr=arm.root_path + '/' + link, name=f'pinch_{arm.index}_{link}', track_contact_forces=True, contact_filter_prim_paths_expr=[self.native_objects['mallet'].usd_prim_path], max_contact_count=128, reset_xform_properties=False, disable_stablization=False)
                v.initialize()
                views.append(v)
            self.grasp_sensors[arm.index] = views
        self.sequence = StrikeSequence([x['key'] for x in self.keys])
        self.contact_stream = (self.args.output_dir / 'contact_samples.jsonl').open('w')
        self.curobo_backend = Backend(self)
        self.finger_geometry = load_x5_gripper(str(asset_root(self.repo) / 'Robots/x5/X5A.urdf'))
        tempo = getattr(self.args, 'strike_tempo', 'brisk')
        self.strike_timing = STRIKE_TEMPOS[tempo]
        self.diverse_pickup_search = True
        self.motion_speed = getattr(self.args, 'motion_speed', 1.0)
        self.result.update(motion_profile=dict(name='quality_v4_complete_release_route', strike_tempo=tempo, key_timing_s=self.strike_timing.copy(), smooth_segment_s=0.7, grasp_approach_s=0.8, gripper_close_s=0.6, gripper_convergence_timeout_s=2.0, post_segment_settle_reference_steps=36, post_segment_settle_reference_hz=240, strike_minimum_s=getattr(self, 'strike_timing', STRIKE_TEMPOS['brisk'])['down_s'], retreat_minimum_s=getattr(self, 'strike_timing', STRIKE_TEMPOS['brisk'])['lift_s'], home_minimum_s=0.8, optimized_waypoints_preserved=True), grasp_attachment_constraints=0, object_pose_commands_after_reset=0, tracking_position_tolerance_m=self.tracking_position_tolerance_m, expert_collection_skipped=False, success_contract='physical_two_finger_pinch_eight_ordered_downward_contacts_tabletop_release_v2')
        self.result['bounded_repair_policy'] = 'workspace_fixture_native_branch_stability_v31'
        self.result['motion_profile'].update(name='quality_v13_corridor_priority' if self.motion_speed > 1 else 'quality_v7_short_clearance_brisk_workspace', motion_speed=self.motion_speed, smooth_segment_s=0.7 / self.motion_speed, contact_timing_preserved=True, settle_samples_required=8, home_reset_required=False)
        if tempo == 'brisk':
            self.result['motion_profile'].update(held_joint_speed_rad_s=min(1.0, 0.65 * self.motion_speed), held_linear_speed_m_s=0.1 * self.motion_speed, held_angular_speed_rad_s=0.35 * self.motion_speed, contact_joint_speed_rad_s=0.4, contact_linear_speed_m_s=0.065, key_lift_clearance_m=0.035, pickup_hover_clearance_m=0.1)

    def pose(self):
        s = self.state('mallet')
        return (np.array(s['position_m']), Rotation.from_quat(np.roll(s['quaternion_wxyz'], -1)).as_matrix())

    def step(self):
        args = getattr(self, 'args', None)
        if args is not None and getattr(args, 'hard', False) and (not getattr(args, 'hard_smoke_seconds', 0)):
            maximum = getattr(args, 'max_duration_s', 30.0)
            if self.step_count * self.physics_dt >= maximum - 1e-09:
                self.result['duration_guard'] = dict(simulated_seconds=self.step_count * self.physics_dt, maximum_seconds=maximum)
                raise RuntimeError('Task duration budget exhausted before complete physical success')
        velocity = self.state('mallet')['linear_velocity_m_s'][2] if self.sensor is not None else 0
        from env.robot_manager.control_manager import MetaControl
        self.native_env.step([MetaControl(copy.deepcopy(self.pending_controls))])
        self.native_env.sim_step(render=False)
        self.step_count += 1
        try:
            self.sample_contacts(velocity)
        finally:
            self.capture_after_step()

    def sample_contacts(self, velocity):
        if self.sensor is None:
            return
        self.live_grasp = []
        self.live_grasp_counts = []
        for view in self.grasp_sensors[self.active_arm.index]:
            data = view.get_contact_force_data(dt=self.physics_dt)
            self.live_grasp.append(float(np.max(np.abs(numpy_value(data[0])), initial=0)))
            self.live_grasp_counts.append(int(np.sum(numpy_value(data[4]))))
        (p, r) = self.pose()
        if self.holding:
            (ep, er) = self.active_arm.pose()
            drift = float(np.linalg.norm(p - (ep + er @ self.relative)))
            self.result['max_grasp_drift_m'] = max(self.result.get('max_grasp_drift_m', 0), drift)
            if drift > 0.02:
                raise RuntimeError(f'Physical mallet grip slipped: {drift:.4f} m')
            if hasattr(self, 'relative_rotation'):
                angle = float(Rotation.from_matrix(er.T @ r @ self.relative_rotation.T).magnitude())
                self.result['max_grasp_rotation_deg'] = max(self.result.get('max_grasp_rotation_deg', 0), float(np.rad2deg(angle)))
                by_phase = self.result.setdefault('grasp_rotation_by_phase', {})
                phase = self.active_arm.phase
                by_phase[phase] = max(by_phase.get(phase, 0.0), float(np.rad2deg(angle)))
                if angle > np.deg2rad(8.0):
                    context = dict(phase=self.active_arm.phase, head_world_m=p.tolist(), tool_world_m=ep.tolist(), relative_rotation_deg=float(np.rad2deg(angle)))
                    if hasattr(self, '_mallet_collision_vertices'):
                        world = self._mallet_collision_vertices @ r.T + p
                        (low, high) = (world.min(0), world.max(0))
                        context['collider_bottom_world_m'] = float(low[2])
                        context['overlapping_obstacle_AABBs'] = [v['object'] for v in self.result.get('native_collision_proxies', {}).get(str(self.active_arm.index), {}).values() if not v['carried'] and np.all(high > np.asarray(v['world_low_m'])) and np.all(low < np.asarray(v['world_high_m']))]
                    self.result['grip_failure_context'] = context
                    raise RuntimeError(f'Physical mallet grip rotated: {np.rad2deg(angle):.3f} deg')
        data = self.sensor.get_contact_force_data(dt=self.physics_dt)
        if data is None:
            return
        (force, points, normals, separations, counts, starts) = map(numpy_value, data)
        contacts = []
        for (n, start) in zip(counts.reshape(-1), starts.reshape(-1)):
            for j in range(int(start), int(start + n)):
                pt = points[j]
                f = abs(float(force.reshape(-1)[j]))
                dist = [np.linalg.norm(pt[:2] - np.array(k['hit_world_m'])[:2]) for k in self.keys]
                k = self.keys[int(np.argmin(dist))]['key'] if min(dist) < 0.016 else None
                local = r.T @ (pt - p)
                head = np.linalg.norm(local) < 0.018 * self.scale
                contacts.append(dict(point_m=pt.tolist(), force_n=f, key=k, head_contact=bool(head)))
                if head and self.active_arm.phase.startswith('strike_'):
                    if float(separations.reshape(-1)[j]) <= 0.0005:
                        self.sequence.observe(k, f, velocity, False, self.step_count, contact_count=1)
        if self.contact_stream:
            self.contact_stream.write(json.dumps(dict(step=self.step_count, contacts=contacts, vertical_velocity_m_s=velocity)) + '\n')

    def move(self, p, r, phase, seconds=0.7, grip=0.044):
        a = self.active_arm
        a.mark(phase)
        self.result['active_motion_phase'] = phase
        brisk = getattr(self.args, 'strike_tempo', 'standard') == 'brisk'
        pinch_phase = phase.startswith('grasp_mallet')
        if self.holding and (not phase.startswith('strike_')):
            seconds = max(seconds, 0.5 if brisk else 1.2)
        if phase in ('approach_mallet', 'grasp_mallet'):
            seconds = max(seconds, 0.75 if brisk else 1.4)
        factor = 1.0 if pinch_phase or phase.startswith('strike_') else min(self.motion_speed, 1.15) if phase == 'place_mallet_lower' else self.motion_speed
        seconds /= factor
        current = a.robot.get_joint_positions()[a.arm].copy()
        carried = 'mallet' if self.holding and grip < 0.035 else None
        path = self.curobo_backend.plan_pose(a.index, current, p, r, phase, carried)
        gentle = self.holding or pinch_phase
        joint_speed = (0.65 if self.holding else 0.9) if brisk and (not pinch_phase) else 0.25 if gentle else 0.6
        ee_speed = (0.1 if self.holding else 0.18) if brisk and (not pinch_phase) else 0.04 if gentle else 0.12
        if self.holding and (not brisk):
            joint_speed = min(joint_speed, 0.25)
            ee_speed = min(ee_speed, 0.04)
        joint_speed = min(1.0, joint_speed * factor)
        ee_speed *= factor
        timer = gentle_timed_path if self.holding else timed_path
        timing_options = dict(angular_speed=(0.35 if brisk else 0.25) * factor) if self.holding else {}
        if pinch_phase and brisk:
            timed = pinch_timed_path(path, a.kine, self.physics_dt, max(1, round(seconds / self.physics_dt)))
            joint_speed = 0.9
            ee_speed = 0.18
        else:
            timed = timer(path, a.kine, self.physics_dt, max(1, round(seconds / self.physics_dt)), joint_speed=joint_speed, ee_speed=ee_speed, **timing_options)
        if hasattr(self, 'finger_geometry'):
            self.finger_geometry.check_path(path, a.kine.fk, grip, finger_boxes(self.result.get('reference_clutter', {}).get('objects', [])), table_z=float(self.layout_item['default_pos'][2]), minimum_steps=80)
        for q in timed:
            a.command(q, grip)
            self.step()
        settled = 0
        for tick in range(max(1, round(0.8 / self.physics_dt))):
            a.command(timed[-1], grip)
            self.step()
            (actual, rotation) = a.pose()
            error = float(np.linalg.norm(actual - p))
            angle = float(np.degrees(Rotation.from_matrix(r @ rotation.T).magnitude()))
            speed = float(np.max(np.abs(a.robot.get_joint_velocities()[a.arm])))
            settled = settled + 1 if error <= self.tracking_position_tolerance_m and angle <= 2.0 and (speed < 0.05) else 0
            if settled >= 8:
                break
        self.result.setdefault('motion_execution', []).append(dict(phase=phase, trajectory_steps=len(timed), motion_speed_factor=factor, physics_dt_s=self.physics_dt, joint_speed_limit_rad_s=joint_speed, ee_speed_limit_m_s=ee_speed, settle_steps=tick + 1, position_error_m=error, angle_error_deg=angle))
        (actual, rotation) = a.pose()
        error = float(np.linalg.norm(actual - p))
        angle = float(np.degrees(Rotation.from_matrix(r @ rotation.T).magnitude()))
        if error > self.tracking_position_tolerance_m or angle > 2.0 or settled < 8:
            raise RuntimeError(f'arm {a.index} {phase}: cuRobo motor tracking error {error}m/{angle}deg')

    def strike_candidates(self, key, shaft, rotation):
        axis = np.cross(shaft, [0, 0, 1])
        axis /= np.linalg.norm(axis)
        preferred = (35, 0) if key == 0 else (25, 0) if key == 1 else (20, 50)
        choices = list(dict.fromkeys([(0, 0), (-35, 0), (-45, 0), (-55, 0), (35, 0), (25, 0), (0, -25), (0, 25), preferred, (45, 0), (35, -25), (35, 25), (20, -50), (20, 50), (35, 90), (35, -90)]))
        if getattr(self, 'diverse_pickup_search', False):
            choices = list(dict.fromkeys(choices + [(a, y) for a in (15, 30, 45, 60) for y in (0, -50, 50, -75, 75, -110, 110, -135, 135, 180)]))
        for (angle, yaw) in choices:
            candidate = Rotation.from_rotvec([0.0, 0.0, np.deg2rad(yaw)]).as_matrix() @ Rotation.from_rotvec(axis * np.deg2rad(angle)).as_matrix() @ rotation
            yield (angle, yaw, candidate)

    def key_target(self, key):
        center = np.array(key['hit_world_m'])
        center[2] = self.layout_height() + 0.013 * self.scale - 0.0003
        clearance = (0.02 if getattr(self, 'diverse_pickup_search', False) else 0.035) if getattr(getattr(self, 'args', None), 'strike_tempo', 'standard') == 'brisk' else 0.055
        return (center, center + [0, 0, clearance])

    def probe_play_route(self, arm, current, p, mallet_rotation, tool, rotation):
        """Reject easy pickups that strand the held head before any later key."""
        relative = rotation.T @ (p - tool)
        self.preflight_mallet_transform = (relative, rotation.T @ mallet_rotation)
        inward = arm.kine.base[:3, 3] - tool
        inward[2] = 0.0
        inward /= max(1e-09, np.linalg.norm(inward))
        lift_error = None
        for (distance, rise) in ((0.0, 0.07), (0.04, 0.07), (0.08, 0.07), (0.0, 0.08)):
            delta = inward * distance + np.array([0.0, 0.0, rise])
            try:
                path = self._pickup_budget.plan(self.curobo_backend, arm.index, current, tool + delta, rotation, 'route_probe_lift_mallet', 'mallet')
                self.preferred_lift_delta = delta
                self.result['planned_lift_delta_m'] = delta.tolist()
                break
            except RuntimeError as exc:
                if isinstance(exc, (PreflightBudgetExceeded, CandidateBudgetExceeded)):
                    raise
                if any((k in str(exc).lower() for k in ('out of memory', 'cuda error', 'illegal memory'))):
                    raise
                lift_error = exc
        else:
            raise lift_error
        budget = [64]
        failures = []
        dead_ends = set()
        geometry_options = {}
        for key in self.keys:
            (center, above) = self.key_target(key)
            valid = []
            for (angle, yaw, candidate) in self.strike_candidates(key['key'], mallet_rotation[:, 1], rotation):
                if isinstance(self.curobo_backend, Backend):
                    goal = np.eye(4)
                    goal[:3, :3] = candidate
                    goal[:3, 3] = center - candidate @ relative
                    try:
                        self.validate_mallet_path(arm.index, np.zeros((1, 6)), 'route_probe_contact_geometry', goal_pose=goal)
                    except RuntimeError as exc:
                        failures.append(dict(key=key['key'], tilt_deg=angle, yaw_deg=yaw, error=str(exc)))
                        continue
                valid.append((angle, yaw, candidate))
            geometry_options[key['key']] = valid
        if isinstance(self.curobo_backend, Backend):
            ranking = corridor_orientation_ranking(arm.kine, path[-1], [self.key_target(key)[1] for key in self.keys], relative, [geometry_options[key['key']] for key in self.keys])
            priority = {(row['tilt_deg'], row['yaw_deg']): i for (i, row) in enumerate(ranking)}
            for choices in geometry_options.values():
                choices.sort(key=lambda item: priority[item[:2]])
            self.result.setdefault('orientation_corridor_ranking', []).append(dict(arm=arm.index, estimates=ranking, scope='priority only; every native route remains required'))

        def duration(route, phase, minimum=0.7):
            return planned_motion_seconds(route, arm.kine, getattr(self, 'physics_dt', 0.004), getattr(self, 'motion_speed', 2.0), phase, minimum)
        prefix = getattr(self, '_planned_pickup_seconds', 0.0) + duration(path, 'lift_mallet') + 2.2

        def search(index, current, previous=None, elapsed=None):
            elapsed = prefix if elapsed is None else elapsed
            state = (index, tuple(np.asarray(current).round(8)), round(elapsed, 3))
            if state in dead_ends:
                return None
            if index == len(self.keys):
                self._preflight_seconds_before_release = elapsed
                if self.probe_release_route(arm, current, p, mallet_rotation, rotation, relative):
                    return {}
                dead_ends.add(state)
                return None
            key = self.keys[index]
            (center, above) = self.key_target(key)
            options = geometry_options[key['key']].copy()
            options = rank_strike_candidates(arm, current, above, center, relative, options, previous, seconds=6.0, future_targets=[self.key_target(self.keys[-1])[1]])
            self.result.setdefault('key_endpoint_priority', []).append(dict(key=key['key'], options=[dict(tilt_deg=a, yaw_deg=y) for (a, y, _) in options[:6]], scope='endpoint IK ordering only; every executed segment requires native planning'))
            failed_entry = 0
            for (angle, yaw, candidate) in options:
                self._pickup_budget.check()
                if budget[0] <= 0:
                    return None
                budget[0] -= 1
                try:
                    approach = self._pickup_budget.plan(self.curobo_backend, arm.index, current, above - candidate @ relative, candidate, 'route_probe_approach_key_' + str(key['key']), 'mallet')
                    down = self._pickup_budget.plan(self.curobo_backend, arm.index, approach[-1], center - candidate @ relative, candidate, 'route_probe_strike_' + str(key['key']), 'mallet')
                    up = self._pickup_budget.plan(self.curobo_backend, arm.index, down[-1], above - candidate @ relative, candidate, 'route_probe_lift_after_' + str(key['key']), 'mallet')
                except RuntimeError as exc:
                    if isinstance(exc, (PreflightBudgetExceeded, CandidateBudgetExceeded)):
                        raise
                    if any((k in str(exc).lower() for k in ('out of memory', 'cuda error', 'illegal memory'))):
                        raise
                    failures.append(dict(key=key['key'], tilt_deg=angle, yaw_deg=yaw, error=str(exc)))
                    failed_entry += 1
                    if failed_entry >= min(12, len(options)):
                        break
                    continue
                seconds = duration(approach, 'approach_key', getattr(self, 'strike_timing', STRIKE_TEMPOS['brisk'])['approach_s']) + duration(down, 'strike_key', getattr(self, 'strike_timing', STRIKE_TEMPOS['brisk'])['down_s']) + duration(up, 'lift_after_key', getattr(self, 'strike_timing', STRIKE_TEMPOS['brisk'])['lift_s'])
                if elapsed + seconds + 0.75 >= 30.0:
                    failures.append(dict(key=key['key'], tilt_deg=angle, yaw_deg=yaw, error='Complete native route exceeds 30s before tabletop release', estimated_seconds=elapsed + seconds))
                    continue
                remaining = search(index + 1, up[-1], (angle, yaw), elapsed + seconds)
                if remaining is not None:
                    return {key['key']: (angle, yaw), **remaining}
            dead_ends.add(state)
            return None
        selected = None
        try:
            selected = search(0, path[-1])
        finally:
            self.result.setdefault('route_preflight_diagnostics', []).append(dict(arm=arm.index, candidates_tested=64 - budget[0], passed=selected is not None, failures=failures))
        if selected is None:
            detail = f"; key {failures[-1]['key']}: {failures[-1]['error']}" if failures else ''
            raise RuntimeError('Complete key route failed after bounded backtracking' + detail + '; see route_preflight_diagnostics')
        return selected

    def probe_release_route(self, arm, current, p, mallet_rotation, rotation, relative):
        """Preflight the same inward clearance route supported during execution."""
        pose = arm.kine.fk(current)
        tool = pose[:3, 3]
        orientation = pose[:3, :3]
        candidates = list(self.tabletop_candidates(arm.index, p, mallet_rotation, rotation.T @ mallet_rotation, relative))
        if not candidates:
            return False
        candidates.sort(key=lambda item: np.linalg.norm(item[1] + [0, 0, 0.02] - tool) + 0.08 * Rotation.from_matrix(item[2] @ orientation.T).magnitude())
        reference = np.asarray(self.keys[-1].get('hit_world_m', p))
        candidates = rank_release_candidates(arm, current, candidates, reference, self.result)
        inward = arm.kine.base[:3, 3] - tool
        inward[2] = 0.0
        inward /= max(1e-09, np.linalg.norm(inward))
        options = [None, inward * 0.04 + np.array([0.0, 0.0, 0.02]), inward * 0.08 + np.array([0.0, 0.0, 0.04])]
        proxies = self.result.get('native_collision_proxies', {}).get(str(arm.index), {})
        obstacle_records = [dict(name=v['object'], world_bounds_m=[v['world_low_m'], v['world_high_m']]) for v in proxies.values() if v['object'] != 'mallet']
        if not obstacle_records:
            obstacle_records = self.result.get('reference_clutter', {}).get('objects', [])
        boxes = finger_boxes(obstacle_records)
        best_cost = float('inf')
        for escape in options:
            escape_seconds = 0.0
            start = current
            if escape is not None:
                try:
                    route = self._pickup_budget.plan(self.curobo_backend, arm.index, start, tool + escape, orientation, 'route_probe_lift_after_' + str(self.keys[-1]['key']), 'mallet')
                    start = route[-1]
                    escape_seconds = planned_motion_seconds(route, arm.kine, getattr(self, 'physics_dt', 0.004), getattr(self, 'motion_speed', 2.0), 'lift_after_key', 0.5)
                except RuntimeError as exc:
                    if isinstance(exc, (PreflightBudgetExceeded, CandidateBudgetExceeded)):
                        if best_cost < float('inf'):
                            return True
                        raise
                    if any((k in str(exc).lower() for k in ('out of memory', 'cuda error', 'illegal memory'))):
                        raise
                    continue
            for (head, place_tool, place_rotation) in candidates[:32]:
                if hasattr(self, 'finger_geometry'):
                    try:
                        for opening in np.linspace(0.0, 0.044, 9):
                            self.finger_geometry.check_pose(place_tool, place_rotation, opening, boxes, table_z=float(self.layout_item['default_pos'][2]))
                    except RuntimeError as exc:
                        self.result.setdefault('release_preflight_rejections', []).append(dict(error=str(exc), stage='opening_geometry'))
                        continue
                for hover in (0.02, 0.04, 0.1):
                    try:
                        above = self._pickup_budget.plan(self.curobo_backend, arm.index, start, place_tool + [0, 0, hover], place_rotation, 'route_probe_place_above', 'mallet')
                        lower = self._pickup_budget.plan(self.curobo_backend, arm.index, above[-1], place_tool, place_rotation, 'route_probe_place_lower', 'mallet')
                        retreat = self._pickup_budget.plan(self.curobo_backend, arm.index, lower[-1], place_tool + [0, 0, 0.03], place_rotation, 'route_probe_release_retreat')
                        if hasattr(self, 'finger_geometry'):
                            table_z = float(self.layout_item['default_pos'][2])
                            for path in (above, lower):
                                self.finger_geometry.check_path(path, arm.kine.fk, 0.0, boxes, table_z=table_z, minimum_steps=40)
                            for opening in np.linspace(0.0, 0.044, 9):
                                self.finger_geometry.check_pose(place_tool, place_rotation, opening, boxes, table_z=table_z)
                            self.finger_geometry.check_path(retreat, arm.kine.fk, 0.044, boxes, table_z=table_z, minimum_steps=40)
                        cost = release_motion_seconds(above, lower, retreat, arm.kine, getattr(self, 'physics_dt', 0.004), getattr(self, 'motion_speed', 2.0))
                        total = getattr(self, '_preflight_seconds_before_release', 0.0) + escape_seconds + cost + 0.75
                        timing = dict(estimated_total_seconds=total, seconds_before_release=getattr(self, '_preflight_seconds_before_release', None), release_motion_seconds=cost, release_escape_seconds=escape_seconds, fits_30s=total <= 30.0)
                        self.result['full_route_time_preflight'] = timing
                        if total > 30.0:
                            self.result.setdefault('release_preflight_rejections', []).append(dict(stage='full_route_time_budget', **timing))
                            continue
                        if cost < best_cost:
                            best_cost = cost
                            self.preflight_placement = (head.copy(), place_tool.copy(), place_rotation.copy())
                            self.preflight_release_escape = None if escape is None else escape.copy()
                            self.result['preflight_release_route'] = dict(escape_xyz_m=None if escape is None else escape.tolist(), hover_m=hover, estimated_motion_seconds=cost, passed=True)
                        if cost <= 3.0:
                            return True
                    except RuntimeError as exc:
                        if isinstance(exc, (PreflightBudgetExceeded, CandidateBudgetExceeded)):
                            if best_cost < float('inf'):
                                return True
                            raise
                        if any((k in str(exc).lower() for k in ('out of memory', 'cuda error', 'illegal memory'))):
                            raise
                        self.result.setdefault('release_preflight_rejections', []).append(dict(error=str(exc), hover_m=hover))
        return best_cost < float('inf')

    def mallet_pick_candidates(self, p, r):
        down = np.array([0.0, 0.0, -1.0])
        jaw = np.cross(down, r[:, 1])
        if np.linalg.norm(jaw) < 1e-06:
            raise RuntimeError('Mallet shaft is vertical; no validated pinch')
        jaw /= np.linalg.norm(jaw)
        profile = strategy_for(getattr(getattr(self, 'args', None), 'hard_episode_index', -1))
        distances = profile.get('candidate_distances', profile['distances'])
        tilts = profile['tilts']
        for tilt in tilts:
            for distance in distances:
                for sign in (1.0, -1.0):
                    grasp = p + r @ np.array([0, distance * self.scale, 0])
                    y = jaw * sign
                    base = np.column_stack([down, y, np.cross(down, y)])
                    rotation = Rotation.from_rotvec(jaw * np.deg2rad(tilt)).as_matrix() @ base
                    tool = grasp - rotation @ np.array([0.151, 0, 0])
                    if hasattr(self, 'layout_item') and hasattr(self, 'finger_geometry') and hasattr(self.finger_geometry, 'meshes'):
                        table_z = float(self.layout_item['default_pos'][2])
                        bottom = min((float((vertices @ rotation.T + tool)[..., 2].min()) for opening in (0.044, 0.022, 0.0) for vertices in self.finger_geometry.meshes(opening).values()))
                        if bottom < table_z + 0.001:
                            correction = table_z + 0.002 - bottom
                            if correction <= 0.01:
                                tool = tool + np.array([0.0, 0.0, correction])
                                self.result.setdefault('pickup_table_margin_adjustments', []).append(dict(grasp_offset_m=distance * self.scale, jaw_sign=sign, tilt_deg=tilt, vertical_tool_shift_m=correction, original_finger_clearance_m=bottom - table_z, target_finger_clearance_m=0.002, maximum_shift_m=0.01))
                    yield (distance, sign, tilt, rotation, tool)

    def plan_checked_pickup(self, arm, current, tool, rotation):
        """Use native staged poses when the direct native route sweeps a finger below the table."""

        def solve(start, position, orientation, phase):
            path = self._pickup_budget.plan(self.curobo_backend, arm.index, start, position, orientation, 'route_probe_' + phase)
            if hasattr(self, 'finger_geometry'):
                self.finger_geometry.check_path(path, arm.kine.fk, 0.044, finger_boxes(self.result.get('reference_clutter', {}).get('objects', [])), table_z=float(self.layout_item['default_pos'][2]), minimum_steps=40)
            return path
        errors = []
        self._planned_pickup_seconds = 0.0
        for hover in (0.04, 0.06, 0.1):
            try:
                first = solve(current, tool - hover * rotation[:, 0], rotation, 'approach_mallet')
                pinch = solve(first[-1], tool, rotation, 'grasp_mallet')
                self._planned_pickup_seconds = planned_motion_seconds(first, arm.kine, getattr(self, 'physics_dt', 0.004), getattr(self, 'motion_speed', 2.0), 'approach_mallet') + planned_motion_seconds(pinch, arm.kine, getattr(self, 'physics_dt', 0.004), getattr(self, 'motion_speed', 2.0), 'grasp_mallet')
                stages = None if hover == 0.1 else [(tool - hover * rotation[:, 0], rotation, 'approach_mallet'), (tool, rotation, 'grasp_mallet')]
                self.result.setdefault('pickup_hover_search', []).append(dict(hover_m=hover, passed=True))
                return (pinch, stages)
            except RuntimeError as exc:
                if isinstance(exc, (PreflightBudgetExceeded, CandidateBudgetExceeded)):
                    raise
                if 'finger collision' not in str(exc) and 'pose planning failed' not in str(exc):
                    raise
                errors.append(str(exc))
                self.result.setdefault('pickup_hover_search', []).append(dict(hover_m=hover, passed=False, error=str(exc)))
        original_error = errors[-1]
        (position, initial_rotation) = arm.pose()
        raised = position.copy()
        raised[2] = max(float(position[2]), float((tool - 0.1 * rotation[:, 0])[2])) + 0.08
        stages = [(raised, initial_rotation, 'pregrasp_mallet_raise'), (raised, rotation, 'pregrasp_mallet_rotate'), (tool - 0.04 * rotation[:, 0], rotation, 'approach_mallet'), (tool - 0.025 * rotation[:, 0], rotation, 'grasp_mallet_step_0'), (tool - 0.01 * rotation[:, 0], rotation, 'grasp_mallet_step_1'), (tool, rotation, 'grasp_mallet')]
        joint = current
        for (position, orientation, phase) in stages:
            path = solve(joint, position, orientation, phase)
            self._planned_pickup_seconds += planned_motion_seconds(path, arm.kine, getattr(self, 'physics_dt', 0.004), getattr(self, 'motion_speed', 2.0), phase)
            joint = path[-1]
        self.result.setdefault('pickup_staging_search', []).append(dict(arm=arm.index, original_direct_error=original_error, passed=True, stages=[dict(phase=phase, position_m=position.tolist()) for (position, _, phase) in stages]))
        return (path, stages)

    def checkpoint_pickup(self, record):
        from core.common.collection_guard import atomic_json
        if hasattr(self, 'args') and hasattr(self.args, 'output_dir'):
            atomic_json(self.args.output_dir / 'strategy_progress.json', dict(candidate=record, attempted=len(self.result.get('pickup_route_search', [])), budget=self.result.get('pickup_preflight_budget')))
        print('[PICKUP_SEARCH]', json.dumps({k: v[:350] if isinstance(v, str) else v for (k, v) in record.items()}), flush=True)

    def choose_mallet_pick(self, p, r):
        candidates = []
        for candidate in self.mallet_pick_candidates(p, r):
            (distance, sign, tilt, rotation, tool) = candidate
            try:
                if hasattr(self, 'finger_geometry'):
                    for opening in (0.044, 0.022, 0.0):
                        self.finger_geometry.check_pose(tool, rotation, opening, finger_boxes(self.result.get('reference_clutter', {}).get('objects', [])), table_z=float(self.layout_item['default_pos'][2]), clearance_m=0.001)
            except RuntimeError as exc:
                self.result.setdefault('pickup_geometry_rejections', []).append(dict(grasp_offset_m=distance * self.scale, jaw_sign=sign, tilt_deg=tilt, error=str(exc)))
                continue
            candidates.append(candidate)
        if not candidates:
            raise RuntimeError('No table-clear mallet pinch geometry')
        distances = (0.055, 0.035, 0.045, 0.05, 0.04, 0.06, 0.03, 0.065)
        tilts = (0.0, 25.0, -25.0, 40.0, -40.0, 60.0, -60.0, 75.0, -75.0)
        if getattr(getattr(self, 'args', None), 'hard_episode_index', -1) >= 50:
            distances = (0.055, 0.05, 0.06, 0.045, 0.04, 0.035, 0.03, 0.065)
        profile = strategy_for(getattr(getattr(self, 'args', None), 'hard_episode_index', -1))
        distances = profile['distances']
        tilts = profile['tilts']
        candidates.sort(key=lambda c: (tilts.index(c[2]), distances.index(c[0]), c[1] < 0))
        rejected_file = getattr(getattr(self, 'args', None), 'rejected_picks', None)
        rejected = _public_loads(rejected_file.read_text()) if rejected_file else []
        global_seconds = profile['global_seconds']
        route_seconds = profile['route_seconds']
        max_calls = profile['max_calls']
        self._pickup_budget = PreflightBudget(seconds=global_seconds, max_calls=max_calls)
        for (candidate, arm) in rank_pickup_pairs(self, candidates, preferred_arm=profile.get('preferred_arm')):
            (distance, sign, tilt, rotation, tool) = candidate
            record = dict(arm=arm.index, grasp_offset_m=distance * self.scale, jaw_sign=sign, tilt_deg=tilt)
            if any((all((abs(float(record[k]) - float(old[k])) < 1e-07 for k in record)) for old in rejected)):
                self.result.setdefault('pickup_measured_rejections', []).append(record)
                continue
            try:
                self._pickup_budget.namespace = (arm.index, float(distance), float(sign), float(tilt))
                self._pickup_budget.candidate_deadline = None
                self._pickup_budget.begin_candidate(seconds=profile['pick_seconds'])
                current = arm.robot.get_joint_positions()[arm.arm].copy()
                (pinch, stages) = self.plan_checked_pickup(arm, current, tool, rotation)
                self._pickup_budget.candidate_deadline = None
                self._pickup_budget.begin_candidate(seconds=route_seconds)
                selected = self.probe_play_route(arm, pinch[-1], p, r, tool, rotation)
            except RuntimeError as exc:
                self.result['pickup_preflight_budget'] = dict(planner_calls=self._pickup_budget.calls, cache_hits=self._pickup_budget.cache_hits, seconds=global_seconds, max_calls=max_calls, pick_candidate_seconds=profile['pick_seconds'], complete_route_seconds=route_seconds, exhausted=isinstance(exc, PreflightBudgetExceeded))
                if isinstance(exc, PreflightBudgetExceeded):
                    record.update(passed=False, error=str(exc))
                    self.result.setdefault('pickup_route_search', []).append(record)
                    self.checkpoint_pickup(record)
                    raise
                if any((k in str(exc).lower() for k in ('out of memory', 'cuda error', 'illegal memory'))):
                    raise
                record.update(passed=False, error=str(exc))
                self.result.setdefault('pickup_route_search', []).append(record)
                self.checkpoint_pickup(record)
                continue
            self.result['pickup_preflight_budget'] = dict(planner_calls=self._pickup_budget.calls, cache_hits=self._pickup_budget.cache_hits, seconds=global_seconds, max_calls=max_calls, pick_candidate_seconds=profile['pick_seconds'], complete_route_seconds=route_seconds)
            self.preferred_strikes = selected
            self.preferred_pickup_stages = stages
            record.update(passed=True, whole_key_sequence_preflight=True)
            self.result.setdefault('pickup_route_search', []).append(record)
            self.checkpoint_pickup(record)
            return (arm, tool, rotation)
        raise RuntimeError('No pickup with a complete collision-checked key route; see pickup_route_search and route_preflight_diagnostics')

    def close_mallet(self, a):
        index = a.index
        a.mark('close_mallet')
        q = (a.commanded if hasattr(a, 'commanded') else a.robot.get_joint_positions())[a.arm].copy()
        trace = []
        for (tick, t) in enumerate(np.linspace(0.044, 0, 150)):
            a.command(q, float(t))
            self.step()
            if tick % 10 == 0 or tick == 149:
                import carb
                sample = dict(step=self.step_count, target_finger_joint_m=float(t), measured_finger_joints_m=np.asarray(a.robot.get_joint_positions()[a.grip]).tolist(), disable_contact_processing=carb.settings.get_settings().get('/physics/disableContactProcessing'), fingers=[])
                for view in self.grasp_sensors[index]:
                    data = view.get_contact_force_data(dt=self.physics_dt)
                    sample['fingers'].append(dict(net=numpy_value(view.get_net_contact_forces(dt=self.physics_dt)).tolist(), matrix=numpy_value(view.get_contact_force_matrix(dt=self.physics_dt)).tolist(), counts=numpy_value(data[4]).tolist(), force_max=float(np.max(np.abs(numpy_value(data[0])), initial=0))))
                trace.append(sample)
        previous = np.asarray(a.robot.get_joint_positions()[a.grip]).copy()
        stable = 0
        settled = False
        monitor = GripStability(self.physics_dt)
        for tick in range(max(1, round(2.0 / self.physics_dt))):
            a.command(q, 0.0)
            self.step()
            current = np.asarray(a.robot.get_joint_positions()[a.grip]).copy()
            speed = float(np.max(np.abs(current - previous)) / self.physics_dt)
            previous = current
            (object_p, object_r) = self.pose()
            (tool_p, tool_r) = a.pose()
            stability = monitor.update(object_p, object_r, tool_p, tool_r, speed, self.live_grasp_counts)
            measured = self.state('mallet')
            sdk_linear_speed = float(np.linalg.norm(measured['linear_velocity_m_s']))
            sdk_angular_speed = float(np.linalg.norm(measured['angular_velocity_rad_s']))
            settled = stability['passed']
            stable = stability['stable_contact_samples']
            if settled:
                break
        self.result['gripper_convergence'] = dict(**stability, jaw_speed_m_s=speed, wait_steps=tick + 1, measured_finger_joints_m=previous.tolist(), relative_stability_required=True, velocity_source='successive measured world poses at physics_dt', sdk_object_linear_speed_m_s=sdk_linear_speed, sdk_object_angular_speed_rad_s=sdk_angular_speed, stable_window_required_s=0.15, diagnostic_anchor_reset=False)
        (self.args.output_dir / 'grasp_sensor_trace.json').write_text(json.dumps(trace, indent=2) + '\n')
        forces = self.live_grasp
        self.result['grasp_contact_forces_n'] = forces
        self.result['grasp_native_contact_counts'] = self.live_grasp_counts
        self.result['contact_validation_policy'] = 'bilateral native contact points plus measured lift and rigid relative pose stability; zero reported force retained'
        if min(self.live_grasp_counts) < 1:
            raise RuntimeError(f'Two-finger contact not established: {self.live_grasp_counts}')
        if not settled:
            raise RuntimeError(f'Mallet jaw convergence timeout: speed={speed:.6f}m/s, contacts={self.live_grasp_counts}')

    def run(self):
        self.wait(0.3)
        self.setup_video()
        self.wait(0.08)
        self.scale = float(self.native_objects['mallet'].scale[0])
        self.active_arm = self.arms[0]
        (p, r) = self.pose()
        self.initial_pose = (p.copy(), r.copy())
        (a, ep, er) = self.choose_mallet_pick(p, r)
        self.active_arm = a
        index = a.index
        stages = getattr(self, 'preferred_pickup_stages', None)
        if stages:
            for (position, rotation, phase) in stages:
                self.move(position, rotation, phase, 0.8 if phase.startswith('grasp_mallet') else 0.7)
        else:
            self.move(ep - 0.1 * er[:, 0], er, 'approach_mallet')
            self.move(ep, er, 'grasp_mallet', 0.8)
        self.close_mallet(a)
        (p, r) = self.pose()
        (ep, er) = a.pose()
        self.relative = er.T @ (p - ep)
        self.relative_rotation = er.T @ r
        self.holding = True
        a.target = 'mallet'
        initial_lift = p.copy()
        self.move(ep + [0, 0, 0.015], er, 'trial_lift_mallet', seconds=0.7 if self.args.strike_tempo == 'brisk' else 1.2, grip=0)
        self.wait(0.15 if self.motion_speed > 1 else 0.25)
        (trial_p, _) = self.pose()
        (tool_p, tool_r) = a.pose()
        trial_drift = float(np.linalg.norm(trial_p - (tool_p + tool_r @ self.relative)))
        trial_rise = float(trial_p[2] - initial_lift[2])
        trial_passed = trial_rise >= 0.01 and trial_drift <= 0.003 and (min(self.live_grasp_counts) >= 1)
        self.result['physical_trial_lift'] = dict(passed=trial_passed, rise_m=trial_rise, relative_drift_m=trial_drift, contact_counts=self.live_grasp_counts.copy())
        if not trial_passed:
            raise RuntimeError('Mallet failed measured trial lift retention')
        self.move(ep + getattr(self, 'preferred_lift_delta', np.array([0.0, 0.0, 0.08])), er, 'lift_mallet', grip=0)
        (p, r) = self.pose()
        self.result['measured_lift_m'] = float(p[2] - self.initial_pose[0][2])
        if self.result['measured_lift_m'] < 0.06:
            raise RuntimeError('Mallet did not physically lift')
        first = self.keys[0]['key']
        preferred = self.preferred_strikes[first]
        probe_rotation = next((c for (angle, yaw, c) in self.strike_candidates(first, r[:, 1], er) if (angle, yaw) == preferred))
        delta = Rotation.from_matrix(probe_rotation @ er.T).as_rotvec()
        if np.linalg.norm(delta) > np.deg2rad(3.0):
            (tool_p, tool_r) = a.pose()
            (head, _) = self.pose()
            probe = Rotation.from_rotvec(delta * min(1.0, np.deg2rad(8.0) / np.linalg.norm(delta))).as_matrix() @ tool_r
            fraction = min(1.0, np.deg2rad(8.0) / np.linalg.norm(delta))
            first_above = self.key_target(self.keys[0])[1]
            probe_head = head + fraction * (first_above - head)
            self.move(probe_head - probe @ self.relative, probe, 'grip_rotation_probe', 1.2, grip=0)
            self.result['rotation_probe_translation_m'] = (probe_head - head).tolist()
            self.wait(0.12 if self.motion_speed > 1 else 0.2)
            self.result['physical_rotation_probe'] = dict(passed=True, angle_deg=min(8.0, float(np.rad2deg(np.linalg.norm(delta)))), return_motion_omitted=True, continuation='measured collision-checked first-key approach')
        for key in self.keys:
            (center, above) = self.key_target(key)
            completed = False
            candidates = list(self.strike_candidates(key['key'], r[:, 1], er))
            preferred = self.preferred_strikes.get(key['key'])
            candidates.sort(key=lambda item: item[:2] != preferred)
            for (angle, yaw, candidate) in candidates:
                try:
                    start = a.robot.get_joint_positions()[a.arm].copy()
                    approach = self.curobo_backend.plan_pose(a.index, start, above - candidate @ self.relative, candidate, f"route_probe_approach_key_{key['key']}", 'mallet')
                    strike = self.curobo_backend.plan_pose(a.index, approach[-1], center - candidate @ self.relative, candidate, f"route_probe_strike_{key['key']}", 'mallet')
                    self.curobo_backend.plan_pose(a.index, strike[-1], above - candidate @ self.relative, candidate, f"route_probe_lift_after_{key['key']}", 'mallet')
                except RuntimeError as exc:
                    if any((word in str(exc).lower() for word in ('cuda', 'out of memory', 'illegal memory'))):
                        raise
                    self.result.setdefault('strike_candidate_search', []).append(dict(key=key['key'], tilt_deg=angle, yaw_deg=yaw, stage='preflight', error=str(exc)))
                    continue
                strike_rotation = candidate
                try:
                    self.move(above - strike_rotation @ self.relative, strike_rotation, f"approach_key_{key['key']}", getattr(self, 'strike_timing', STRIKE_TEMPOS['brisk'])['approach_s'], grip=0)
                except RuntimeError as exc:
                    if 'cuRobo motor tracking error' not in str(exc) and 'pose planning failed' not in str(exc):
                        raise
                    self.result.setdefault('strike_candidate_search', []).append(dict(key=key['key'], tilt_deg=angle, yaw_deg=yaw, stage='approach', error=str(exc)))
                    continue
                self.sequence.observe(None, 0, 0, True, self.step_count)
                before = len(self.sequence.events)
                a.mark(f"strike_{key['key']}")
                try:
                    start = a.robot.get_joint_positions()[a.arm].copy()
                    path = self.curobo_backend.plan_pose(a.index, start, center - strike_rotation @ self.relative, strike_rotation, f"strike_{key['key']}", 'mallet')
                    brisk = getattr(self.args, 'strike_tempo', 'standard') == 'brisk'
                    timed = gentle_timed_path(path, a.kine, self.physics_dt, max(1, round(getattr(self, 'strike_timing', STRIKE_TEMPOS['brisk'])['down_s'] / self.physics_dt)), joint_speed=0.4 if brisk else 0.25, ee_speed=0.065 if brisk else 0.04, angular_speed=0.7 if brisk else 0.25)
                    for q in timed:
                        a.command(q, 0)
                        self.step()
                        if len(self.sequence.events) > before:
                            a.command(a.robot.get_joint_positions()[a.arm], 0)
                            break
                except RuntimeError as exc:
                    if 'cuRobo motor tracking error' not in str(exc) and 'pose planning failed' not in str(exc):
                        raise
                    self.result.setdefault('contact_approach_recoveries', []).append(dict(key=key['key'], tilt_deg=angle, yaw_deg=yaw, error=str(exc)))
                if len(self.sequence.events) == before + 1:
                    self.result.setdefault('selected_strike_orientations', []).append(dict(key=key['key'], tilt_deg=angle, yaw_deg=yaw))
                    self.lift_after_key(key['key'], above, strike_rotation)
                    completed = True
                    break
                self.result.setdefault('strike_candidate_search', []).append(dict(key=key['key'], tilt_deg=angle, yaw_deg=yaw, stage='contact', error='No new validated downward head contact'))
                (current_p, current_r) = a.pose()
                self.move(current_p + [0, 0, 0.04], current_r, f"recover_key_{key['key']}", 0.35, grip=0)
            if not completed:
                raise RuntimeError(f"No validated physical strike for key {key['key']} after bounded native cuRobo orientation search")
        self.place_mallet()
        self.result.update(strike_events=self.sequence.events, home_return=dict(required=False, passed=False, reason='Task ends after stable tabletop release'), success=self.sequence.complete and self.result['mallet_placement']['passed'])

    def lift_after_key(self, key, above, rotation):
        """Recover a blocked retraction with fresh native solves and measured pose."""
        phase = f'lift_after_{key}'
        try:
            self.move(above - rotation @ self.relative, rotation, phase, getattr(self, 'strike_timing', STRIKE_TEMPOS['brisk'])['lift_s'], grip=0)
            return
        except RuntimeError as exc:
            if any((k in str(exc).lower() for k in ('out of memory', 'cuda error', 'illegal memory'))):
                raise
            if 'motor tracking error' not in str(exc) and 'pose planning failed' not in str(exc):
                raise
            initial_error = str(exc)
        for rise in (0.02, 0.04):
            try:
                (tool, measured_rotation) = self.active_arm.pose()
                self.move(tool + [0, 0, rise], measured_rotation, f'recover_key_{key}_lift', 0.8, grip=0)
                (_, measured_rotation) = self.active_arm.pose()
                self.move(above - measured_rotation @ self.relative, measured_rotation, phase, 0.5, grip=0)
            except RuntimeError as exc:
                if any((k in str(exc).lower() for k in ('out of memory', 'cuda error', 'illegal memory'))):
                    raise
                if 'motor tracking error' not in str(exc) and 'pose planning failed' not in str(exc):
                    raise
                continue
            self.result.setdefault('contact_lift_recoveries', []).append(dict(key=key, initial_error=initial_error, measured_vertical_retreat_m=rise, passed=True, policy='fresh native routes; original tracking and grip limits unchanged'))
            return
        raise RuntimeError(f'Post-contact lift recovery failed: {initial_error}')

    def tabletop_candidates(self, arm_index, initial_p, initial_rotation, object_to_tool, relative):
        """Whole-body geometry, both table sides and alternative flat yaw angles."""
        local = np.asarray(_public_loads((Path(__file__).resolve().parents[1] / 'assets/objects/mallet/00000/metadata.json').read_text())['geometry']['aligned_bbox']['vertices']) * self.scale
        table_z = float(self.layout_item['default_pos'][2])
        side = -1 if arm_index == 0 else 1
        xy = [tuple(initial_p[:2]), (side * 0.22, -0.2), (side * 0.3, -0.16), (side * 0.16, -0.24), (side * 0.28, -0.28), (side * 0.1, -0.18)]
        xy += [(float(initial_p[0] + dx), float(initial_p[1] + dy)) for dx in (-0.08, -0.04, 0.0, 0.04, 0.08) for dy in (-0.08, -0.04, 0.0, 0.04, 0.08)]
        xy += [(x, y) for y in (-0.24, -0.16, -0.08, 0.08, 0.16) for x in (side * 0.32, side * 0.24, side * 0.12, -side * 0.12, -side * 0.24, -side * 0.32)]
        occupied = [(np.asarray(v['world_low_m']), np.asarray(v['world_high_m'])) for v in self.result.get('native_collision_proxies', {}).get(str(arm_index), {}).values() if not v['carried'] and (not v['object'].startswith('other_arm/'))]
        rotations = [Rotation.from_euler('z', yaw, degrees=True).as_matrix() @ initial_rotation for yaw in (0, 90, -90, 45, -45, 180)]
        if getattr(self, 'holding', False):
            (current_head, current_rotation) = self.pose()
            delta = current_rotation @ initial_rotation.T
            yaw = np.arctan2(delta[1, 0] - delta[0, 1], delta[0, 0] + delta[1, 1])
            closest = Rotation.from_euler('z', yaw).as_matrix() @ initial_rotation
            rotations.insert(0, closest)
            rotations.sort(key=lambda candidate: Rotation.from_matrix(candidate @ current_rotation.T).magnitude())
            xy += [(float(current_head[0] + dx), float(current_head[1] + dy)) for dx in np.arange(-0.16, 0.161, 0.02) for dy in np.arange(-0.16, 0.161, 0.02)]
            xy += [(float(current_head[0] + dx), float(current_head[1] + dy)) for dx in np.arange(-0.32, 0.321, 0.04) for dy in np.arange(-0.32, 0.321, 0.04) if max(abs(dx), abs(dy)) > 0.161]
        if not getattr(self, 'holding', False) and getattr(self, 'keys', None):
            end = np.asarray(self.keys[-1]['hit_world_m'])
            xy += [(float(end[0] + dx), float(end[1] + dy)) for dx in np.arange(-0.16, 0.161, 0.02) for dy in np.arange(-0.16, 0.161, 0.02)]
        reference = self.pose()[0] if getattr(self, 'holding', False) else np.asarray(self.keys[-1]['hit_world_m']) if getattr(self, 'keys', None) else initial_p
        xy = list(dict.fromkeys(xy))
        if getattr(self, 'holding', False):
            xy.sort(key=lambda point: np.linalg.norm(np.asarray(point) - reference[:2]))
        for (x, y) in xy:
            for object_rotation in rotations:
                offsets = local @ object_rotation.T
                head = np.array([x, y, table_z - offsets[:, 2].min() + 0.01])
                low = head + offsets.min(axis=0)
                high = head + offsets.max(axis=0)
                if np.any(low[:2] < [-0.48, -0.36]) or np.any(high[:2] > [0.48, 0.32]):
                    continue
                if any((np.all(high[:2] + 0.012 > lo[:2]) and np.all(low[:2] - 0.012 < hi[:2]) for (lo, hi) in occupied)):
                    continue
                tool_rotation = object_rotation @ object_to_tool.T
                yield (head, head - tool_rotation @ relative, tool_rotation)

    def placement_candidates(self):
        fallback = getattr(self, 'preflight_placement', None)
        if fallback is not None:
            yield fallback
        (head, r) = self.pose()
        (_, er) = self.active_arm.pose()
        (current, rotation) = self.active_arm.pose()
        candidates = list(self.tabletop_candidates(self.active_arm.index, *self.initial_pose, er.T @ r, self.relative))
        candidates.sort(key=lambda candidate: np.linalg.norm(candidate[1] + [0, 0, 0.02] - current) / 0.2 + Rotation.from_matrix(candidate[2] @ rotation.T).magnitude() / 1.4)
        if hasattr(self.active_arm, 'kine'):
            q = self.active_arm.robot.get_joint_positions()[self.active_arm.arm].copy()
            candidates = rank_release_candidates(self.active_arm, q, candidates, head, self.result)
        yield from candidates[:12]
        yield from candidates[12:]

    def place_mallet(self):
        escape = getattr(self, 'preflight_release_escape', None)
        if escape is not None:
            (tool, orientation) = self.active_arm.pose()
            self.move(tool + escape, orientation, f"lift_after_{self.keys[-1]['key']}", 0.5, grip=0)
            self.result['executed_preflight_release_escape_m'] = escape.tolist()
        for attempt in range(2):
            try:
                self._place_mallet_search()
                return
            except RuntimeError as exc:
                search_failure = str(exc)
                if attempt or not search_failure.startswith(('Tabletop release search budget exhausted', 'No reachable unoccupied tabletop placement for mallet')):
                    raise
            a = self.active_arm
            (tool, rotation) = a.pose()
            final_key = self.keys[-1]['key']
            inward = a.kine.base[:3, 3] - tool
            inward[2] = 0.0
            inward /= max(1e-09, np.linalg.norm(inward))
            target = None
            for (distance, rise) in ((0.04, 0.02), (0.08, 0.04), (0.0, 0.02)):
                delta = inward * distance + np.array([0.0, 0.0, rise])
                try:
                    current = a.robot.get_joint_positions()[a.arm].copy()
                    self.curobo_backend.plan_pose(a.index, current, tool + delta, rotation, f'route_probe_lift_after_{final_key}', 'mallet')
                except RuntimeError as exc:
                    if any((x in str(exc).lower() for x in ('out of memory', 'cuda error', 'illegal memory'))):
                        raise
                    continue
                target = tool + delta
                break
            if target is None:
                raise RuntimeError(search_failure + '; no collision-checked inward/upward final-key retreat')
            self.move(target, rotation, f'lift_after_{final_key}', 0.5, grip=0)
            self.result.setdefault('release_clearance_recoveries', []).append(dict(initial_search_error=search_failure, additional_vertical_lift_m=rise, retreat_xyz_m=delta.tolist(), measured_start_tool_position_m=tool.tolist(), passed=True, native_and_physical_gates_unchanged=True))

    def _place_mallet_search(self):
        a = self.active_arm
        deadline = time.monotonic() + 240.0
        planning_calls = 0
        for (head, tool, rotation) in self.placement_candidates():
            if time.monotonic() >= deadline or planning_calls >= 72:
                raise RuntimeError('Tabletop release search budget exhausted without a complete collision-checked route')
            clearance = None
            best_seconds = float('inf')
            for hover in (0.02, 0.04, 0.1):
                try:
                    if time.monotonic() >= deadline or planning_calls >= 72:
                        break
                    planning_calls += 1
                    current = a.robot.get_joint_positions()[a.arm].copy()
                    above = self.curobo_backend.plan_pose(a.index, current, tool + [0, 0, hover], rotation, 'route_probe_place_above', 'mallet')
                    lower = self.curobo_backend.plan_pose(a.index, above[-1], tool, rotation, 'route_probe_place_lower', 'mallet')
                    retreat = self.curobo_backend.plan_pose(a.index, lower[-1], tool + [0, 0, 0.03], rotation, 'route_probe_release_retreat')
                except RuntimeError as exc:
                    if any((k in str(exc).lower() for k in ('out of memory', 'cuda error', 'illegal memory'))):
                        raise
                    self.result.setdefault('placement_search', []).append(dict(head_position_m=head.tolist(), hover_m=hover, error=str(exc)))
                    continue
                estimated_seconds = release_motion_seconds(above, lower, retreat, a.kine, self.physics_dt, self.motion_speed)
                if estimated_seconds < best_seconds:
                    clearance = hover
                    best_seconds = estimated_seconds
            if clearance is None:
                continue
            self.result['last_release_budget'] = dict(simulated_seconds=self.step_count * self.physics_dt, estimated_motion_seconds=best_seconds, reserve_for_opening_settling_s=0.75, head_m=head.tolist(), hover_m=clearance, fits_30s=self.step_count * self.physics_dt + best_seconds + 0.75 <= 30.0)
            if hasattr(self, 'args') and hasattr(self.args, 'output_dir'):
                from core.common.collection_guard import atomic_json
                atomic_json(self.args.output_dir / 'placement_progress.json', self.result['last_release_budget'])
            if self.step_count * self.physics_dt + best_seconds + 0.75 > 30.0:
                self.result.setdefault('placement_search', []).append(dict(head_position_m=head.tolist(), estimated_motion_seconds=best_seconds, error='Native release path cannot fit remaining 30s motion budget'))
                continue
            self.result['placement_goal'] = dict(head_m=head.tolist(), tool_m=tool.tolist(), rotation=rotation.tolist(), hover_m=clearance)
            self.move(tool + [0, 0, clearance], rotation, 'place_mallet_above', grip=0)
            self.move(tool, rotation, 'place_mallet_lower', seconds=0.5, grip=0)
            a.mark('release_mallet')
            a.command(a.robot.get_joint_positions()[a.arm], 0.044)
            self.holding = False
            a.target = None
            if self.motion_speed > 1:
                stable_open = 0
                for opening_tick in range(max(1, round(0.5 / self.physics_dt))):
                    self.step()
                    joints = np.asarray(a.robot.get_joint_positions()[a.grip])
                    jaw_speed = float(np.max(np.abs(a.robot.get_joint_velocities()[a.grip])))
                    good = bool(np.max(np.abs(joints - 0.044)) < 0.001 and jaw_speed < 0.001 and (max(self.live_grasp_counts) == 0))
                    stable_open = stable_open + 1 if good else 0
                    if stable_open >= 8:
                        break
                self.result['release_opening_wait'] = dict(steps=opening_tick + 1, stable_samples=stable_open, measured_jaw_speed_m_s=jaw_speed, measured_finger_joints_m=joints.tolist())
            else:
                self.wait(0.8)
            for _ in range(max(1, round(0.3 / self.physics_dt))):
                if max(self.live_grasp_counts) == 0:
                    break
                self.step()
            if max(self.live_grasp_counts) > 0:
                raise RuntimeError('Mallet release still has finger contact')
            (ep, er) = a.pose()
            self.move(ep + [0, 0, 0.03], er, 'release_retreat', seconds=0.6)
            if self.motion_speed <= 1:
                self.wait(0.5)
            before = np.array(self.state('mallet')['position_m'])
            self.wait(0.25 if self.motion_speed > 1 else 0.4)
            state = self.state('mallet')
            after = np.array(state['position_m'])
            (_, actual_rotation) = self.pose()
            bounds = after + np.asarray(_public_loads((Path(__file__).resolve().parents[1] / 'assets/objects/mallet/00000/metadata.json').read_text())['geometry']['aligned_bbox']['vertices']) * self.scale @ actual_rotation.T
            bottom = float(bounds[:, 2].min())
            table_z = float(self.layout_item['default_pos'][2])
            drift = float(np.linalg.norm(after - before))
            speed = float(np.linalg.norm(state['linear_velocity_m_s']))
            passed = bool(abs(bottom - table_z) < 0.012 and drift < 0.005 and (speed < 0.02) and np.all(bounds[:, :2] > [-0.48, -0.36]) and np.all(bounds[:, :2] < [0.48, 0.32]) and (max(self.live_grasp_counts) == 0))
            self.result['mallet_placement'] = dict(required=True, passed=passed, released=True, target_head_m=head.tolist(), approach_clearance_m=clearance, pre_opening_table_gap_m=0.01, natural_gravity_settling_required=True, post_release_retreat_m=0.03, position_m=after.tolist(), bottom_height_m=bottom, table_height_m=table_z, settling_drift_m=drift, speed_m_s=speed, finger_contact_counts=self.live_grasp_counts.copy())
            if not passed:
                raise RuntimeError('Mallet did not settle released on the table')
            return
        raise RuntimeError('No reachable unoccupied tabletop placement for mallet')

    def layout_height(self):
        item = self.layout_item
        return float(item['default_pos'][2] + 0.021 * item['scale'][2])

    def close(self):
        if hasattr(self, 'sequence'):
            self.result['strike_events'] = self.sequence.events
        if self.contact_stream is not None:
            self.contact_stream.close()
            self.contact_stream = None
        super().close()
