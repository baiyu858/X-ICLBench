"""Small state and trajectory helpers shared by official T02 execution."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
import numpy as np
from scipy.spatial.transform import Rotation
from t02_planning import plan_episode, rotation, world_hooks, candidate_key, PLANNING_REVISION, prior_search_exclusions
from t02_success import evaluate, mug_metrics
from t02_control import lift_stability, phase_policy, task_errors, handle_target_orientation, carry_pose_targets, contact_goal_bias
from t02_wall_pinch import measured_wall_pinch, cavity_probe_paths, pinch_centering_offset
from t02_execution_policy import has_hard_scene
from t02_handle_passage import handle_passage

class T02EpisodeBase:

    def states(self):
        return {name: self.object_state(i) for (i, name) in enumerate(self.names)}

    def sample(self):
        self.stream.write(json.dumps({'step': self.step_count, 'time_s': self.step_count / 240, 'robots': [{'joint_names': arm.names, 'positions': arm.robot.get_joint_positions().tolist(), 'velocities': arm.robot.get_joint_velocities().tolist(), 'joint_position_command': arm.commanded.tolist(), 'phase': arm.phase} for arm in self.arms], 'objects': self.states(), 'gripper_contacts': self.contact_forces(self.arms[self.active_plan['arm']]) if hasattr(self, 'active_plan') else None}) + '\n')

    def monitored_lift(self, arm, lift, item):
        """Verify root lift; compensate a retained cup's initial rim pivot."""
        (peak, minimum_hold, maximum_drift) = (0.0, float('inf'), 0.0)
        stability = None
        corrections = []
        retracted = 0.0
        retreat_direction = None
        initial_z = self.initial[item['mug']]['position_m'][2]

        def observe():
            nonlocal peak, maximum_drift
            state = self.object_state(arm.target)
            height = state['position_m'][2] - initial_z
            peak = max(peak, height)
            (ep, er) = arm.pose()
            material = np.asarray(state['position_m']) + rotation(state['quaternion_wxyz']) @ item['grasp_local_m']
            drift = float(np.linalg.norm(er.T @ (material - ep) - self.grasp_reference[arm.index]))
            maximum_drift = max(maximum_drift, drift)
            if drift > 0.012:
                raise RuntimeError(f'lift: grasp slipped {drift * 1000:.2f} mm')
            return (state, height)
        target = np.asarray(lift['ee_position_m'])
        target_r = rotation(lift['ee_quaternion_wxyz'])
        try:
            for attempt in range(2):
                if attempt:
                    arm.mark('lift_correction')
                for distance in [retracted] + [d for d in (0.03, 0.06) if d > retracted + 1e-09]:
                    adjusted = target.copy()
                    if distance > retracted:
                        adjusted += (distance - retracted) * retreat_direction
                    try:
                        for _ in arm.move(adjusted, target_r, seconds=1.2 if attempt == 0 else 0.5, grip=self.closed_grip):
                            self.step()
                            observe()
                    except RuntimeError as exc:
                        if not getattr(self, 'metadata', {}).get('hard_layout_file') or 'cuRobo pose planning failed' not in str(exc) or distance >= 0.06:
                            raise
                        if retreat_direction is None:
                            retreat_direction = arm.kine.base[:3, 3] - target
                            retreat_direction[2] = 0.0
                            norm = np.linalg.norm(retreat_direction)
                            if norm < 1e-09:
                                raise
                            retreat_direction /= norm
                        self.result.setdefault('lift_reachability_recoveries', []).append(dict(phase=arm.phase, rejected_retraction_m=distance, error=str(exc)))
                        continue
                    (target, retracted) = (adjusted, distance)
                    break
                q = arm.robot.get_joint_positions()[arm.arm].copy()
                hold_states = []
                minimum_hold = float('inf')
                for _ in range(120):
                    arm.command(q, self.closed_grip)
                    self.step()
                    (state, height) = observe()
                    minimum_hold = min(minimum_hold, height)
                    hold_states.append(state)
                if minimum_hold >= 0.045:
                    stability = lift_stability(hold_states, position_limit=0.01, angle_limit=15.0)
                    if not stability['stable']:
                        raise RuntimeError('lift hold: mug has not stabilized in the fingers')
                    return
                extra = 0.055 - minimum_hold
                if attempt == 0 and 0.0 < extra <= 0.03:
                    (target, target_r) = arm.pose()
                    target = target + np.array([0.0, 0.0, extra])
                    corrections.append(dict(measured_root_lift_m=minimum_hold, additional_lift_m=extra))
                    continue
                raise RuntimeError(f'lift: peak={peak * 1000:.2f} mm, sustained={minimum_hold * 1000:.2f} mm; grasp not retained')
        finally:
            self.result['lift_diagnostics'] = dict(peak_lift_m=peak, sustained_lift_m=minimum_hold if np.isfinite(minimum_hold) else None, maximum_grasp_drift_m=maximum_drift, stability=stability, maximum_retraction_m=retracted, measured_height_corrections=corrections, final_contacts=self.contact_forces(arm))

    def verify_wall_pinch(self, arm, item, phase, raise_on_failure=True):
        """Use PhysX finger poses to verify one pad inside and one outside."""
        state = self.object_state(arm.target)
        (p, r) = (np.asarray(state['position_m']), rotation(state['quaternion_wxyz']))
        pads = {}
        for (name, local) in (('link7', [0.06443, -0.024494417, 0.0]), ('link8', [0.06443, 0.024494417, 0.0])):
            (positions, quaternions) = arm.finger_views[name].get_world_poses()
            world = np.asarray(positions[0]) + rotation(quaternions[0]) @ local
            pads[name] = r.T @ (world - p)
        report = measured_wall_pinch(pads, item['grasp_profile'])
        report['phase'] = phase
        self.result.setdefault('wall_pinch_checks', []).append(report)
        if not report['passed'] and has_hard_scene(self.metadata):
            try:
                from omni.physx import get_physx_scene_query_interface
                profile = item['grasp_profile']
                radial = np.array([np.cos(profile['angle_rad']), np.sin(profile['angle_rad']), 0.0])
                center = np.r_[profile['body_center_xy_m'], profile['grasp_local_m'][2]]
                radius = profile['outer_wall_radius_m'] + 0.03
                probes = []
                for (origin, direction) in ((center, radial), (center + radius * radial, -radial)):
                    hits = []

                    def hit_callback(hit):
                        hits.append(dict(distance_m=float(hit.distance), rigid_body=str(getattr(hit, 'rigid_body', '')), collision=str(getattr(hit, 'collision', ''))))
                        return True
                    get_physx_scene_query_interface().raycast_all(tuple(map(float, p + r @ origin)), tuple(map(float, r @ direction)), float(radius), hit_callback)
                    probes.append(dict(origin_local_m=origin.tolist(), direction_local=direction.tolist(), hits=hits))
                report['cooked_radial_probes'] = probes
            except Exception as exc:
                report['cooked_radial_probe_error'] = str(exc)
        if not report['passed'] and raise_on_failure:
            raise RuntimeError('Single-wall pinch does not have one inner and one outer finger: ' + str(report))

    def probe_wall_cavity(self, arm, item):
        from omni.physx import get_physx_scene_query_interface
        state = self.object_state(arm.target)
        rim = self.geometry['mugs'][str(item['category_idx'])]['rim_z_m']
        report = {'passed': False, 'probes': [], 'scope': 'five inner-finger entry rays; not a full mesh collision proof'}
        self.result['wall_pinch_cooked_cavity'] = report
        if has_hard_scene(self.metadata):
            control = get_physx_scene_query_interface().raycast_closest((0.0, 0.0, 5.0), (0.0, 0.0, -1.0), 10.0)
            report['query_positive_control'] = {'hit': bool(control['hit']), 'rigid_body': str(control.get('rigidBody', ''))}
            if not control['hit']:
                raise RuntimeError('Physical scene query failed its positive control; cavity is unverified')
        for (origin, direction, length) in cavity_probe_paths(item['grasp_profile'], rim, state):
            hit = get_physx_scene_query_interface().raycast_closest(tuple(map(float, origin)), tuple(map(float, direction)), length)
            probe = {'origin_world_m': origin.tolist(), 'direction_world': direction.tolist(), 'length_m': length, 'hit': bool(hit['hit'])}
            if hit['hit']:
                probe.update(rigid_body=str(hit.get('rigidBody', '')), distance_m=float(hit['distance']))
            report['probes'].append(probe)
            if hit['hit']:
                raise RuntimeError('Cooked collision blocks inner-finger insertion: ' + str(probe))
        report['passed'] = True

    def settle_wall_grip(self, arm, q):
        """Hold closure until measured fingers stop moving, with a bounded wait."""
        previous = np.asarray(arm.robot.get_joint_positions()[arm.grip]).copy()
        history = [previous.copy()]
        passed = False
        speed = float('inf')
        for tick in range(max(1, round(2.0 / self.physics_dt))):
            arm.command(q, self.closed_grip)
            self.step()
            current = np.asarray(arm.robot.get_joint_positions()[arm.grip]).copy()
            instantaneous_speed = float(np.max(np.abs(current - previous)) / self.physics_dt)
            previous = current
            history.append(current.copy())
            history = history[-9:]
            if len(history) == 9:
                speed = float(np.max(np.ptp(history, axis=0)) / (8 * self.physics_dt))
                passed = speed < 0.001
            if passed:
                break
        self.result['gripper_convergence'] = dict(passed=passed, wait_steps=tick + 1, jaw_speed_m_s=speed, instantaneous_jaw_speed_m_s=instantaneous_speed, window_steps=8, measured_joints_m=previous.tolist())
        if not passed:
            raise RuntimeError('Single-wall pinch: measured jaw convergence timeout')

    def center_wall_grip(self, arm, item):
        report = self.result['wall_pinch_checks'][-1]
        deadband = max(0.0001, min(0.00025, 0.05 * item['grasp_profile'].get('wall_thickness_m', 0.005)))
        offset = pinch_centering_offset(report['pad_centres_in_mug_m'], item['grasp_profile'], deadband_m=deadband)
        self.result['pinch_centering'] = {'offset_object_m': offset.tolist(), 'applied': False}
        if not np.any(offset):
            return
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        for _ in range(round(0.25 / self.physics_dt)):
            arm.command(q, 0.044)
            self.step()
        state = self.object_state(arm.target)
        (p, r) = arm.pose()
        translation = rotation(state['quaternion_wxyz']) @ offset
        arm.mark('approach_body')
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        path = self.curobo_backend.plan_pose(arm.index, q, p + translation, r, arm.phase)
        if np.max(np.abs(path[-1] - q)) > 0.08:
            raise RuntimeError('No pinch-centering route within the 0.08 rad joint offset')
        self.drive(arm._execute_path(path, seconds=0.3, grip=0.044))
        tracking_error = np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - path[-1]))
        if tracking_error > 0.05:
            raise RuntimeError(f'Pinch centering joint tracking error {tracking_error:.6f} rad')
        (actual, _) = arm.pose()
        self.result['pinch_centering']['measured_tool_translation_m'] = (actual - p).tolist()
        self.result['pinch_centering']['tool_translation_error_m'] = float(np.linalg.norm(actual - p - translation))
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        for command in np.linspace(0.044, self.closed_grip, max(2, round(0.4 / self.physics_dt))):
            arm.command(q, float(command))
            self.step()
        self.settle_wall_grip(arm, q)
        self.verify_wall_pinch(arm, item, 'after_centering')
        self.result['pinch_centering']['applied'] = True
        self.result['grasp_diagnostics']['after_centering_finger_positions_m'] = arm.robot.get_joint_positions()[arm.grip].tolist()

    def prepare_wall_grip_for_lift(self, arm, item):
        """Centre a scaled Hard cup on the table before the trial lift."""
        hard_scene = has_hard_scene(self.metadata)
        if hard_scene:
            q = arm.robot.get_joint_positions()[arm.arm].copy()
            self.settle_wall_grip(arm, q)
        self.verify_wall_pinch(arm, item, 'after_closing', raise_on_failure=False)
        if hard_scene:
            self.center_wall_grip(arm, item)
            self.verify_wall_pinch(arm, item, 'before_trial_lift')

    def trial_lift_grasp(self, arm, item):
        """Check the retained material point; a rim-held cup can pivot initially."""
        state = self.object_state(arm.target)
        before = np.asarray(state['position_m'])
        grasp = np.asarray(item['grasp_local_m'])
        point_before = before + rotation(state['quaternion_wxyz']) @ grasp
        (ep, er) = arm.pose()
        reference = er.T @ (point_before - ep)
        maximum_drift = 0.0

        def observe():
            nonlocal maximum_drift
            state = self.object_state(arm.target)
            origin = np.asarray(state['position_m'])
            point = origin + rotation(state['quaternion_wxyz']) @ grasp
            (pos, rot) = arm.pose()
            drift = float(np.linalg.norm(rot.T @ (point - pos) - reference))
            maximum_drift = max(maximum_drift, drift)
            if drift > 0.004:
                raise RuntimeError(f'Trial lift: grasp point slipped {drift * 1000:.2f} mm')
            return (float(point[2] - point_before[2]), float(origin[2] - before[2]))
        arm.mark('trial_lift_grasp_15mm')
        for _ in arm.move(ep + [0, 0, 0.015], er, seconds=0.65, grip=self.closed_grip):
            self.step()
            observe()
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        (peak, minimum, root_peak) = (0.0, float('inf'), 0.0)
        for _ in range(120):
            arm.command(q, self.closed_grip)
            self.step()
            (lift, root_lift) = observe()
            peak = max(peak, lift)
            minimum = min(minimum, lift)
            root_peak = max(root_peak, root_lift)
        if item.get('grasp_mode') == 'external_body_pinch_v1':
            self.verify_external_pinch(arm, item, 'after_trial_lift')
        elif item.get('grasp_mode') == 'top_down_wall_pinch_v1':
            self.verify_wall_pinch(arm, item, 'after_trial_lift')
        passed = peak >= 0.01 and minimum >= 0.005
        self.result['grasp_trial_lift'] = {'passed': bool(passed), 'position_feature': 'grasp_material_point', 'peak_lift_m': peak, 'minimum_lift_m': minimum, 'cup_origin_peak_lift_m': root_peak, 'maximum_grasp_drift_m': maximum_drift, 'grasp_drift_limit_m': 0.004, 'required_peak_m': 0.01, 'required_hold_m': 0.005, 'hold_steps': 120}
        if not passed:
            raise RuntimeError('Mug grasp failed the 15 mm trial lift')
        if getattr(self, 'metadata', {}).get('hard_layout_file') and item.get('grasp_mode') == 'top_down_wall_pinch_v1':
            self.verify_load_bearing_grasp(arm, item)

    def verify_load_bearing_grasp(self, arm, item):
        """Require the whole cup to clear the table and carry its weight."""
        from pathlib import Path
        from build_geometry_catalog import collision_mesh, ROOT
        from t02_grasp_load import load_bearing_report
        if not hasattr(self, '_load_bearing_vertices'):
            source = ROOT / f"assets/t02_usd_bundle/assets/mug/{item['category_idx']:05d}/object.usdz"
            vertices = collision_mesh(source).vertices * np.asarray(self.metadata['objects'][item['mug']]['scale'])
            layout = _public_loads(Path(self.args.hard_layout_file).read_text())
            self._load_bearing_vertices = np.asarray(vertices)
            self._load_bearing_table_z = float(layout['table']['surface_z_m'])
        initial_z = self.initial[item['mug']]['position_m'][2]
        attempts = []
        self.result['grasp_load_verification'] = dict(passed=False, attempts=attempts)

        def observe():
            state = self.object_state(arm.target)
            (p, r) = (np.asarray(state['position_m']), rotation(state['quaternion_wxyz']))
            (ep, er) = arm.pose()
            drift = float(np.linalg.norm(er.T @ (p + r @ item['grasp_local_m'] - ep) - self.grasp_reference[arm.index]))
            if drift > 0.004:
                self.result['grasp_load_verification']['failure_reason'] = f'grasp slipped {drift * 1000:.2f} mm'
                raise RuntimeError(f'Load-bearing trial: grasp slipped {drift * 1000:.2f} mm')
            return dict(root_lift_m=float(p[2] - initial_z), table_clearance_m=float((self._load_bearing_vertices @ r.T + p)[:, 2].min() - self._load_bearing_table_z), grasp_drift_m=drift, position_m=p.tolist(), quaternion_wxyz=state['quaternion_wxyz'])
        for extra in (0.0, 0.01):
            if extra:
                (ep, er) = arm.pose()
                arm.mark('trial_lift_grasp_extra_10mm')
                for _ in arm.move(ep + [0, 0, extra], er, seconds=0.8, grip=self.closed_grip):
                    self.step()
                    observe()
            q = arm.robot.get_joint_positions()[arm.arm].copy()
            samples = []
            forces = []
            for _ in range(round(0.48 / self.physics_dt)):
                arm.command(q, self.closed_grip)
                self.step()
                samples.append(observe())
                contact = self.contact_forces(arm)
                if contact.get('force_signal_usable'):
                    forces.append(contact['finger_mug_force_norms_n'])
            report = load_bearing_report(samples, self.physics_dt)
            report['additional_tool_lift_m'] = extra
            force_verified = len(forces) >= 0.9 * len(samples)
            report['force_signal_verified'] = force_verified
            report['force_samples'] = len(forces)
            if force_verified:
                mean = np.mean(forces, axis=0)
                required = self.metadata['objects'][item['mug']]['mass_kg'] * 9.81 / (2 * 0.5) * 1.25
                report.update(mean_finger_mug_force_norms_n=mean.tolist(), required_per_finger_force_n=required)
                report['passed'] = report['passed'] and bool(np.min(mean) >= required)
            else:
                report['force_signal_status'] = 'unverified; acceptance requires measured whole-cup load bearing'
            attempts.append(report)
            self.result['grasp_load_verification'] = dict(passed=report['passed'], attempts=attempts)
            if report['passed']:
                self.verify_wall_pinch(arm, item, 'after_load_bearing_trial')
                return
        raise RuntimeError('Cup failed whole-cup clearance and stable load-bearing verification')

    def descend_wall(self, arm, point):
        """The open fingers should enter without pushing the free cup."""
        peak = 0.0
        report = {'passed': False, 'maximum_finger_force_n': 0.0, 'limit_n': 1.0}
        self.result['wall_pinch_entry'] = report
        for _ in arm.move(np.asarray(point['ee_position_m']), rotation(point['ee_quaternion_wxyz']), seconds=2.5, grip=point['grip_m'], cartesian=True):
            self.step()
            contact = self.contact_forces(arm)
            if not contact['available']:
                raise RuntimeError('Cannot monitor cup contact during inside/outside finger insertion')
            peak = max(peak, max(contact['finger_mug_force_norms_n']))
            report['maximum_finger_force_n'] = peak
            if peak > report['limit_n']:
                raise RuntimeError(f'Single-wall insertion pushed the cup before closing; force={peak:.3f} N')
        report['passed'] = True

    def drive(self, generator):
        for _ in generator:
            self.step()

    def servo_mug(self, arm, point, seconds=0.85):
        """Replan each measured grasp-to-hook segment with cuRobo."""
        continuous = bool(self.metadata.get('hard_layout_file') or self.metadata.get('source_hard_layout_file'))
        policy = phase_policy(arm.phase)
        goal = np.asarray(point['object_position_m'], dtype=float)
        nominal_goal = goal.copy()
        goal_r = rotation(point['object_quaternion_wxyz'])
        grasp = np.asarray(self.active_plan['grasp_local_m'])
        feature = np.asarray(self.geometry['mugs'][str(self.active_plan['category_idx'])]['hole_center_local_m']) if policy['mode'] == 'hook_alignment' else grasp
        report = {'mug': self.names[arm.target], 'phase': arm.phase, 'controller': 'measured_state_curobo_replanning', 'policy': policy, 'replans': [], 'continuous_carry': continuous}
        self.result.setdefault('curobo_carry_reports', []).append(report)
        maximum_drift = 0.0
        simple_turn = self.active_plan.get('orientation_strategy') == 'simple_quarter_turn'
        alternatives = not simple_turn and arm.phase in ('orient_handle', 'move_in_front_of_hook', 'align_peg')
        error = angle_error = float('inf')
        last_planning_error = None
        families = [None, (1, 0.0), (-1, 0.0), (1, 30.0), (1, -30.0), (-1, 30.0), (-1, -30.0)]
        if alternatives and getattr(getattr(self, 'args', None), 'measured_carry_preflight', False):
            families += [(sign, twist) for twist in (60.0, -60.0, 90.0, -90.0, 180.0) for sign in (1, -1)]
        if not simple_turn and arm.phase == 'align_peg' and getattr(getattr(self, 'args', None), 'measured_carry_preflight', False) and hasattr(self, '_carry_camera_geometry'):
            from t02_camera_layout import project_world
            (vertices, camera) = self._carry_camera_geometry
            target_feature = nominal_goal + goal_r @ feature
            ranked = []
            for sign in (1, -1):
                base_r = goal_r if sign == 1 else goal_r @ Rotation.from_euler('x', np.pi).as_matrix()
                for twist in range(-180, 180, 5):
                    candidate_r = Rotation.from_rotvec(base_r[:, 1] * np.deg2rad(twist)).as_matrix() @ base_r
                    root_p = target_feature - candidate_r @ feature
                    (pixels, depth) = project_world(vertices @ candidate_r.T + root_p, camera)
                    margin = min(float(pixels.min()), float(np.min(np.asarray(camera.resolution) - pixels.max(axis=0))))
                    if margin >= 2.0 and np.min(depth) > camera.clipping_range_m[0]:
                        ranked.append((margin, sign, float(twist)))
            ranked.sort(reverse=True)
            fine = [(sign, twist) for (margin, sign, twist) in ranked[:12]]
            families = fine + [family for family in families if family not in fine]
            report['projected_alignment_candidates'] = [dict(margin_px=margin, normal_sign=sign, twist_deg=twist) for (margin, sign, twist) in ranked[:12]]
        scored = self.active_plan.get('nominal_hook_endpoint_reachability', {}).get('feasible_goal_families', [])
        if alternatives and len(scored) == 1:
            preferred = (scored[0]['normal_sign'], scored[0]['twist_deg'])
            families = [preferred] + [family for family in families if family != preferred]
            if point.get('scored_orientation_only'):
                families = [preferred]
        precision_contact = continuous and arm.phase in ('thread_handle', 'seat_handle')
        contact_bias = np.zeros(3)
        for (attempt, family) in enumerate(families if alternatives else [None] * (6 if precision_contact else 3)):
            goal = nominal_goal.copy() + contact_bias
            state = self.object_state(arm.target)
            (p, r) = (np.asarray(state['position_m']), rotation(state['quaternion_wxyz']))
            (ep, er) = arm.pose()
            if policy['mode'] == 'transport':
                (error, angle_error) = task_errors(p, r, goal, goal_r, feature, policy['mode'])
                if error <= policy['position_tolerance_m'] and angle_error <= policy['angle_tolerance_deg']:
                    report.update(converged=True, maximum_grasp_drift_m=maximum_drift, already_within_transport_tolerance=True)
                    return
            orientation_target = goal_r if continuous and policy['mode'] == 'hook_alignment' else None
            if family is not None:
                (normal_sign, twist) = family
                equivalent = goal_r if normal_sign == 1 else goal_r @ Rotation.from_euler('x', np.pi).as_matrix()
                orientation_target = Rotation.from_rotvec(equivalent[:, 1] * np.deg2rad(twist)).as_matrix() @ equivalent
                report.setdefault('orientation_goal_variants', []).append(dict(attempt=attempt + 1, normal_sign=normal_sign, twist_deg=twist))
            stage_targets = carry_pose_targets(p, r, ep, er, goal, goal_r, feature, arm.phase, orientation_target=orientation_target, continuous=continuous)
            if (self.metadata.get('hard_layout_file') or self.metadata.get('source_hard_layout_file')) and arm.phase in ('clear_pickup', 'orient_handle', 'clear_rack', 'move_in_front_of_hook'):
                from t02_camera_layout import camera_for_layout, world_vertices, frame_carry_targets
                from pathlib import Path
                layout_path = Path(self.args.hard_layout_file)
                if not hasattr(self, '_carry_camera_geometry'):
                    data = _public_loads(layout_path.read_text())
                    obj = next((o for o in data['objects'] if o['instance_id'] == 'mug0'))
                    local_obj = dict(obj, position_m=[0.0, 0.0, 0.0], quaternion_wxyz=[1.0, 0.0, 0.0, 0.0])
                    self._carry_camera_geometry = (world_vertices(local_obj, layout_path.parent.parent), camera_for_layout(data))
                (vertices, camera) = self._carry_camera_geometry
                try:
                    (stage_targets, offset) = frame_carry_targets(vertices, camera, p, r, ep, er, stage_targets)
                except RuntimeError as exc:
                    if alternatives and 'No bounded free carrying target' in str(exc):
                        last_planning_error = exc
                        report.setdefault('planning_rejections', []).append(dict(attempt=attempt + 1, error=str(exc)))
                        continue
                    raise
                if np.linalg.norm(offset) > 1e-07:
                    goal = goal + offset
                    report.setdefault('camera_goal_adjustments', []).append(dict(attempt=attempt + 1, offset_world_m=offset.tolist(), goal_root_position_m=goal.tolist(), layout_and_camera_unchanged=True))
            if arm.phase == 'orient_handle':
                report.setdefault('orientation_staging', []).append({'attempt': attempt + 1, 'segments': len(stage_targets), 'feature_path': 'shared_nominal_and_measured_material_feature'})
            try:
                lost_contact_ticks = 0
                reference_feature = er.T @ (p + r @ feature - ep)
                reference_rotation = er.T @ r
                if getattr(getattr(self, 'args', None), 'measured_carry_preflight', False):
                    q = arm.robot.get_joint_positions()[arm.arm].copy()
                    relative = (er.T @ (p - ep), er.T @ r)
                    for (target_p, target_r) in stage_targets:
                        probe = self.curobo_backend.plan_pose(arm.index, q, target_p, target_r, arm.phase, self.names[arm.target])
                        self.curobo_backend.check_path(arm.index, probe, arm.phase, relative)
                        q = probe[-1]
                    report['whole_family_preflight_passed'] = True
                for (stage_index, (stage_p, stage_r)) in enumerate(stage_targets):
                    desired_feature = stage_p + stage_r @ reference_feature
                    desired_object_r = stage_r @ reference_rotation
                    measured = self.object_state(arm.target)
                    measured_p = np.asarray(measured['position_m'])
                    measured_r = rotation(measured['quaternion_wxyz'])
                    (measured_ep, measured_er) = arm.pose()
                    feature_in_ee = measured_er.T @ (measured_p + measured_r @ feature - measured_ep)
                    object_in_ee = measured_er.T @ measured_r
                    stage_r = desired_object_r @ object_in_ee.T
                    stage_p = desired_feature - stage_r @ feature_in_ee
                    report['grasp_transform_update'] = 'measured_before_each_segment'
                    stage_seconds = (min(seconds, 0.4) if precision_contact and attempt >= 3 else seconds) / len(stage_targets)
                    for _ in arm.move(stage_p, stage_r, seconds=stage_seconds, grip=self.closed_grip):
                        state = self.object_state(arm.target)
                        (p, r) = (np.asarray(state['position_m']), rotation(state['quaternion_wxyz']))
                        (ep, er) = arm.pose()
                        material_point = er.T @ (p + r @ grasp - ep)
                        drift = float(np.linalg.norm(material_point - self.grasp_reference[arm.index]))
                        maximum_drift = max(maximum_drift, drift)
                        if drift > 0.015:
                            raise RuntimeError(f'{arm.phase}: mug slipped {drift:.4f} m relative to fingers')
                        geom = self.geometry['mugs'][str(self.active_plan['category_idx'])]
                        import itertools
                        corners = np.array(list(itertools.product(*zip(geom['bounds_min_m'], geom['bounds_max_m']))))
                        if np.min((corners @ r.T + p)[:, 2]) < 0.767:
                            raise RuntimeError(f'{arm.phase}: carried mug envelope reaches the table')
                        contact = self.contact_forces(arm)
                        geometry_grasp = self.active_plan.get('grasp_mode') in ('external_body_pinch_v1', 'top_down_wall_pinch_v1')
                        if not contact['available'] and (not geometry_grasp):
                            raise RuntimeError(f'{arm.phase}: finger-to-mug contact data unavailable')
                        lost_contact_ticks = lost_contact_ticks + 1 if contact['available'] and min(contact['finger_mug_force_norms_n']) < 0.1 else 0
                        if not geometry_grasp and lost_contact_ticks >= 8:
                            raise RuntimeError(f'{arm.phase}: sustained loss of bilateral mug contact')
                        self.step()
            except (RuntimeError, ValueError) as exc:
                if alternatives and any((reason in str(exc) for reason in ('cuRobo pose planning failed', 'carried mug intersects', 'carried mug outside recording camera'))):
                    last_planning_error = exc
                    report.setdefault('planning_rejections', []).append(dict(attempt=attempt + 1, error=str(exc)))
                    continue
                raise
            last_planning_error = None
            state = self.object_state(arm.target)
            (error, angle_error) = task_errors(np.asarray(state['position_m']), rotation(state['quaternion_wxyz']), nominal_goal if precision_contact else goal, goal_r, feature, policy['mode'])
            report['replans'].append({'attempt': attempt + 1, 'task_position_error_m': error, 'task_orientation_error_deg': angle_error})
            if error <= policy['position_tolerance_m'] and angle_error <= policy['angle_tolerance_deg']:
                report.update(converged=True, maximum_grasp_drift_m=maximum_drift)
                return
            if precision_contact:
                contact_bias = contact_goal_bias(np.asarray(state['position_m']), rotation(state['quaternion_wxyz']), nominal_goal, goal_r, feature, contact_bias)
                report.setdefault('contact_command_corrections', []).append(dict(attempt=attempt + 1, offset_world_m=contact_bias.tolist(), nominal_task_goal_unchanged=True))
        report.update(converged=False, maximum_grasp_drift_m=maximum_drift)
        if last_planning_error is not None:
            raise last_planning_error
        raise RuntimeError(f"{arm.phase}: cuRobo replanning did not converge; {policy['position_feature']}={error * 1000:.3f} mm, {policy['orientation_feature']}={angle_error:.3f} deg")

    def recover_verified_alignment(self, arm, item, point, rejected_error):
        """Use measured axial entry while retaining the certified peg goal."""
        axis = np.asarray(item['hook_axis_world'], dtype=float)
        norm = np.linalg.norm(axis)
        if not np.isfinite(norm) or norm < 1e-08:
            raise ValueError('Invalid hook axis for alignment recovery') from rejected_error
        axis = axis / norm
        hole = np.asarray(self.geometry['mugs'][str(item['category_idx'])]['hole_center_local_m'])
        target_hole = np.asarray(point['object_position_m']) + rotation(point['object_quaternion_wxyz']) @ hole
        for distance in (0.06, 0.02):
            state = self.object_state(arm.target)
            entry_hole = target_hole + distance * axis
            entry = dict(point, phase='move_in_front_of_hook', object_position_m=(entry_hole - rotation(state['quaternion_wxyz']) @ hole).tolist(), object_quaternion_wxyz=state['quaternion_wxyz'])
            recovery = dict(strategy='measured_axial_entry_before_alignment', rejected_error=str(rejected_error), entry_offset_m=distance, entry_hole_world_m=entry_hole.tolist(), target_hole_world_m=target_hole.tolist(), entry_goal=entry, mandatory_peg_goal_unchanged=True)
            self.result.setdefault('align_route_recoveries', []).append(recovery)
            try:
                arm.mark(entry['phase'])
                self.servo_mug(arm, entry)
                arm.mark(point['phase'])
                self.servo_mug(arm, point)
            except (RuntimeError, ValueError) as exc:
                if distance == 0.02 or not any((reason in str(exc) for reason in ('cuRobo pose planning failed', 'carried mug intersects', 'carried mug outside recording camera', 'No bounded free carrying target'))):
                    raise
                recovery['predictive_rejection'] = str(exc)
            else:
                recovery['converged'] = True
                return

    def execute_carry(self, arm, item):
        """Try the measured staged route if clean's in-place flip is blocked."""
        if has_hard_scene(getattr(self, 'metadata', {})) and (item.get('orientation_strategy') == 'simple_quarter_turn' or item.get('full_route_screened') is True):
            self.result['carry_execution_strategy'] = 'verified_preflight_waypoint_order'
            for point in item['waypoints'][3:]:
                arm.mark(point['phase'])
                try:
                    self.servo_mug(arm, point)
                except (RuntimeError, ValueError) as exc:
                    if point['phase'] != 'align_peg' or item.get('hook_axis_world') is None or (not getattr(getattr(self, 'args', None), 'measured_carry_preflight', False)) or (not any((reason in str(exc) for reason in ('cuRobo pose planning failed', 'carried mug intersects', 'carried mug outside recording camera', 'No bounded free carrying target')))):
                        raise
                    self.recover_verified_alignment(arm, item, point, exc)
            return
        staged = any((point['phase'] == 'clear_pickup' for point in item['waypoints']))
        recovered_clearance = False
        completed_front = None
        staging_front = None
        recovered_alignment = False
        endpoint = getattr(self, 'active_plan', {}).get('nominal_hook_endpoint_reachability', {})
        if not staged and getattr(self, 'metadata', {}).get('hard_layout_file') and endpoint.get('reachable') and (len(endpoint.get('feasible_goal_families', [])) == 1):
            front = next((p for p in item['waypoints'] if p['phase'] == 'move_in_front_of_hook'), None)
            if front is not None:
                state = self.object_state(arm.target)
                position = list(state['position_m'])
                position[:2] = front['object_position_m'][:2]
                transport = dict(front, phase='clear_pickup', object_position_m=position, object_quaternion_wxyz=state['quaternion_wxyz'])
                self.result.setdefault('carry_route_recoveries', []).append(dict(strategy='proactive_front_staging_then_orient', transport_goal=transport))
                arm.mark('clear_pickup')
                self.servo_mug(arm, transport)
                staged = True
                recovered_clearance = True
                staging_front = front
        for point in item['waypoints'][3:]:
            if point is completed_front:
                continue
            if staging_front is not None and point['phase'] == 'orient_handle':
                point = dict(point, object_position_m=staging_front['object_position_m'], object_quaternion_wxyz=staging_front['object_quaternion_wxyz'])
            if recovered_clearance and point['phase'] == 'clear_rack':
                self.result['carry_route_recoveries'][-1]['redundant_phase_omitted'] = 'clear_rack'
                recovered_clearance = False
                continue
            if point['phase'] == 'clear_rack' and getattr(self, 'metadata', {}).get('hard_layout_file') and getattr(self, 'active_plan', {}).get('nominal_hook_endpoint_reachability', {}).get('reachable'):
                front = next((p for p in item['waypoints'] if p['phase'] == 'move_in_front_of_hook'), None)
                if front is not None:
                    arm.mark(front['phase'])
                    try:
                        self.servo_mug(arm, front)
                    except (RuntimeError, ValueError) as exc:
                        if not any((reason in str(exc) for reason in ('cuRobo pose planning failed', 'carried mug intersects', 'carried mug outside recording camera', 'No bounded free carrying target'))):
                            raise
                        self.result.setdefault('direct_front_rejections', []).append(dict(error=str(exc)))
                    else:
                        completed_front = front
                        self.result.setdefault('direct_front_approaches', []).append(dict(skipped_optional_phase='clear_rack', full_path_collision_checks=True))
                        continue
            arm.mark(point['phase'])
            if point['phase'] == 'clear_rack':
                state = self.object_state(arm.target)
                point = dict(point, object_quaternion_wxyz=state['quaternion_wxyz'])
            try:
                command_point = point
                if point['phase'] == 'orient_handle' and (not staged) and (len(getattr(self, 'active_plan', {}).get('nominal_hook_endpoint_reachability', {}).get('feasible_goal_families', [])) == 1):
                    command_point = dict(point, scored_orientation_only=True)
                self.servo_mug(arm, command_point)
            except (RuntimeError, ValueError) as exc:
                if point['phase'] == 'clear_rack' and (self.metadata.get('hard_layout_file') or self.metadata.get('source_hard_layout_file')) and any((reason in str(exc) for reason in ('carried mug outside recording camera', 'No bounded free carrying target inside the recording camera'))):
                    front = next((p for p in item['waypoints'] if p['phase'] == 'move_in_front_of_hook'), None)
                    if front is not None:
                        self.result.setdefault('camera_route_recoveries', []).append(dict(skipped_optional_phase='clear_rack', reason=str(exc), camera_and_layout_unchanged=True))
                        arm.mark(front['phase'])
                        self.servo_mug(arm, front)
                        completed_front = front
                        continue
                if point['phase'] == 'move_in_front_of_hook' and getattr(getattr(self, 'args', None), 'measured_carry_preflight', False) and any((reason in str(exc) for reason in ('cuRobo pose planning failed', 'carried mug intersects', 'carried mug outside recording camera', 'No bounded free carrying target'))):
                    alignment = next((p for p in item['waypoints'] if p['phase'] == 'align_peg'), None)
                    if alignment is not None:
                        arm.mark('align_peg')
                        try:
                            self.servo_mug(arm, alignment)
                        except (RuntimeError, ValueError) as direct_error:
                            self.result.setdefault('direct_alignment_rejections', []).append(dict(front_error=str(exc), alignment_error=str(direct_error)))
                            raise
                        else:
                            completed_front = alignment
                            self.result.setdefault('direct_alignment_approaches', []).append(dict(omitted_phase='move_in_front_of_hook', full_path_collision_checks=True))
                            continue
                if point['phase'] == 'align_peg' and (not recovered_alignment) and getattr(self, 'metadata', {}).get('hard_layout_file') and (item.get('hook_axis_world') is not None) and any((reason in str(exc) for reason in ('cuRobo pose planning failed', 'carried mug intersects', 'carried mug outside recording camera', 'No bounded free carrying target'))):
                    axis = np.asarray(item['hook_axis_world'], dtype=float)
                    norm = np.linalg.norm(axis)
                    if not np.isfinite(norm) or norm < 1e-08:
                        raise ValueError('Invalid hook axis for alignment recovery') from exc
                    axis = axis / norm
                    hole = np.asarray(self.geometry['mugs'][str(item['category_idx'])]['hole_center_local_m'])
                    target_hole = np.asarray(point['object_position_m']) + rotation(point['object_quaternion_wxyz']) @ hole
                    recovered_alignment = True
                    for distance in (0.06, 0.02):
                        state = self.object_state(arm.target)
                        current_r = rotation(state['quaternion_wxyz'])
                        entry_hole = target_hole + distance * axis
                        entry = dict(point, phase='move_in_front_of_hook', object_position_m=(entry_hole - current_r @ hole).tolist(), object_quaternion_wxyz=state['quaternion_wxyz'])
                        recovery = dict(strategy='measured_axial_entry_before_alignment', rejected_error=str(exc), entry_offset_m=distance, entry_hole_world_m=entry_hole.tolist(), target_hole_world_m=target_hole.tolist(), entry_goal=entry)
                        self.result.setdefault('align_route_recoveries', []).append(recovery)
                        try:
                            arm.mark(entry['phase'])
                            self.servo_mug(arm, entry)
                            arm.mark(point['phase'])
                            self.servo_mug(arm, point)
                        except (RuntimeError, ValueError) as retry_error:
                            if distance == 0.02 or not any((reason in str(retry_error) for reason in ('cuRobo pose planning failed', 'carried mug intersects', 'carried mug outside recording camera', 'No bounded free carrying target'))):
                                raise
                            recovery['predictive_rejection'] = str(retry_error)
                        else:
                            recovery['converged'] = True
                            break
                    continue
                if point['phase'] == 'clear_rack' and any((reason in str(exc) for reason in ('cuRobo pose planning failed', 'carried mug intersects', 'carried mug outside recording camera', 'No bounded free carrying target'))):
                    self.result.setdefault('optional_clearance_rejections', []).append(dict(phase=point['phase'], error=str(exc)))
                    continue
                if point['phase'] != 'orient_handle' or staged or (not any((reason in str(exc) for reason in ('cuRobo pose planning failed', 'carried mug intersects', 'carried mug outside recording camera', 'No bounded free carrying target')))):
                    raise
                clear = next((p for p in item['waypoints'] if p['phase'] == 'clear_rack'), None)
                if clear is None:
                    raise
                state = self.object_state(arm.target)
                transport = dict(clear, phase='clear_pickup', object_quaternion_wxyz=state['quaternion_wxyz'])
                strategy = 'measured_translate_then_orient'
                if getattr(self, 'active_plan', {}).get('nominal_hook_endpoint_reachability', {}).get('reachable'):
                    front = next((p for p in item['waypoints'] if p['phase'] == 'move_in_front_of_hook'), None)
                    if front is not None:
                        staging = list(state['position_m'])
                        staging[:2] = front['object_position_m'][:2]
                        transport['object_position_m'] = staging
                        strategy = 'measured_low_front_staging_then_orient'
                self.result.setdefault('carry_route_recoveries', []).append(dict(strategy=strategy, rejected_phase=point['phase'], planning_error=str(exc), transport_goal=transport))
                arm.mark('clear_pickup')
                self.servo_mug(arm, transport)
                state = self.object_state(arm.target)
                orient = dict(point, object_position_m=state['position_m'])
                if strategy == 'measured_low_front_staging_then_orient':
                    orient['object_position_m'] = front['object_position_m']
                arm.mark('orient_handle')
                self.servo_mug(arm, orient)
                staged = True
                recovered_clearance = True

    def run(self):
        for _ in range(480):
            self.step()
        self.initial = self.states()
        if any((s['speed'] > 0.03 or s['angular_speed'] > 0.5 for s in self.initial.values())):
            raise RuntimeError('Selected official layout did not settle')
        for (label, state) in self.initial.items():
            self.metadata['objects'][label].update(position_m=state['position_m'], quaternion_wxyz=state['quaternion_wxyz'])
        for arm in self.arms:
            (p, r) = arm.pose()
            fk = arm.kine.fk(arm.robot.get_joint_positions()[arm.arm])
            if np.linalg.norm(p - fk[:3, 3]) > 0.004 or np.degrees(np.linalg.norm(Rotation.from_matrix(r @ fk[:3, :3].T).as_rotvec())) > 2:
                raise RuntimeError('X5 runtime pose differs from shared URDF FK')
        self.metadata['requested_highest_tier_hook'] = getattr(self.args, 'highest_tier_hook', None)
        self.metadata['preferred_arm'] = getattr(self.args, 'preferred_arm', None)
        self.metadata['candidate_variant'] = getattr(self.args, 'candidate_variant', 0)
        self.metadata['hard_full_route_preflight'] = getattr(self.args, 'full_route_preflight', True)
        self.metadata['excluded_candidate_keys'] = []
        self.metadata['excluded_grasp_keys'] = []
        self.metadata['excluded_pregrasp_keys'] = []
        for path in getattr(self.args, 'exclude_plan', []):
            previous = _public_loads(path.read_text())
            if previous.get('planning_revision') != PLANNING_REVISION:
                continue
            (rejected_routes, rejected_entries) = prior_search_exclusions(previous)
            self.metadata['excluded_candidate_keys'].extend(rejected_routes)
            self.metadata['excluded_pregrasp_keys'].extend(rejected_entries)
            result_path = path.parent / 'result.json'
            failure = ' '.join(_public_loads(result_path.read_text()).get('failure_reasons', [])) if result_path.exists() else ''
            grasp_failed = any((message in failure for message in ('Mug grasp failed', 'mug slipped', 'Single-wall pinch', 'Trial lift: grasp point slipped', 'External body pinch')))
            for item in previous.get('plans', []):
                key = candidate_key(item)
                self.metadata['excluded_candidate_keys'].append(list(key))
                carry_failed = getattr(self.args, 'exclude_failed_carry_grasps', False) and any((phase in failure for phase in ('orient_handle:', 'clear_pickup:', 'move_in_front_of_hook:', 'No bounded free carrying target')))
                if grasp_failed or carry_failed:
                    self.metadata['excluded_grasp_keys'].append(list((*key[:4], key[6])))
        plan = plan_episode(self.metadata, self.repo, curobo_backend=getattr(self, 'curobo_backend', None))
        plan['planning_revision'] = PLANNING_REVISION
        (self.args.output_dir / 'expert_plan.json').write_text(json.dumps(plan, indent=2) + '\n')
        self.result['planning_status'] = plan['status']
        if plan['status'] != 'planned':
            raise RuntimeError(plan['failure'])
        if plan.get('plans'):
            self.metadata.setdefault('selection', {}).update(target_hook_index=plan['target_hook_index'], highest_tier_hook_indices=plan['highest_tier_hook_indices'], task_scope='one mug on any highest-tier hook')
            self.result.update(target_hook_index=plan['target_hook_index'], highest_tier_hook_indices=plan['highest_tier_hook_indices'], task_scope='one mug on any highest-tier hook')
            (self.args.output_dir / 'scene_metadata.json').write_text(json.dumps(self.metadata, indent=2) + '\n')
        self.hooks = world_hooks(self.metadata['objects']['cup_holder'], self.geometry)
        if self.args.audit_only:
            self.result['audit_passed'] = True
            return
        self.setup_video()
        for item in plan['plans']:
            self.active_plan = item
            arm = self.arms[item['arm']]
            arm.target = self.names.index(item['mug'])
            self.configure_gripper(arm, item)
            external_grasp = item.get('grasp_mode') == 'external_body_pinch_v1'
            wall_grasp = item.get('grasp_mode') == 'top_down_wall_pinch_v1'
            geometry_grasp = external_grasp or wall_grasp
            if not external_grasp:
                self.probe_wall_cavity(arm, item)
            pregrasp = item['gripper']['pregrasp_command_m']
            for (index, point) in enumerate(item['waypoints'][:2]):
                arm.mark(point['phase'])
                if index == 1 and (not external_grasp) and (not wall_grasp):
                    self.descend_wall(arm, point)
                else:
                    self.drive(arm.move(np.asarray(point['ee_position_m']), rotation(point['ee_quaternion_wxyz']), seconds=0.8, grip=point['grip_m'], cartesian=point['cartesian']))
                if index == 0 and (not external_grasp):
                    arm.mark('set_single_wall_opening_above_rim')
                    q = arm.robot.get_joint_positions()[arm.arm].copy()
                    for tick in range(120):
                        arm.command(q, 0.044 + (pregrasp - 0.044) * min(1.0, (tick + 1) / 96))
                        self.step()
            if external_grasp:
                self.verify_external_pinch(arm, item, 'before_closing')
            elif wall_grasp:
                self.verify_wall_pinch(arm, item, 'before_closing', raise_on_failure=False)
            elif not wall_grasp:
                self.verify_wall_pinch(arm, item, 'before_closing')
            arm.mark('close_on_rim')
            q = arm.robot.get_joint_positions()[arm.arm].copy()
            forces = []
            for tick in range(288):
                arm.command(q, pregrasp + (self.closed_grip - pregrasp) * min(1.0, (tick + 1) / 192))
                self.step()
                if tick >= 240:
                    contact = self.contact_forces(arm)
                    if contact['available']:
                        forces.append(contact['finger_mug_force_norms_n'])
            if wall_grasp and (self.metadata.get('hard_layout_file') or self.metadata.get('hard_route_repair_v48')):
                corrections = []
                for correction in range(3):
                    measured_opening = float(np.mean(arm.robot.get_joint_positions()[arm.grip]))
                    desired = float(item['grasp_profile']['contact_joint_position_m'])
                    error = measured_opening - desired
                    command = max(0.0, self.closed_grip - min(0.001, max(0.0, error)))
                    corrections.append(dict(measured_opening_m=measured_opening, contact_opening_m=desired, command_m=command))
                    if command >= self.closed_grip - 1e-06:
                        break
                    self.closed_grip = command
                    for _ in range(120):
                        arm.command(q, self.closed_grip)
                        self.step()
                self.result['grasp_closure_feedback'] = corrections
                forces = []
                for _ in range(48):
                    arm.command(q, self.closed_grip)
                    self.step()
                    contact = self.contact_forces(arm)
                    if contact['available']:
                        forces.append(contact['finger_mug_force_norms_n'])
            if wall_grasp and (self.metadata.get('hard_layout_file') or self.metadata.get('hard_route_repair_v48')):
                self.settle_wall_grip(arm, q)
            actual = arm.robot.get_joint_positions()[arm.grip]
            minimum_force = self.metadata['objects'][item['mug']]['mass_kg'] * 9.81 / (2 * 0.5) * 1.25
            measured = np.mean(forces, axis=0) if len(forces) == 48 else None
            self.result['grasp_diagnostics'] = {'profile': item['grasp_profile'], 'closed_command_m': self.closed_grip, 'actual_finger_positions_m': actual.tolist(), 'mean_finger_mug_force_norms_n': measured.tolist() if measured is not None else None, 'required_per_finger_force_norm_n': minimum_force, 'force_threshold_enforced': not geometry_grasp, 'last_contact_sample': self.contact_forces(arm)}
            if measured is None and (not geometry_grasp):
                raise RuntimeError('Cannot verify grasp: filtered finger-to-mug force data unavailable')
            if measured is not None and min(measured) < minimum_force and (not geometry_grasp):
                raise RuntimeError(f'Insufficient bilateral mug contact: measured={measured.tolist()} N; required={minimum_force:.3f} N/finger')
            if external_grasp:
                self.verify_external_pinch(arm, item, 'after_closing')
            elif wall_grasp:
                self.prepare_wall_grip_for_lift(arm, item)
            elif not wall_grasp:
                self.verify_wall_pinch(arm, item, 'after_closing')
            (p, r) = arm.pose()
            state = self.object_state(arm.target)
            self.grasp_reference[arm.index] = r.T @ (np.asarray(state['position_m']) + rotation(state['quaternion_wxyz']) @ item['grasp_local_m'] - p)
            self.trial_lift_grasp(arm, item)
            lift = item['waypoints'][2]
            arm.mark('lift')
            self.monitored_lift(arm, lift, item)
            self.execute_carry(arm, item)
            if has_hard_scene(self.metadata) and item.get('orientation_strategy') == 'simple_quarter_turn':
                state = self.object_state(arm.target)
                hook = next((h for h in self.hooks if h['index'] == item['hook']))
                check = handle_passage(np.asarray(state['position_m']), rotation(state['quaternion_wxyz']), self.geometry['mugs'][str(item['category_idx'])], hook, half_thickness=item['handle_half_thickness_y_m'])
                self.result['measured_handle_passage_before_release'] = check
                if not check['passed']:
                    raise RuntimeError('release: peg does not pass the complete handle thickness')
            arm.mark('release')
            q = arm.robot.get_joint_positions()[arm.arm].copy()
            release_grip = item['gripper']['release_command_m']
            for tick in range(192):
                arm.command(q, self.closed_grip + (release_grip - self.closed_grip) * min(1.0, (tick + 1) / 144))
                self.step()
            arm.mark('withdraw_from_rim')
            self.drive(arm.move_joints(self.parking[arm.index], seconds=0.8, grip=release_grip))
            arm.mark('outside_frame')
            self.assigned_hooks[item['mug']] = item['hook']
            for _ in range(240):
                self.step()
            state = self.object_state(arm.target)
            metrics = mug_metrics(state, self.initial[item['mug']], self.geometry['mugs'][str(item['category_idx'])], self.hooks, item['hook'])
            self.result.setdefault('placed_mugs', {})[item['mug']] = metrics
            if not metrics['passed'] or state['speed'] > 0.03:
                raise RuntimeError(item['mug'] + ': released mug is not supported by its assigned peg')
            arm.target = None
        window = []
        physics_dt = getattr(self, 'physics_dt', 1 / 240)
        required = int(np.ceil(0.5 / physics_dt))
        for tick in range(480):
            self.step()
            if tick >= 480 - required:
                window.append(self.states())
        opened = all((min(a.robot.get_joint_positions()[a.grip]) > 0.035 for a in self.arms))
        parked = all((np.max(np.abs(a.robot.get_joint_positions()[a.arm] - self.parking[a.index])) < 0.05 for a in self.arms))
        contract = evaluate(window, self.initial, self.geometry, self.hooks, self.assigned_hooks, opened, parked, physics_dt=physics_dt)
        if has_hard_scene(self.metadata) and (not contract['success']) and (contract.get('failure_reasons') == ['mug0: not stable after release']):
            from collections import deque
            from t02_replay_timing import settle_until_contract
            before_settle = contract
            limit = getattr(self.args, 'task_time_limit_s', None)
            seconds = 2.4 if limit is None else min(2.4, max(0.0, limit - self.step_count * physics_dt - physics_dt))

            def settled_contract(samples):
                opened_now = all((min(a.robot.get_joint_positions()[a.grip]) > 0.035 for a in self.arms))
                parked_now = all((np.max(np.abs(a.robot.get_joint_positions()[a.arm] - self.parking[a.index])) < 0.05 for a in self.arms))
                return evaluate(samples, self.initial, self.geometry, self.hooks, self.assigned_hooks, opened_now, parked_now, physics_dt=physics_dt)
            (contract, extra) = settle_until_contract(self.step, self.states, settled_contract, deque(window, maxlen=required), physics_dt, max_seconds=seconds)
            self.result['post_release_settling'] = dict(initial_contract=before_settle, extra_physics_steps=extra, extra_simulation_s=extra * physics_dt, maximum_extra_s=seconds, contract_thresholds_unchanged=True, final_contract=contract)
        self.result.update(success=contract['success'], score=contract['score'], success_contract=contract)
        self.result['failure_reasons'].extend(contract['failure_reasons'])

    def verify_external_pinch(self, arm, item, phase):
        """Check that both pads straddle the outer mug body at the planned height."""
        state = self.object_state(arm.target)
        (p, r) = (np.asarray(state['position_m']), rotation(state['quaternion_wxyz']))
        profile = item['grasp_profile']
        center = np.asarray(profile['body_center_xy_m'], dtype=float)
        radial = np.array([np.cos(profile['angle_rad']), np.sin(profile['angle_rad'])])
        pads = {}
        for (name, local) in (('link7', [0.06443, -0.024494417, 0.0]), ('link8', [0.06443, 0.024494417, 0.0])):
            (positions, quaternions) = arm.finger_views[name].get_world_poses()
            world = np.asarray(positions[0]) + rotation(quaternions[0]) @ local
            pads[name] = r.T @ (world - p)
        projections = {name: float((point[:2] - center) @ radial) for (name, point) in pads.items()}
        radius = float(profile['outer_wall_radius_m'])
        height_errors = {name: abs(float(point[2]) - float(profile['grasp_local_m'][2])) for (name, point) in pads.items()}
        bracketed = min(projections.values()) < 0 < max(projections.values())
        seated = all((abs(value) >= radius - 0.004 for value in projections.values())) if phase == 'before_closing' else all((abs(abs(value) - radius) < 0.004 for value in projections.values()))
        passed = bool(bracketed and seated and (max(height_errors.values()) < 0.01))
        report = {'passed': passed, 'phase': phase, 'pad_radial_offsets_m': projections, 'outer_wall_radius_m': radius, 'pad_height_errors_m': height_errors, 'pad_centres_in_mug_m': {name: point.tolist() for (name, point) in pads.items()}}
        self.result.setdefault('external_pinch_checks', []).append(report)
        if not passed:
            raise RuntimeError('External body pinch did not place both pads on opposite mug sides: ' + str(report))
