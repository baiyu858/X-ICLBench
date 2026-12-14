"""PhysX liquid measurements and ICL025 motion expert."""
import numpy as np
from scipy.spatial.transform import Rotation

from scene import BOTTLE_HEIGHT, BOTTLE_RIM, CUP_HEIGHT, FILL_MAX, FILL_MIN, TARGET_LEVEL, VESSELS
from shared_runtime.native_x5 import numpy_value

RETRYABLE_POSE_ERRORS = ('cuRobo pose planning failed', 'winding route rejected',
                         'end-effector leaves route corridor', 'leaves restricted joint range',
                         'held vessel envelopes intersect')


def object_pose(env, label):
    value, orientation = env.scene_manager.layout_manager.get_instance_pose(0, label=label, relative=False)
    return numpy_value(value).reshape(3).copy(), Rotation.from_quat(
        np.roll(numpy_value(orientation).reshape(4), -1)).as_matrix()


class FluidState:
    def __init__(self, env):
        from pxr import Usd, UsdGeom

        self.fluid, = env.scene_manager.get_objects(env_ids=[0], object_type='fluid').values()
        self.transform = np.asarray(UsdGeom.Xformable(self.fluid.point_instancer.GetPrim())
                                    .ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        self.initial = len(self.fluid.init_particle_positions)

    @staticmethod
    def inside(world, pose, vessel):
        xyz = (world - pose[0]) @ pose[1]
        z = xyz[:, 2]
        heights, outside_radii = np.asarray(vessel['rings']).T
        radius = np.interp(z, heights, outside_radii) - vessel['wall']
        mask = ((np.linalg.norm(xyz[:, :2], axis=1) < radius + .002)
                & (z > .001) & (z < heights[-1] + .001))
        return z[mask]

    def read(self, bottle, cup):
        particle = self.fluid.get_particle_positions()[0]
        if len(particle) != self.initial or self.initial < 50 or not np.isfinite(particle).all():
            raise RuntimeError('Invalid PhysX particle states')
        world = particle @ self.transform[:3, :3] + self.transform[3, :3]
        src = self.inside(world, bottle, VESSELS['bottle'])
        dst = self.inside(world, cup, VESSELS['cup'])
        return {'particle_total': self.initial, 'source_count': len(src), 'target_count': len(dst),
                'outside_count': max(0, self.initial-len(src)-len(dst)),
                'cup_level_m': float(np.quantile(dst, .95) + .0015) if len(dst) else 0.}


class PourExpert:
    def __init__(self, env, config, args, liquid):
        from env.robot_manager.control_manager import MetaControl
        from motion_probe import build_episode
        from episode_recording import EpisodeRecording
        from shared_runtime.native_curobo import NativeCuroboBackend
        from task_packages.ICL062_stack_bowls.tools.expert.contacts import configure_bowls, configure_pads
        from scene import REPO

        self.env, self.args, self.liquid = env, args, liquid
        self.episode = build_episode(env, config, REPO, args.output)
        self.arms = self.episode.arms
        self.dt = self.episode.physics_dt
        self.control_type = MetaControl
        configure_bowls(self.episode)
        configure_pads(self.episode)
        self.episode.result['gripper_drive'] = {'stiffness': 20000., 'damping': 285.}
        for arm in self.arms:
            arm.robot.key.write_joint_stiffness_to_sim(20000., joint_ids=arm.grip)
            arm.robot.key.write_joint_damping_to_sim(285., joint_ids=arm.grip)
        self.homes = [self.joints(arm) for arm in self.arms]
        self.hard_guard = getattr(args, 'hard_guard', None)
        self.retryable_held_routes = RETRYABLE_POSE_ERRORS if self.hard_guard is not None else (RETRYABLE_POSE_ERRORS[0],)
        if self.hard_guard is not None:
            from hard_profile import HardCuroboBackend
            self.planner = HardCuroboBackend(self.episode, self.hard_guard)
            self.episode.result['hard_runtime_validation'] = self.hard_guard.report
        else:
            self.planner = NativeCuroboBackend(self.episode)
        self.recording = None if args.probe else EpisodeRecording(self.episode, self.pose)
        self.step_count = 0
        self.bottle_at_start = self.pose('bottle')
        self.cup_at_start = self.pose('cup')
        source_idx = 0 if self.bottle_at_start[0][0] < 0 else 1
        self.source_arm = self.arms[source_idx if args.arm is None else args.arm]
        self.phases = []
        self.cup_motion = []
        self.fluid_samples = []
        self.max_slip = {}
        self.held = {}
        self.cup_fixed = None
        self.filled_cup = False
        self.dual_pour_samples = []
        self.grip_value = {}

    def pose(self, label):
        return object_pose(self.env, label)

    @staticmethod
    def joints(arm):
        return arm.robot.get_joint_positions()[arm.arm].copy()

    def phase(self, arm, name):
        print(f'[ICL025] {name} arm={arm.index} step={self.step_count}', flush=True)
        arm.phase = name

    def step(self):
        self.env.step([self.control_type(self.episode.pending_controls)])
        self.env.sim_step(render=False)
        self.step_count += 1
        if self.hard_guard is not None and self.step_count % 8 == 0:
            self.hard_guard.episode.step_count = self.step_count
            self.hard_guard.check()
        if self.step_count % 9 == 0:
            for label, (arm, position, rotation) in self.held.items():
                p, r = arm.pose()
                op, ore = self.pose(label)
                relative = r.T @ (op - p) - position
                error = float(np.linalg.norm(relative))
                angle = float(Rotation.from_matrix(rotation.T @ r.T @ ore).magnitude())
                old = self.max_slip.get(label, (0., 0.))
                self.max_slip[label] = (max(old[0], error), max(old[1], angle))
                if label == 'cup' and self.cup_fixed is None:
                    # Permit lateral reseating between the two jaws while
                    # moving to the held pose. Reject axial movement or drop.
                    slipped = (abs(relative[1]) > .024 or np.linalg.norm(relative[[0, 2]]) > .009
                               or angle > .23)
                else:
                    slipped = error > .016 or angle > .48
                if slipped:
                    raise RuntimeError(f'{arm.phase}: {label} slipped {error:.4f} m / {angle:.3f} rad '
                                       f'with local displacement {relative.tolist()}')
            if self.cup_fixed is not None:
                cup, attitude = self.pose('cup')
                if np.linalg.norm(self.cup_fixed - cup) > .012 or attitude[2, 2] < .96:
                    raise RuntimeError(f'Target cup displaced or tilted during pour at step {self.step_count}: '
                                       f'{cup.tolist()}, started at {self.cup_fixed.tolist()}, '
                                       f'upright={attitude[2, 2]:.3f}')
        if self.recording is not None:
            self.recording.step_count = self.step_count
            self.recording.capture_after_step()

    def wait(self, seconds):
        for _ in range(round(seconds / self.dt)):
            self.step()

    def follow(self, arm, path, grip, seconds, name):
        from shared_runtime.fast30 import retime_path
        from shared_runtime.motion_quality import check_path

        # Use the shared corridor allowance for empty-hand entry and parking.
        corridor = 'approach_above_t' if 'approach' in name or 'park' in name else name
        path = check_path(path, arm.kine, np.asarray(arm.kine.bounds), corridor)
        carried = next((label for label, (owner, _, _) in self.held.items()
                        if owner.index == arm.index), None)
        contact = name.startswith(('enter_grasp_', 'lower_', 'tilt_', 'recover_'))
        velocity = 1.9 if contact else 2.05 if carried == 'cup' else 2.45 if carried else 3.6
        acceleration = 24. if contact else 23. if carried == 'cup' else 32. if carried else 55.
        if carried == 'cup' and self.filled_cup and getattr(self.args, 'stabilize_filled_cup', False):
            velocity = min(velocity, 1.45)
            acceleration = 12.
        if carried == 'bottle' and self.filled_cup and getattr(self.args, 'stabilize_source_return', False):
            velocity = min(velocity, 1.65)
            acceleration = 14.
        if (carried == 'bottle' and name in ('lift_bottle', 'lift_to_transport', 'transport')
                and getattr(self.args, 'stabilize_source_transport', False)):
            velocity = min(velocity, 1.75)
            acceleration = 17.
        commands = retime_path(path, min(.36, seconds), self.dt, carrying=carried is not None,
                               contact=contact, velocity_limit=velocity, acceleration_limit=acceleration)
        start = self.step_count
        peak_speed = 0.
        previous = self.joints(arm)
        for command in commands:
            arm.command(command, grip)
            self.step()
            measured = self.joints(arm)
            peak_speed = max(peak_speed, float(np.max(np.abs(measured - previous)) / self.dt))
            previous = measured
        for _ in range(max(4, round(.36 / self.dt))):
            self.step()
            if (np.max(np.abs(self.joints(arm) - path[-1])) < .006 and
                    np.max(np.abs(arm.robot.get_joint_velocities()[arm.arm])) < .10):
                break
        error = float(np.max(np.abs(self.joints(arm) - path[-1])))
        self.phases.append({'name': name, 'arm': arm.index, 'first_step': start,
                            'last_step': self.step_count, 'terminal_rad': error,
                            'peak_joint_speed_rad_s': peak_speed,
                            'requested_speed_cap_rad_s': velocity})
        if error > .025:
            raise RuntimeError(f'{name}: measured joint error {error:.4f} rad')

    def plan(self, arm, p, r, name, contact=None, *, start=None):
        from shared_runtime.motion_quality import check_path
        from scene import write_json

        if start is None:
            start = self.joints(arm)
        corridor = 'approach_above_t' if 'approach' in name else name
        bounds = np.asarray(arm.kine.bounds)

        def validate(path):
            path = check_path(path, arm.kine, bounds, corridor)
            if (self.hard_guard is not None and contact == 'bottle' and 'bottle' in self.held
                    and (self.cup_fixed is not None or name.startswith('preflight_pour_corridor_'))):
                from hard_profile import check_pour_vessel_clearance
                check_pour_vessel_clearance(arm, path, self.held['bottle'], self.pose('cup'))
            return path

        try:
            path = self.planner.plan_pose(arm.index, start, p, r, name, contact)
            return validate(path)
        except RuntimeError as pose_error:
            if not any(term in str(pose_error) for term in RETRYABLE_POSE_ERRORS):
                raise
            # As in the local ICL007 collector, give the same cuRobo
            # collision scene a continuous IK target on the measured branch.
            try:
                goal = arm.kine.solve(p, r, start)
                self.planner.refresh(arm.index, contact, name)
                result = self.planner.planner.plan_joint(start, goal)
                if result.get('status') != 'Success':
                    raise RuntimeError('cuRobo rejected the continuous IK target')
                path = np.asarray(result['position'], dtype=float)
                if (path.ndim != 2 or path.shape[1] != 6 or not len(path)
                        or not np.isfinite(path).all() or np.max(np.abs(path[0]-start)) > .03
                        or np.max(np.abs(path[-1]-goal)) > .006):
                    raise RuntimeError('invalid cuRobo joint-recovery path')
                path = validate(path)
            except RuntimeError as ik_error:
                raise pose_error from ik_error
            index = len(self.phases)
            write_json(self.args.output / f'curobo_joint_recovery_{index:03d}_{name}.json',
                       {'phase': name, 'arm': arm.index, 'positions_rad': path.tolist()})
            return path

    def move(self, arm, p, r, name, grip, contact=None, seconds=.30):
        self.phase(arm, name)
        path = self.plan(arm, p, r, name, contact)
        self.follow(arm, path, grip, seconds, name)

    def park(self, arm):
        name = 'park_' + str(arm.index)
        self.phase(arm, name)
        path = self.planner.plan_joints(arm.index, self.joints(arm), self.homes[arm.index], name)
        self.follow(arm, path, .044, .40, name)

    def jaw(self, arm, position, duration):
        arm.command(self.joints(arm), position)
        self.wait(duration)

    def grasp(self, arm, label, yaw, pitch):
        from task_packages.ICL062_stack_bowls.tools.expert.policy import TCP

        origin, _ = self.pose(label)
        base = arm.kine.base[:3, 3]
        heading = np.degrees(np.arctan2(origin[1]-base[1], origin[0]-base[0])) - 90.
        preferred_yaw = heading * .35 + yaw
        source_rise, cup_rise = self.args.grasp_height_offset_m
        height = .044 + source_rise if label == 'bottle' else .033 + cup_rise
        grip_center = origin + [0., 0., height]
        name = f'approach_{label}'
        self.phase(arm, name)
        lengths = ((.090, .018), (.063, .035), (.038, .057), (.020, .083))
        if getattr(self.args, 'raise_approach', False):
            lengths = ((.061, .056), (.038, .076), (.020, .090), *lengths)
        if origin[1] < -.175 and pitch < 30.:
            pitches = (34., 45., pitch)
        elif origin[1] < -.135:
            pitches = (pitch, 32., 45.)
        else:
            pitches = (pitch, 28.)
        approach_failure = None
        for yaw_offset in (0., 10., -10., 20., -20.):
            yaw_rad = np.radians(preferred_yaw + yaw_offset)
            across = np.array([-np.cos(yaw_rad), -np.sin(yaw_rad), 0.])
            for candidate_pitch in pitches:
                elevation = np.radians(candidate_pitch)
                forward = np.array([-np.sin(yaw_rad)*np.cos(elevation), np.cos(yaw_rad)*np.cos(elevation),
                                    -np.sin(elevation)])
                r = np.column_stack((forward, across, np.cross(forward, across)))
                link6 = grip_center - r @ TCP
                for distance, height in lengths:
                    point = link6 - distance * forward + [0., 0., height]
                    try:
                        if self.hard_guard is not None:
                            path = self.plan(arm, point, r, name)
                        else:
                            path = self.planner.plan_pose(arm.index, self.joints(arm), point, r, name)
                        self.plan(arm, link6, r, 'screen_enter_' + label, label, start=path[-1])
                        approach_failure = None
                        break
                    except RuntimeError as exc:
                        if not any(term in str(exc) for term in RETRYABLE_POSE_ERRORS):
                            raise
                        approach_failure = exc
                if approach_failure is None:
                    break
            if approach_failure is None:
                break
        if approach_failure is not None:
            raise approach_failure
        self.follow(arm, path, .044, .30, name)
        current = self.pose(label)[0]
        if np.linalg.norm(current-origin) > .009:
            raise RuntimeError(f'{label}: touched before closure')
        self.move(arm, link6, r, f'enter_grasp_{label}', .044, label, seconds=.45)
        if np.linalg.norm(self.pose(label)[0]-origin) > .013:
            raise RuntimeError(f'{label}: pushed during grasp entry')
        hold = .008 if label == 'bottle' else 0.
        self.phase(arm, 'close_' + label)
        self.jaw(arm, hold, .30)
        self.grip_value[label] = hold
        p, r = arm.pose()
        obj_p, obj_r = self.pose(label)
        offset = r.T @ (obj_p-p)
        local_r = r.T @ obj_r
        self.held[label] = (arm, offset, local_r)
        arm.target = label
        lift_name = 'lift_' + label
        self.phase(arm, lift_name)
        for retreat in (0., .032, .060, .086):
            try:
                target = p + [0., 0., .071] - retreat*r[:, 0]
                if self.hard_guard is not None:
                    path = self.plan(arm, target, r, lift_name, label)
                else:
                    path = self.planner.plan_pose(arm.index, self.joints(arm), target, r, lift_name, label)
                break
            except RuntimeError as exc:
                if retreat == .086 or not any(term in str(exc) for term in self.retryable_held_routes):
                    raise
        self.follow(arm, path, hold, .40, lift_name)
        lifted = self.pose(label)[0][2] - origin[2]
        if lifted < .055:
            raise RuntimeError(f'{label}: physical lift was only {lifted:.4f} m')
        tp, tr = arm.pose()
        op, ore = self.pose(label)
        self.held[label] = (arm, tr.T @ (op - tp), tr.T @ ore)
        return p, r

    def place(self, arm, label, p, r, *, destination=None):
        hold = self.grip_value[label]
        if label == 'cup' and self.filled_cup and getattr(self.args, 'stabilize_filled_cup', False):
            tool_position, tool_rotation = arm.pose()
            center, attitude = self.pose(label)
            offset = tool_rotation.T @ (center-tool_position)
            relative_rotation = tool_rotation.T @ attitude
            pickup = p + r @ self.held[label][1]
            if np.linalg.norm((center-self.bottle_at_start[0])[:2]) > .108:
                # Lower the full cup almost vertically where it was held.
                # Avoid a long return carrying liquid near the rim.
                pickup = center.copy()
            pickup[2] = self.cup_at_start[0][2]
            yaw = np.arctan2(attitude[1, 0], attitude[0, 0])
            upright = Rotation.from_euler('z', yaw).as_matrix()
            r = upright @ relative_rotation.T
            p = pickup - r @ offset
            self.cup_motion[-1]['filled_cup_placement_m'] = pickup.tolist()
        elif destination is not None:
            _, offset, _ = self.held[label]
            p = np.asarray(destination) - r @ offset
        if label == 'bottle' and self.filled_cup and getattr(self.args, 'stabilize_source_return', False):
            current, tool_rotation = arm.pose()
            center, attitude = self.pose(label)
            offset = tool_rotation.T @ (center-current)
            relative_rotation = tool_rotation.T @ attitude
            # Recompute the lowering target after the cup has shifted in the
            # grasp during pouring, so its base approaches the table upright.
            r = self.bottle_at_start[1] @ relative_rotation.T
            p = self.bottle_at_start[0] - r @ offset
            midpoint = (current + p + [0., 0., .069]) / 2
            midpoint[2] = max(current[2], p[2] + .069)
            self.move(arm, midpoint, r, 'stabilize_bottle_return', hold, label)
        self.move(arm, p + [0., 0., .069], r, 'return_above_' + label, hold, label, seconds=.55)
        self.move(arm, p + [0., 0., .004], r, 'lower_' + label, hold, label, seconds=.45)
        del self.held[label]
        arm.target = None
        self.phase(arm, 'open_' + label)
        self.jaw(arm, .044, .24)
        name = 'withdraw_' + label
        self.phase(arm, name)
        for setback, lift in ((.082, .027), (.061, .058), (.038, .083)):
            try:
                retreat = p - setback * r[:, 0] + [0., 0., lift]
                path = self.plan(arm, retreat, r, name, label)
                break
            except RuntimeError as exc:
                if lift == .083 or not any(term in str(exc) for term in RETRYABLE_POSE_ERRORS):
                    raise
        self.follow(arm, path, .044, .28, name)
        self.park(arm)

    def cup_destination(self, cup_arm, radius, z):
        """Candidate midline cup poses keep the source return area clear."""
        side = 1 if cup_arm.index == 1 else -1
        source = self.bottle_at_start[0]
        y_choices = (-.018, -.065, .023, -.108, .055, -.135)
        x_choices = (side * radius, side * (radius+.033), side * .025, 0.)
        if self.args.source_first and z - source[2] > .06:
            y_choices += (.090, .125, -.160, -.190)
            x_choices += (side * .164, side * .198)
        for y in y_choices:
            for x in x_choices:
                candidate = np.array([x, y + getattr(self.args, 'staged_cup_y_shift_m', 0.), z])
                if np.linalg.norm((candidate-source)[:2]) >= .108:
                    yield candidate

    def hand_off_cup(self, source_arm, cup_arm):
        """Bring a same-side cup onto the table within reach of the other arm."""
        original = self.pose('cup')[0]
        p, r = self.grasp(source_arm, 'cup', self.args.yaw, self.args.pitch)
        _, offset, _ = self.held['cup']
        for destination in self.cup_destination(cup_arm, .012, original[2]):
            tool = destination-r@offset
            try:
                above = self.plan(source_arm, tool + [0., 0., .069], r, 'screen_handoff_above', 'cup')
                self.plan(source_arm, tool + [0., 0., .004], r, 'screen_handoff_lower',
                          'cup', start=above[-1])
                self.place(source_arm, 'cup', p, r, destination=destination)
            except RuntimeError as exc:
                if 'cup' not in self.held or not any(term in str(exc) for term in RETRYABLE_POSE_ERRORS):
                    raise
                continue
            landed = self.pose('cup')[0]
            if np.linalg.norm(landed-destination) > .022:
                raise RuntimeError('The cup slid outside the grasp handoff region')
            self.cup_motion.append({'handoff_from': source_arm.index, 'handoff_to': cup_arm.index,
                                    'start_m': original.tolist(), 'handoff_m': landed.tolist()})
            return
        raise RuntimeError('No collision-free handoff position for the receiving cup')

    def hold_receiving_cup(self, arm):
        origin = self.pose('cup')[0]
        _, r = arm.pose()
        _, offset, _ = self.held['cup']
        side = 1 if arm.index == 1 else -1
        wrist_yaws = tuple(dict.fromkeys((getattr(self.args, 'staged_cup_yaw_deg', 46.), 46., 32., 58., 22.)))
        for yaw in wrist_yaws:
            outward = Rotation.from_euler('z', side*yaw, degrees=True).as_matrix() @ r
            radius = getattr(self.args, 'staged_cup_radius_m', .058)
            height = getattr(self.args, 'staged_cup_height_m', .080)
            for destination in self.cup_destination(arm, radius,
                                                     max(origin[2], self.cup_at_start[0][2] + height)):
                target = destination-outward@offset
                try:
                    phase = 'move_held_cup_to_pour'
                    if self.hard_guard is not None:
                        path = self.plan(arm, target, outward, phase, 'cup')
                    else:
                        path = self.planner.plan_pose(arm.index, self.joints(arm), target, outward, phase, 'cup')
                except RuntimeError as exc:
                    if not any(term in str(exc) for term in self.retryable_held_routes):
                        raise
                    continue
                self.phase(arm, phase)
                self.follow(arm, path, self.grip_value['cup'], .30, phase)
                self.wait(.16)
                actual, attitude = self.pose('cup')
                tool_pos, tool_rot = arm.pose()
                side_axis = tool_rot[:, 1]
                jaw_axis_locations = [
                    np.asarray(numpy_value(view.get_world_poses()[0])).reshape(3) @ side_axis
                    for view in arm.finger_views.values()
                ]
                cup_axis = float(actual @ side_axis)
                clear_above_table = actual[2] > self.cup_at_start[0][2] + .061
                between_jaws = min(jaw_axis_locations) < cup_axis < max(jaw_axis_locations)
                if (np.linalg.norm(actual-destination) > .029 or attitude[2,2] < .96
                        or not clear_above_table or not between_jaws):
                    raise RuntimeError('The receiving cup did not stabilize between the closed jaws at its held pose')
                self.held['cup'] = (arm, tool_rot.T @ (actual-tool_pos), tool_rot.T @ attitude)
                self.cup_motion.append({'holding_arm': arm.index, 'wrist_yaw_deg': side*yaw,
                                        'start_m': self.cup_at_start[0].tolist(),
                                        'held_pour_pose_m': actual.tolist()})
                return
        raise RuntimeError('No collision-free elevated receiving-cup pose')

    def sample_fluid(self):
        row = self.liquid.read(self.pose('bottle'), self.pose('cup'))
        self.fluid_samples.append({'step': self.step_count, **row})
        if self.cup_fixed is not None:
            if set(self.held) != {'bottle', 'cup'}:
                raise RuntimeError('A vessel was released during the pour')
            source = self.pose('bottle')[0]
            cup = self.pose('cup')[0]
            self.dual_pour_samples.append({
                'step': self.step_count, 'arms': {label: value[0].index for label, value in self.held.items()},
                'vessel_base_z_m': {'bottle': float(source[2]), 'cup': float(cup[2])},
                'target_particles': row['target_count'],
            })
        return row

    def align_cup_for_corridor(self, arm, reference, orientation, adjustment):
        direction = 1 if arm.index else -1
        dx, dy, dz, yaw = adjustment
        rotation = Rotation.from_euler('z', direction * yaw, degrees=True).as_matrix() @ orientation
        _, offset, _ = self.held['cup']
        destination = reference + [direction * dx, dy, dz]
        name = 'adjust_held_cup_for_pour'
        self.phase(arm, name)
        try:
            path = self.plan(arm, destination-rotation@offset, rotation, name, 'cup')
        except RuntimeError as exc:
            if any(term in str(exc) for term in RETRYABLE_POSE_ERRORS):
                return False
            raise
        self.follow(arm, path, self.grip_value['cup'], .30, name)
        self.wait(.10)
        center, attitude = self.pose('cup')
        tool_p, tool_r = arm.pose()
        if (np.linalg.norm(center-destination) > .026 or attitude[2, 2] < .96
                or center[2] <= self.cup_at_start[0][2] + .058):
            raise RuntimeError('The receiving cup did not stay upright in the corridor adjustment')
        self.held['cup'] = (arm, tool_r.T @ (center-tool_p), tool_r.T @ attitude)
        self.cup_motion.append({'holding_arm': arm.index, 'corridor_adjustment_m': list(adjustment[:3]),
                                'wrist_yaw_adjustment_deg': direction*yaw,
                                'held_pour_pose_m': center.tolist()})
        return True

    def pour(self, arm):
        _, offset, local_rotation = self.held['bottle']
        if set(self.held) != {'bottle', 'cup'} or self.held['cup'][0].index == arm.index:
            raise RuntimeError('The source vessel and receiving cup require two physical arm grasps')
        cup_arm = self.held['cup'][0]
        start_position, start_tool = arm.pose()
        cup = self.pose('cup')[0]
        z = np.array([0., 0., 1.])
        hold = self.grip_value['bottle']
        # The left X5's roll path approaches the rim more closely.
        clearance = max(self.args.rim_clearance, .048) if arm.index == 0 else self.args.rim_clearance
        side = 1 if arm.index else -1

        def geometry(yaw):
            tool = Rotation.from_euler('z', yaw, degrees=True).as_matrix() @ start_tool
            bottle_rotation = tool @ local_rotation
            axis = tool[:, 0].copy()
            axis[2] = 0.
            axis /= np.linalg.norm(axis)
            sign = self.args.tilt_sign or -side
            if self.args.tilt_sign is None and (np.cross(axis, z) * sign)[0] * side > 0:
                sign = -sign
            return tool, bottle_rotation, axis, sign, np.cross(axis, z) * sign

        selected = geometry(0.)

        def goal(angle, extra=0.):
            upright_tool, original_bottle_rotation, axis, sign, stream = selected
            swing = Rotation.from_rotvec(np.radians(angle) * axis * sign).as_matrix()
            tool_rotation = swing @ upright_tool
            source_rotation = swing @ original_bottle_rotation
            lip = BOTTLE_HEIGHT * source_rotation[:, 2] + BOTTLE_RIM * (swing @ stream)
            upright_clearance = max(0., 1. - angle / 35.)
            desired = (cup - (getattr(self.args, 'pour_aim_offset_m', .010) + .064 * upright_clearance) * stream
                       + z * (CUP_HEIGHT + clearance + extra + .052 * upright_clearance))
            return desired - lip - tool_rotation @ offset, tool_rotation

        def tilt_margins(angle, heights):
            shifts = (0., .028, .054) if angle in (35, 55) else (0., .015) if angle == 67 else (0.,)
            margins = [(height, shift) for shift in shifts for height in heights]
            if self.args.screen_pour_corridor and angle in (67, 74, 77, 80):
                # Keep the lip above the target while letting the wrist use
                # a lower branch near its reach limit.
                margins.extend([(-.006, 0.), (-.014, 0.)])
                if angle == 67:
                    margins.extend([(.012, .027), (-.006, .018)])
            if self.hard_guard is not None and angle in (72, 74, 76, 77, 80):
                margins.extend([(.012, .011), (.026, .012), (.006, -.008)])
            return margins

        checked_heights = {}
        if getattr(self.args, 'screen_pour_corridor', False):
            reference = cup.copy()
            _, orientation = cup_arm.pose()
            alternatives = ((None, 0.), (None, side * 17.), (None, -side * 17.),
                            ((.025, .036, .008, 11.), 0.),
                            ((.016, -.030, .024, 16.), side * 13.),
                            ((-.020, .043, .016, -12.), -side * 13.),
                            ((.042, .065, .010, 19.), 0.),
                            ((-.015, -.054, .016, 12.), 0.))
            best_adjustment, best_yaw = None, 0.
            completed_screen = False
            for adjustment, yaw in alternatives:
                if adjustment is not None and not self.align_cup_for_corridor(cup_arm, reference, orientation, adjustment):
                    continue
                cup = self.pose('cup')[0]
                selected = geometry(yaw)
                joints = self.joints(arm)
                heights = {}
                for angle, extra in ((0, .020), (35, .050), (55, .030), (67, .012), (74, 0.), (80, 0.)):
                    for above, shift in tilt_margins(angle, (extra, extra + .025, extra + .050)):
                        p, r = goal(angle, above)
                        try:
                            path = self.plan(arm, p - shift * selected[-1], r, f'preflight_pour_corridor_{angle}',
                                             'bottle', start=joints)
                        except RuntimeError as exc:
                            if any(term in str(exc) for term in RETRYABLE_POSE_ERRORS):
                                continue
                            raise
                        joints = path[-1]
                        heights[angle] = (above, shift)
                        break
                    else:
                        break
                if len(heights) > len(checked_heights):
                    checked_heights, best_adjustment, best_yaw = heights, adjustment, yaw
                if len(heights) == 6:
                    completed_screen = True
                    break
            if not completed_screen:
                fallback = best_adjustment or (0., 0., 0., 0.)
                self.align_cup_for_corridor(cup_arm, reference, orientation, fallback)
                cup = self.pose('cup')[0]
            selected = geometry(best_yaw)
            self.episode.result['pour_corridor'] = {
                'bottle_upright_yaw_deg': best_yaw, 'checked_tilt_height_and_retraction_m': checked_heights}
        stream = selected[-1]
        self.cup_fixed = cup.copy()
        p, r = goal(0., checked_heights.get(0, (.020, 0.))[0])
        # Keep the vessel clear of the table and cup during lateral travel.
        lift = start_position.copy()
        lift[2] = max(lift[2], p[2] + .03)
        self.move(arm, lift, start_tool, 'lift_to_transport', hold, 'bottle')
        self.move(arm, p, r, 'transport', hold, 'bottle', seconds=.50)
        self.sample_fluid()
        def rotate_to(angle, name, heights, *, retract=0.):
            self.phase(arm, name)
            last = None
            margins = tilt_margins(angle, heights) if name.startswith('tilt_') else [(h, 0.) for h in heights]
            if angle in checked_heights and name.startswith('tilt_'):
                margins = list(dict.fromkeys((checked_heights[angle], *margins)))
            for extra, shift in margins:
                p, r = goal(angle, extra)
                try:
                    path = self.plan(arm, p-(retract+shift)*stream, r, name, 'bottle')
                    break
                except RuntimeError as exc:
                    if not any(term in str(exc) for term in RETRYABLE_POSE_ERRORS):
                        raise
                    last = exc
            else:
                raise last
            self.follow(arm, path, hold, .29, name)

        def close_flow(name, heights):
            for angle in (55, 52, 57, 48) if self.hard_guard is not None else (55,):
                try:
                    rotate_to(angle, name, heights)
                except RuntimeError as error:
                    if angle == 48 or self.hard_guard is None or not any(
                            term in str(error) for term in RETRYABLE_POSE_ERRORS):
                        raise
                else:
                    return

        target_particles = self.args.target_particles
        stop = False
        fine_tilts = getattr(self.args, 'hard_fine_tilts', False) and self.args.rule == 'target_level'
        angles = (35, 55, 67, 74, 77, 80, 83, 85, 90, 96, 103, 112, 121) if fine_tilts else (
            35, 55, 67, 74, 80, 85, 90, 96, 103, 112, 121)
        for angle in angles:
            clearance_height = {35: .050, 55: .030, 67: .012}.get(angle, 0.)
            heights = (clearance_height, clearance_height + .025, clearance_height + .050)
            try:
                rotate_to(angle, f'tilt_{angle}', heights)
            except RuntimeError as error:
                if not (fine_tilts and angle == 74
                        and any(term in str(error) for term in RETRYABLE_POSE_ERRORS)):
                    raise
                try:
                    rotate_to(72, 'tilt_72', heights)
                except RuntimeError as alternative:
                    if not any(term in str(alternative) for term in RETRYABLE_POSE_ERRORS):
                        raise
                    rotate_to(76, 'tilt_76', heights)
            previous = self.sample_fluid()
            # Give a still-flowing shallow tilt time to reach the mark. A
            # steeper tilt near the end can release several hundred particles
            # during the wrist motion alone.
            max_samples = (28 if self.args.rule == 'target_level' else 16) if angle >= 74 else 1
            minimum_dwell = 4 if fine_tilts and angle in (74, 77) else 2
            idle = 0
            for dwell in range(max_samples):
                if self.args.rule == 'target_level':
                    pause = .06 if previous['target_count'] >= target_particles - 540 else .12
                else:
                    pause = .20
                self.wait(pause)
                state = self.sample_fluid()
                flow = max(0, previous['source_count'] - state['source_count'])
                if self.args.rule == 'target_level':
                    # Airborne drops distort surface height while the stream is
                    # falling. Particle count and the recent flow set the cutoff.
                    # Account for the falling stream plus the brief flow during wrist return.
                    # The two natural roll branches take different times to stop.
                    coast = min(flow / pause * (.216 if arm.index else .252), 490)
                    projected = state['target_count'] + state['outside_count'] + coast
                    stop = projected >= target_particles or state['source_count'] < .12 * state['particle_total']
                else:
                    stop = state['target_count'] >= .97 * state['particle_total']
                minimum_flow = 100 * pause if self.args.rule == 'target_level' else 12
                idle = idle + 1 if flow < minimum_flow else 0
                if stop or (dwell >= minimum_dwell and idle >= (2 if fine_tilts else 1)):
                    break
                previous = state
            print(f'[ICL025] liquid {state}', flush=True)
            if stop:
                break
        if self.args.rule == 'target_level':
            close_flow('recover_close_flow', (.025, .045, .067))
            self.wait(.26)
            settled = self.sample_fluid()
            level_shift = self.args.settling_level_change_m
            if settled['cup_level_m'] < FILL_MIN-level_shift+.00045 and settled['source_count'] > 500:
                # A jump back to the primary pour angle can release most of
                # the remaining dose before the wrist reaches its target.
                deficit = (FILL_MIN + FILL_MAX) / 2 - level_shift - settled['cup_level_m']
                budget = min(350, max(65, round(70000 * deficit)))
                moved = False
                for tip in (64, 67, 69, 71, 73):
                    try:
                        rotate_to(tip, f'tilt_level_top_up_{tip}', (.012, .032, .052))
                    except RuntimeError as error:
                        if not any(reason in str(error) for reason in RETRYABLE_POSE_ERRORS):
                            raise
                        continue
                    moved = True
                    previous = self.sample_fluid()
                    if settled['source_count'] - previous['source_count'] >= budget:
                        break
                    stop_top_up = False
                    for _ in range(6):
                        self.wait(.04)
                        current = self.sample_fluid()
                        dispensed = settled['source_count'] - current['source_count']
                        flow = max(0, previous['source_count'] - current['source_count'])
                        stop_top_up = dispensed + min(100, 4 * flow) >= budget
                        if stop_top_up or flow < 4:
                            break
                        previous = current
                    if stop_top_up:
                        break
                if moved:
                    close_flow('recover_after_top_up', (.028, .048, .070))
                    self.wait(.24)
                    self.sample_fluid()
        elif getattr(self.args, 'staged_recovery', False):
            rotate_to(65, 'recover_close_flow', (.018, .040, .065))
        rotate_to(38, 'recover_38', (.060, .083, .105), retract=.022)
        rotate_to(0, 'recover_0', (.030, .054, .078), retract=.034)
        self.wait(.40)
        return self.sample_fluid()

    def run(self):
        initial = self.sample_fluid()
        minimum_initial = .95 if self.args.probe else .995
        if initial['source_count'] < minimum_initial * initial['particle_total'] or initial['target_count']:
            raise RuntimeError(f'Initial liquid state invalid: {initial}')
        arm = self.source_arm
        cup_arm = self.arms[1 - arm.index]
        cup_x = self.cup_at_start[0][0]
        signed_side = 1 if arm.index else -1
        needs_handoff = cup_x * signed_side > .115
        if needs_handoff:
            self.hand_off_cup(arm, cup_arm)
        source_home = None
        if self.args.source_first and not needs_handoff:
            # Keep the receiving arm clear of a cross-table source grasp.
            source_home = self.grasp(arm, 'bottle', self.args.yaw, self.args.pitch)
        cup_home_position, cup_home_rotation = self.grasp(cup_arm, 'cup', -self.args.yaw, self.args.pitch)
        self.hold_receiving_cup(cup_arm)
        if source_home is None:
            source_home = self.grasp(arm, 'bottle', self.args.yaw, self.args.pitch)
        home_pos, home_rot = source_home
        poured = self.pour(arm)
        self.filled_cup = True
        self.cup_fixed = None
        self.place(arm, 'bottle', home_pos, home_rot)
        self.place(cup_arm, 'cup', cup_home_position, cup_home_rotation)
        self.wait(.55)
        final = self.sample_fluid()
        cup = self.pose('cup')
        bottle = self.pose('bottle')
        total = initial['particle_total']
        accepted = {
            'vessels_upright': bool(min(cup[1][2, 2], bottle[1][2, 2]) > .96),
            'bottle_returned': bool(np.linalg.norm(bottle[0]-self.bottle_at_start[0]) < .028),
            'both_grasped_above_table_during_transfer': bool(
                self.dual_pour_samples and any(sample['target_particles'] > 100 for sample in self.dual_pour_samples)
                and all(sample['arms']['cup'] != sample['arms']['bottle']
                        and sample['vessel_base_z_m']['cup'] > self.cup_at_start[0][2] + .058
                        and sample['vessel_base_z_m']['bottle'] > self.bottle_at_start[0][2] + .038
                        for sample in self.dual_pour_samples)),
            'spill_at_most_two_percent': final['outside_count'] / total <= .020,
        }
        if self.args.rule == 'target_level':
            accepted['at_black_mark'] = FILL_MIN <= final['cup_level_m'] <= FILL_MAX
            accepted['source_has_residual'] = final['source_count'] / total >= .10
        else:
            accepted['at_least_97_percent_transferred'] = final['target_count'] / total >= .97
        self.episode.result.update(amount_rule=self.args.rule, amount_checks=accepted,
                                   initial_fluid=initial, after_pour=poured, final_fluid=final,
                                   target_level_m=TARGET_LEVEL if self.args.rule == 'target_level' else None,
                                   accepted_fill_height_m=[FILL_MIN, FILL_MAX] if self.args.rule == 'target_level' else None,
                                   held_object_max_slip=self.max_slip, cup_transfer=self.cup_motion,
                                   dual_pour_samples=self.dual_pour_samples,
                                   phase_report=self.phases, steps_completed=self.step_count)
        if not all(accepted.values()):
            raise RuntimeError(f'Final strict checks failed: {accepted}; {final}')


def recording_session(recording, *, compression_level=3):
    """Configure the shared recorder for a fresh ICL025 RGB-D capture."""
    from contextlib import ExitStack
    from functools import partial
    from unittest.mock import patch

    import imageio.v2 as imageio

    from mp4_writer import MP4Reader, MP4Writer
    from shared_runtime import lerobot_storage

    stack = ExitStack()
    try:
        buffered_depth = partial(lerobot_storage.DepthParquetWriter,
                                 buffer_frames_per_camera=8, compression_level=compression_level)
        stack.enter_context(patch.object(lerobot_storage, 'DepthParquetWriter', buffered_depth))
        recording.result['depth_frames_per_camera_group'] = 8
        recording.result['rgb_encoder'] = 'PyAV / libx264'
        stack.enter_context(patch.object(imageio, 'get_writer', MP4Writer))
        stack.enter_context(patch.object(imageio, 'get_reader', MP4Reader))
        stack.enter_context(recording.session())
        return stack
    except BaseException:
        stack.close()
        raise


def run_expert(env, config, args, liquid):
    from contextlib import nullcontext
    from scene import write_json

    expert = PourExpert(env, config, args, liquid)
    try:
        with (recording_session(expert.recording, compression_level=9 if args.hard else 3)
              if expert.recording is not None else nullcontext()):
            expert.run()
        if args.output.name.startswith(('v10_pilot_', 'v11_pilot_', 'v12_pilot_')):
            from cup_qa import save_level_side_view
            try:
                save_level_side_view(env, expert.pose('cup')[0], args.output)
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                print(f'[ICL025] Supplemental level image unavailable: {exc}', flush=True)
    finally:
        write_json(args.output / 'expert_progress.json', {
            'phases': expert.phases, 'fluid_samples': expert.fluid_samples,
            'cup_motion': expert.cup_motion, 'steps': expert.step_count,
            'max_slip': expert.max_slip, 'results': expert.episode.result,
        })
    return expert.episode.result
