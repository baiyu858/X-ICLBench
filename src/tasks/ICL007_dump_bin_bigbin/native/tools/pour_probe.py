"""Measure particle transfer under native motor control."""
import json
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from task_packages.ICL062_stack_bowls.tools.expert.policy import (
    OPEN, TCP, separated_convex_vertices,
)


def bowl_clearance(episode, arm, pose):
    """Check the carried collision hull using the measured grasp transform."""
    from pxr import Usd, UsdGeom
    from scipy.spatial import ConvexHull

    def vertices(label):
        path = episode.native_objects[label].prim_path
        root = episode.stage.GetPrimAtPath(path)
        root_transform = np.asarray(UsdGeom.Xformable(root).ComputeLocalToWorldTransform(
            Usd.TimeCode.Default()))
        orientation = Rotation.from_matrix(root_transform[:3, :3].T).as_matrix()
        points = []
        for suffix in ('/collision', '/grasp_tab'):
            prim = episode.stage.GetPrimAtPath(path + suffix)
            if not prim.IsValid():
                continue
            for mesh in Usd.PrimRange(prim):
                transform = np.asarray(UsdGeom.Xformable(mesh).ComputeLocalToWorldTransform(
                    Usd.TimeCode.Default()))
                if mesh.IsA(UsdGeom.Mesh):
                    local = np.asarray(UsdGeom.Mesh(mesh).GetPointsAttr().Get())
                elif mesh.IsA(UsdGeom.Cube):
                    half = UsdGeom.Cube(mesh).GetSizeAttr().Get() / 2
                    local = np.asarray(list(product((-half, half), repeat=3)))
                else:
                    continue
                points.append(local @ transform[:3, :3] + transform[3, :3])
        if not points:
            raise RuntimeError(f'No collision geometry for {label}')
        world = np.concatenate(points)
        return ((world - root_transform[3, :3]) @ orientation)[ConvexHull(world).vertices]

    source_vertices = vertices('bottle')
    target_vertices = vertices('cup')

    def check(path, phase, offset, attitude):
        target, target_rotation = pose('cup')
        obstacle = target_vertices @ target_rotation.T + target
        for q in path:
            tool = arm.kine.fk(q)
            center = tool[:3, 3] + tool[:3, :3] @ offset
            rotation = tool[:3, :3] @ attitude
            payload = source_vertices @ rotation.T + center
            axes = np.vstack((center - target, np.eye(3), rotation.T, target_rotation.T))
            if not separated_convex_vertices(payload, obstacle, axes, margin=.001):
                raise RuntimeError(f'{phase}: source hull may intersect target bowl')

    return check


def transfer(episode, arm, source_rest, source, source_rotation, grip, pose, plan, follow, step,
             *, yaw=0., direction_deg=None, check_clearance=False, near_side=False,
             screen_ik=False, clear_after_pour=False, route_skip=0, rim_aim=False,
             retry_aim_insets=False,
             retreat_before_upright=False, final_tilt=95, aim_inset_mm=None,
             handleless=False, preferred_pour=None, retrace_transport=False,
             direct_home_after_release=False, reverse_pour_exit=False, reuse_tilt_plan=False,
             stabilize_source_return=False, pour_lateral_mm=0, recover_placement=False,
             finish_draining=False, track_grasp=False, check_tilt_clearance=False,
             fast_tilt_exit=False, upright_transport=False, segment_transport=False):
    output = episode.args.output_dir
    env = episode.native_env
    fluid, = env.scene_manager.get_objects(env_ids=[0], object_type="fluid").values()
    from pxr import Usd, UsdGeom

    matrix = np.asarray(UsdGeom.Xformable(fluid.point_instancer.GetPrim())
                        .ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    initial_count = len(fluid.init_particle_positions)

    def counts(*, measure_target_edge=False):
        local = fluid.get_particle_positions()[0]
        if len(local) != initial_count or not np.isfinite(local).all():
            raise RuntimeError("Particle count or state changed unexpectedly")
        points = local @ matrix[:3, :3] + matrix[3, :3]
        result = {}
        for label in ("bottle", "cup"):
            center, attitude = pose(label)
            relative = (points - center) @ attitude
            radius = np.linalg.norm(relative[:, :2], axis=1)
            z = relative[:, 2]
            inside = (z > -.028) & (z < .030) & (radius < .074)
            result[label] = int(inside.sum())
            if measure_target_edge and label == "cup":
                near_edge = (z > -.045) & (z < .045) & (radius >= .074) & (radius < .145)
                missed = (points[near_edge] - center)[:, :2]
                lateral = np.r_[-toward_arm[1], toward_arm[0]]
                witness["target_edge_misses"] = {
                    "count": len(missed),
                    "mean_world_xy_m": missed.mean(axis=0).tolist() if len(missed) else None,
                    "mean_lateral_m": float((missed @ lateral).mean()) if len(missed) else None,
                }
        return result

    tool, rotation = arm.pose()
    offset = rotation.T @ (source - tool)
    relative_attitude = rotation.T @ source_rotation
    clearance_check = (bowl_clearance(episode, arm, pose)
                       if check_clearance or check_tilt_clearance or segment_transport else None)
    transport_yaw_correction = np.eye(3)
    transport_split = None
    target, _ = pose("cup")
    home = episode.homes[arm.index]
    witness = {"initial": counts(), "particle_count": initial_count,
               "target_opening_diameter_m": .148}

    def save():
        (output / "pour_probe.json").write_text(json.dumps(witness, indent=2) + "\n")

    if handleless and .85 * initial_count <= witness["initial"]["bottle"] < .90 * initial_count:
        # A near-threshold load can still be sloshing after the gripper settles.
        # Give airborne liquid over the source a short chance to fall back.
        readings = [witness["initial"]]
        for _ in range(5):
            for _ in range(round(.06 / episode.physics_dt)):
                step()
            measured = counts()
            readings.append(measured)
            if measured["bottle"] >= .90 * initial_count:
                break
        witness["lift_settle_counts"] = readings
        witness["initial"] = measured

    save()
    if witness["initial"]["bottle"] < .90 * initial_count:
        raise RuntimeError(f"Source lost liquid during lift: {witness['initial']}")

    def goal(center, bowl_attitude):
        attitude = bowl_attitude @ relative_attitude.T
        tcp = center - attitude @ offset + attitude @ TCP
        return tcp, attitude

    def use_measured_grasp():
        nonlocal offset, relative_attitude
        center, bowl_attitude = pose("bottle")
        tool, rotation = arm.pose()
        offset = rotation.T @ (center - tool)
        relative_attitude = rotation.T @ bowl_attitude

    def withdraw_from_contact(tcp, rotation, q):
        # The open gripper starts next to the placed rim. As in ICL062 and
        # ICL025, exempt that bowl's coarse proxy only for the short withdrawal.
        released, _ = pose("bottle")
        for lift, retreat in ((.035, .040), (.055, .025), (.072, .012)):
            endpoint = tcp + [0., 0., lift] - retreat * rotation[:, 0]
            try:
                path = plan(arm, q, endpoint, rotation, "withdraw", "bottle")
            except RuntimeError as error:
                if any(term in str(error).lower() for term in
                       ("cuda error", "out of memory", "illegal memory", "device-side")):
                    raise
            else:
                follow(arm, path, "withdraw", OPEN, .35, .22)
                settled, rotation = pose("bottle")
                displacement = float(np.linalg.norm(settled - released))
                witness["contact_withdraw_source_displacement_m"] = displacement
                save()
                if displacement > .012 or rotation[2, 2] < .94:
                    raise RuntimeError("withdraw: open gripper displaced the released source bowl")
                return True
        return False

    def route(phase, center, bowl_attitude, q, carried):
        nonlocal transport_split
        tcp, attitude = goal(center, bowl_attitude)
        if phase in ("transport", "return_loaded"):
            current_tool, current_rotation = arm.pose()
            current_tcp = current_tool + current_rotation @ TCP
            travel = (tcp - current_tcp)[:2]
            lateral = np.r_[-travel[1], travel[0], 0.]
            lateral /= max(np.linalg.norm(lateral), 1e-9)
            error = None
            for clearance, fractions, detour, turn_late in (
                    (.025, (.5,), 0., False), (.04, (.5,), 0., False),
                    (.015, (), 0., False), (0., (), 0., False),
                    (.012, (.25, .5, .75), 0., False),
                    (.025, (.55, .8), .055, True), (.025, (.55, .8), -.055, True),
                    (.015, (.65,), 0., True)):
                high = max(current_tcp[2], tcp[2]) + clearance
                first = current_tcp + [0., 0., high - current_tcp[2]]
                last = tcp + [0., 0., high - tcp[2]]
                waypoints = [(first, current_rotation)]
                if fractions:
                    twist = Rotation.from_matrix(attitude @ current_rotation.T).as_rotvec()
                    for f in fractions:
                        turn = max(0., (f - .55) / .45) if turn_late else f
                        intermediate = Rotation.from_rotvec(twist * turn).as_matrix() @ current_rotation
                        point = first + (last - first) * f + lateral * detour
                        waypoints.append((point, intermediate))
                waypoints.extend(((last, attitude), (tcp, attitude)))
                try:
                    seed = q.copy()
                    paths = []
                    for waypoint, orientation in waypoints:
                        segment = plan(arm, seed, waypoint, orientation, phase, carried)
                        paths.append(segment)
                        seed = segment[-1]
                    path = np.concatenate(paths, axis=0)
                    if phase == "transport":
                        bowl_up = relative_attitude[:, 2]
                        uprightness = np.array([arm.kine.fk(knot)[2, :3] @ bowl_up for knot in path])
                        if upright_transport:
                            # The measured start may already be slightly tilted.
                            # Allow that pose only while leveling the loaded bowl.
                            first_limit = min(uprightness[0], np.cos(np.deg2rad(13.)))
                            limits = np.linspace(first_limit, np.cos(np.deg2rad(13.)), len(path))
                        else:
                            limits = np.cos(np.deg2rad(22.))
                        if np.any(uprightness < limits - 1e-6):
                            raise RuntimeError("transport: nominal route tips the loaded bowl")
                        if check_clearance or segment_transport:
                            clearance_check(path, phase, offset, relative_attitude)
                except RuntimeError as exc:
                    if any(s in str(exc).lower() for s in ("cuda error", "out of memory", "illegal memory")):
                        raise
                    error = exc
                else:
                    if phase == 'transport' and segment_transport:
                        # cuRobo stops at each planned waypoint. A cut inside a
                        # segment forces the retimer to decelerate a moving knot.
                        internal_ends = np.cumsum([len(segment) for segment in paths[:-1]]) - 1
                        transport_split = min(internal_ends, key=lambda end: abs(end - len(path) / 2))
                    break
            else:
                raise RuntimeError(f"{phase}: no route at the tested heights") from error
        else:
            try:
                path = plan(arm, q, tcp, attitude, phase, carried)
            except RuntimeError as exc:
                if not phase.startswith("tilt_") or any(word in str(exc).lower() for word in
                        ("cuda error", "out of memory", "illegal memory", "device-side")):
                    raise
                start = arm.kine.fk(q)
                start_rotation = start[:3, :3]
                start_tcp = start[:3, 3] + start_rotation @ TCP
                twist = Rotation.from_matrix(attitude @ start_rotation.T).as_rotvec()
                paths = []
                for fraction in (.33, .67, 1.):
                    position = start_tcp + fraction * (tcp - start_tcp)
                    orientation = Rotation.from_rotvec(fraction * twist).as_matrix() @ start_rotation
                    segment = plan(arm, q, position, orientation, phase, carried)
                    paths.append(segment)
                    q = segment[-1]
                path = np.concatenate(paths)
            if check_tilt_clearance and phase.startswith("tilt_"):
                clearance_check(path, phase, offset, relative_attitude)
        return path

    def move(phase, center, bowl_attitude, minimum, speed, grip_value=grip, carried="bottle",
             planned=None):
        nonlocal transport_yaw_correction
        q = arm.robot.get_joint_positions()[arm.arm]
        path = planned if planned is not None else route(
            phase, center, bowl_attitude, q, carried)
        if segment_transport and phase == 'transport' and transport_split is not None:
            split = transport_split
            first = path[:split + 1]
            follow(arm, first, phase, grip_value, minimum, speed)
            midway = counts()
            _, measured_up = pose('bottle')
            witness['transport_midpoint'] = dict(particles=midway, up_dot=float(measured_up[2, 2]),
                                                 planner_waypoint_index=int(split))
            save()
            if measured_up[2, 2] < .94 or midway['bottle'] < .90 * initial_count:
                raise RuntimeError(f'transport: loaded bowl did not stay upright through its midpoint: {midway}')
            use_measured_grasp()
            q = arm.robot.get_joint_positions()[arm.arm]
            path = route(phase, center, bowl_attitude, q, carried)
        else:
            first = None
        follow(arm, path, phase, grip_value, minimum, speed)
        if first is not None:
            path = np.concatenate((first, path[1:]), axis=0)
        if carried:
            actual, actual_attitude = pose("bottle")
            error = float(np.linalg.norm(actual - center))
            angle = float(Rotation.from_matrix(actual_attitude @ bowl_attitude.T).magnitude())
            if (segment_transport and phase == 'transport' and .025 < error <= .065
                    and actual_attitude[2, 2] >= .94 and counts()['bottle'] >= .90 * initial_count):
                # The round bowl can settle into another yaw in the grip.
                # Recenter it with that yaw and retain the same lip aim.
                actual_yaw = np.arctan2(actual_attitude[1, 0], actual_attitude[0, 0])
                wanted_yaw = np.arctan2(bowl_attitude[1, 0], bowl_attitude[0, 0])
                transport_yaw_correction = Rotation.from_euler('z', actual_yaw - wanted_yaw).as_matrix()
                bowl_attitude = bowl_attitude @ transport_yaw_correction
                use_measured_grasp()
                q = arm.robot.get_joint_positions()[arm.arm]
                correction = route('return_align', center, bowl_attitude, q, carried)
                clearance_check(correction, 'return_align', offset, relative_attitude)
                follow(arm, correction, 'return_align', grip_value, minimum, speed)
                path = np.concatenate((path, correction[1:]), axis=0)
                actual, actual_attitude = pose('bottle')
                error = float(np.linalg.norm(actual - center))
                angle = float(Rotation.from_matrix(actual_attitude @ bowl_attitude.T).magnitude())
                witness['transport_yaw_correction_rad'] = float(actual_yaw - wanted_yaw)
            early_tilt = phase in ('tilt_10', 'tilt_20')
            correction_min = .12 if early_tilt and track_grasp else .22
            correction_max = .34 if phase == 'transport' else .285
            minimum_up = .94 if phase == 'transport' else .92
            if (upright_transport and (phase == 'transport' or early_tilt)
                    and error <= .025 and correction_min < angle <= correction_max
                    and actual_attitude[2, 2] >= minimum_up):
                # Refresh the grasp transform and correct the measured bowl
                # pose before it reaches the receiver or starts to dispense.
                use_measured_grasp()
                q = arm.robot.get_joint_positions()[arm.arm]
                correction_phase = 'return_align' if phase == 'transport' else phase
                correction = route(correction_phase, center, bowl_attitude, q, carried)
                check = clearance_check or bowl_clearance(episode, arm, pose)
                check(correction, phase, offset, relative_attitude)
                follow(arm, correction, phase, grip_value, minimum, speed)
                path = np.concatenate((path, correction[1:]), axis=0)
                actual, actual_attitude = pose('bottle')
                error = float(np.linalg.norm(actual - center))
                angle = float(Rotation.from_matrix(actual_attitude @ bowl_attitude.T).magnitude())
                witness.setdefault('early_grasp_corrections', []).append(phase)
            if (handleless and stabilize_source_return and phase == "return_loaded"
                    and (error > .025 or angle > .22)
                    and error <= .035 and angle <= .26 and actual_attitude[2, 2] >= .94):
                witness["return_loaded_before_correction"] = {
                    "center_error_m": error, "angle_error_rad": angle,
                }
                save()
                use_measured_grasp()
                outward = actual[:2] - center[:2]
                outward /= max(np.linalg.norm(outward), 1e-9)
                current = arm.robot.get_joint_positions()[arm.arm]
                correction_error = None
                # The round bowl can settle with a different yaw while its rim
                # stays level. Keep the measured yaw when that shortens the move.
                yaw_now = np.arctan2(actual_attitude[1, 0], actual_attitude[0, 0])
                level = Rotation.from_euler('z', yaw_now).as_matrix()
                orientations = (level, bowl_attitude) if angle > .06 else (bowl_attitude, level)
                for orientation, shift in product(orientations, (0., .007, .012)):
                    alignment_center = center + np.r_[shift * outward, 0.]
                    try:
                        correction = route("return_align", alignment_center, orientation,
                                           current, carried)
                    except RuntimeError as exc:
                        if any(term in str(exc).lower() for term in
                               ("cuda error", "out of memory", "illegal memory", "device-side")):
                            raise
                        correction_error = exc
                    else:
                        witness["return_alignment_offset_m"] = shift
                        witness["return_alignment_yaw_rad"] = float(np.arctan2(orientation[1, 0], orientation[0, 0]))
                        break
                else:
                    raise RuntimeError("return_align: no reachable source-bowl correction") from correction_error
                follow(arm, correction, "return_align", grip_value, .25, .20)
                actual, actual_attitude = pose("bottle")
                error = float(np.linalg.norm(actual - center))
                angle = float(Rotation.from_matrix(actual_attitude @ orientation.T).magnitude())
                use_measured_grasp()
            witness[phase] = {"center_error_m": error, "angle_error_rad": angle,
                              "source_up_dot": float(actual_attitude[2, 2]),
                              "source_center_world_m": actual.tolist(),
                              "source_rotation_world": actual_attitude.tolist(),
                              "particles": counts()}
            save()
            if error > .025 or angle > .22:
                raise RuntimeError(f"{phase}: source slipped {error:.3f} m / {angle:.3f} rad")
        return path

    if direction_deg is None:
        delta = target - source
        direction_deg = np.rad2deg(np.arctan2(delta[1], delta[0]))
    witness["route_search"] = []
    start = arm.robot.get_joint_positions()[arm.arm]
    toward_arm = arm.kine.base[:2, 3] - target[:2]
    toward_arm /= max(np.linalg.norm(toward_arm), 1e-9)
    lateral_to_arm = np.r_[-toward_arm[1], toward_arm[0]]
    if near_side:
        direction_deg = np.rad2deg(np.arctan2(-toward_arm[1], -toward_arm[0]))
    route_options = (
            (0, 0, .096, 0), (0, 0, .087, 0), (0, 0, .106, 0),
            (20, 15, .096, 0), (-20, -15, .096, 0),
            (0, 30, .096, 0), (0, -30, .096, 0),
            (0, 0, .096, .018), (0, 20, .096, .025),
            (0, -20, .096, .025), (20, 0, .087, .025), (-20, 0, .087, .025))
    if near_side:
        route_options = ((0, 0, .080, .025), (25, 0, .080, .025),
                         (-25, 0, .080, .025), (0, 0, .089, .020),
                         (0, 0, .103, .014), (35, 0, .103, .014),
                         (-35, 0, .103, .014), (65, 20, .104, .020),
                         (-65, -20, .104, .020)) + route_options
    if check_clearance:
        route_options = ((0, 0, .114, 0), (0, 0, .125, 0),
                         (0, 25, .114, 0), (0, -25, .114, 0),
                         (20, 0, .114, .018), (-20, 0, .114, .018)) + route_options
    angles = ((0, 20, 40, min(65, final_tilt - 10), final_tilt) if handleless
              else (0, 35, min(65, final_tilt - 10), final_tilt))
    if upright_transport and track_grasp:
        angles = (0, 10, 20, 30, 40, min(65, final_tilt - 10), final_tilt)

    def candidate(dyaw, dazimuth, height, inset, approach=0.):
        azimuth = np.deg2rad(direction_deg + dazimuth)
        direction = np.array([np.cos(azimuth), np.sin(azimuth), 0.])
        axis = np.cross([0., 0., 1.], direction)
        initial_attitude = source_rotation
        if upright_transport:
            heading = np.arctan2(source_rotation[1, 0], source_rotation[0, 0])
            initial_attitude = Rotation.from_euler('z', heading).as_matrix()
        upright = Rotation.from_euler("z", yaw + dyaw, degrees=True).as_matrix() @ initial_attitude
        lip = upright.T @ (.071 * direction + [0., 0., .025])
        pour_point = target + np.r_[inset * toward_arm + (pour_lateral_mm / 1000) * lateral_to_arm,
                                    height]
        attempt = dict(yaw_deg=yaw + dyaw, direction_deg=direction_deg + dazimuth,
                       height_m=height, aim_inset_mm=float(inset * 1000), aim_world_m=pour_point.tolist(),
                       approach_offset_m=approach, lateral_mm=pour_lateral_mm)
        poses = []
        for angle in angles:
            phase = "transport" if angle == 0 else f"tilt_{angle}"
            attitude = Rotation.from_rotvec(np.deg2rad(angle) * axis).as_matrix() @ upright
            # Start turning while approaching the lip to keep the upright wrist
            # inside its reach. The final stages keep the stream aim fixed.
            retreat = approach * max(0., 1. - angle / 60.)
            poses.append((phase, pour_point + np.r_[retreat * toward_arm, 0.]
                          - attitude @ lip, attitude))
        return attempt, poses

    def plan_candidate(option):
        attempt, poses = candidate(*option)
        witness['route_search'].append(attempt)
        paths = []
        q = start
        try:
            for phase, center, attitude in poses:
                path = route(phase, center, attitude, q, 'bottle')
                paths.append((phase, center, attitude, path))
                q = path[-1]
        except RuntimeError as exc:
            if any(word in str(exc).lower() for word in
                   ('cuda error', 'out of memory', 'illegal memory', 'device-side')):
                raise
            attempt['rejection'] = str(exc)
            save()
            return None
        attempt['planned'] = True
        save()
        return attempt, paths

    preferred = None
    selection = None
    if preferred_pour is not None:
        preferred_yaw, preferred_direction, height_mm, inset_mm, approach_mm = preferred_pour
        preferred = (preferred_yaw - yaw, preferred_direction - direction_deg,
                     height_mm / 1000, inset_mm / 1000, approach_mm / 1000)
        selection = plan_candidate(preferred)

    if screen_ik and selection is None:
        screened = []
        failures = {}
        witness["ik_screen_failures"] = failures
        insets = (.045, .055) if rim_aim else (.025,)
        if aim_inset_mm is not None:
            insets = (aim_inset_mm / 1000,)
        heights = (.078, .093, .108) if handleless else (.088, .107)
        approach_offsets = (0., .075) if handleless else (0.,)
        yaws = (0, -60, 60, -120, 120, 180)
        azimuths = (0, -45, 45, -90, 90, 180)
        if handleless:
            yaws += (-30,30,-90,90,-150,150)
            azimuths += (135,-135,-22.5,22.5,-67.5,67.5)
        def screen(aim_insets):
            grid = product(yaws, azimuths, heights, aim_insets, approach_offsets)
            for option in grid:
                attempt, poses = candidate(*option)
                q = start
                travel = 0.
                try:
                    for phase, center, attitude in poses:
                        tcp, rotation = goal(center, attitude)
                        position = tcp - rotation @ TCP
                        if handleless:
                            from pour_reach import branches
                            roots = branches(arm.kine, position, rotation, q)
                            next_q = next((v for v in roots if np.max(np.abs(v-q)) <= 3.), None)
                            if next_q is None:
                                raise RuntimeError("X5 wrist cannot reach this pose continuously")
                            result = arm.kine.fk(next_q)
                            if (np.linalg.norm(result[:3,3]-position) > .0005 or
                                    np.linalg.norm(result[:3,:3]-rotation) > .001):
                                raise RuntimeError("X5 prefilter residual too high")
                        else:
                            next_q = arm.kine.solve(position, rotation, q, max_joint_step=3.)
                        travel += float(np.linalg.norm(next_q - q))
                        q = next_q
                except RuntimeError as exc:
                    failure = failures.setdefault(phase, {"count": 0, "first_error": str(exc)})
                    failure["count"] += 1
                    continue
                if handleless and clear_after_pour:
                    # Leave room to raise the tilted bowl clear of the receiver.
                    if not branches(arm.kine, position+[0.,0.,.035], rotation, q):
                        continue
                # Prefer having room above the target and approaching from its near side.
                clearance_penalty = 0.
                if handleless:
                    if option[0] not in (0,-60,60,-120,120,180) or option[1] not in (0,-45,45,-90,90,180):
                        travel += 1.
                    clearance_penalty = (3. if attempt["height_m"] < .085 else 0.)
                    # Avoid aiming the liquid stream away from the center of the target.
                    clearance_penalty += 4. * (1. - np.cos(np.deg2rad(option[1]))) if option[3] > 0 else 4. * (1. + np.cos(np.deg2rad(option[1])))
                    if attempt["approach_offset_m"] == 0.:
                        clearance_penalty += 2.
                    if upright_transport and track_grasp:
                        # A rim pinch has limited resistance to torque around
                        # the finger-closing axis. Rank candidate tilt planes
                        # by that torque before trying their native plans.
                        arm_lever = offset - TCP
                        torque = max(abs(np.cross(arm_lever, -(attitude @ relative_attitude.T)[2])[1])
                                     for _, _, attitude in poses)
                        clearance_penalty += 140. * torque
                screened.append((travel + clearance_penalty, option))

        screen(insets)
        witness["ik_screen_primary_count"] = len(screened)
        if handleless and (len(screened) <= route_skip or retry_aim_insets):
            # Keep the same human layout and grasp when the selected lip aim
            # leaves too few poses for cuRobo. Try nearby reachable aim points.
            fallback = tuple(v for v in (.025, -.025, .015, -.015, .035, -.035)
                             if v not in insets)
            screen(fallback)
        witness["ik_screen_candidate_count"] = len(screened)
        ordered = sorted(screened)
        start_rank = min(route_skip, max(0, len(ordered) - 1))
        ranking = ordered[start_rank:]
        if handleless:
            # Avoid spending every planning attempt on height variants of one wrist branch.
            distinct = {}
            for _, option in ranking:
                distinct.setdefault(option[:2],option)
            route_options = tuple(dict.fromkeys([o for _,o in ranking[:4]]+list(distinct.values())+
                                                [o for _,o in ranking]))[:18]
        else:
            route_options = tuple(o for _,o in ranking[:12])
        save()
    if selection is None:
        for option in route_options:
            if option != preferred:
                selection = plan_candidate(option)
                if selection is not None:
                    break
    if selection is None:
        raise RuntimeError('transport: no complete cuRobo route through the tilt stages')
    attempt, paths = selection
    tilt_grasp_offset = offset.copy()
    tilt_grasp_attitude = relative_attitude.copy()
    executed_paths = []
    for index, (phase, center, attitude, path) in enumerate(paths):
        tilt_speed = .18 if handleless else .22
        use_plan = index == 0
        if index and 'transport_yaw_correction_rad' in witness:
            attitude = attitude @ transport_yaw_correction
        if handleless and track_grasp and index:
            use_measured_grasp()
            drift = float(np.linalg.norm(offset - tilt_grasp_offset))
            turn = float(Rotation.from_matrix(relative_attitude @ tilt_grasp_attitude.T).magnitude())
            witness.setdefault("pour_grasp_drift", {})[phase] = {
                "translation_m": drift, "angle_rad": turn,
            }
            if drift > .018 or turn > .22:
                save()
                raise RuntimeError(f"{phase}: measured grasp drift {drift:.3f} m / {turn:.3f} rad")
        elif handleless and reuse_tilt_plan and index and 'transport_yaw_correction_rad' not in witness:
            measured = arm.robot.get_joint_positions()[arm.arm]
            measured_target, _ = pose("cup")
            use_plan = (np.max(np.abs(measured - path[0])) <= .006
                        and np.linalg.norm(measured_target - target) <= .001)
            if use_plan and check_tilt_clearance:
                try:
                    clearance_check(path, phase, offset, relative_attitude)
                except RuntimeError:
                    use_plan = False
            witness.setdefault("reused_tilt_plans", {})[phase] = bool(use_plan)
        executed_paths.append(move(phase, center, attitude, .65 if index == 0 else .30,
                                   .28 if index == 0 else tilt_speed, planned=path if use_plan else None))
        if index == 0 and ('transport_yaw_correction_rad' in witness
                           or (segment_transport and track_grasp)):
            # Use the verified end of the loaded move as the grasp reference
            # for tilting, after any small seating motion during transport.
            use_measured_grasp()
            tilt_grasp_offset = offset.copy()
            tilt_grasp_attitude = relative_attitude.copy()
        if (handleless and phase == "transport"
                and sum(witness[phase]["particles"].values()) < .85 * initial_count):
            raise RuntimeError(f"Source lost liquid during transport: {witness[phase]['particles']}")
    drain_seconds = (2.5 if handleless else .45) if final_tilt == 95 else (2.5 if handleless else 1.1)
    for _ in range(round(drain_seconds / episode.physics_dt)):
        step()
    witness["after_pour"] = counts(measure_target_edge=handleless)
    witness["completion_ratio"] = witness["after_pour"]["cup"] / initial_count
    save()
    if (handleless and finish_draining and final_tilt < 95
            and .86 <= witness["completion_ratio"] < .90
            and sum(witness["after_pour"].values()) >= .90 * initial_count):
        # A few particles can remain in the source after the initial hold.
        # Keep the same contact transform and lip aim for a short steeper pour.
        _, center, attitude, _ = paths[-1]
        attitude = attitude @ transport_yaw_correction
        azimuth = np.deg2rad(attempt["direction_deg"])
        direction = np.array([np.cos(azimuth), np.sin(azimuth), 0.])
        axis = np.cross([0., 0., 1.], direction)
        pivot = np.asarray(attempt["aim_world_m"])
        witness["before_finish_draining"] = witness["after_pour"]
        drain_poses = ((min(90, final_tilt + 5), 4), (min(95, final_tilt + 10), 6), (100, 5))
        for tilt, waits in drain_poses:
            rotation = Rotation.from_rotvec(np.deg2rad(tilt - final_tilt) * axis).as_matrix()
            move(f"tilt_finish_{tilt}", pivot + rotation @ (center - pivot),
                 rotation @ attitude, .24, .18)
            for _ in range(waits):
                for _ in range(round(.20 / episode.physics_dt)):
                    step()
                remaining = counts()
                if remaining["cup"] >= .90 * initial_count:
                    break
            if (remaining["cup"] >= .90 * initial_count
                    or sum(remaining.values()) < .90 * initial_count):
                break
        witness["after_pour"] = counts(measure_target_edge=True)
        witness["completion_ratio"] = witness["after_pour"]["cup"] / initial_count
        save()
    if handleless and witness["completion_ratio"] < .90:
        raise RuntimeError(f"Target retained {witness['completion_ratio']:.1%} of the liquid after draining")
    _, upright_center, upright_attitude, transport_path = paths[0]
    upright_attitude = upright_attitude @ transport_yaw_correction
    if segment_transport:
        transport_path = executed_paths[0]
    if handleless and reverse_pour_exit:
        # Try the already reached bowl poses in reverse, with new collision
        # checks using the current grasp and the now-filled target.
        use_measured_grasp()
        witness["reverse_pour_exit"] = True
        exit_poses = list(reversed(paths[:-1]))
        reverse_paths = [None] * len(exit_poses)
        if fast_tilt_exit and 'before_finish_draining' not in witness:
            check = clearance_check or bowl_clearance(episode, arm, pose)
            q = arm.robot.get_joint_positions()[arm.arm]
            try:
                checked = []
                for forward in reversed(executed_paths[1:]):
                    path = forward[::-1]
                    if np.max(np.abs(q - path[0])) > .006:
                        join = plan(arm, q, None, None, "return_join", "bottle", joint_goal=path[0])
                        path = np.concatenate((join, path[1:]), axis=0)
                    check(path, "tilt_exit", offset, relative_attitude)
                    checked.append(path)
                    q = path[-1]
            except RuntimeError as error:
                if any(term in str(error).lower() for term in
                       ("cuda error", "out of memory", "illegal memory", "device-side")):
                    raise
                witness["reverse_tilt_joint_rejection"] = str(error)
            else:
                reverse_paths = checked
                witness["reverse_tilt_joint_paths"] = True
        for (phase, center, attitude, _), path in zip(exit_poses, reverse_paths):
            name = 'upright' if phase == 'transport' else phase.replace('tilt_', 'tilt_exit_', 1)
            attitude = attitude @ transport_yaw_correction
            if path is not None:
                terminal = arm.kine.fk(path[-1])
                center = terminal[:3, 3] + terminal[:3, :3] @ offset
                attitude = terminal[:3, :3] @ relative_attitude
            elif fast_tilt_exit:
                # Retry the already measured wrist branch when opposite
                # orientation planning cannot connect the next exit pose.
                forward_index = next(i for i, stage in enumerate(paths) if stage[0] == phase)
                original_joint = executed_paths[forward_index][-1]
                q = arm.robot.get_joint_positions()[arm.arm]
                try:
                    alternative = plan(arm, q, None, None, name, "bottle", joint_goal=original_joint)
                    (clearance_check or bowl_clearance(episode, arm, pose))(
                        alternative, name, offset, relative_attitude)
                except RuntimeError as error:
                    if any(term in str(error).lower() for term in
                           ("cuda error", "out of memory", "illegal memory", "device-side")):
                        raise
                else:
                    terminal = arm.kine.fk(alternative[-1])
                    center = terminal[:3, 3] + terminal[:3, :3] @ offset
                    attitude = terminal[:3, :3] @ relative_attitude
                    path = alternative
            move(name, center, attitude, .22, .21, planned=path)
    elif clear_after_pour or retreat_before_upright:
        tilted_center, tilted_attitude = pose("bottle")
        heights = (.035, .025, .018) if handleless else (.035,)
        q = arm.robot.get_joint_positions()[arm.arm]
        for height in heights:
            lift = np.array([0., 0., height])
            try:
                clearance_path = route("clear_after_pour", tilted_center + lift,
                                       tilted_attitude, q, "bottle")
                break
            except RuntimeError as exc:
                if height == heights[-1] or any(word in str(exc).lower() for word in
                        ("cuda error", "out of memory", "illegal memory", "device-side")):
                    raise
        witness["clear_after_pour_height_m"] = height
        move("clear_after_pour", tilted_center + lift, tilted_attitude, .30, .20,
             planned=clearance_path)
        upright_center = upright_center + lift
        upright_path = None
        if handleless and not retreat_before_upright:
            try:
                upright_path = route("upright", upright_center, upright_attitude,
                                     arm.robot.get_joint_positions()[arm.arm], "bottle")
            except RuntimeError as exc:
                if any(word in str(exc).lower() for word in
                       ("cuda error", "out of memory", "illegal memory", "device-side")):
                    raise
                witness["upright_direct_rejection"] = str(exc)
                retreat_before_upright = True
        if retreat_before_upright:
            q = arm.robot.get_joint_positions()[arm.arm]
            lateral = np.r_[-toward_arm[1], toward_arm[0], 0.]
            retreat_error = None
            for distance, side in ((.065, 0.), (.095, 0.), (.045, 0.), (.065, .035), (.065, -.035)):
                upright_center = tilted_center + lift + np.r_[distance * toward_arm, 0.] + side * lateral
                try:
                    retreat_path = route("retreat_after_pour", upright_center, tilted_attitude, q, "bottle")
                    upright_path = route("upright", upright_center, upright_attitude,
                                         retreat_path[-1], "bottle")
                    break
                except RuntimeError as exc:
                    if any(word in str(exc).lower() for word in
                           ("cuda error", "out of memory", "illegal memory", "device-side")):
                        raise
                    retreat_error = exc
            else:
                raise RuntimeError("retreat_after_pour: no reachable retreat and upright pair") from retreat_error
            witness["upright_retreat_m"] = [distance, side]
            move("retreat_after_pour", upright_center, tilted_attitude, .35, .22, planned=retreat_path)
            upright_path = None
        move("upright", upright_center, upright_attitude, .45, .25, planned=upright_path)
    else:
        move("upright", upright_center, upright_attitude, .45, .25)
    return_path = None
    if handleless and retrace_transport:
        # A pose goal can select a different wrist branch at the same TCP.
        # Join the checked transport path at its exact joint endpoint.
        use_measured_grasp()
        q = arm.robot.get_joint_positions()[arm.arm]
        try:
            connect = plan(arm, q, None, None, "return_join", "bottle",
                           joint_goal=transport_path[-1])
            retraced = np.concatenate((connect, transport_path[-2::-1]), axis=0)
            check = clearance_check or bowl_clearance(episode, arm, pose)
            check(retraced, "return_join", offset, relative_attitude)
            if min(arm.kine.fk(knot)[2, :3] @ relative_attitude[:, 2]
                   for knot in retraced) < np.cos(np.deg2rad(22.)):
                raise RuntimeError("return_join: nominal route tips the source bowl")
        except RuntimeError as exc:
            if any(word in str(exc).lower() for word in
                   ("cuda error", "out of memory", "illegal memory", "device-side")):
                raise
            witness["return_join_rejection"] = str(exc)
        else:
            return_path = retraced
            witness["reverse_transport_recovery"] = True
    if handleless:
        use_measured_grasp()
    return_center = source_rest + [0., 0., .06]
    return_rotation = source_rotation
    if handleless and return_path is None:
        q = arm.robot.get_joint_positions()[arm.arm]
        try:
            return_path = route("return_loaded", return_center, return_rotation, q, "bottle")
        except RuntimeError as exc:
            if "no route at the tested heights" not in str(exc):
                raise
            if recover_placement:
                # The round source bowl can return upright on a different yaw
                # when the original wrist branch cannot reach its return pose.
                for yaw_delta in (15., -15., 30., -30.):
                    rotation = Rotation.from_euler("z", yaw_delta, degrees=True).as_matrix() @ source_rotation
                    try:
                        return_path = route("return_loaded", return_center, rotation, q, "bottle")
                    except RuntimeError as error:
                        if any(term in str(error).lower() for term in
                               ("cuda error", "out of memory", "illegal memory", "device-side")):
                            raise
                    else:
                        return_rotation = rotation
                        witness["source_return_yaw_delta_deg"] = yaw_delta
                        break
    if handleless and return_path is None:
        entry = arm.kine.fk(transport_path[-1])
        rotation = entry[:3, :3]
        connect = plan(arm, arm.robot.get_joint_positions()[arm.arm],
                       entry[:3, 3] + rotation @ TCP, rotation, "return_join", "bottle")
        if np.max(np.abs(connect[-1] - transport_path[-1])) > .01:
            raise RuntimeError("return_join: wrist branch differs from transport")
        return_path = np.concatenate((connect, transport_path[-2::-1]), axis=0)
        witness["reverse_transport_recovery"] = True
    move("return_loaded", return_center, return_rotation, .60,
         .22 if handleless else .28, planned=return_path)
    placement_center = source_rest + [0., 0., .003]
    placement_rotation = source_rotation
    if handleless and recover_placement:
        q = arm.robot.get_joint_positions()[arm.arm]
        toward_base = arm.kine.base[:2, 3] - source_rest[:2]
        toward_base /= max(np.linalg.norm(toward_base), 1e-9)
        place_error = None
        for placement_offset, yaw_delta, lift in (
                (0., 0., .003), (0., 12., .006), (0., -12., .006),
                (.008, 0., .006), (.014, 0., .008), (.008, 20., .008), (.008, -20., .008),
                (0., witness.get("source_return_yaw_delta_deg", 0.), .006)):
            placement_center = source_rest + np.r_[placement_offset * toward_base, lift]
            placement_rotation = (Rotation.from_euler("z", yaw_delta, degrees=True).as_matrix()
                                  @ source_rotation)
            try:
                placement_path = route("place", placement_center, placement_rotation, q, "bottle")
            except RuntimeError as error:
                if any(term in str(error).lower() for term in
                       ("cuda error", "out of memory", "illegal memory", "device-side")):
                    raise
                place_error = error
                if placement_offset == 0. and yaw_delta == 0.:
                    use_measured_grasp()
            else:
                witness["placement_offset_m"] = placement_offset
                witness["placement_yaw_delta_deg"] = yaw_delta
                move("place", placement_center, placement_rotation, .35, .15, planned=placement_path)
                break
        else:
            raise RuntimeError("place: no reachable source-bowl placement") from place_error
    else:
        move("place", placement_center, placement_rotation, .35, .15)
    q = arm.robot.get_joint_positions()[arm.arm]
    arm.phase = "release"
    arm.target = None
    arm.command(q, OPEN)
    for _ in range(round(.12 / episode.physics_dt)):
        step()
    home_path = None
    if handleless and direct_home_after_release:
        q = arm.robot.get_joint_positions()[arm.arm]
        try:
            home_path = episode.curobo_backend.plan_joints(arm.index, q, home, "return_home")
        except RuntimeError as exc:
            if any(word in str(exc).lower() for word in
                   ("cuda error", "out of memory", "illegal memory", "device-side")):
                raise
            witness["direct_home_rejection"] = str(exc)
        else:
            witness["withdraw_direct_home"] = True
    if handleless and home_path is None:
        # The fixed-height pose can exceed the X5 workspace on bowls near
        # the edge of reach. Validate a shorter vertical exit before homing.
        q = arm.robot.get_joint_positions()[arm.arm]
        tool_position, tool_rotation = arm.pose()
        tcp = tool_position + tool_rotation @ TCP
        outward = -tool_rotation[:, 0]
        withdraw_error = None
        for height, retreat in ((.08, 0.), (.06, 0.), (.04, 0.), (.028, 0.),
                                (.022, .025), (.025, .045), (.035, .06)):
            try:
                if retreat:
                    exit_tcp = tcp + [0., 0., height] + retreat * outward
                    exit_path = plan(arm, q, exit_tcp, tool_rotation, "withdraw")
                else:
                    exit_path = route("withdraw", placement_center + [0., 0., height - .003],
                                      placement_rotation, q, None)
            except RuntimeError as exc:
                if any(word in str(exc).lower() for word in
                       ("cuda error", "out of memory", "illegal memory", "device-side")):
                    raise
                withdraw_error = exc
            else:
                witness["withdraw_height_m"] = height
                witness["withdraw_retreat_m"] = retreat
                save()
                follow(arm, exit_path, "withdraw", OPEN, .35, .26)
                break
        else:
            recovered = recover_placement and withdraw_from_contact(tcp, tool_rotation, q)
            if recovered:
                q = arm.robot.get_joint_positions()[arm.arm]
            if direct_home_after_release and not recovered:
                save()
                raise RuntimeError("withdraw: no reachable clearance waypoint or home path") from withdraw_error
            try:
                # The empty gripper can sometimes leave the workspace on a
                # safe joint path even when every fixed exit pose is unreachable.
                home_path = episode.curobo_backend.plan_joints(arm.index, q, home, "return_home")
            except RuntimeError as exc:
                if any(word in str(exc).lower() for word in
                       ("cuda error", "out of memory", "illegal memory", "device-side")):
                    raise
                witness["withdraw_pose_rejection"] = str(withdraw_error)
                save()
                raise RuntimeError("withdraw: no reachable clearance waypoint or home path") from exc
            witness["withdraw_direct_home"] = True
    elif not handleless:
        move("withdraw", source_rest + [0., 0., .08], source_rotation, .35, .26,
             grip_value=OPEN, carried=None)
    if home_path is None:
        q = arm.robot.get_joint_positions()[arm.arm]
        home_path = episode.curobo_backend.plan_joints(arm.index, q, home, "return_home")
    follow(arm, home_path, "return_home", OPEN, .35, .32)
    witness["final"] = counts()
    witness["completion_ratio"] = witness["final"]["cup"] / initial_count
    witness["passed"] = witness["completion_ratio"] >= .90
    if handleless:
        returned, returned_rotation = pose("bottle")
        witness["source_return_error_m"] = float(np.linalg.norm(returned - source_rest))
        witness["source_return_up_dot"] = float(returned_rotation[2, 2])
        witness["home_error_rad"] = max(
            float(np.linalg.norm(each.robot.get_joint_positions()[each.arm] - initial, ord=np.inf))
            for each, initial in zip(episode.arms, episode.homes))
        if (witness["source_return_error_m"] > .04 or witness["source_return_up_dot"] < .94
                or witness["home_error_rad"] > .08):
            witness["passed"] = False
            save()
            raise RuntimeError("Source bowl or robot did not settle at the return position")
    save()
    if not witness["passed"]:
        raise RuntimeError(f"Target retained {witness['completion_ratio']:.1%} of the liquid")
