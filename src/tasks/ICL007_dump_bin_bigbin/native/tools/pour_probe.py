"""Measure particle transfer under native motor control."""
import json
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from task_packages.ICL062_stack_bowls.tools.expert.policy import (
    OPEN, TCP, separated_convex_vertices,
)


def bowl_clearance(episode, arm, pose, offset, attitude):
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

    def check(path):
        target, target_rotation = pose('cup')
        obstacle = target_vertices @ target_rotation.T + target
        for q in path:
            tool = arm.kine.fk(q)
            center = tool[:3, 3] + tool[:3, :3] @ offset
            rotation = tool[:3, :3] @ attitude
            payload = source_vertices @ rotation.T + center
            axes = np.vstack((center - target, np.eye(3), rotation.T, target_rotation.T))
            if not separated_convex_vertices(payload, obstacle, axes, margin=.001):
                raise RuntimeError('transport: source hull may intersect target bowl')

    return check


def transfer(episode, arm, source_rest, source, source_rotation, grip, pose, plan, follow, step,
             *, yaw=0., direction_deg=None, check_clearance=False, near_side=False,
             screen_ik=False, clear_after_pour=False, route_skip=0, rim_aim=False,
             retreat_before_upright=False, final_tilt=95, aim_inset_mm=None):
    output = episode.args.output_dir
    env = episode.native_env
    fluid, = env.scene_manager.get_objects(env_ids=[0], object_type="fluid").values()
    from pxr import Usd, UsdGeom

    matrix = np.asarray(UsdGeom.Xformable(fluid.point_instancer.GetPrim())
                        .ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
    initial_count = len(fluid.init_particle_positions)

    def counts():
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
        return result

    tool, rotation = arm.pose()
    offset = rotation.T @ (source - tool)
    relative_attitude = rotation.T @ source_rotation
    clearance_check = (bowl_clearance(episode, arm, pose, offset, relative_attitude)
                       if check_clearance else None)
    target, _ = pose("cup")
    home = episode.homes[arm.index]
    witness = {"initial": counts(), "particle_count": initial_count,
               "target_opening_diameter_m": .148}

    def save():
        (output / "pour_probe.json").write_text(json.dumps(witness, indent=2) + "\n")

    save()
    if witness["initial"]["bottle"] < .90 * initial_count:
        raise RuntimeError(f"Source lost liquid during lift: {witness['initial']}")

    def goal(center, bowl_attitude):
        attitude = bowl_attitude @ relative_attitude.T
        tcp = center - attitude @ offset + attitude @ TCP
        return tcp, attitude

    def route(phase, center, bowl_attitude, q, carried):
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
                        lowest_up = min(float(arm.kine.fk(knot)[2, :3] @ bowl_up)
                                        for knot in path)
                        if lowest_up < np.cos(np.deg2rad(22.)):
                            raise RuntimeError("transport: nominal route tips the loaded bowl")
                        if clearance_check is not None:
                            clearance_check(path)
                except RuntimeError as exc:
                    if any(s in str(exc).lower() for s in ("cuda error", "out of memory", "illegal memory")):
                        raise
                    error = exc
                else:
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
        return path

    def move(phase, center, bowl_attitude, minimum, speed, grip_value=grip, carried="bottle",
             planned=None):
        q = arm.robot.get_joint_positions()[arm.arm]
        path = planned if planned is not None else route(phase, center, bowl_attitude, q, carried)
        follow(arm, path, phase, grip_value, minimum, speed)
        if carried:
            actual, actual_attitude = pose("bottle")
            error = float(np.linalg.norm(actual - center))
            angle = float(Rotation.from_matrix(actual_attitude @ bowl_attitude.T).magnitude())
            witness[phase] = {"center_error_m": error, "angle_error_rad": angle,
                              "particles": counts()}
            save()
            if error > .025 or angle > .22:
                raise RuntimeError(f"{phase}: source slipped {error:.3f} m / {angle:.3f} rad")

    if direction_deg is None:
        delta = target - source
        direction_deg = np.rad2deg(np.arctan2(delta[1], delta[0]))
    witness["route_search"] = []
    start = arm.robot.get_joint_positions()[arm.arm]
    toward_arm = arm.kine.base[:2, 3] - target[:2]
    toward_arm /= max(np.linalg.norm(toward_arm), 1e-9)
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
    angles = (0, 35, min(65, final_tilt - 10), final_tilt)

    def candidate(dyaw, dazimuth, height, inset):
        azimuth = np.deg2rad(direction_deg + dazimuth)
        direction = np.array([np.cos(azimuth), np.sin(azimuth), 0.])
        axis = np.cross([0., 0., 1.], direction)
        upright = Rotation.from_euler("z", yaw + dyaw, degrees=True).as_matrix() @ source_rotation
        lip = upright.T @ (.071 * direction + [0., 0., .025])
        pour_point = target + np.r_[inset * toward_arm, height]
        attempt = dict(yaw_deg=yaw + dyaw, direction_deg=direction_deg + dazimuth,
                       height_m=height, aim_world_m=pour_point.tolist())
        poses = []
        for angle in angles:
            phase = "transport" if angle == 0 else f"tilt_{angle}"
            attitude = Rotation.from_rotvec(np.deg2rad(angle) * axis).as_matrix() @ upright
            poses.append((phase, pour_point - attitude @ lip, attitude))
        return attempt, poses

    if screen_ik:
        screened = []
        insets = (.045, .055) if rim_aim else (.025,)
        if aim_inset_mm is not None:
            insets = (aim_inset_mm / 1000,)
        grid = product((0, -60, 60, -120, 120, 180),
                       (0, -45, 45, -90, 90, 180), (.088, .107), insets)
        for option in grid:
            attempt, poses = candidate(*option)
            q = start
            travel = 0.
            try:
                for _, center, attitude in poses:
                    tcp, rotation = goal(center, attitude)
                    next_q = arm.kine.solve(tcp - rotation @ TCP, rotation, q, max_joint_step=3.)
                    travel += float(np.linalg.norm(next_q - q))
                    q = next_q
            except RuntimeError:
                continue
            screened.append((travel, option))
        witness["ik_screen_candidate_count"] = len(screened)
        route_options = tuple(option for _, option in sorted(screened)[route_skip:route_skip + 12])
        save()

    for option in route_options:
        attempt, poses = candidate(*option)
        witness["route_search"].append(attempt)
        paths = []
        q = start
        try:
            for phase, center, attitude in poses:
                path = route(phase, center, attitude, q, "bottle")
                paths.append((phase, center, attitude, path))
                q = path[-1]
        except RuntimeError as exc:
            if any(word in str(exc).lower() for word in
                   ("cuda error", "out of memory", "illegal memory", "device-side")):
                raise
            attempt["rejection"] = str(exc)
            save()
        else:
            attempt["planned"] = True
            save()
            break
    else:
        raise RuntimeError("transport: no complete cuRobo route through the tilt stages")
    for index, (phase, center, attitude, path) in enumerate(paths):
        move(phase, center, attitude, .65 if index == 0 else .30, .28 if index == 0 else .22,
             planned=path if index == 0 else None)
    drain_seconds = .45 if final_tilt == 95 else 1.1
    for _ in range(round(drain_seconds / episode.physics_dt)):
        step()
    witness["after_pour"] = counts()
    witness["completion_ratio"] = witness["after_pour"]["cup"] / initial_count
    save()
    _, upright_center, upright_attitude, _ = paths[0]
    if clear_after_pour or retreat_before_upright:
        tilted_center, tilted_attitude = pose("bottle")
        lift = np.array([0., 0., .035])
        move("clear_after_pour", tilted_center + lift, tilted_attitude, .30, .20)
        if retreat_before_upright:
            clear_center = tilted_center + lift + np.r_[.065 * toward_arm, 0.]
            move("retreat_after_pour", clear_center, tilted_attitude, .35, .22)
            move("upright", clear_center, upright_attitude, .45, .25)
        else:
            move("upright", upright_center + lift, upright_attitude, .45, .25)
    else:
        move("upright", upright_center, upright_attitude, .45, .25)
    move("return_loaded", source_rest + [0., 0., .06], source_rotation, .60, .28)
    move("place", source_rest + [0., 0., .003], source_rotation, .35, .15)
    q = arm.robot.get_joint_positions()[arm.arm]
    arm.phase = "release"
    arm.target = None
    arm.command(q, OPEN)
    for _ in range(round(.12 / episode.physics_dt)):
        step()
    move("withdraw", source_rest + [0., 0., .08], source_rotation, .35, .26,
         grip_value=OPEN, carried=None)
    q = arm.robot.get_joint_positions()[arm.arm]
    path = episode.curobo_backend.plan_joints(arm.index, q, home, "return_home")
    follow(arm, path, "return_home", OPEN, .35, .32)
    witness["final"] = counts()
    witness["completion_ratio"] = witness["final"]["cup"] / initial_count
    witness["passed"] = witness["completion_ratio"] >= .90
    save()
    if not witness["passed"]:
        raise RuntimeError(f"Target retained {witness['completion_ratio']:.1%} of the liquid")
