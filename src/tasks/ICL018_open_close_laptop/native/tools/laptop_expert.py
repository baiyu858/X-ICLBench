"""PhysX-driven opening and closing pilot for the official articulated laptop."""
import math

import numpy as np
from scipy.spatial.transform import Rotation

from laptop_replay import CLOSED_DEG, INITIAL_CLOSED_DEG, SETTLE_S
from motion import FREE_SECONDS, RETURN_SECONDS, TrackingError, execute
from shared_runtime.curobo_planning import quaternion
from shared_runtime.native_curobo import NativeCuroboBackend


class HingeRouteError(RuntimeError):
    pass


def laptop_links(episode):
    from pxr import Usd, UsdPhysics

    root = episode.stage.GetPrimAtPath(str(episode.native_objects["laptop"].prim_path))
    if root.HasAPI(UsdPhysics.RigidBodyAPI):
        root = root.GetParent()
    joints = [UsdPhysics.RevoluteJoint(prim) for prim in Usd.PrimRange(root)
              if prim.IsA(UsdPhysics.RevoluteJoint)]
    if len(joints) != 1:
        raise RuntimeError(f"Expected one native laptop hinge beneath {root.GetPath()}, found {len(joints)}")
    joint, = joints
    base, = joint.GetBody0Rel().GetForwardedTargets()
    lid, = joint.GetBody1Rel().GetForwardedTargets()
    return tuple(episode.stage.GetPrimAtPath(path) for path in (base, lid))


class LaptopBackend(NativeCuroboBackend):
    def plan_joints(self, index, current, goal, phase):
        if phase != "hinge":
            return super().plan_joints(index, current, goal, phase)
        self.hinge_joint_plan = True
        try:
            return super().plan_joints(index, current, goal, phase)
        finally:
            self.hinge_joint_plan = False

    def scene(self, index, carried, phase=None):
        from pxr import UsdGeom

        if phase is None and getattr(self, "hinge_joint_plan", False):
            phase = "reverse_close"
        model = super().scene(index, carried, phase)
        for key, item in self.env.result["native_collision_proxies"][str(index)].items():
            if item["object"] == "laptop":
                del model["cuboid"][key]

        arm_base = self.env.arms[index].kine.base
        cache = UsdGeom.BBoxCache(0, ["default", "render", "proxy"])
        for link, prim in zip(("base", "lid"), laptop_links(self.env)):
            if not prim.IsValid():
                raise RuntimeError(f"Missing runtime laptop {link} link")
            box = cache.ComputeLocalBound(prim)
            rotation = np.asarray(box.GetMatrix().ExtractRotationMatrix()).T
            local_range = box.GetRange()
            world = UsdGeom.Xformable(prim.GetParent()).ComputeLocalToWorldTransform(0)
            center = np.asarray(world.Transform(box.GetMatrix().Transform(local_range.GetMidpoint())))
            rotation = np.asarray(world.ExtractRotationMatrix()).T @ rotation
            center = arm_base[:3, :3].T @ (center - arm_base[:3, 3])
            # The wrist trajectory may intentionally contact the moving lid.
            # Keep the base, table and other arm in the planner throughout.
            if link == "lid" and phase in ("pinch", "hinge", "release", "release_escape", "press", "reverse_close"):
                center = np.full(3, 100.)
            scale = np.linalg.norm(np.asarray(world)[:3, :3], axis=1)
            link_scale = np.linalg.norm(np.asarray(box.GetMatrix())[:3, :3], axis=1)
            dimensions = np.asarray(local_range.GetSize()) * scale * link_scale
            if link == "base" and phase == "release_escape":
                # The full visual hull includes keys and rounded shell edges.
                # Allow the initially touching fingertip to leave that margin.
                dimensions = np.maximum(dimensions - [.006, .006, .004], .001)
            if link == "base" and phase == "brace":
                # The loaded fingertip deliberately reaches the upper shell.
                # Keep the base hull below that surface and the other arm in the scene.
                vertical = int(np.argmax(np.abs(rotation[2])))
                reduction = min(.012, dimensions[vertical] * .55)
                dimensions[vertical] -= reduction
                center -= .5 * reduction * (arm_base[:3, :3].T @ np.array([0., 0., 1.]))
            model["cuboid"][link] = {
                "dims": dimensions.tolist(),
                "pose": center.tolist() + quaternion(arm_base[:3, :3].T @ rotation),
            }
        return model


def _articulation_geometry(episode):
    from pxr import UsdGeom

    base_link, lid_link = laptop_links(episode)
    lid = UsdGeom.Xformable(lid_link)
    body = UsdGeom.Xformable(base_link)
    transform = lid.ComputeLocalToWorldTransform(0)
    basis = np.asarray(transform)[:3, :3].T
    scale = np.linalg.norm(basis, axis=0)
    rotation = basis / scale
    pivot = np.asarray(transform.ExtractTranslation())
    base = np.asarray(body.ComputeLocalToWorldTransform(0).ExtractTranslation())
    return pivot, rotation, scale, base


def _hinge_angle(episode):
    value = np.asarray(episode.native_objects["laptop"].get_joint_positions()).ravel()
    if value.size != 1 or not math.isfinite(value[0]):
        raise RuntimeError(f"Unexpected laptop joint state {value.tolist()}")
    return float(value[0])


def run(episode):
    backend = LaptopBackend(episode)
    pivot, lid, scale, base = _articulation_geometry(episode)
    initial = _hinge_angle(episode)
    if abs(math.degrees(initial)) > INITIAL_CLOSED_DEG:
        raise RuntimeError(f"Initial lid not closed: {math.degrees(initial):.1f} deg")
    # The pad front is 0.15757 m from link6. Target slightly inside
    # the visual edge so that the pad actually overlaps the lid.
    arms = sorted(episode.arms, key=lambda candidate: abs(candidate.kine.base[0, 3] - pivot[0]))

    if episode.args.arm is not None:
        arms = [episode.arms[episode.args.arm]]

    def goal(angle, backoff, roll, pitch, lateral, *, geometry=None, contact_edge=None):
        pivot_at_contact, lid_at_contact, measured_angle = geometry or (pivot, lid, initial)
        frame = lid_at_contact @ Rotation.from_rotvec([angle - measured_angle, 0., 0.]).as_matrix()
        contact_edge = contact_edge or episode.args.contact_edge
        wrist_y = frame[:, 1]
        if contact_edge == "front":
            wrist_x = -frame[:, 2]
            point = [lateral, .0034 if episode.args.edge_calibrated else .009, .117]
        else:
            # The free corner of the lid offers more space above the keyboard.
            left = contact_edge == "left"
            wrist_x = frame[:, 0] if left else -frame[:, 0]
            point = [-.016 if left else .153, .0038, lateral]
            if episode.args.edge_calibrated:
                point[0] += .004 if left else -.004
                point[1] -= .007
        wrist_rot = np.column_stack((wrist_x, wrist_y, np.cross(wrist_x, wrist_y)))
        wrist_rot = wrist_rot @ Rotation.from_euler("xz", [roll, pitch], degrees=True).as_matrix()
        edge = pivot_at_contact + frame @ (scale * (.32 / .17933) * np.array(point))
        return edge - wrist_rot[:, 0] * (.151 + backoff), wrist_rot

    # Evaluate approach and pinch from measured/planned joints before moving.
    chosen = None
    opening_grip = episode.args.opening_grip_mm / 1000.
    pinch_backoff = episode.args.grasp_backoff_mm / 1000.
    stations = (.067, .035, .105) if episode.args.contact_edge == "front" else (.109, .101, .092)
    if episode.args.edge_station is not None:
        stations = (episode.args.edge_station,)
    rolls = (180, 0) if episode.args.contact_edge == "left" and episode.args.edge_calibrated else (0, 180)
    params = [(roll, pitch, station) for pitch in (0, -12, 12, -25, 25, -40, 40)
              for roll in rolls for station in stations]
    if episode.args.edge_calibrated and episode.args.contact_edge in ("left", "right"):
        established = (rolls[0], -25, stations[0])
        params.remove(established)
        params.insert(0, established)
    for candidate in arms:
        origin = candidate.robot.get_joint_positions()[candidate.arm].copy()
        ranked_params = params
        if episode.args.grasp_roll_pitch is not None:
            ranked_params = [(*episode.args.grasp_roll_pitch, episode.args.edge_station)]
        elif episode.args.search_grasp_yaw:
            # Prefer a wrist whose approach direction points from its base
            # toward the laptop, with enough angle to enter at the side edge.
            base_position = candidate.kine.base[:2, 3]
            approach_direction = pivot[:2] - base_position
            approach_direction /= max(np.linalg.norm(approach_direction), 1e-12)
            additional = [(roll, pitch, station) for pitch in (-55, 55, -67, 67)
                          for roll in rolls for station in stations]
            ranked_params = sorted(
                [*params, *additional],
                key=lambda entry: -float(goal(initial, .035, *entry)[1][:2, 0] @ approach_direction),
            )
        for parameters in ranked_params:
            try:
                target, rotation = goal(initial, .035, *parameters)
                approach = backend.plan_pose(candidate.index, origin, target, rotation, "approach")
                if np.max(np.abs(approach - origin)) > 3.25:
                    continue
                target, rotation = goal(initial, pinch_backoff, *parameters)
                pinch = backend.plan_pose(candidate.index, approach[-1], target, rotation, "pinch")
                if np.max(np.abs(pinch - approach[-1])) > .85:
                    continue
                if episode.args.edge_calibrated:
                    target, rotation = goal(initial - math.radians(8.), pinch_backoff, *parameters)
                    first_lift = backend.plan_pose(candidate.index, pinch[-1], target, rotation, "hinge")
                    if episode.args.search_grasp_yaw and np.max(np.abs(first_lift - pinch[-1])) > .85:
                        continue
                    if episode.args.screen_open_route:
                        current = first_lift[-1]
                        for degrees, adjustment in ((24., 0.), (40., -8.), (55., -15.), (70., -22.), (85., -28.), (100., -32.)):
                            target, rotation = goal(-math.radians(degrees), pinch_backoff, *parameters)
                            adjusted = rotation @ Rotation.from_euler("y", adjustment, degrees=True).as_matrix()
                            target += .151 * (rotation[:, 0] - adjusted[:, 0])
                            screened = backend.plan_pose(candidate.index, current, target, adjusted, "hinge")
                            current = screened[-1]
            except RuntimeError as exc:
                if "cuRobo pose planning failed" not in str(exc):
                    raise
                continue
            chosen = candidate, origin, parameters, approach
            break
        if chosen is not None:
            break
    if chosen is None:
        raise RuntimeError("Both arms exhausted the cuRobo approach and pinch candidate set")
    arm, home, parameters, approach = chosen
    episode.result["contact_candidate"] = {
        "arm": arm.index, "edge": episode.args.contact_edge,
        "roll_pitch_deg_and_edge_station_m": parameters,
    }

    def move(angle, phase, seconds, grip, backoff=0.):
        arm.phase = phase
        target, rotation = goal(angle, backoff, *parameters)
        measured = arm.robot.get_joint_positions()[arm.arm]
        path = backend.plan_pose(arm.index, measured, target, rotation, phase)
        execute(episode, arm, path, grip, seconds=seconds, contact=phase in ("pinch", "hinge", "release"))

    arm.phase = "approach"
    execute(episode, arm, approach, .044, seconds=FREE_SECONDS)
    arm.command(arm.robot.get_joint_positions()[arm.arm], .018)
    for _ in range(round(.10 / episode.physics_dt)):
        episode.step()
    move(initial, "pinch", .24, .018, backoff=pinch_backoff)
    if episode.args.lip_lift_mm:
        arm.phase = "lip_lift"
        position, orientation = arm.pose()
        target = position + .003 * orientation[:, 0] + [0., 0., episode.args.lip_lift_mm / 1000.]
        measured = arm.robot.get_joint_positions()[arm.arm]
        path = backend.plan_pose(arm.index, measured, target, orientation, "pinch")
        if np.max(np.abs(path - measured)) > .45:
            raise RuntimeError("Lid lip lift needs a different wrist branch")
        execute(episode, arm, path, .009, seconds=.18, contact=True)
        _, _, _, measured_base = _articulation_geometry(episode)
        if np.linalg.norm(measured_base - base) > .025:
            raise RuntimeError("Base shifted during the lid lip lift")
        episode.result["lip_lift"] = {
            "requested_m": episode.args.lip_lift_mm / 1000.,
            "measured_hinge_deg": math.degrees(_hinge_angle(episode)),
        }
    arm.command(arm.robot.get_joint_positions()[arm.arm], opening_grip)
    for _ in range(round(.12 / episode.physics_dt)):
        episode.step()
    fingers = arm.robot.get_joint_positions()[arm.grip]
    from pxr import UsdGeom
    from shared_runtime.asset_paths import asset_root
    from shared_runtime.x5_grasp_geometry import load_x5_gripper

    position, orientation = arm.pose()
    lid_prim = laptop_links(episode)[1]
    lid_transform = np.asarray(UsdGeom.Xformable(lid_prim).ComputeLocalToWorldTransform(0))
    lid_box = UsdGeom.BBoxCache(0, ["default", "render", "proxy"]).ComputeUntransformedBound(
        lid_prim
    ).ComputeAlignedRange()
    meshes = load_x5_gripper(asset_root(episode.repo) / "Robots/x5/X5A.urdf").meshes(fingers)
    inverse = np.linalg.inv(lid_transform)
    tips = {}
    for name, mesh in meshes.items():
        vertices = mesh.reshape(-1, 3)
        vertices = vertices[vertices[:, 0] >= .145]
        world = vertices @ orientation.T + position
        local = (np.column_stack((world, np.ones(len(world)))) @ inverse)[:, :3]
        tips[name] = [local.min(axis=0).tolist(), local.max(axis=0).tolist()]
    episode.result["pinch_geometry"] = {
        "lid_bounds_m": [list(lid_box.GetMin()), list(lid_box.GetMax())],
        "finger_tip_bounds_in_lid_m": tips,
    }
    episode.result["pinch_feedback"] = {
        "finger_position_m": fingers.tolist(),
        "hinge_deg": math.degrees(_hinge_angle(episode)),
    }
    held_position, held_orientation = arm.pose()
    held_pivot, held_lid, _, _ = _articulation_geometry(episode)
    position_in_lid = held_lid.T @ (held_position - held_pivot)
    orientation_in_lid = held_lid.T @ held_orientation

    previous_adjustment = (0., 0.)
    opening_adjustments = []
    opening_joints = [arm.robot.get_joint_positions()[arm.arm].copy()]
    world_contact_bias = np.zeros(3)

    def follow_hinge(angle, closing, *, final_seating=False, retry=True, alternate_wrist=False):
        nonlocal previous_adjustment
        arm.phase = "hinge"
        current_pivot, current_lid, _, current_base = _articulation_geometry(episode)
        opening_bias = np.zeros(3)
        if not closing and episode.args.open_centering_mm:
            drift = base[:2] - current_base[:2]
            limit = episode.args.open_centering_mm / 1000.
            opening_bias[:2] = drift * min(.55, limit / max(np.linalg.norm(drift), 1e-12))
        if not closing and episode.args.open_vertical_feedback:
            opening_bias[2] = float(np.clip(.6 * (base[2] - current_base[2]), -.006, 0.))
        if closing and episode.args.close_centering_mm:
            drift = base[:2] - current_base[:2]
            limit = episode.args.close_centering_mm / 1000.
            world_contact_bias[:2] = drift * min(1., limit / max(np.linalg.norm(drift), 1e-12))
        if final_seating:
            drift = base[:2] - current_base[:2]
            world_contact_bias[:2] = drift * min(.2, .004 / max(np.linalg.norm(drift), 1e-12))
        sweep = Rotation.from_rotvec(current_lid[:, 0] * (angle - _hinge_angle(episode))).as_matrix()
        frame = sweep @ current_lid
        position = current_pivot + frame @ position_in_lid + opening_bias
        orientation = frame @ orientation_in_lid
        measured = arm.robot.get_joint_positions()[arm.arm]
        adjustments = [(previous_adjustment[0] + delta, previous_adjustment[1])
                       for delta in (0., -4., 4., -8., 8., -12., 12., -16., 16., -20., 20.)]
        if episode.args.adaptive_wrist:
            # In-plane turns preserve the closing axis and can avoid the
            # elbow limit without forcing either finger through the lid.
            offsets = ((0., 0.), (-8., 0.), (8., 0.), (-16., 0.), (16., 0.),
                       (0., -4.), (0., 4.), (-12., -8.), (12., -8.),
                       (-24., 0.), (24., 0.), (-24., -12.), (24., -12.),
                       (0., -12.), (0., 12.), (-16., 8.), (16., 8.),
                       (-28., 8.), (28., 8.), (-32., 0.), (32., 0.))
            adjustments = [(previous_adjustment[0] + normal, previous_adjustment[1] + pitch)
                           for pitch, normal in offsets]
        if (closing and opening_adjustments and not alternate_wrist
                and episode.args.close_wrist_policy in ("nearest", "feedback")):
            nearest = min(opening_adjustments, key=lambda item: abs(item[0] - angle))
            preferred = nearest[1]
            if np.linalg.norm(np.subtract(preferred, previous_adjustment)) <= 28.:
                adjustments = [preferred, *adjustments]
        future = None
        if not closing and episode.args.lookahead_open_wrist and -91. <= math.degrees(angle) <= -65.:
            future_angle = max(math.radians(-episode.args.open_angle), angle - math.radians(10.))
            future_frame = Rotation.from_rotvec(current_lid[:, 0] * (future_angle - angle)).as_matrix() @ frame
            future = current_pivot + future_frame @ position_in_lid + opening_bias, future_frame @ orientation_in_lid
        selected = None
        for adjustment in dict.fromkeys(adjustments):
            normal, pitch = adjustment
            pitch_limit = 65.
            if (episode.args.search_grasp_yaw and episode.args.contact_edge == "front"
                    and pitch * parameters[1] < 0.
                    and abs(pitch + parameters[1]) <= episode.args.front_wrist_range):
                pitch_limit = min(145., abs(parameters[1]) + episode.args.front_wrist_range)
            if abs(normal) > 48. or abs(pitch) > pitch_limit:
                continue
            correction = Rotation.from_euler("yz", adjustment, degrees=True).as_matrix()
            adjusted = orientation @ correction
            # Preserve the pad center when rotating about the closing axis.
            target = position + .151 * (orientation[:, 0] - adjusted[:, 0])
            if closing:
                target = target + world_contact_bias
            try:
                path = backend.plan_pose(arm.index, measured, target, adjusted, arm.phase)
            except RuntimeError as exc:
                if "cuRobo pose planning failed" not in str(exc):
                    raise
                continue
            excursion = float(np.max(np.abs(path - measured)))
            if excursion > 3.0:
                episode.result.setdefault("rejected_hinge_paths", []).append({
                    "target_deg": math.degrees(angle), "adjustment_deg": list(adjustment),
                    "max_joint_excursion_rad": excursion,
                })
                continue
            if alternate_wrist and (adjustment == previous_adjustment or excursion > .85):
                continue
            if future is not None:
                if selected is None:
                    selected = adjustment, path
                future_position, future_orientation = future
                future_adjusted = future_orientation @ correction
                future_target = future_position + .151 * (future_orientation[:, 0] - future_adjusted[:, 0])
                try:
                    preview = backend.plan_pose(arm.index, path[-1], future_target,
                                                future_adjusted, arm.phase)
                except RuntimeError as exc:
                    if "cuRobo pose planning failed" not in str(exc):
                        raise
                    continue
                if np.max(np.abs(preview - path[-1])) > .85:
                    continue
            selected = adjustment, path
            break
        if selected is not None:
            adjustment, path = selected
            try:
                grip = episode.args.closing_grip_mm / 1000. if closing else opening_grip
                execute(episode, arm, path, grip, seconds=.17, contact=True)
            except TrackingError as exc:
                if not (closing and retry and exc.peak_error <= .16 and exc.final_error <= .08):
                    raise
                measured_angle = _hinge_angle(episode)
                _, _, _, measured_base = _articulation_geometry(episode)
                if (abs(measured_angle - angle) > math.radians(9.)
                        or np.linalg.norm(measured_base - base) > .025):
                    raise
                episode.result.setdefault("closing_tracking_retries", []).append({
                    "target_deg": math.degrees(angle), "measured_deg": math.degrees(measured_angle),
                    "final_error_rad": exc.final_error,
                })
                if episode.args.close_wrist_policy != "feedback" or (
                    measured_angle < angle - math.radians(2.)
                ):
                    return follow_hinge(angle, closing, final_seating=final_seating,
                                        retry=False, alternate_wrist=True)
            previous_adjustment = adjustment
            if not closing:
                opening_adjustments.append((angle, adjustment))
                opening_joints.append(arm.robot.get_joint_positions()[arm.arm].copy())
            normal, pitch = adjustment
            episode.result.setdefault("hinge_wrist_adjustment_deg", []).append({"normal_deg": normal, "in_plane_deg": pitch})
            return
        raise HingeRouteError(f"Hinge route exhausted at {math.degrees(angle):.1f} degrees")

    def travel_to(endpoint, *, minimum_open=None):
        start = _hinge_angle(episode)
        closing = endpoint > start
        step_deg = episode.args.close_step_deg if closing else episode.args.open_step_deg
        count = max(1, math.ceil(abs(endpoint - start) / math.radians(step_deg)))
        for angle in np.linspace(start, endpoint, count + 1)[1:]:
            try:
                follow_hinge(angle, closing)
            except HingeRouteError:
                measured = _hinge_angle(episode)
                if minimum_open is not None and minimum_open < measured:
                    # A smaller hinge step can keep the planner on the
                    # current IK branch near the opening limit.
                    intermediate = (angle + measured) / 2
                    if intermediate < measured - math.radians(1.):
                        follow_hinge(intermediate, closing=False)
                        measured = _hinge_angle(episode)
                if minimum_open is None or measured > minimum_open:
                    raise
                episode.result["reachable_open_endpoint_deg"] = math.degrees(measured)
                return
            measured = _hinge_angle(episode)
            _, _, _, now = _articulation_geometry(episode)
            episode.result.setdefault("hinge_samples", []).append({
                "target_deg": math.degrees(angle), "measured_deg": math.degrees(measured),
                "base_drift_m": float(np.linalg.norm(now - base)),
            })
            if abs(measured - angle) > math.radians(9.) or np.linalg.norm(now - base) > .025:
                raise RuntimeError("Lid lost contact or base shifted during hinge motion")
        if abs(_hinge_angle(episode) - endpoint) > math.radians(8.):
            raise RuntimeError(f"Measured hinge did not reach endpoint {math.degrees(endpoint):.1f} degrees")
    def open_with_feedback(endpoint):
        minimum_open = math.radians(-92.)
        lost_segments = 0
        for _ in range(65):
            start = _hinge_angle(episode)
            if start <= endpoint + math.radians(.3):
                return
            step = episode.args.open_step_deg
            for increment in (step, step / 2, 1.5):
                angle = max(endpoint, start - math.radians(increment))
                try:
                    follow_hinge(angle, closing=False)
                except HingeRouteError:
                    continue
                measured = _hinge_angle(episode)
                _, _, _, now = _articulation_geometry(episode)
                drift = float(np.linalg.norm(now - base))
                episode.result.setdefault("hinge_samples", []).append({
                    "target_deg": math.degrees(angle), "measured_deg": math.degrees(measured),
                    "base_drift_m": drift,
                })
                if drift > .025 or abs(measured - angle) > math.radians(9.):
                    raise RuntimeError("Lid lost contact or base shifted during feedback opening")
                if episode.args.retain_opening_grip and math.radians(-91.) < measured < math.radians(-70.):
                    fingers = arm.robot.get_joint_positions()[arm.grip]
                    lost_segments = lost_segments + 1 if np.sum(fingers) < .005 else 0
                    if lost_segments >= 2:
                        episode.result.setdefault("opening_grip_lost", []).append({
                            "hinge_deg": math.degrees(measured), "finger_position_m": fingers.tolist(),
                        })
                        raise HingeRouteError("The fingers lost pinch resistance before reaching the opening endpoint")
                if start - measured >= math.radians(.65):
                    break
                if measured <= minimum_open:
                    return
            else:
                if _hinge_angle(episode) <= minimum_open:
                    return
                raise HingeRouteError(f"Feedback opening stalled at {math.degrees(_hinge_angle(episode)):.1f}°")
        raise HingeRouteError("Feedback opening exceeded its segment limit")

    def close_with_feedback():
        endpoint = math.radians(-4.)
        stalled = 0
        for _ in range(42):
            measured = _hinge_angle(episode)
            if measured >= endpoint:
                return
            for increment in (episode.args.close_step_deg, 2.):
                target = min(endpoint, measured + math.radians(increment))
                try:
                    follow_hinge(target, closing=True)
                    break
                except HingeRouteError:
                    # Refresh after a tracking retry, which may have moved
                    # the contact before exhausting its alternate wrist paths.
                    measured = _hinge_angle(episode)
                    if measured >= endpoint:
                        return
            else:
                raise HingeRouteError(f"Feedback closing blocked at {math.degrees(measured):.1f}°")
            actual = _hinge_angle(episode)
            _, _, _, now = _articulation_geometry(episode)
            drift = float(np.linalg.norm(now - base))
            episode.result.setdefault("hinge_samples", []).append({
                "target_deg": math.degrees(target), "measured_deg": math.degrees(actual),
                "base_drift_m": drift,
            })
            if drift > .025:
                raise RuntimeError("Base shifted during feedback closing")
            stalled = stalled + 1 if actual - measured < math.radians(.65) else 0
            if stalled >= 3:
                raise HingeRouteError(f"Feedback closing stalled at {math.degrees(actual):.1f}°")
        raise HingeRouteError("Feedback closing exceeded its segment limit")

    clearance_joints = []

    def release():
        arm.phase = "release"
        position, orientation = arm.pose()
        measured = arm.robot.get_joint_positions()[arm.arm]
        low_lid = abs(math.degrees(_hinge_angle(episode))) <= 12.
        staged = episode.args.staged_release and low_lid
        # Opening both fingers fully beside the table can drive the lower
        # finger into it. First separate only enough to clear the lid edge.
        release_grip = episode.args.release_gap_mm / 1000. if staged else .044
        arm.command(measured, release_grip)
        arm.target = None
        for _ in range(round(.11 / episode.physics_dt)):
            episode.step()
        held = position.copy()
        measured = arm.robot.get_joint_positions()[arm.arm]
        retreats = ((.045, .018), (.025, .028), (.015, .04), (.035, .006))
        if abs(math.degrees(_hinge_angle(episode))) <= 8.:
            retreats = ((.015, .04), (.025, .028), (.045, .018), (.035, .006))
        for backoff, lift in retreats:
            target = position - backoff * orientation[:, 0] + [0., 0., lift]
            try:
                path = backend.plan_pose(arm.index, measured, target, orientation, arm.phase)
            except RuntimeError as exc:
                if "cuRobo pose planning failed" not in str(exc):
                    raise
                continue
            if np.max(np.abs(path - measured)) <= .85:
                break
        else:
            near_closed = abs(math.degrees(_hinge_angle(episode))) <= 8.
            if not near_closed and not episode.args.seating_retry:
                raise RuntimeError("No continuous clearance path after releasing the lid")
            if near_closed:
                arm.phase = "release_escape"
            backwards = -orientation[:, 0].copy()
            backwards[2] = max(backwards[2], 0.)
            poses = [(backoff, lift, 0., 0.)
                     for backoff, lift in ((.02, .008), (.035, .006), (.015, .025), (0., .027))]
            if staged or not near_closed:
                poses.extend((backoff, lift, roll, pitch)
                             for backoff, lift in ((.025, .02), (.012, .032), (.04, .04))
                             for roll, pitch in ((0., -15.), (0., 15.), (-18., 0.), (18., 0.)))
            for backoff, lift, roll, pitch in poses:
                wrist = orientation @ Rotation.from_euler("xz", [roll, pitch], degrees=True).as_matrix()
                target = position + backoff * backwards + [0., 0., lift]
                target += .151 * (orientation[:, 0] - wrist[:, 0])
                try:
                    path = backend.plan_pose(arm.index, measured, target, wrist, arm.phase)
                except RuntimeError as exc:
                    if "cuRobo pose planning failed" not in str(exc):
                        raise
                    continue
                if np.max(np.abs(path - measured)) <= .6:
                    break
            else:
                if not staged or abs(math.degrees(_hinge_angle(episode))) > CLOSED_DEG:
                    raise RuntimeError("No continuous clearance path after releasing the lid")
                # The pre-pinch approach already cleared the table and base.
                # Plan back to it from the measured, released configuration.
                arm.phase = "release_waypoint"
                path = backend.plan_joints(arm.index, measured, approach[-1], arm.phase)
                episode.result["release_escape"] = {"method": "pre_pinch_waypoint"}
            if arm.phase in ("release_escape", "release"):
                episode.result["release_escape"] = {
                    "backoff_m": backoff, "lift_m": lift, "roll_deg": roll, "pitch_deg": pitch,
                }
        execute(episode, arm, path, release_grip, seconds=.24, contact=True)
        if staged:
            arm.command(arm.robot.get_joint_positions()[arm.arm], .044)
        _, _, _, measured_base = _articulation_geometry(episode)
        if np.linalg.norm(measured_base - base) > .025:
            raise RuntimeError("Base shifted during lid release")
        clearance_joints.append(arm.robot.get_joint_positions()[arm.arm].copy())
        for _ in range(round(.4 / episode.physics_dt)):
            episode.step()
        episode.result["released_tip_displacement_m"] = float(np.linalg.norm(arm.pose()[0] - held))

    def regrasp(*, closing=False):
        nonlocal arm, home
        edge = episode.args.regrasp_edge
        edges = [edge]
        if (closing and episode.args.alternate_close_regrasp
                or not closing and (episode.args.recover_open_grasp
                                   or episode.args.screen_regrasp_closure)):
            edges.extend(other for other in ("left", "right", "front") if other != edge)
        release()
        if closing and episode.args.reset_before_close_grasp:
            return_home()
            if episode.args.other_arm_close_grasp:
                arm = episode.arms[1 - arm.index]
                home = arm.robot.get_joint_positions()[arm.arm].copy()
                clearance_joints.clear()
            episode.result["closing_regrasp_after_reset"] = arm.index
        for candidate_edge in edges:
            if try_regrasp(candidate_edge, closing):
                return
        raise RuntimeError(
            f"No continuous {'/'.join(edges)} regrasp at {math.degrees(_hinge_angle(episode)):.1f} degrees"
        )

    def try_regrasp(edge, closing):
        nonlocal approach, position_in_lid, orientation_in_lid, previous_adjustment
        p, r, _, _ = _articulation_geometry(episode)
        angle = _hinge_angle(episode)
        geometry = p, r, angle
        stations = (.067, .035, .105) if edge == "front" else (.109, .101, .092)
        rolls = (180., 0.) if edge == "left" else (0., 180.)
        direction = 1. if closing else -1.
        for pitch in (-25., 0., -20., 20., -40., 40., -55., 55.):
            for roll in rolls:
                for station in stations:
                    parameters = roll, pitch, station
                    current = arm.robot.get_joint_positions()[arm.arm]
                    try:
                        entry, entry_rotation = goal(angle, .04, *parameters, geometry=geometry, contact_edge=edge)
                        regrasp_approach = backend.plan_pose(arm.index, current, entry, entry_rotation, "approach")
                        target, rotation = goal(angle, .012, *parameters, geometry=geometry, contact_edge=edge)
                        pinch = backend.plan_pose(arm.index, regrasp_approach[-1], target, rotation, "pinch")
                        target, rotation = goal(angle + direction * math.radians(6.), .012, *parameters,
                                                geometry=geometry, contact_edge=edge)
                        follow = backend.plan_pose(arm.index, pinch[-1], target, rotation, "hinge")
                        if episode.args.screen_regrasp_closure and not closing:
                            target, rotation = goal(angle + math.radians(12.), .012, *parameters,
                                                    geometry=geometry, contact_edge=edge)
                            early_close = backend.plan_pose(arm.index, pinch[-1], target, rotation, "hinge")
                            if np.max(np.abs(early_close - pinch[-1])) > .85:
                                continue
                    except RuntimeError as exc:
                        if "cuRobo pose planning failed" not in str(exc):
                            raise
                        continue
                    if max(np.max(np.abs(pinch - regrasp_approach[-1])),
                           np.max(np.abs(follow - pinch[-1]))) > .85:
                        continue
                    arm.phase = "regrasp_approach"
                    try:
                        execute(episode, arm, regrasp_approach, .044, seconds=FREE_SECONDS)
                    except TrackingError as error:
                        if not (episode.args.recover_open_grasp and error.peak_error <= .09
                                and error.final_error <= .065):
                            raise
                        actual, actual_rotation = arm.pose()
                        rotation_error = Rotation.from_matrix(entry_rotation.T @ actual_rotation).magnitude()
                        if np.linalg.norm(actual - entry) > .006 or rotation_error > math.radians(5.):
                            raise
                        episode.result.setdefault("approach_tracking_recovery", []).append({
                            "joint_error_rad": error.final_error, "rotation_error_rad": rotation_error,
                        })
                    arm.phase = "regrasp_pinch"
                    current = arm.robot.get_joint_positions()[arm.arm]
                    target, rotation = goal(angle, .012, *parameters, geometry=geometry, contact_edge=edge)
                    path = backend.plan_pose(arm.index, current, target, rotation, "pinch")
                    execute(episode, arm, path, .025, seconds=.24, contact=True)
                    arm.command(arm.robot.get_joint_positions()[arm.arm], .0005 if closing else opening_grip)
                    for _ in range(round(.14 / episode.physics_dt)):
                        episode.step()
                    fingers = arm.robot.get_joint_positions()[arm.grip]
                    check_contact = (episode.args.alternate_close_regrasp if closing
                                     else episode.args.recover_open_grasp or episode.args.screen_regrasp_closure)
                    if check_contact and np.sum(fingers) < .006:
                        episode.result.setdefault("empty_regrasps", []).append({
                            "edge": edge, "parameters": list(parameters),
                            "finger_position_m": fingers.tolist(),
                        })
                        release()
                        p, r, _, _ = _articulation_geometry(episode)
                        angle = _hinge_angle(episode)
                        geometry = p, r, angle
                        continue
                    p, r, _, _ = _articulation_geometry(episode)
                    position, orientation = arm.pose()
                    position_in_lid = r.T @ (position - p)
                    orientation_in_lid = r.T @ orientation
                    previous_adjustment = (0., 0.)
                    opening_adjustments.clear()
                    opening_joints[:] = [arm.robot.get_joint_positions()[arm.arm].copy()]
                    if closing and episode.args.other_arm_close_grasp:
                        approach = regrasp_approach
                    episode.result["regrasp"] = {
                        "edge": edge, "angle_deg": math.degrees(_hinge_angle(episode)),
                        "roll_pitch_deg_and_edge_station_m": list(parameters),
                        "finger_position_m": fingers.tolist(),
                    }
                    return True
        return False

    def regrip_at_peak():
        nonlocal position_in_lid, orientation_in_lid, previous_adjustment
        position, orientation = arm.pose()
        measured = arm.robot.get_joint_positions()[arm.arm]
        shift = episode.args.regrip_at_peak_mm / 1000.
        pivot_now, lid_now, _, _ = _articulation_geometry(episode)
        pad_center = position + .151 * orientation[:, 0]
        if episode.args.align_peak_grip:
            # Re-center the two fingers on opposite sides of the actual lid.
            measured_pad = lid_now.T @ (pad_center - pivot_now)
            pad_center = pivot_now + lid_now @ np.array([
                np.clip(measured_pad[0], .047, .194), .004,
                np.clip(measured_pad[2], .198, .212),
            ])
            forward = orientation[:, 0]
            normal = lid_now[:, 1]
            across = normal - forward * np.dot(forward, normal)
            if np.linalg.norm(across) > .25:
                across /= np.linalg.norm(across)
                if np.dot(across, orientation[:, 1]) < 0:
                    across = -across
                orientation = np.column_stack((forward, across, np.cross(forward, across)))
        for tilt in (0., -9., 9., -16., 16.):
            wrist = orientation @ Rotation.from_euler("y", tilt, degrees=True).as_matrix()
            goal_position = pad_center - (.151 - shift) * wrist[:, 0]
            try:
                route = backend.plan_pose(arm.index, measured, goal_position, wrist, "hinge")
            except RuntimeError as error:
                if "cuRobo pose planning failed" not in str(error):
                    raise
                continue
            if np.max(np.abs(route - measured)) <= (.65 if episode.args.align_peak_grip else .32):
                break
        else:
            raise HingeRouteError("No continuous wrist adjustment while regripping")
        arm.phase = "regrasp_pinch"
        execute(episode, arm, route, .021 if episode.args.align_peak_grip else .015,
                seconds=.18, contact=True)
        arm.command(arm.robot.get_joint_positions()[arm.arm], .0005)
        for _ in range(round(.15 / episode.physics_dt)):
            episode.step()
        fingers = arm.robot.get_joint_positions()[arm.grip]
        if np.sum(fingers) < .006:
            raise HingeRouteError("The peak regrip did not capture the lid")
        current_pivot, current_lid, _, _ = _articulation_geometry(episode)
        position, wrist = arm.pose()
        position_in_lid = current_lid.T @ (position - current_pivot)
        orientation_in_lid = current_lid.T @ wrist
        previous_adjustment = (0., 0.)
        opening_adjustments.clear()
        episode.result["peak_regrip"] = {"shift_mm": episode.args.regrip_at_peak_mm,
                                         "tilt_deg": tilt, "finger_position_m": fingers.tolist()}

    def press_lid(*, opening=False):
        # Follow the measured lid surface with the closed gripper tip.
        nonlocal approach
        direction = -1. if opening else 1.
        surface = 0. if opening else .010
        endpoint = math.radians(-episode.args.open_angle) if opening else 0.
        previous_contact = None
        stalled = 0
        for _ in range(30):
            start = _hinge_angle(episode)
            if (start <= math.radians(-92.) if opening else abs(math.degrees(start)) <= CLOSED_DEG):
                return
            p, r, _, now = _articulation_geometry(episode)
            if np.linalg.norm(now - base) > .025:
                raise RuntimeError("Base shifted during lid pressing")
            step = 2. if episode.args.press_centering and abs(math.degrees(start)) < 28. else 4.
            target_angle = start + math.copysign(min(abs(endpoint - start), math.radians(step)),
                                                  endpoint - start)
            if episode.args.press_centering:
                correction = base[:2] - now[:2]
                p[:2] += correction * min(.3, .005 / max(np.linalg.norm(correction), 1e-12))
            next_frame = r @ Rotation.from_rotvec([target_angle - start, 0., 0.]).as_matrix()
            outward = direction * r[:, 1]
            hinge_axis = r[:, 0]
            orientations = []
            if episode.args.side_entry_press:
                lateral_biases = (-1.4, 1.4, -.65, .65, 0.)
            else:
                lateral_biases = (0., -.65, .65, -1.2, 1.2) if episode.args.oblique_press else (0.,)
            downward_biases = (0., .4, .8)
            if episode.args.press_top_edge and abs(math.degrees(start)) >= 55.:
                downward_biases = (1.6, 2.4, .8)
            for lateral_bias in lateral_biases:
                for downward_bias in downward_biases:
                    forward = -outward + lateral_bias * hinge_axis - downward_bias * np.array([0., 0., 1.])
                    forward /= np.linalg.norm(forward)
                    across = hinge_axis - forward * np.dot(hinge_axis, forward)
                    across /= np.linalg.norm(across)
                    wrist = np.column_stack((forward, across, np.cross(forward, across)))
                    orientations.extend(wrist @ Rotation.from_euler("x", roll, degrees=True).as_matrix()
                                        for roll in (0., 180., 45., -45., 90., -90.))
            if abs(math.degrees(start)) <= 15.:
                for pitch in (55., 70., 80.):
                    for yaw in (90., 60., 120., 30., 150., -90.):
                        wrist = (Rotation.from_euler("z", yaw, degrees=True)
                                 * Rotation.from_euler("y", pitch, degrees=True)).as_matrix()
                        if np.dot(wrist[:, 0], outward) < -.5:
                            orientations.append(wrist)
            # A point closer to the hinge or to the active arm can keep the
            # wrist within reach while still applying closing torque.
            near_side = .055 if arm.index == 0 else .155
            points = ((.105, .185), (near_side, .185), (near_side, .145))
            if episode.args.press_top_edge and abs(math.degrees(start)) >= 55.:
                points = ((near_side, .216), (.105, .215), (near_side, .197), *points)
            if episode.args.oblique_press or episode.args.side_entry_press:
                points = (*points, (near_side, .125), (.105, .145), (near_side, .205))
            if episode.args.seating_retry and abs(math.degrees(start)) <= 25.:
                # A shorter approach from a near corner avoids the elbow
                # branch that can be blocked directly above the lid center.
                points = ((near_side, .206), (near_side, .165), *points, (.105, .125))
                for pitch in (40., 50., 62., 75.):
                    for yaw in (0., 45., 90., 135., 180., -45., -90., -135.):
                        wrist = (Rotation.from_euler("z", yaw, degrees=True)
                                 * Rotation.from_euler("y", pitch, degrees=True)).as_matrix()
                        if np.dot(wrist[:, 0], outward) < -.38:
                            orientations.append(wrist)
            candidates = [(orientation, x, z) for x, z in points for orientation in orientations]
            if previous_contact is not None:
                candidates.insert(0, previous_contact)
            measured = arm.robot.get_joint_positions()[arm.arm]
            for orientation, x, z in candidates:
                overhead = episode.args.overhead_seating and abs(math.degrees(start)) < 32.
                if overhead and orientation[2, 0] > -.75:
                    continue
                local_pad = np.array([x, surface, z])
                pad = p + next_frame @ local_pad
                contact = pad - .157 * orientation[:, 0]
                try:
                    if previous_contact is None:
                        above = p + r @ local_pad + .035 * outward
                        if episode.args.seating_retry and abs(math.degrees(start)) <= 25.:
                            above += .012 * np.array([0., 0., 1.])
                        above -= .157 * orientation[:, 0]
                        if overhead:
                            approach_offsets = ([0., 0., .065], [0., 0., .043])
                        elif episode.args.side_entry_press:
                            approach_offsets = (np.zeros(3), [.0, .0, .045],
                                                .05 * hinge_axis, -.05 * hinge_axis)
                        else:
                            approach_offsets = (np.zeros(3),)
                        for offset in approach_offsets:
                            try:
                                press_approach = backend.plan_pose(arm.index, measured, above + offset,
                                                                   orientation, "approach")
                            except RuntimeError as exc:
                                if "cuRobo pose planning failed" not in str(exc):
                                    raise
                                continue
                            break
                        else:
                            continue
                        start_joints = press_approach[-1]
                    else:
                        start_joints = measured
                    path = backend.plan_pose(arm.index, start_joints, contact, orientation, "press")
                except RuntimeError as exc:
                    if "cuRobo pose planning failed" not in str(exc):
                        raise
                    continue
                if np.max(np.abs(path - start_joints)) > 1.1:
                    continue
                if previous_contact is None:
                    arm.phase = "press_approach"
                    execute(episode, arm, press_approach, .0005, seconds=FREE_SECONDS)
                    if overhead:
                        _, _, _, arrived_base = _articulation_geometry(episode)
                        if np.linalg.norm(arrived_base - base) > .025:
                            raise RuntimeError("Base shifted during the overhead seating approach")
                    if episode.args.press_other_arm:
                        approach = press_approach
                    measured = arm.robot.get_joint_positions()[arm.arm]
                    path = backend.plan_pose(arm.index, measured, contact, orientation, "press")
                arm.phase = "press"
                execute(episode, arm, path, .0005, seconds=.32 if overhead else .20,
                        contact=True, final_tolerance=.10)
                progress = direction * (_hinge_angle(episode) - start)
                stalled = stalled + 1 if progress < math.radians(.6) else 0
                if stalled >= 3:
                    raise RuntimeError("Lid stalled during pressing")
                previous_contact = orientation, x, z
                episode.result.setdefault("press_samples", []).append(
                    {"before_deg": math.degrees(start), "after_deg": math.degrees(_hinge_angle(episode))})
                break
            else:
                raise RuntimeError(f"No continuous press route at {math.degrees(start):.1f} degrees")
        raise RuntimeError("Lid pressing did not reach the endpoint")

    def finish_side_grasp():
        if episode.args.seat_after_release:
            return
        for _ in range(6):
            measured = _hinge_angle(episode)
            if not -12. <= math.degrees(measured) < -CLOSED_DEG:
                return
            target = min(0., measured + math.radians(1.))
            try:
                follow_hinge(target, closing=True, final_seating=True)
            except TrackingError as error:
                if not (episode.args.seating_retry and error.peak_error <= .16 and error.final_error <= .08):
                    raise
                _, _, _, now = _articulation_geometry(episode)
                if np.linalg.norm(now - base) > .025:
                    raise
            except HingeRouteError:
                if not episode.args.seating_retry:
                    return
            if _hinge_angle(episode) - measured < math.radians(.5):
                if not episode.args.seating_retry:
                    return
                actual = _hinge_angle(episode)
                if abs(math.degrees(actual)) <= CLOSED_DEG:
                    return
                target = min(0., actual + math.radians(1.5))
                try:
                    follow_hinge(target, closing=True, final_seating=True, alternate_wrist=True)
                except HingeRouteError:
                    return

    def return_home():
        arm.phase = "return_home"
        current = arm.robot.get_joint_positions()[arm.arm]
        try:
            route = [backend.plan_joints(arm.index, current, home, arm.phase)]
        except RuntimeError as direct_error:
            if "cuRobo joint planning failed" not in str(direct_error):
                raise
            for waypoint in [*reversed(clearance_joints[:-1]), approach[-1]]:
                try:
                    retreat = backend.plan_joints(arm.index, current, waypoint, arm.phase)
                    finish = backend.plan_joints(arm.index, retreat[-1], home, arm.phase)
                except RuntimeError as waypoint_error:
                    if "cuRobo joint planning failed" not in str(waypoint_error):
                        raise
                    continue
                route = [retreat, finish]
                break
            else:
                raise direct_error
        for path in route:
            execute(episode, arm, path, .044, seconds=RETURN_SECONDS)

    def change_press_arm():
        nonlocal arm, home
        return_home()
        arm = episode.arms[1 - arm.index]
        home = arm.robot.get_joint_positions()[arm.arm].copy()
        clearance_joints.clear()
        episode.result["closing_press_arm"] = arm.index

    def brace_base():
        from pxr import UsdGeom

        support = episode.arms[1 - arm.index]
        support_home = support.robot.get_joint_positions()[support.arm].copy()
        p, r, _, _ = _articulation_geometry(episode)
        angle = _hinge_angle(episode)
        closed = r @ Rotation.from_rotvec([-angle, 0., 0.]).as_matrix()
        box = UsdGeom.BBoxCache(0, ["default", "render", "proxy"]).ComputeWorldBound(
            laptop_links(episode)[0]).ComputeAlignedRange()
        palm_height = float(box.GetMax()[2])
        points = [p + closed @ np.array([x, 0., z])
                  for x in (.050, .195, .090, .150) for z in (.202, .181)]
        points.sort(key=lambda point: np.linalg.norm(point[:2] - support.kine.base[:2, 3]))
        for point in points:
            point[2] = palm_height - .0015
            bearing = point[:2] - support.kine.base[:2, 3]
            yaw = math.degrees(math.atan2(bearing[1], bearing[0]))
            for pitch in (76., 62., 86.):
                orientation = (Rotation.from_euler("z", yaw, degrees=True)
                               * Rotation.from_euler("y", pitch, degrees=True)).as_matrix()
                contact = point - .157 * orientation[:, 0]
                approach_goal = contact + [0., 0., .032]
                try:
                    route = backend.plan_pose(support.index, support_home, approach_goal,
                                              orientation, "approach")
                    seat = backend.plan_pose(support.index, route[-1], contact, orientation, "brace")
                except RuntimeError as error:
                    if "cuRobo pose planning failed" not in str(error):
                        raise
                    continue
                if np.max(np.abs(seat - route[-1])) > .85:
                    continue
                support.phase = "brace_approach"
                execute(episode, support, route, .0005, seconds=FREE_SECONDS)
                support.phase = "brace"
                execute(episode, support, seat, .0005, seconds=.20,
                        contact=True, final_tolerance=.075)
                episode.result["base_brace"] = {"arm": support.index, "start_degrees": math.degrees(angle),
                                                "target_m": point.tolist()}
                return support, support_home, approach_goal, orientation
        raise HingeRouteError("No continuous approach to brace the laptop base")

    def release_brace(brace):
        support, support_home, clearance, orientation = brace
        measured = support.robot.get_joint_positions()[support.arm]
        retreat = backend.plan_pose(support.index, measured, clearance, orientation, "brace")
        support.phase = "brace_release"
        execute(episode, support, retreat, .0005, seconds=.20, contact=True)
        current = support.robot.get_joint_positions()[support.arm]
        retreat = backend.plan_joints(support.index, current, support_home, "return_home")
        support.phase = "return_home"
        execute(episode, support, retreat, .044, seconds=RETURN_SECONDS)

    if episode.args.regrasp_at is not None:
        travel_to(math.radians(-episode.args.regrasp_at))
        regrasp()
    brace = None
    if episode.args.brace_at_deg is not None:
        travel_to(math.radians(-episode.args.brace_at_deg))
        brace = brace_base()
    open_target = math.radians(-episode.args.open_angle)

    def complete_opening():
        if episode.args.search_grasp_yaw and episode.args.open_step_deg == 4.:
            open_with_feedback(open_target)
        else:
            travel_to(open_target, minimum_open=math.radians(-92.))

    try:
        complete_opening()
    except HingeRouteError:
        angle = _hinge_angle(episode)
        if episode.args.finish_open_with_press and angle <= math.radians(-80.):
            release()
            press_lid(opening=True)
        elif episode.args.recover_open_grasp and angle <= math.radians(-18.):
            attempts = 2 if episode.args.retain_opening_grip else 1
            for number in range(attempts):
                regrasp()
                try:
                    complete_opening()
                    break
                except HingeRouteError:
                    if number + 1 == attempts:
                        raise
        else:
            raise
    if brace is not None:
        release_brace(brace)
    if episode.args.regrip_at_peak_mm is not None:
        regrip_at_peak()
    changed_open_grasp = "regrasp" in episode.result
    if episode.args.press_from_peak:
        release()
        if episode.args.press_other_arm:
            change_press_arm()
        press_lid()
        release()
    elif episode.args.close_wrist_policy in ("reverse", "reverse_regrasp"):
        recover_grasp = episode.args.close_wrist_policy == "reverse_regrasp"
        arm.phase = "hinge"
        stalled_segments = 0
        for target in reversed(opening_joints[:-1]):
            start = _hinge_angle(episode)
            measured = arm.robot.get_joint_positions()[arm.arm]
            path = backend.plan_joints(arm.index, measured, target, "hinge")
            try:
                execute(episode, arm, path, episode.args.closing_grip_mm / 1000., seconds=.19, contact=True)
            except TrackingError as error:
                if not (
                    recover_grasp and error.peak_error <= .16 and error.final_error <= .075
                    and _hinge_angle(episode) - start >= math.radians(1.)
                ):
                    raise
                episode.result.setdefault("reverse_close_tracking_recovery", []).append({
                    "hinge_deg": math.degrees(_hinge_angle(episode)),
                    "joint_error_rad": error.final_error,
                })
            _, _, _, now = _articulation_geometry(episode)
            episode.result.setdefault("reverse_close_samples", []).append({
                "measured_deg": math.degrees(_hinge_angle(episode)),
                "base_drift_m": float(np.linalg.norm(now - base)),
            })
            angle = _hinge_angle(episode)
            if recover_grasp and angle < math.radians(-25.):
                stalled_segments = stalled_segments + 1 if angle - start < math.radians(1.5) else 0
                if stalled_segments >= 2:
                    if episode.args.press_on_close_stall and angle >= math.radians(-65.):
                        episode.result["press_transition_deg"] = -math.degrees(angle)
                        break
                    regrasp(closing=True)
                    travel_to(0.)
                    break
        if recover_grasp:
            remaining = -math.degrees(_hinge_angle(episode))
            press_after_reverse = episode.args.press_after_reverse and remaining <= 65.
            if episode.args.regrasp_after_reverse and 20. <= remaining <= 72.:
                regrasp(closing=True)
                try:
                    close_with_feedback()
                except HingeRouteError:
                    if (_hinge_angle(episode) < math.radians(-65.)
                            or not episode.args.press_after_reverse):
                        raise
                    episode.result["press_transition_deg"] = -math.degrees(_hinge_angle(episode))
            elif changed_open_grasp and remaining > 8. and not press_after_reverse:
                try:
                    close_with_feedback()
                except HingeRouteError:
                    if _hinge_angle(episode) < math.radians(-60.):
                        raise
            finish_side_grasp()
        release()
        # Once the lid is below vertical, press the exterior if the
        # reverse path has lost its grip before reaching closure.
        press_start = 72. if episode.args.press_after_reverse else 65.
        if -press_start < math.degrees(_hinge_angle(episode)) < -CLOSED_DEG:
            if episode.args.press_other_arm:
                change_press_arm()
            press_lid()
            release()
    elif episode.args.press_close_at is None:
        feedback = episode.args.close_wrist_policy == "feedback"
        try:
            if feedback:
                close_with_feedback()
            else:
                travel_to(math.radians(-4.))
        except HingeRouteError:
            remaining = -math.degrees(_hinge_angle(episode))
            if not CLOSED_DEG < remaining <= (60. if feedback else 25.):
                raise
            episode.result["press_transition_deg"] = remaining
        finish_side_grasp()
        release()
        if -65. < math.degrees(_hinge_angle(episode)) < -CLOSED_DEG:
            press_lid()
            release()
    else:
        travel_to(math.radians(-episode.args.press_close_at))
        release()
        press_lid()
        release()
    return_home()
    for _ in range(round(SETTLE_S / episode.physics_dt)):
        episode.step()
        if abs(_hinge_angle(episode)) > math.radians(CLOSED_DEG):
            raise RuntimeError("Released lid did not remain closed")
    episode.result["laptop_contact_pilot_passed"] = True
