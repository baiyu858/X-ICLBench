"""Task-scoped native graph planning and conservative cooperative scene prediction."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from contextlib import contextmanager
import numpy as np
from core.common.native_curobo import NativeCuroboBackend
from core.common.curobo_planning import quaternion
from .geometry import quaternion_matrix_wxyz
from .planning_geometry import LinkFrames, collision_meshes, table_in_base, transform, move_bounds, box_vertices, convex_penetration, self_collision_pairs, transform_planes, slot_collision_points

class CooperativeBackend(NativeCuroboBackend):

    def initialize_motion_scene(self):
        self.predicted_joints = {}
        self.predicted_lock = None
        self.predicted_attachments = {}
        self.predicted_grips = {}
        self.frames = [LinkFrames(self.env.repo, arm.kine.base) for arm in self.env.arms]
        self.meshes = collision_meshes(str(self.env.repo))
        self.self_pairs = self_collision_pairs(self.env.repo, self.meshes)
        from .planning_repairs import physical_self_collision_config
        (self.planner.robot_cfg, padding_changes) = physical_self_collision_config(self.planner.robot_cfg)
        self.env.result['self_collision_padding_repair'] = dict(changes=padding_changes, scope='T13 planner instance only', mesh_guard_unchanged=True)
        self.planner.use_graph_planner = True
        super().initialize_motion_scene()
        self.env.result['planner_scene_initialization'].update(native_planner_parameters_preserved=False, task_overrides=['native PRM graph fallback', 'measured table with fixed mount seats', 'additional native convex mesh self-collision guard', 'remove moving-link negative self-collision padding'], native_kinematics_and_collision_constraints_preserved=True)
        self.env.result['cooperative_planner'] = dict(version='t13_cooperative_graph_v1', graph_search=True, graph_fallback_attempt=1, self_collision=True, scene_collision=True, physical_table_mesh_check=True, held_object_table_and_other_arm_check=True, physical_self_mesh_check=True, self_mesh_penetration_tolerance_m=0.0005, held_object_other_arm_narrow_phase='native convex collision meshes', fixed_mount_contact_seat_size_m=0.11, fixed_mount_sphere_allowance_m=0.012)

    @contextmanager
    def prediction(self, joints=None, lock=None, attachments=None, grips=None, key=None, shackle_open_m=None):
        old_open = getattr(self, 'predicted_shackle_open_m', None)
        self.predicted_shackle_open_m = old_open if shackle_open_m is None else float(shackle_open_m)
        old_key = getattr(self, 'predicted_key', None)
        self.predicted_key = old_key if key is None else key
        (old_joints, old_lock) = (self.predicted_joints, self.predicted_lock)
        old_attachments = getattr(self, 'predicted_attachments', {})
        old_grips = getattr(self, 'predicted_grips', {})
        self.predicted_joints = {**old_joints, **(joints or {})}
        self.predicted_lock = old_lock if lock is None else lock
        self.predicted_attachments = {**old_attachments, **(attachments or {})}
        self.predicted_grips = {**old_grips, **(grips or {})}
        try:
            yield
        finally:
            self.predicted_key = old_key
            (self.predicted_joints, self.predicted_lock) = (old_joints, old_lock)
            self.predicted_attachments = old_attachments
            self.predicted_grips = old_grips
            self.predicted_shackle_open_m = old_open

    def scene(self, index, carried, phase=None):
        model = super().scene(index, carried, phase)
        model['cuboid'].pop('table', None)
        base = self.env.arms[index].kine.base
        model['cuboid'].update(table_in_base(self.env.layout, self.env.configs, base))
        from .route_repair import hard_clutter_cuboids
        model['cuboid'].update(hard_clutter_cuboids(self.env, base))
        proxies = self.env.result['native_collision_proxies'][str(index)]
        from pxr import Usd, UsdGeom
        from .planning_repairs import oriented_proxy
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
        for (name, proxy) in proxies.items():
            if proxy['object'] not in ('slot', 'lock_core', 'shackle'):
                continue
            prim = self.stage.GetPrimAtPath(proxy['prim_path'])
            box = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
            if box.IsEmpty():
                continue
            (low, high) = (np.array(box.GetMin()), np.array(box.GetMax()))
            matrix = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            scale = np.linalg.norm(matrix[:3, :3], axis=0)
            frame = np.eye(4)
            frame[:3, :3] = matrix[:3, :3] / scale
            frame[:3, 3] = matrix[:3, :3] @ ((low + high) / 2) + matrix[:3, 3]
            dims = np.maximum((high - low) * scale, 0.0001)
            (cuboid, lo, hi) = oriented_proxy(frame, dims, base)
            proxy.update(world_low_m=lo.tolist(), world_high_m=hi.tolist(), world_box_frame=frame.tolist(), box_dims_m=dims.tolist())
            if max((abs(v) for v in model['cuboid'][name]['pose'][:3])) <= 90:
                model['cuboid'][name] = cuboid
        return self.predicted_scene(model, proxies, index)

    def predicted_scene(self, model, proxies, index):
        base = self.env.arms[index].kine.base
        other = 1 - index
        deltas = {}
        if other in self.predicted_joints:
            actual = self.env.arms[other].robot.get_joint_positions()
            proposed = actual.copy()
            proposed[:6] = self.predicted_joints[other]
            if other in getattr(self, 'predicted_grips', {}):
                proposed[6:] = self.predicted_grips[other]
            if not np.allclose(proposed, actual, atol=1e-12, rtol=0.0):
                (old, new) = (self.frames[other](actual), self.frames[other](proposed))
                deltas = {f'other_arm/{link}': new[link] @ np.linalg.inv(old[link]) for link in new}
        if self.predicted_lock is not None:
            (p, q) = self.env.object_pose('slot')
            actual = transform(p, quaternion_matrix_wxyz(q))
            proposed = transform(*self.predicted_lock)
            if not np.allclose(proposed, actual, atol=1e-12, rtol=0.0):
                delta = proposed @ np.linalg.inv(actual)
                deltas.update({label: delta for label in ('slot', 'lock_core', 'shackle')})
        if getattr(self, 'predicted_shackle_open_m', None) is not None:
            (p, q) = self.env.object_pose('slot')
            actual = transform(p, quaternion_matrix_wxyz(q))
            (sp, _) = self.env.object_pose('shackle')
            opening = float((actual[:3, :3].T @ (sp - p))[1])
            relative = np.eye(4)
            relative[1, 3] = self.predicted_shackle_open_m - opening
            proposed = actual if self.predicted_lock is None else transform(*self.predicted_lock)
            deltas['shackle'] = proposed @ relative @ np.linalg.inv(actual)
        if getattr(self, 'predicted_key', None) is not None:
            (p, q) = self.env.object_pose('key')
            actual = transform(p, quaternion_matrix_wxyz(q))
            proposed = transform(*self.predicted_key)
            if not np.allclose(proposed, actual, atol=1e-12, rtol=0.0):
                deltas['key'] = proposed @ np.linalg.inv(actual)
        for (name, proxy) in proxies.items():
            delta = deltas.get(proxy['object'])
            if delta is None:
                continue
            if 'world_box_frame' in proxy:
                from .planning_repairs import oriented_proxy
                frame = delta @ np.asarray(proxy['world_box_frame'])
                (cuboid, low, high) = oriented_proxy(frame, proxy['box_dims_m'], base)
                proxy.update(world_low_m=low.tolist(), world_high_m=high.tolist(), world_box_frame=frame.tolist(), predicted=True)
                if max((abs(v) for v in model['cuboid'][name]['pose'][:3])) <= 90:
                    model['cuboid'][name] = cuboid
                continue
            (low, high) = move_bounds(proxy['world_low_m'], proxy['world_high_m'], delta)
            proxy.update(world_low_m=low.tolist(), world_high_m=high.tolist(), predicted=True)
            if max((abs(v) for v in model['cuboid'][name]['pose'][:3])) > 90:
                continue
            center = base[:3, :3].T @ ((low + high) / 2 - base[:3, 3])
            model['cuboid'][name] = dict(dims=np.maximum(high - low, 0.0001).tolist(), pose=center.tolist() + quaternion(base[:3, :3].T))
        return model

    def plan_pose(self, index, current, position, orientation, phase, carried=None):
        check = getattr(self.env, 'check_planning_budget', None)
        if check is not None:
            check(phase)
        predicted = getattr(self, 'predicted_attachments', {})
        if carried in ('key', 'slot') and (carried in predicted or carried in getattr(self.env, 'grasp_references', {})):
            if carried in predicted:
                (rel_p, rel_r) = predicted[carried]
            else:
                (rel_p, rel_r) = self.env._object_in_tool(self.env.arms[index], *self.env.object_pose(carried))
            from .route_repair import require_visible_pose
            require_visible_pose(self.env, np.asarray(position) + np.asarray(orientation) @ rel_p, np.asarray(orientation) @ rel_r, carried, phase)
        cache_key = None
        if getattr(self.env, 'planning_deadline', None) is not None:
            from .planning_repairs import preflight_failure_key
            self.refresh(index, carried, phase)
            cache_key = preflight_failure_key(index, current, position, orientation, phase, carried, self.active_scene, self.env.arms[index].robot.get_joint_positions(), getattr(self, 'predicted_grips', {}), getattr(self, 'predicted_attachments', {}), getattr(self.env, 'step_count', 0), predicted=dict(lock=self.predicted_lock, key=getattr(self, 'predicted_key', None), joints=self.predicted_joints))
            rejected = getattr(self, '_preflight_rejections', {})
            if cache_key in rejected:
                self.env.result['preflight_failure_cache_hits'] = self.env.result.get('preflight_failure_cache_hits', 0) + 1
                raise RuntimeError('Repeated preflight search rejection: ' + rejected[cache_key])
        try:
            graph = self.planner.use_graph_planner
            try:
                self.planner.use_graph_planner = False
                try:
                    try:
                        path = super().plan_pose(index, current, position, orientation, phase, carried)
                        self.validate_path(index, path, carried, phase)
                    except RuntimeError:
                        from .route_repair import transit_waypoints
                        alternatives = transit_waypoints(self.env, index, current, position, orientation, phase)
                        if not alternatives:
                            raise
                        last_error = None
                        for waypoints in alternatives:
                            segments = []
                            start = np.asarray(current).copy()
                            try:
                                for (waypoint, rotation) in waypoints:
                                    if check is not None:
                                        check(phase + '_transit_fallback')
                                    part = super().plan_pose(index, start, waypoint, rotation, phase, carried)
                                    self.validate_path(index, part, carried, phase)
                                    segments.append(part)
                                    start = part[-1]
                                path = np.vstack(segments)
                                self.env.result.setdefault('transit_route_repairs', []).append(dict(arm=index, phase=phase, waypoints=len(segments), native_planner=True))
                                break
                            except RuntimeError as exc:
                                last_error = exc
                        else:
                            raise last_error
                except RuntimeError:
                    self._pose_cache = []
                    if check is not None:
                        check(phase + '_graph_fallback')
                    self.planner.use_graph_planner = graph
                    path = super().plan_pose(index, current, position, orientation, phase, carried)
                    self.validate_path(index, path, carried, phase)
            finally:
                self.planner.use_graph_planner = graph
        except RuntimeError as exc:
            self._pose_cache = []
            recovered = False
            if getattr(self.env, 'planning_deadline', None) is None and 'cuRobo pose planning failed' in str(exc):
                from .seeded_replan import replan
                try:
                    path = replan(self, index, np.asarray(current), np.asarray(position), np.asarray(orientation), phase, carried)
                    recovered = True
                except (RuntimeError, ValueError) as seed_error:
                    self.env.result.setdefault('seeded_native_replan_failures', []).append(dict(arm=index, phase=phase, reason=str(seed_error)))
            if not recovered:
                deterministic = any((x in str(exc).lower() for x in ('actual self collision', 'mesh/table clearance', 'key envelope strikes', 'intersects native lock collider', 'axial insertion radial')))
                if cache_key is not None and deterministic:
                    if not hasattr(self, '_preflight_rejections'):
                        self._preflight_rejections = {}
                    self._preflight_rejections[cache_key] = str(exc)
                raise
        from .seeded_replan import retain
        retain(self, index, current, position, orientation, phase, carried, path)
        return path

    def plan_joints(self, index, current, goal, phase):
        check = getattr(self.env, 'check_planning_budget', None)
        if check is not None:
            check(phase)
        path = super().plan_joints(index, current, goal, phase)
        self.validate_path(index, path, None, phase)
        return path

    def validate_path(self, index, path, carried, phase):
        """Check real moving-link meshes against the uncut table at every knot."""
        q = np.broadcast_to(self.env.arms[index].robot.get_joint_positions(), (len(path), 8)).copy()
        if index in getattr(self, 'predicted_grips', {}):
            q[:, 6:] = self.predicted_grips[index]
        q[:, :6] = path
        frames = self.frames[index].batch(q)
        from .route_repair import require_robot_clutter_clear
        require_robot_clutter_clear(self, index, frames, phase)
        table = self.env.layout['Table']
        table_r = quaternion_matrix_wxyz(table['default_ori'])
        half = np.array(table['scale']) / 2
        center = np.array(table['default_pos'])

        def bounds(points):
            local = (points - center) @ table_r
            (lo, hi) = (local.min(1), local.max(1))
            over = np.all(hi[:, :2] >= -half[:2], axis=1) & np.all(lo[:, :2] <= half[:2], axis=1)
            return (lo, hi, over)

        def require(points, label, allowance):
            (lo, hi, over) = bounds(points)
            bad = over & (lo[:, 2] < half[2] + allowance)
            if np.any(bad):
                knot = int(np.flatnonzero(bad)[0])
                clearance = float(lo[knot, 2] - half[2])
                raise RuntimeError(f'{phase}: actual {label} mesh/table clearance {clearance:.6f}m at knot{knot}')
        world_meshes = {}
        for (link, points) in self.meshes.items():
            frame = frames[link]
            world = np.einsum('vj,nij->nvi', points, frame[:, :3, :3]) + frame[:, None, :3, 3]
            world_meshes[link] = world
            if link != 'base_link':
                require(world, link, -0.0005)
        for (first, second) in getattr(self, 'self_pairs', []):
            if not hasattr(self, 'mesh_planes'):
                from scipy.spatial import ConvexHull
                self.mesh_planes = {link: ConvexHull(points).equations for (link, points) in self.meshes.items()}
            (a, b) = (world_meshes[first], world_meshes[second])
            overlaps = np.all(a.max(1) >= b.min(1), axis=1) & np.all(b.max(1) >= a.min(1), axis=1)
            for knot in np.flatnonzero(overlaps):
                depth = convex_penetration(a[knot], b[knot], transform_planes(self.mesh_planes[first], frames[first][knot]), transform_planes(self.mesh_planes[second], frames[second][knot]))
                if depth > 0.0005:
                    raise RuntimeError(f'{phase}: actual self collision {first}/{second} interior radius {depth:.6f}m at knot{int(knot)}')
        if phase == 'retreat_after_release_slot':
            from .planning_geometry import object_collision_points
            from .planning_repairs import validate_released_geometry
            components = object_collision_points(self.env, 'slot', separate=True)
            if self.predicted_lock is not None:
                (lp, lr) = self.predicted_lock
            else:
                (lp, lq) = self.env.object_pose('slot')
                lr = quaternion_matrix_wxyz(lq)
            validate_released_geometry(world_meshes, components, lp, lr)
            self.env.result.setdefault('release_mesh_checks', 0)
            self.env.result['release_mesh_checks'] += 1
        predicted = getattr(self, 'predicted_attachments', {})
        if carried in ('key', 'slot') and (carried in self.env.grasp_references or carried in predicted):
            arm = self.env.arms[index]
            (p, q_obj) = self.env.object_pose(carried)
            (rel_p, rel_r) = predicted[carried] if carried in predicted else self.env._object_in_tool(arm, p, q_obj)
            frame = frames['link6']
            r = frame[:, :3, :3] @ rel_r
            p = frame[:, :3, 3] + np.einsum('nij,j->ni', frame[:, :3, :3], rel_p)
            points = self.env.key_collision_hull if carried == 'key' else slot_collision_points(self.env)
            world = np.einsum('vj,nij->nvi', points, r) + p[:, None, :]
            from .route_repair import require_visible_path
            require_visible_path(self.env, world, carried, phase)
            from .route_repair import require_clutter_clear_path
            require_clutter_clear_path(self.env, world, carried, phase)
            recovering = carried == 'slot' and phase == 'recover_open_lock_from_table'
            require(world, carried, -0.0005 if recovering or phase.startswith(('trial_lift', 'set_down_open_lock_contact')) else 0.003)
            if recovering:
                from .cleanup import validate_table_liftoff
                (lo, _, _) = bounds(world)
                validate_table_liftoff((p - center) @ table_r, table_r.T @ r, lo[:, 2] - half[2])
            if carried == 'key' and (not phase.startswith(('insert_key', 'turn_key'))):
                if self.predicted_lock is not None:
                    (lp, lr) = self.predicted_lock
                else:
                    (lp, lq) = self.env.object_pose('slot')
                    lr = quaternion_matrix_wxyz(lq)
                local = (world - lp) @ lr
                (lo, hi) = (local.min(1), local.max(1))
                hit = np.all(hi >= np.array([-0.045, -0.0327, 0]) - 0.0005, axis=1) & np.all(lo <= np.array([0.045, 0.084, 0.0463]) + 0.0005, axis=1)
                if np.any(hit):
                    raise RuntimeError(f'{phase}: key envelope strikes lock before insertion')
            (low, high) = (world.min(1), world.max(1))
            proxies = self.env.result['native_collision_proxies'][str(index)]
            other = 1 - index
            other_q = self.env.arms[other].robot.get_joint_positions().copy()
            if other in self.predicted_joints:
                other_q[:6] = self.predicted_joints[other]
            if other in getattr(self, 'predicted_grips', {}):
                other_q[6:] = self.predicted_grips[other]
            other_frames = self.frames[other](other_q)
            for proxy in proxies.values():
                if not proxy['object'].startswith('other_arm/'):
                    continue
                hit = np.all(high >= np.array(proxy['world_low_m']) - 0.001, axis=1) & np.all(low <= np.array(proxy['world_high_m']) + 0.001, axis=1)
                if not np.any(hit):
                    continue
                link = proxy['object'].split('/', 1)[1]
                if link not in self.meshes:
                    raise RuntimeError(f"{phase}: held payload intersects {proxy['object']} collision proxy")
                other_frame = other_frames[link]
                collider = self.meshes[link] @ other_frame[:3, :3].T + other_frame[:3, 3]
                for knot in np.flatnonzero(hit):
                    depth = convex_penetration(world[knot], collider)
                    if depth > 0.0005:
                        raise RuntimeError(f"{phase}: carried {carried} strikes {proxy['object']} convex interior radius {depth:.6f}m at knot{int(knot)}")
        self.env.result.setdefault('physical_path_checks', []).append(dict(arm=index, phase=phase, knots=len(path), moving_link_table=True, self_collision_mesh=True, carried=carried, passed=True))
