"""T02 native-scene cuRobo routes and task-specific carried-mug checks."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import itertools
import time
import copy
import numpy as np
from scipy.spatial.transform import Rotation
from core.common.curobo_planning import resample_path
from core.common.curobo_scene import boxes_overlap
from core.common.native_curobo import NativeCuroboBackend
from core.common.native_x5 import NativeX5Arm
from t02_planning import rotation, CachedNominalFailure, TCP, check_planning_budget, PlanningBudgetExceeded
from t02_control import carry_pose_targets, phase_policy
from t02_execution_policy import has_hard_scene
from t02_replay_timing import execution_duration

def hard_self_collision_config(robot_config):
    """Keep native spheres, but stop permitting arm self penetration on Hard."""
    config = copy.deepcopy(robot_config)
    kinematics = config['robot_cfg']['kinematics']
    buffers = kinematics.setdefault('self_collision_buffer', {})
    for link in kinematics['collision_link_names']:
        buffers[link] = max(0.0, buffers.get(link, 0.0))
    return config

class PayloadSurfaceCheck:
    """Keep the cup's apertures when refining a fixture broad-phase hit."""

    def __init__(self, triangles):
        import trimesh
        self.trimesh = trimesh
        triangles = np.asarray(triangles, dtype=float)
        self.triangles = triangles
        self.low = triangles.min(axis=(0, 1))
        self.high = triangles.max(axis=(0, 1))
        self.manager = trimesh.collision.CollisionManager()
        self.manager.add_object('payload', self.mesh(triangles))

    def mesh(self, triangles):
        return self.trimesh.Trimesh(vertices=triangles.reshape(-1, 3), faces=np.arange(triangles.size // 3).reshape(-1, 3), process=False)

    def intersects(self, position, orientation, fixture_triangles):
        local = (np.asarray(fixture_triangles) - position) @ orientation
        near = np.all((local.min(axis=1) <= self.high) & (local.max(axis=1) >= self.low), axis=1)
        return bool(np.any(near) and self.manager.in_collision_single(self.mesh(local[near])))

def box_intersects_triangles(position, orientation, bounds, triangles, limits=None):
    """Test an oriented mug box against the actual holder collision surface."""
    if len(triangles) == 0:
        return False
    if limits is not None:
        corners = np.array(list(itertools.product(*zip(bounds[0], bounds[1]))))
        world_corners = corners @ orientation.T + position
        (low, high) = (world_corners.min(axis=0), world_corners.max(axis=0))
        (triangle_low, triangle_high) = limits
        near = np.all((triangle_low <= high) & (triangle_high >= low), axis=1)
        triangles = triangles[near]
        if len(triangles) == 0:
            return False
    center = position + orientation @ np.asarray(bounds).mean(axis=0)
    half = (np.asarray(bounds)[1] - np.asarray(bounds)[0]) / 2
    vertices = (np.asarray(triangles) - center) @ orientation
    if not np.any(np.all((vertices.min(axis=1) <= half) & (vertices.max(axis=1) >= -half), axis=1)):
        return False
    vertices = vertices[np.all((vertices.min(axis=1) <= half) & (vertices.max(axis=1) >= -half), axis=1)]
    edges = np.roll(vertices, -1, axis=1) - vertices
    normals = np.cross(edges[:, 0], edges[:, 1])
    plane = np.abs(np.einsum('ij,ij->i', normals, vertices[:, 0]))
    valid = plane <= np.abs(normals) @ half + 1e-12
    for axis in np.eye(3):
        for edge in range(3):
            separating = np.cross(edges[:, edge], axis)
            projection = np.einsum('ntj,nj->nt', vertices, separating)
            radius = np.abs(separating) @ half
            valid &= (projection.min(axis=1) <= radius + 1e-12) & (projection.max(axis=1) >= -radius - 1e-12)
    return bool(np.any(valid))

def surface_cover_cells(triangles, pitch=0.008):
    """Conservative voxel cover of every triangle; preserve assembly openings."""
    triangles = np.asarray(triangles, dtype=float)
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3) or (not np.isfinite(triangles).all()):
        raise ValueError('Invalid fixture triangles')
    leaves = []
    pending = triangles
    for _ in range(16):
        span = np.ptp(pending, axis=1)
        small = np.all(span <= pitch, axis=1)
        leaves.append(pending[small])
        large = pending[~small]
        if not len(large):
            break
        (a, b, c) = (large[:, 0], large[:, 1], large[:, 2])
        (ab, bc, ca) = ((a + b) / 2, (b + c) / 2, (c + a) / 2)
        pending = np.concatenate([np.stack(v, axis=1) for v in [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]])
    else:
        raise ValueError('Fixture subdivision did not converge')
    triangles = np.concatenate(leaves)
    low = np.floor(triangles.min(axis=1) / pitch).astype(int)
    high = np.floor(triangles.max(axis=1) / pitch).astype(int)
    offsets = np.array(list(itertools.product((0, 1), repeat=3)))
    cells = low[:, None, :] + offsets[None, :, :]
    valid = np.all(cells <= high[:, None, :], axis=2)
    indices = np.unique(cells[valid], axis=0)
    return (indices + 0.5) * pitch

class T02CuroboBackend(NativeCuroboBackend):
    TRIAL_LIFT_TABLE_TOLERANCE_M = 0.01

    @staticmethod
    def _matches_object(name, label):
        value = str(name)
        return value == label or value.startswith(label + '_') or '/' + label in value or (label in value)

    def __init__(self, episode):
        planner = episode.manager.planner[episode.manager.robot_list[0].robot_name]
        if has_hard_scene(episode.metadata):
            planner.use_graph_planner = True
        if episode.metadata.get('hard_route_repair_v48'):
            planner.use_cuda_graph = False
        planner.robot_cfg = hard_self_collision_config(planner.robot_cfg)
        episode.result['hard_self_collision_model'] = dict(policy='nonnegative native self-collision buffers; native exclusions preserved', sphere_topology_preserved=True, kinematics=copy.deepcopy(planner.robot_cfg['robot_cfg']['kinematics']))
        super().__init__(episode)
        if has_hard_scene(episode.metadata):
            episode.result['planner_runtime_safety'] = dict(cuda_graph_capture=bool(getattr(planner, 'use_cuda_graph', True)), joint_cuda_graph_capture=False, graph_route_search=True, isolated_joint_planner=True, scope='this T02 planner instance only', reason='use separate pose and joint planners and avoid CUDA Graph capture during joint trajectory metrics')
        episode.result['hard_global_route_search'] = bool(has_hard_scene(episode.metadata) and self.planner.use_graph_planner)
        episode.result['collision_scope'] = 'native cuRobo self/table and measured task/fixture/other-arm proxies; carried mug checked against table and proxy obstacles, with cup-holder box hits confirmed against its USD collision triangles; cup-holder proxy omitted during final peg threading and post-placement withdrawal, then checked by task success guards; released mug and hook fixture proxies omitted during withdrawal to permit brief contact'

    def gravity_threading(self):
        mug = self.env.metadata.get('objects', {}).get('mug0', {})
        return has_hard_scene(self.env.metadata) and int(mug.get('category_idx', -1)) == 7

    def fixture_contact_allowed(self, phase):
        if self.gravity_threading() and phase in ('thread_handle', 'seat_handle'):
            return False
        return phase in ('thread_handle', 'seat_handle', 'withdraw_from_rim') or (phase == 'align_peg' and (not has_hard_scene(self.env.metadata)))

    def exclude_obstacle(self, name, carried, phase):
        if carried and self._matches_object(name, carried):
            return True
        if self._matches_object(name, 'mug0') and phase in ('enter_frame', 'approach_rim', 'approach_body'):
            return True
        if self._matches_object(name, 'mug0') and phase == 'withdraw_from_rim':
            return True
        return self._matches_object(name, 'cup_holder') and self.fixture_contact_allowed(phase)

    def score_hook_grasp(self, candidate):
        """Rank nominal grasp endpoints with native collision-aware IK only."""
        index = candidate['arm']
        arm = self.env.arms[index]
        category = self.env.metadata['objects']['mug0']['category_idx']
        hole = np.asarray(self.env.geometry['mugs'][str(category)]['hole_center_local_m'])
        grasp = np.asarray(candidate['grasp_local_m'])
        local_tool = np.asarray(candidate['tool_rotation_in_object'])
        base = arm.kine.base
        current = self.planner._build_joint_state(arm.robot.get_joint_positions()[arm.arm])
        motion = self.planner.motion_planner
        families = [(sign, twist) for sign in (1, -1) for twist in (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 180.0)]
        if candidate.get('orientation_strategy') == 'simple_quarter_turn':
            families = [(1, 0.0)]
        feasible = np.ones(len(families), dtype=bool)
        for phase in ('move_in_front_of_hook', 'align_peg', 'seat_handle'):
            check_planning_budget(self, 'endpoint_rank_' + phase, ranking=True)
            point = next((p for p in candidate['waypoints'] if p['phase'] == phase))
            nominal = rotation(point['object_quaternion_wxyz'])
            hole_world = np.asarray(point['object_position_m']) + nominal @ hole
            self.refresh(index, 'mug0', phase)
            for (i, (sign, twist)) in enumerate(families):
                check_planning_budget(self, 'endpoint_rank_' + phase, ranking=True)
                if not feasible[i]:
                    continue
                equivalent = nominal if sign == 1 else nominal @ Rotation.from_euler('x', np.pi).as_matrix()
                object_r = Rotation.from_rotvec(equivalent[:, 1] * np.deg2rad(twist)).as_matrix() @ equivalent
                tool_r = object_r @ local_tool
                tool_p = hole_world + object_r @ (grasp - hole) - tool_r @ TCP
                position = base[:3, :3].T @ (tool_p - base[:3, 3]) + np.asarray(self.planner.frame_bias)
                orientation = base[:3, :3].T @ tool_r
                quaternion = np.roll(Rotation.from_matrix(orientation).as_quat(), 1)
                result = motion.ik_solver.solve_pose(goal_tool_poses=self.planner._build_goal_pose(position, quaternion), current_state=current, return_seeds=motion.trajopt_solver.config.num_seeds)
                feasible[i] = result.success is not None and bool(result.success.any().item())
            if not np.any(feasible):
                break
        return dict(reachable=bool(np.any(feasible)), feasible_goal_families=[dict(normal_sign=sign, twist_deg=twist, hook_axis_twist_deg=round(float(twist * np.dot((nominal if sign == 1 else nominal @ Rotation.from_euler('x', np.pi).as_matrix())[:, 1], candidate.get('hook_axis_world', nominal[:, 1]))), 6)) for ((sign, twist), valid) in zip(families, feasible) if valid], check='native_endpoint_ik_ranking_only_not_carried_path_certification')

    def scene(self, index, carried, phase=None):
        if phase is None:
            phase = getattr(self, '_joint_plan_phase', None)
        step = getattr(self.env, 'step_count', 0)
        if getattr(self, '_scene_cache_step', None) != step:
            self._scene_cache_step = step
            self._static_scene_cache = {}
        scene_key = (index, carried, self.exclude_obstacle('mug0', carried, phase), self.exclude_obstacle('cup_holder', carried, phase))
        self._current_scene_token = (step, scene_key)
        if scene_key in self._static_scene_cache:
            (model, proxies) = self._static_scene_cache[scene_key]
            self.env.result['native_collision_proxies'][str(index)] = proxies
            return model
        model = super().scene(index, carried, phase)
        from pxr import Usd, UsdGeom
        from core.common.native_curobo import geometry_collision_paths
        from core.common.curobo_planning import quaternion
        base = self.env.arms[index].kine.base
        base_quaternion = quaternion(base[:3, :3].T)
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
        proxies = self.env.result['native_collision_proxies'][str(index)]
        for (name, root) in getattr(self.env, 'hard_clutter_paths', {}).items():
            for (number, path) in enumerate(geometry_collision_paths(self.stage, root)):
                box = cache.ComputeWorldBound(self.stage.GetPrimAtPath(path)).ComputeAlignedRange()
                (low, high) = (np.array(box.GetMin()), np.array(box.GetMax()))
                if not np.isfinite([low, high]).all():
                    raise ValueError('Invalid Hard obstacle bounds: ' + path)
                key = f'obstacle_hard_{name}_{number}'
                center = base[:3, :3].T @ ((low + high) / 2 - base[:3, 3])
                model.setdefault('cuboid', {})[key] = dict(dims=np.maximum(high - low, 0.0001).tolist(), pose=center.tolist() + base_quaternion)
                proxies[key] = dict(object='hard/' + name, prim_path=path, world_low_m=low.tolist(), world_high_m=high.tolist(), carried=False)
        if has_hard_scene(self.env.metadata):
            fixture = [key for (key, proxy) in proxies.items() if self._matches_object(proxy['object'], 'cup_holder')]
            if fixture:
                if not hasattr(self, '_fixture_surface_centers'):
                    paths = set()
                    for key in fixture:
                        paths.update(geometry_collision_paths(self.stage, proxies[key]['prim_path']))
                    surfaces = []
                    for path in sorted(paths):
                        surface = self.holder_collision_triangles(path)
                        if surface is not None:
                            surfaces.append(surface[0])
                    if not surfaces:
                        raise RuntimeError('No holder surface for conservative proxy refinement')
                    self._fixture_surface_centers = surface_cover_cells(np.concatenate(surfaces))
                for key in fixture:
                    model['cuboid'].pop(key, None)
                exempt = self.exclude_obstacle('cup_holder', carried, phase)
                for (number, world) in enumerate(self._fixture_surface_centers):
                    center = np.array([100.0, 100.0, 100.0]) if exempt else base[:3, :3].T @ (world - base[:3, 3])
                    model['cuboid'][f'holder_surface_{number}'] = dict(dims=[0.008] * 3, pose=center.tolist() + base_quaternion)
                self.env.result['fixture_proxy_refinement'] = dict(geometry='conservative complete triangle-surface voxel cover', pitch_m=0.008, cuboids=len(self._fixture_surface_centers), original_assembly_boxes_replaced=len(fixture), payload_triangle_checks_preserved=True)
        self._static_scene_cache[scene_key] = (model, proxies)
        return model

    def refresh(self, index, carried, phase=None):
        from curobo.scene import Scene
        self.active_scene = self.scene(index, carried, phase)
        token = self._current_scene_token
        if token != getattr(self, '_uploaded_scene_token', None):
            self.planner.motion_planner.update_world(Scene.create(self.active_scene))
            self._uploaded_scene_token = token

    def plan_joints(self, index, current, goal, phase=''):
        previous = getattr(self, '_joint_plan_phase', None)
        self._joint_plan_phase = phase
        pose_planner = None
        joint_planner = None
        try:
            if has_hard_scene(self.env.metadata):
                self.refresh(index, None, phase)
                original_model = self.planner.scene_model
                original_cuda_graph = self.planner.use_cuda_graph
                try:
                    self.planner.scene_model = self.active_scene
                    # Joint trajectory metrics reported CUDA error 700 during graph capture.
                    self.planner.use_cuda_graph = False
                    config = self.planner._build_motion_planner_cfg(1)
                finally:
                    self.planner.scene_model = original_model
                    self.planner.use_cuda_graph = original_cuda_graph
                pose_planner = self.planner.motion_planner
                joint_planner = type(pose_planner)(config)
                self.planner.motion_planner = joint_planner
                self._uploaded_scene_token = None
            return super().plan_joints(index, current, goal, phase)
        finally:
            if pose_planner is not None:
                self.planner.motion_planner = pose_planner
                self._uploaded_scene_token = None
            if joint_planner is not None:
                joint_planner.destroy()
            self._joint_plan_phase = previous

    def plan_pose(self, index, current, position, orientation, phase, carried=None):
        from t02_endpoint_diagnostics import observe_graph_endpoints
        graph = getattr(getattr(getattr(self, 'planner', None), 'motion_planner', None), 'graph_planner', None)
        output_dir = getattr(getattr(self.env, 'args', None), 'output_dir', None)
        if graph is not None and output_dir is not None:
            observe_graph_endpoints(graph, output_dir)
            graph._t02_endpoint_context = dict(phase=phase, arm=index, goal_position_m=np.asarray(position).tolist(), carried=carried is not None)
        path = super().plan_pose(index, current, position, orientation, phase, carried)
        if carried is None and phase in ('enter_frame', 'approach_body', 'approach_rim'):
            goal = self.env.arms[index].kine.nearest_equivalent(path[-1], current)
            if np.max(np.abs(goal - path[-1])) > np.pi:
                revised = self.plan_joints(index, current, goal, phase)
                original_pose = self.env.arms[index].kine.fk(path[-1])
                revised_pose = self.env.arms[index].kine.fk(revised[-1])
                if not np.allclose(original_pose, revised_pose, atol=0.0001, rtol=0.0):
                    raise RuntimeError('Pregrasp winding correction changed the tool pose')
                self.env.result.setdefault('pregrasp_winding_corrections', []).append(dict(arm=index, phase=phase, original_goal_rad=path[-1].tolist(), equivalent_goal_rad=goal.tolist(), planner='curobo_joint_space'))
                path = revised
        return path

    def holder_collision_triangles(self, path):
        """Cache world-space triangles from the measured USD collision mesh."""
        if not hasattr(self, '_holder_mesh_cache'):
            self._holder_mesh_cache = {}
        if path not in self._holder_mesh_cache:
            from pxr import Gf, Usd, UsdGeom
            prim = self.stage.GetPrimAtPath(path)
            if not prim.IsA(UsdGeom.Mesh):
                from core.common.native_curobo import geometry_collision_paths
                surfaces = []
                for child in geometry_collision_paths(self.stage, path):
                    if child == path:
                        continue
                    surface = self.holder_collision_triangles(child)
                    if surface is not None:
                        surfaces.append(surface[0])
                if surfaces:
                    triangles = np.concatenate(surfaces)
                    self._holder_mesh_cache[path] = (triangles, (triangles.min(axis=1), triangles.max(axis=1)))
                else:
                    self._holder_mesh_cache[path] = None
            else:
                mesh = UsdGeom.Mesh(prim)
                transform = UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)
                points = np.asarray([transform.Transform(Gf.Vec3d(*point)) for point in mesh.GetPointsAttr().Get()], dtype=float)
                counts = mesh.GetFaceVertexCountsAttr().Get()
                indices = mesh.GetFaceVertexIndicesAttr().Get()
                faces = []
                offset = 0
                for count in counts:
                    face = indices[offset:offset + count]
                    faces.extend(((face[0], face[i], face[i + 1]) for i in range(1, count - 1)))
                    offset += count
                triangles = points[np.asarray(faces, dtype=int)]
                self._holder_mesh_cache[path] = (triangles, (triangles.min(axis=1), triangles.max(axis=1)))
        return self._holder_mesh_cache[path]

    def payload_hits_fixture(self, position, orientation, bounds, surface, phase):
        if not box_intersects_triangles(position, orientation, bounds, *surface):
            return False
        refine = phase == 'align_peg' or (self.gravity_threading() and phase in ('thread_handle', 'seat_handle'))
        if not refine or not has_hard_scene(self.env.metadata):
            return True
        return self.payload_surface_check().intersects(position, orientation, surface[0])

    def payload_surface_check(self):
        if not hasattr(self, '_payload_surface_check'):
            from pathlib import Path
            from types import SimpleNamespace
            from pxr import Usd
            source = Path(self.env.args.output_dir) / 'mug_thin_collision.usda'
            stage = Usd.Stage.Open(str(source))
            if stage is None:
                raise RuntimeError('Missing alignment payload collision mesh: ' + str(source))
            reader = object.__new__(T02CuroboBackend)
            reader.env = SimpleNamespace(stage=stage)
            mesh = reader.holder_collision_triangles('/root')
            if mesh is None:
                raise RuntimeError('Missing alignment payload collision triangles')
            scale = np.asarray(self.env.metadata['objects']['mug0']['scale'])
            self._payload_surface_check = PayloadSurfaceCheck(mesh[0] * scale)
            self.env.result['align_payload_mesh_check'] = dict(source=str(source), scale=scale.tolist(), apertures_preserved=True)
        return self._payload_surface_check

    def handle_half_thickness(self, geometry):
        vertices = self.payload_surface_check().triangles.reshape(-1, 3)
        handle = vertices[vertices[:, 0] > geometry['hole_center_local_m'][0]]
        if not len(handle):
            raise RuntimeError('Missing handle mesh for passage thickness')
        half = float(np.max(np.abs(handle[:, 1] - geometry['hole_center_local_m'][1])))
        if half <= 0.0:
            raise RuntimeError('Invalid handle passage thickness')
        self.env.result['handle_passage_geometry'] = dict(half_thickness_y_m=half, source='scaled physical cup collision triangles beyond handle opening centre')
        return half

    def payload_hits_hard_clutter(self, position, orientation, prim_path):
        """Confirm a clutter proxy hit against authored collider geometry.

        Missing or unsupported colliders remain rejected. Materialize authored
        convex hulls; never replace a decomposed fixture by a guessed hull.
        """
        import trimesh
        from audit_penetration import pair_finding
        if not hasattr(self, '_hard_clutter_payload_mesh'):
            from pathlib import Path
            from types import SimpleNamespace
            from pxr import Usd
            source = Path(self.env.args.output_dir) / 'mug_thin_collision.usda'
            stage = Usd.Stage.Open(str(source))
            if stage is None:
                raise RuntimeError('Missing payload collision mesh: ' + str(source))
            reader = object.__new__(T02CuroboBackend)
            reader.env = SimpleNamespace(stage=stage)
            surface = reader.holder_collision_triangles('/root')
            if surface is None:
                raise RuntimeError('Missing payload collision triangles')
            triangles = surface[0] * np.asarray(self.env.metadata['objects']['mug0']['scale'])
            self._hard_clutter_payload_mesh = trimesh.Trimesh(triangles.reshape(-1, 3), np.arange(len(triangles) * 3).reshape(-1, 3), process=True)
        if not hasattr(self, '_hard_clutter_mesh_cache'):
            self._hard_clutter_mesh_cache = {}
        if prim_path not in self._hard_clutter_mesh_cache:
            from core.common.native_curobo import geometry_collision_paths
            parts = []
            for path in geometry_collision_paths(self.stage, prim_path):
                prim = self.stage.GetPrimAtPath(path)
                approximation = prim.GetAttribute('physics:approximation').Get()
                surface = self.holder_collision_triangles(path)
                if surface is None or approximation not in (None, 'none', 'convexHull'):
                    return True
                triangles = surface[0]
                mesh = trimesh.Trimesh(triangles.reshape(-1, 3), np.arange(len(triangles) * 3).reshape(-1, 3), process=True)
                parts.append(mesh.convex_hull if approximation == 'convexHull' else mesh)
            if not parts:
                return True
            self._hard_clutter_mesh_cache[prim_path] = parts
        payload = self._hard_clutter_payload_mesh.copy()
        transform = np.eye(4)
        (transform[:3, :3], transform[:3, 3]) = (orientation, position)
        payload.apply_transform(transform)
        return any((pair_finding(payload, mesh) is not None for mesh in self._hard_clutter_mesh_cache[prim_path]))

    def check_path(self, index, path, phase, relative=None):
        if relative is None:
            return
        arm = self.env.arms[index]
        mug = self.env.metadata['objects']['mug0']
        geometry = self.env.geometry['mugs'][str(mug['category_idx'])]
        bounds = np.array([geometry['bounds_min_m'], geometry['bounds_max_m']], dtype=float)
        collision_skin = 0.002
        bounds[0] += collision_skin
        bounds[1] -= collision_skin
        corners = np.array(list(itertools.product(*zip(bounds[0], bounds[1]))))
        (rel_p, rel_r) = relative
        base = arm.kine.base
        lifting = phase in ('lift', 'trial_lift_grasp_15mm', 'trial_lift_grasp_extra_10mm')
        initial_bottom = None
        proxy_map = self.env.result.get('native_collision_proxies', {}).get(str(index), {})
        holder_surfaces = []
        if not self.fixture_contact_allowed(phase):
            paths = {proxy['prim_path'] for proxy in proxy_map.values() if self._matches_object(proxy.get('object'), 'cup_holder')}
            for holder_path in sorted(paths):
                surface = self.holder_collision_triangles(holder_path)
                if surface is None:
                    raise RuntimeError('Missing carried-mug holder collision surface: ' + holder_path)
                holder_surfaces.append(surface)
        indices = np.unique(np.r_[np.arange(0, len(path), max(1, len(path) // 160)), len(path) - 1])
        for sample in indices:
            transform = arm.kine.fk(path[sample])
            world_p = transform[:3, 3] + transform[:3, :3] @ rel_p
            world_r = transform[:3, :3] @ rel_r
            camera_geometry = getattr(self.env, '_carry_camera_geometry', None)
            if camera_geometry is not None:
                from t02_camera_layout import project_world
                (vertices, camera) = camera_geometry
                (pixels, depth) = project_world(vertices @ world_r.T + world_p, camera)
                (width, height) = camera.resolution
                if has_hard_scene(self.env.metadata):
                    from t02_camera_layout import mug_motion_view
                    category = self.env.metadata['objects']['mug0']['category_idx']
                    view = mug_motion_view(vertices, world_p, world_r, self.env.geometry['mugs'][str(category)], camera)
                    outside = not view['passed']
                else:
                    view = {}
                    outside = np.any(depth <= camera.clipping_range_m[0]) or np.any(pixels < 2.0) or np.any(pixels > [width - 2.0, height - 2.0])
                if outside:
                    raise ValueError(f'{phase}: carried mug outside recording camera along cuRobo route; {view}')
            bottom = float((corners @ world_r.T + world_p)[:, 2].min())
            if initial_bottom is None:
                initial_bottom = bottom
            minimum = initial_bottom - self.TRIAL_LIFT_TABLE_TOLERANCE_M if lifting else 0.7648
            if bottom < minimum:
                raise ValueError(f'{phase}: cuRobo carried mug intersects table ({bottom:.6f} m)')
            if any((self.payload_hits_fixture(world_p, world_r, bounds, surface, phase) for surface in holder_surfaces)):
                from t02_endpoint_diagnostics import append_diagnostic
                append_diagnostic(getattr(getattr(self.env, 'args', None), 'output_dir', None), dict(kind='payload_fixture_surface_intersection', phase=phase, arm=index, path_sample=int(sample), path_samples=len(path), mug_position_m=world_p.tolist(), mug_rotation_matrix=world_r.tolist(), joints_rad=np.asarray(path[sample]).tolist(), fixture='cup_holder', surface_refined=bool(phase == 'align_peg' or (self.gravity_threading() and phase in ('thread_handle', 'seat_handle')))))
                raise ValueError(f'{phase}: carried mug intersects cup_holder along cuRobo route')
            local_p = base[:3, :3].T @ (world_p - base[:3, 3])
            local_r = base[:3, :3].T @ world_r
            for (key, box) in self.active_scene.get('cuboid', {}).items():
                if not key.startswith('obstacle_'):
                    continue
                source = proxy_map.get(key, {}).get('object')
                if self._matches_object(source, 'mug0'):
                    continue
                if self._matches_object(source, 'cup_holder') and self.fixture_contact_allowed(phase):
                    continue
                half = np.maximum(np.asarray(box['dims'], dtype=float) / 2 - collision_skin, 0.0001)
                other_p = np.asarray(box['pose'][:3], dtype=float)
                other_r = Rotation.from_quat(np.roll(box['pose'][3:], -1)).as_matrix()
                if boxes_overlap(local_p, local_r, bounds, other_p, other_r, np.array([-half, half])):
                    if str(source).startswith('hard/'):
                        clutter_path = proxy_map.get(key, {}).get('prim_path', '')
                        if clutter_path and (not self.payload_hits_hard_clutter(world_p, world_r, clutter_path)):
                            self.env.result['hard_clutter_proxy_false_positives_refined'] = self.env.result.get('hard_clutter_proxy_false_positives_refined', 0) + 1
                            continue
                    if self._matches_object(source, 'cup_holder'):
                        from core.common.native_curobo import geometry_collision_paths
                        holder_path = proxy_map.get(key, {}).get('prim_path', '')
                        meshes = [self.holder_collision_triangles(path) for path in geometry_collision_paths(self.stage, holder_path)]
                        if meshes and all((mesh is not None for mesh in meshes)) and (not any((self.payload_hits_fixture(world_p, world_r, bounds, mesh, phase) for mesh in meshes))):
                            continue
                    raise ValueError(f'{phase}: carried mug intersects {source or key} along cuRobo route')
        if phase == 'lift' and len(path):
            transform = arm.kine.fk(path[-1])
            final_p = transform[:3, 3] + transform[:3, :3] @ rel_p
            final_r = transform[:3, :3] @ rel_r
            final_bottom = float((corners @ final_r.T + final_p)[:, 2].min())
            if final_bottom - initial_bottom < 0.04:
                raise ValueError('lift: cuRobo endpoint raises the mug less than 40 mm')

    def check_aperture_goal(self, candidate):
        """Reject impossible free-space goals before solving the robot route."""
        index = candidate['arm']
        proxy_map = self.env.result.get('native_collision_proxies', {}).get(str(index), {})
        paths = {proxy['prim_path'] for proxy in proxy_map.values() if self._matches_object(proxy.get('object'), 'cup_holder')}
        if not paths:
            raise RuntimeError('align_peg: missing holder proxies for aperture goal check')
        mug = self.env.metadata['objects']['mug0']
        geometry = self.env.geometry['mugs'][str(mug['category_idx'])]
        bounds = np.array([geometry['bounds_min_m'], geometry['bounds_max_m']])
        cache = getattr(self, '_aperture_goal_mesh_cache', None)
        if cache is None:
            self._aperture_goal_mesh_cache = cache = {}
        for point in candidate['waypoints']:
            if point['phase'] not in ('move_in_front_of_hook', 'align_peg', 'thread_handle', 'seat_handle'):
                continue
            camera_geometry = getattr(self.env, '_carry_camera_geometry', None)
            if camera_geometry is not None and point['phase'] != 'move_in_front_of_hook':
                from t02_camera_layout import mug_motion_view
                (vertices, camera) = camera_geometry
                view = mug_motion_view(vertices, np.asarray(point['object_position_m']), rotation(point['object_quaternion_wxyz']), geometry, camera)
                if not view['passed']:
                    raise ValueError(point['phase'] + ': nominal cup goal outside recording camera; ' + str(view))
            for path in paths:
                surface = self.holder_collision_triangles(path)
                if surface is None:
                    raise RuntimeError('align_peg: missing holder triangle surface')
                key = (path, tuple(np.round(np.r_[point['object_position_m'], point['object_quaternion_wxyz']], 8)))
                if key not in cache:
                    cache[key] = self.payload_hits_fixture(np.asarray(point['object_position_m']), rotation(point['object_quaternion_wxyz']), bounds, surface, 'align_peg')
                if cache[key]:
                    raise ValueError(point['phase'] + ': nominal cup goal intersects holder mesh')

    def solve_candidate(self, candidate, waypoint_count=None):
        from t02_planning import check_planning_budget, PlanningBudgetExceeded
        check_planning_budget(self, 'candidate_start')
        index = candidate['arm']
        arm = self.env.arms[index]
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        relative = None
        (segments, endpoints) = ([], [])
        waypoints = candidate['waypoints'][:waypoint_count]
        full_route = waypoint_count is None
        if full_route:
            expanded = list(waypoints[:2])
            trial = dict(waypoints[1], phase='trial_lift_grasp_15mm')
            trial['ee_position_m'] = (np.asarray(trial['ee_position_m']) + [0, 0, 0.015]).tolist()
            expanded.append(trial)
            expanded.extend(waypoints[2:])
            waypoints = expanded
        for (number, point) in enumerate(waypoints):
            check_planning_budget(self, point['phase'])
            if getattr(self, 'aperture_search_deadline', None) is not None and time.monotonic() >= self.aperture_search_deadline:
                raise ValueError('align_peg: aperture search time budget exhausted')
            phase = point['phase']
            carried = 'mug0' if number >= 2 else None
            if carried and relative is None:
                transform = arm.kine.fk(q)
                state = self.env.states()['mug0']
                relative = (transform[:3, :3].T @ (np.asarray(state['position_m']) - transform[:3, 3]), transform[:3, :3].T @ rotation(state['quaternion_wxyz']))
            targets = [(np.asarray(point['ee_position_m']), rotation(point['ee_quaternion_wxyz']))]
            if carried and 'object_position_m' in point:
                transform = arm.kine.fk(q)
                (ep, er) = (transform[:3, 3], transform[:3, :3])
                (p, r) = (ep + er @ relative[0], er @ relative[1])
                policy = phase_policy(phase) if phase != 'lift' else None
                if policy is not None:
                    category = self.env.metadata['objects']['mug0']['category_idx']
                    feature = np.asarray(self.env.geometry['mugs'][str(category)]['hole_center_local_m']) if policy['mode'] == 'hook_alignment' else np.asarray(candidate['grasp_local_m'])
                    targets = carry_pose_targets(p, r, ep, er, np.asarray(point['object_position_m']), rotation(point['object_quaternion_wxyz']), feature, phase, orientation_target=rotation(point['object_quaternion_wxyz']) if policy['mode'] == 'hook_alignment' and (self.env.metadata.get('hard_layout_file') or self.env.metadata.get('source_hard_layout_file')) else None, continuous=bool(self.env.metadata.get('hard_layout_file') or self.env.metadata.get('source_hard_layout_file')))
            elif phase == 'orient_handle':
                start = arm.kine.fk(q)
                delta = Rotation.from_matrix(targets[0][1] @ start[:3, :3].T).as_rotvec()
                end = targets[0][0]
                count = max(1, int(np.ceil(np.linalg.norm(delta) / np.deg2rad(25))), int(np.ceil(np.linalg.norm(end - start[:3, 3]) / 0.05)))
                targets = [(start[:3, 3] + part / count * (end - start[:3, 3]), Rotation.from_rotvec(delta * part / count).as_matrix() @ start[:3, :3]) for part in range(1, count + 1)]
            camera_geometry = getattr(self.env, '_carry_camera_geometry', None)
            if carried and camera_geometry is not None and (phase in ('clear_pickup', 'orient_handle', 'clear_rack', 'move_in_front_of_hook')) and ('object_position_m' in point):
                from t02_camera_layout import frame_carry_targets
                try:
                    (targets, offset) = frame_carry_targets(*camera_geometry, p, r, ep, er, targets)
                except RuntimeError as exc:
                    raise ValueError(f'{phase}: {exc}') from exc
                if np.linalg.norm(offset) > 1e-07:
                    point['object_position_m'] = (np.asarray(point['object_position_m']) + offset).tolist()
                    point['ee_position_m'] = (np.asarray(point['ee_position_m']) + offset).tolist()
                    candidate.setdefault('nominal_camera_adjustments', []).append(dict(phase=phase, offset_world_m=offset.tolist(), layout_and_camera_unchanged=True))
            for (target_p, target_r) in targets:
                check_planning_budget(self, phase)
                payload = () if relative is None else tuple(np.round(np.r_[relative[0], relative[1].ravel()], 7))
                key = (index, phase, tuple(np.round(q, 7)), tuple(np.round(target_p, 7)), tuple(np.round(target_r.ravel(), 7)), payload)
                failures = getattr(self, '_nominal_failed_segments', None)
                if failures is None:
                    self._nominal_failed_segments = failures = {}
                if key in failures:
                    raise CachedNominalFailure(failures[key])
                successes = getattr(self, '_nominal_successful_segments', None)
                if successes is None:
                    self._nominal_successful_segments = successes = {}
                if key in successes:
                    path = successes[key]
                    candidate['nominal_segment_cache_hits'] = candidate.get('nominal_segment_cache_hits', 0) + 1
                else:
                    try:
                        path = self.plan_pose(index, q, target_p, target_r, phase, carried)
                        actual = arm.kine.fk(path[-1])
                        position_error = float(np.linalg.norm(actual[:3, 3] - target_p))
                        angle_error = float(np.degrees(np.linalg.norm(Rotation.from_matrix(target_r @ actual[:3, :3].T).as_rotvec())))
                        if position_error > 0.012 or angle_error > 6.0:
                            raise ValueError(f'{phase}: cuRobo endpoint residual {position_error * 1000:.1f} mm/{angle_error:.1f} deg')
                        if carried:
                            self.check_path(index, path, phase, relative)
                    except (RuntimeError, ValueError) as exc:
                        if isinstance(exc, PlanningBudgetExceeded):
                            raise
                        if not any((token in str(exc).lower() for token in ('cuda error', 'out of memory', 'illegal memory'))):
                            failures[key] = str(exc)
                        raise
                    successes[key] = path
                increments = np.diff(np.vstack([q, path]), axis=0)
                segments.append({'phase': phase, 'samples': len(path), 'planner': 'curobo', 'max_joint_increment_rad': float(np.abs(increments).max())})
                q = path[-1]
                endpoints.append(q.tolist())
        if not full_route:
            (lower, upper) = arm.kine.bounds[5]
            margin = min(float(q[5] - lower), float(upper - q[5]))
            candidate['pregrasp_wrist_margin_rad'] = margin
            if margin < 0.35:
                raise ValueError(f'pregrasp wrist has only {margin:.3f} rad before its joint limit')
        candidate.update(endpoint_joints_rad=endpoints, continuous_paths=segments, planner_backend='curobo', full_route_screened=full_route, online_curobo_phases=[p['phase'] for p in candidate['waypoints'][2:]], nominal_feature_path='shared_with_measured_execution')
        return candidate

class T02CuroboArm(NativeX5Arm):

    def move(self, pos, rot, seconds=2.0, grip=0.044, cartesian=True):
        backend = self.env.curobo_backend
        q = self.robot.get_joint_positions()[self.arm].copy()
        carried = self.env.names[self.target] if self.target is not None and grip < 0.043 and (self.phase not in ('enter_frame', 'approach_body', 'approach_rim')) else None
        path = backend.plan_pose(self.index, q, pos, rot, self.phase, carried)
        if carried:
            state = self.env.object_state(self.target)
            (ep, er) = self.pose()
            relative = (er.T @ (np.asarray(state['position_m']) - ep), er.T @ rotation(state['quaternion_wxyz']))
            backend.check_path(self.index, path, self.phase, relative)
        yield from self._execute_path(path, seconds, grip, carried is not None)
        (actual, orientation) = self.pose()
        error = float(np.linalg.norm(actual - pos))
        angle = float(np.degrees(np.linalg.norm(Rotation.from_matrix(rot @ orientation.T).as_rotvec())))
        if error > self.env.tracking_position_tolerance_m or angle > self.env.tracking_angle_tolerance_deg:
            raise RuntimeError(f'{self.phase}: cuRobo motor tracking error {error * 1000:.2f} mm/{angle:.2f} deg')

    def _execute_path(self, path, seconds, grip, carrying=False):
        requested_seconds = seconds
        motion_speed = getattr(getattr(self.env, 'args', None), 'motion_speed', 1.0)
        seconds = execution_duration(self.phase, seconds, carrying, motion_speed=motion_speed)
        if carrying and self.env.metadata.get('hard_route_repair_v48') and (self.phase in ('clear_pickup', 'clear_rack', 'orient_handle', 'move_in_front_of_hook')):
            seconds /= 0.75
        path = resample_path(path, int(np.ceil(seconds / self.env.physics_dt)))
        self.env.result.setdefault('curobo_motion_segments', []).append({'arm': self.index, 'phase': self.phase, 'samples': len(path), 'carrying_mug': carrying, 'requested_duration_s': requested_seconds, 'executed_duration_s': seconds, 'configured_motion_speed': motion_speed})
        for joints in path:
            self.command(joints, grip)
            yield
            if carrying:
                state = self.env.object_state(self.target)
                (ep, er) = self.pose()
                grasp = np.asarray(self.env.active_plan['grasp_local_m'])
                point = np.asarray(state['position_m']) + rotation(state['quaternion_wxyz']) @ grasp
                drift = float(np.linalg.norm(er.T @ (point - ep) - self.env.grasp_reference[self.index]))
                self.env.result['maximum_curobo_grasp_drift_m'] = max(self.env.result.get('maximum_curobo_grasp_drift_m', 0.0), drift)
                if drift > 0.015:
                    raise RuntimeError(f'{self.phase}: mug slipped {drift * 1000:.1f} mm during cuRobo motion')
        stable = 0
        settling_seconds = 0.08 if self.phase in ('enter_frame', 'withdraw_from_rim') else 0.2 if carrying else 0.14
        for _ in range(max(8, round(settling_seconds / self.env.physics_dt))):
            self.command(path[-1], grip)
            yield
            error = np.max(np.abs(self.robot.get_joint_positions()[self.arm] - path[-1]))
            stable = stable + 1 if error < 0.01 else 0
            if stable >= 8:
                break

    def move_joints(self, goal, seconds=2.0, grip=0.044):
        if grip < 0.035:
            raise ValueError('Joint return requires an open gripper')
        current = self.robot.get_joint_positions()[self.arm].copy()
        path = self.env.curobo_backend.plan_joints(self.index, current, goal, self.phase)
        yield from self._execute_path(path, seconds, grip)
        error = float(np.max(np.abs(self.robot.get_joint_positions()[self.arm] - goal)))
        if error > 0.05:
            raise RuntimeError(f'{self.phase}: cuRobo joint tracking error {error:.6f} rad')
