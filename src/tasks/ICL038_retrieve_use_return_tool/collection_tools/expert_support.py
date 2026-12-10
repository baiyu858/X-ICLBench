"""Task-local cabinet collision repair and measured-contact planning policy."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from contextlib import contextmanager
from types import SimpleNamespace
import copy
import numpy as np
from .curobo_motion import TaskBackend

@contextmanager
def robot_contact_reports():
    from env.robot_manager.robot_config import x5
    original = x5.get_robot_config

    def reported():
        cfg = original()
        cfg.spawn.activate_contact_sensors = True
        cfg.spawn.articulation_props.solver_position_iteration_count = 32
        cfg.spawn.articulation_props.solver_velocity_iteration_count = 4
        return cfg
    x5.get_robot_config = reported
    try:
        yield
    finally:
        x5.get_robot_config = original

def prepare_cabinet(stage, path):
    """Keep source visuals; replace uncookable planar colliders by thin panels.

    Each panel is fitted to its original visual mesh in the rigid link frame.
    Unlike a whole-drawer AABB, this retains the actual storage cavity.
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade, PhysxSchema
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
    entries = {}
    details = []
    disabled = 0
    for link in ('link_0', 'link_1', 'link_2', 'link_3'):
        body = stage.GetPrimAtPath(path + '/' + link)
        world = np.asarray(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
        axis_scale = np.linalg.norm(world[:3, :3], axis=0)
        coll = stage.GetPrimAtPath(path + '/' + link + '/collisions')
        coll.SetInstanceable(False)
        for prim in Usd.PrimRange(coll):
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
                disabled += 1
        PhysxSchema.PhysxContactReportAPI.Apply(body).CreateThresholdAttr(0.0)
        for prim in Usd.PrimRange(stage.GetPrimAtPath(path + '/' + link + '/visuals'), Usd.TraverseInstanceProxies()):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            b = cache.ComputeRelativeBound(prim, body).ComputeAlignedRange()
            (low, high) = (np.array(b.GetMin()), np.array(b.GetMax()))
            if np.any(high < low):
                continue
            center = (low + high) / 2
            size = np.maximum(high - low, 0.0024 / axis_scale)
            number = str(prim.GetPath()).split('/visual_')[1].split('/')[0]
            name = f'cabinet/{link}/panel_{number}'
            cube = UsdGeom.Cube.Define(stage, path + '/' + link + '/RuntimeColliders/panel_' + number)
            cube.CreateSizeAttr(1.0)
            cube.AddTranslateOp().Set(Gf.Vec3d(*center))
            cube.AddScaleOp().Set(Gf.Vec3f(*size))
            cube.CreatePurposeAttr('proxy')
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            api = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
            api.CreateContactOffsetAttr(0.0008)
            api.CreateRestOffsetAttr(0.0)
            entries[name] = str(cube.GetPath())
            details.append(dict(name=name, local_center=center.tolist(), local_size=size.tolist(), visual_mesh=str(prim.GetPath())))
    from .cabinet_profile import landmarks
    from .build_assets import material
    layout = landmarks()
    expected_normal = np.asarray(layout['eraser_initial_working_normal_world'])
    if abs(float(np.dot(expected_normal, [0.0, 0.0, 1.0]))) < 0.95:
        frame = world
        rotation = frame[:3, :3] / axis_scale
        support_size_world = np.array([0.13, 0.006, 0.035])
        support_size_local = np.abs(rotation.T) @ support_size_world / axis_scale
        tool_position = np.asarray(layout['eraser_initial_position_m'])
        support_material = material(stage, path + '/EraserHolderMaterial', [0.88, 0.87, 0.82])
        for (side, sign) in (('front', -1.0), ('rear', 1.0)):
            center_world = tool_position + [0.0, sign * 0.023, 0.0175]
            center_local = np.linalg.inv(frame) @ np.r_[center_world, 1.0]
            name = f'cabinet/link_2/eraser_holder_{side}'
            cube = UsdGeom.Cube.Define(stage, path + '/link_2/RuntimeColliders/EraserHolder_' + side)
            cube.CreateSizeAttr(1.0)
            cube.AddTranslateOp().Set(Gf.Vec3d(*center_local[:3]))
            cube.AddScaleOp().Set(Gf.Vec3f(*support_size_local))
            UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
            api = PhysxSchema.PhysxCollisionAPI.Apply(cube.GetPrim())
            api.CreateContactOffsetAttr(0.0008)
            api.CreateRestOffsetAttr(0.0)
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(support_material)
            entries[name] = str(cube.GetPath())
            details.append(dict(name=name, world_center=center_world.tolist(), world_size=support_size_world.tolist(), purpose='gravity-settled eraser cradle'))
    drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath(path + '/joints/joint_2'), 'linear')
    drive.CreateStiffnessAttr(0.0)
    drive.CreateDampingAttr(3.0)
    drive.CreateMaxForceAttr(3.0)
    return dict(cabinet_collision_parts=entries, cabinet_collision_repair=dict(disabled_source_colliders=disabled, parts=details, policy='visual-matched individual panel boxes, 2.4 mm minimum thickness; cavity preserved'), **landmarks())

class ExpertBackend(TaskBackend):

    def plan_pose(self, index, current, position, orientation, phase, carried=None):
        pushing = phase.startswith('drawer_push') and self.env.drawer_joint is not None
        if pushing and (not self.env.result.get('tool_return', {}).get('passed')):
            raise RuntimeError('Coupled push requires the verified returned tool on the drawer floor')
        self.drawer_plan_shift = float(position[1] - self.env.arms[index].pose()[0][1]) if pushing else 0.0
        if pushing:
            self.env.result['drawer_push_world_prediction'] = dict(phase=phase, target_delta_y_m=self.drawer_plan_shift, policy='retain panels at coupled endpoint; check co-moving panels at every motor waypoint', verified_handle_constraint=True, drawer_motor_commanded=False)
        try:
            return self._plan_pose(index, current, position, orientation, phase, carried)
        finally:
            self.drawer_plan_shift = 0.0

    def _plan_pose(self, index, current, position, orientation, phase, carried=None):
        pushing = phase.startswith('drawer_push') and self.env.drawer_joint is not None
        pulling = phase.startswith('drawer_pull') and self.env.drawer_joint is not None
        if phase not in ('board_contact_touch', 'board_lift_after_wipe', 'eraser_release_retreat') and (not phase.startswith('wipe_')) and (not (pushing or pulling)):
            return super().plan_pose(index, current, position, orientation, phase, carried)
        from curobo.types import ToolPoseCriteria
        if pushing or pulling:
            weights = [0.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0]
            mode = 'drawer_push' if pushing else 'drawer_pull'
        elif phase == 'eraser_release_retreat':
            weights = [1.0, 1.0, 1.0, 100.0, 100.0, 100.0]
            mode = 'release'
        elif phase == 'board_contact_touch':
            weights = [5.0] * 6
            mode = 'descent'
        elif phase == 'board_lift_after_wipe':
            weights = [1000.0, 1000.0, 0.0, 1000.0, 1000.0, 1000.0]
            mode = 'vertical_lift'
        else:
            weights = [0.0, 0.0, 1000.0, 1000.0, 1000.0, 1000.0]
            mode = 'wipe'
        self.env.result.setdefault('contact_planning_criteria', {})[mode] = dict(axes='base-frame x,y,z,roll,pitch,yaw', non_terminal_weights=weights, terminal_weights=[1.0] * 6, controller='native cuRobo ToolPoseCriteria; full collision checks retained')
        native = self.planner.motion_planner
        device = self.planner.device_cfg
        defaults = {f: ToolPoseCriteria(device_cfg=device) for f in native.tool_frames}
        criteria = dict(defaults)
        criteria[self.planner.ee_link] = ToolPoseCriteria(terminal_pose_axes_weight_factor=[1.0] * 6, non_terminal_pose_axes_weight_factor=weights, device_cfg=device)
        native.update_tool_pose_criteria(criteria)
        try:
            return super().plan_pose(index, current, position, orientation, phase, carried)
        finally:
            native.update_tool_pose_criteria(defaults)

    def initialize_motion_scene(self):
        from pxr import Usd, UsdGeom
        self.planner.use_cuda_graph = False
        self.env.result['curobo_cuda_graph_capture'] = False
        from .motion_profile import PROFILE
        self.planner.dt = PROFILE['planner_interpolation_dt_s']
        self.env.result['planner_interpolation_dt_s'] = self.planner.dt
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
        self.local_bounds = {}
        self.active_index = 0
        self.env.native_objects = {'eraser': self.env.native_objects['eraser']}
        for (name, path) in self.env.layout['cabinet_collision_parts'].items():
            self.env.native_objects[name] = SimpleNamespace(prim_path=path)
            body_path = path.split('/RuntimeColliders/')[0]
            body = self.env.stage.GetPrimAtPath(body_path)
            b = cache.ComputeRelativeBound(self.env.stage.GetPrimAtPath(path), body).ComputeAlignedRange()
            (lo, hi) = (np.array(b.GetMin()), np.array(b.GetMax()))
            matrix = np.asarray(UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            scale = np.linalg.norm(matrix[:3, :3], axis=0)
            self.local_bounds[name] = (body_path, (lo + hi) / 2 * scale, (hi - lo) / 2 * scale)
        for (index, arm) in enumerate(self.env.arms):
            for link in ('base_link', 'link1', 'link2', 'link3', 'link4', 'link5', 'link6', 'link7', 'link8', 'camera_base', 'camera'):
                prim = self.env.stage.GetPrimAtPath(arm.root_path + '/' + link)
                b = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
                (lo, hi) = (np.array(b.GetMin()), np.array(b.GetMax()))
                self.local_bounds[index, link] = ((lo + hi) / 2, (hi - lo) / 2)
        for name in ('Surface', 'Left', 'Right', 'Back', 'Front'):
            self.env.native_objects['board/' + name] = SimpleNamespace(prim_path='/World/ICL038/Whiteboard/' + name)
        original = self.planner.robot_cfg
        expanded = copy.deepcopy(original)
        cfg = expanded['robot_cfg']['kinematics']
        cfg['extra_collision_spheres'] = None
        from core.common.x5_grasp_geometry import load_x5_gripper
        from core.common.asset_paths import asset_root
        import trimesh
        geometry = copy.copy(load_x5_gripper(asset_root(self.env.repo) / 'Robots/x5/X5A.urdf'))
        geometry.parts = {}
        original_geometry = load_x5_gripper(asset_root(self.env.repo) / 'Robots/x5/X5A.urdf')
        for (name, (vertices, axis)) in original_geometry.parts.items():
            mesh = trimesh.Trimesh(vertices=vertices.reshape(-1, 3), faces=np.arange(vertices.size // 3).reshape(-1, 3), process=True).convex_hull
            geometry.parts[name] = (np.asarray(mesh.triangles), axis.copy())
        self.env.gripper_geometry = geometry
        self.finger_start = len(cfg['collision_spheres']['link6'])
        self.finger_guides = []
        for (number, vertices) in enumerate(geometry.meshes(0.0).values()):
            mesh = trimesh.Trimesh(vertices=vertices.reshape(-1, 3), faces=np.arange(vertices.size // 3).reshape(-1, 3), process=True)
            radius = 0.005
            centers = mesh.voxelized(0.01).fill().points
            centers = np.unique(np.round(np.clip(centers, vertices.min((0, 1)) + radius, vertices.max((0, 1)) - radius), 7), axis=0)
            self.finger_guides.append((centers, radius, 1.0 if number == 0 else -1.0))
            for center in centers:
                position = center + [0.0, 0.044 if number == 0 else -0.044, 0.0]
                cfg['collision_spheres']['link6'].append(dict(center=position.tolist(), radius=radius))
        self.finger_count = sum((len(c) for (c, _, _) in self.finger_guides))
        cfg['collision_spheres']['link6'] += [dict(center=[0.0, 0.0, 0.0], radius=-100.0) for _ in range(96)]
        try:
            self.planner.robot_cfg = expanded
            super().initialize_motion_scene()
        finally:
            self.planner.robot_cfg = original
        params = self.planner.motion_planner.kinematics.config.kinematics_config
        self.empty_link6 = params.get_link_spheres('link6').clone()
        self.env.result['payload_model'] = dict(allocated_spheres=96, attached=False, effective_eraser_scale=self.env.layout['eraser_uniform_scale'], coverage_policy='full effective collision AABB covered by circumscribed grid-cell spheres')
        self.env.result['gripper_planning_model'] = dict(guide_spheres=self.finger_count, policy='native PhysX convex-hull finger guides plus convex-hull triangle/box pre-execution gate')
        self.env.result['dynamic_obstacle_state_source'] = 'PhysX actor/link poses, source-local shape bounds; never dynamic USD world transforms'

    def scene(self, index, carried, phase=None):
        self.active_index = index
        model = super().scene(index, carried, phase)
        planning_phase = phase or getattr(self, '_joint_planning_phase', None) or getattr(self.env, 'phase', '')
        if self.env.held is None and (planning_phase == 'park_right_after_return' or getattr(self.env, 'released_tool_is_obstacle', False)):
            from scipy.spatial.transform import Rotation
            (hp, hr) = self.env.eraser_transform()
            base = self.env.arms[index].kine.base
            center = hp + hr @ np.array([0.0, 0.0, self.env.size[2] / 2])
            center = center + np.array([0.0, getattr(self, 'drawer_plan_shift', 0.0), 0.0])
            proxies = self.env.result['native_collision_proxies'][str(index)]
            keys = [key for (key, value) in proxies.items() if value['object'] == 'eraser']
            if len(keys) != 1:
                raise RuntimeError('Released eraser planner proxy is ambiguous')
            key = keys[0]
            model['cuboid'][key] = dict(dims=self.env.size.tolist(), pose=(base[:3, :3].T @ (center - base[:3, 3])).tolist() + np.roll(Rotation.from_matrix(base[:3, :3].T @ hr).as_quat(), 1).tolist())
            proxies[key]['planning_obb'] = dict(world_center_m=center.tolist(), world_rotation=hr.tolist(), size_m=self.env.size.tolist())
            self.env.result['released_tool_collision_policy'] = dict(included=True, model='full-size oriented box at measured PhysX pose', release_contact_exemption_ended=True)
        return model

    def plan_joints(self, index, current, goal, phase):
        self._joint_planning_phase = phase
        try:
            return super().plan_joints(index, current, goal, phase)
        finally:
            self._joint_planning_phase = None

    def refresh(self, index, carried, phase=None):
        import torch
        params = self.planner.motion_planner.kinematics.config.kinematics_config
        grip = self.env.arms[index].gripper_target
        guides = np.vstack([np.column_stack((c + [0.0, sign * grip, 0.0], np.full(len(c), r))) for (c, r, sign) in self.finger_guides])
        params.update_link_spheres('link6', torch.as_tensor(guides, device=self.empty_link6.device, dtype=self.empty_link6.dtype), start_sph_idx=self.finger_start)
        self._pose_cache = []
        super().refresh(index, carried, phase)

    def planning_bounds(self, name, low, high):
        if name == 'eraser':
            (low, high) = super().planning_bounds(name, low, high)
            shift = np.array([0.0, getattr(self, 'drawer_plan_shift', 0.0), 0.0])
            return (low + shift, high + shift)
        if name.startswith('cabinet/'):
            (path, center, half) = self.local_bounds[name]
            (p, r) = self.env.object_pose(path)
            center = p + r @ center
            half = np.abs(r) @ half
            if name.startswith('cabinet/link_2/'):
                center = center + np.array([0.0, getattr(self, 'drawer_plan_shift', 0.0), 0.0])
            return (center - half - 0.0002, center + half + 0.0002)
        if name.startswith('other_arm/'):
            index = 1 - self.active_index
            link = name.split('/')[-1]
            (center, half) = self.local_bounds[index, link]
            native = self.env.manager.robot_list[index]
            pose = self.env.manager.get_link_pose(native, link, env_idx_list=[0], is_relative=False)[0]
            from scipy.spatial.transform import Rotation
            r = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
            center = np.asarray(pose[:3]) + r @ center
            half = np.abs(r) @ half
            return (center - half - 0.002, center + half + 0.002)
        return super().planning_bounds(name, low, high)

    def check_drawer_push(self, index, sequence):
        """Check every robot sphere against the drawer's moving panel geometry."""
        if index not in range(len(self.env.arms)) or self.env.drawer_joint is None:
            raise RuntimeError('Coupled drawer check requires an attached handle constraint and active arm')
        import torch
        from curobo.types import JointState
        kine = self.planner.motion_planner.kinematics
        params = kine.config.kinematics_config
        link6 = params.get_sphere_index_from_link_name('link6').cpu().numpy()
        base = self.env.arms[index].kine.base
        start = self.env.arms[index].pose()[0]
        offsets = np.array([self.env.arms[index].kine.fk(q)[1, 3] - start[1] for q in sequence])
        minimum = float('inf')
        panels = {name: value for (name, value) in self.local_bounds.items() if isinstance(name, str) and name.startswith('cabinet/link_2/')}
        panels['drawer_contents/eraser'] = (None, np.array([0.0, 0.0, self.env.size[2] / 2]), self.env.size / 2)
        for begin in range(0, len(sequence), 128):
            q = torch.as_tensor(np.asarray(sequence[begin:begin + 128]), dtype=torch.float32, device=self.planner.device_cfg.device).contiguous()
            state = kine.compute_kinematics(JointState.from_position(q, joint_names=self.planner.cspace_joint_names))
            spheres = state.get_link_spheres().detach().cpu().numpy().reshape(len(q), -1, 4)
            centers = spheres[..., :3] @ base[:3, :3].T + base[:3, 3]
            for (name, (path, local, half)) in panels.items():
                (p, r) = self.env.eraser_transform() if path is None else self.env.object_pose(path)
                panel = np.repeat((p + r @ local)[None], len(q), axis=0)
                panel[:, 1] += offsets[begin:begin + len(q)]
                relative = (centers - panel[:, None]) @ r
                distance = np.linalg.norm(np.maximum(np.abs(relative) - half - 0.0002, 0.0), axis=-1) - spheres[..., 3]
                valid = spheres[..., 3] > 0
                if name.rsplit('/', 1)[-1] in ('panel_7', 'panel_8', 'panel_9'):
                    valid[:, link6] = False
                minimum = min(minimum, float(distance[valid].min()))
        if minimum < -1e-05:
            raise RuntimeError(f'Predicted moving drawer intersects robot spheres: {minimum} m')
        self.env.result['drawer_push_coupled_collision_check'] = dict(passed=True, checked_motor_samples=len(sequence), minimum_robot_panel_clearance_m=minimum, handle_contact_exemption='link6/finger spheres against handle panels only', static_cabinet_and_table_retained=True)

    def exclude_obstacle(self, name, carried, phase):
        phase = phase or getattr(self.env, 'phase', '')
        if name in ('cabinet/link_2/panel_7', 'cabinet/link_2/panel_8', 'cabinet/link_2/panel_9') and phase.startswith(('drawer_pull', 'drawer_push')) and (self.env.drawer_joint is not None):
            return True
        if carried:
            if carried != 'eraser' or self.env.held is None:
                raise RuntimeError('Payload requested without a verified physical grasp')
            if name == 'eraser':
                return True
        if name == 'eraser' and phase.startswith(('eraser_grasp', 'eraser_release')):
            return True
        if name == 'board/Surface' and phase.startswith(('wipe_', 'board_contact', 'board_lift')):
            return True
        if name in ('cabinet/link_2/panel_5', 'cabinet/link_2/panel_6') and (phase in ('eraser_lift_preclear', 'eraser_place_in_drawer') or phase.startswith(('eraser_lift_side_clear', 'eraser_release'))):
            return True
        return False

    def set_payload(self, relative=None):
        params = self.planner.motion_planner.kinematics.config.kinematics_config
        params.update_link_spheres('link6', self.empty_link6)
        self.env.result['payload_model']['attached'] = relative is not None
        if relative is not None:
            import torch
            from itertools import product
            size = self.env.size
            count = np.array([6, 4, 4])
            cell = size / count
            centers = np.array(list(product(*[np.linspace(-size[a] / 2 + cell[a] / 2, size[a] / 2 - cell[a] / 2, count[a]) for a in range(3)])))
            centers[:, 2] += size[2] / 2
            (rp, rr) = relative
            local = centers @ rr.T + rp
            spheres = np.column_stack((local, np.full(len(local), np.linalg.norm(cell) / 2)))
            params.update_link_spheres('link6', torch.as_tensor(spheres, device=self.empty_link6.device, dtype=self.empty_link6.dtype), start_sph_idx=len(self.empty_link6) - 96)
            self.env.result['payload_model'].update(attached=True, active_spheres=len(spheres), model='source collision AABB covered by circumscribed grid-cell spheres', measured_link6_to_eraser_position_m=np.asarray(rp).tolist())
