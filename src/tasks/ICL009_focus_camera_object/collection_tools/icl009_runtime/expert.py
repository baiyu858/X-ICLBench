"""Measured-state expert for ICL009 physical toy-camera aiming."""

from __future__ import annotations

import copy
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
from . import RESOURCE_ROOT
import time
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf
from pxr import Gf, Sdf, PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation, Slerp

from .v39_scene import V39SceneMixin, append_clutter_obstacles


from core.common.hard_scene import HardSceneConfig, apply_hard_scene
from core.common.hard_scene_usd import world_bounds
from core.common.clutter_selection import clutter_config_for_episode
from core.common.native_curobo import NativeCuroboBackend, geometry_collision_paths
from core.common.native_x5 import NativeJointView, numpy_value, robot_root
from core.common.official_scene import DEFAULT_SCENE_PROFILE
from core.common.tiled_video_capture import RGBVideoRecorder
from core.common.x5_grasp_geometry import load_x5_gripper
from core.common.x5_kinematics import (
    cartesian_joint_path,
    solve_servo_increment,
)

from .capture import DATASET_SCHEMA, EpisodeWriter
from .planning_diagnostics import PlannerDiagnostics
from .single_arm_support import load_profile, tool_rotation as single_tool_rotation, before_close, verify_contact, check_lift
from .catalog import (
    CAMERA_ANGLE_THRESHOLD_DEG,
    CAMERA_LENS_CENTER_LOCAL_M,
    CAMERA_LENS_FORWARD_LOCAL,
    CAMERA_EXTENTS_M,
    CAMERA_GRASP_LOCAL_M,
    CAMERA_LIFT_HEIGHT_M,
    CAMERA_HORIZONTAL_FOV_DEG,
    CAMERA_PLACEMENT_ANGLE_TOLERANCE_DEG,
    CAMERA_PLACEMENT_POSITION_TOLERANCE_M,
    CAMERA_SERVO_ANGLE_TOLERANCE_DEG,
    CAMERA_SERVO_POSITION_TOLERANCE_M,
    CAMERA_TRACKING_ANGLE_TOLERANCE_DEG,
    CAMERA_TRACKING_POSITION_TOLERANCE_M,
    CAMERA_SKIP_WITHDRAW,
    CAMERA_DIRECT_PARK,
    CAMERA_RELEASE_YAW_CORRECTION_DEG,
    CAMERA_TARGET_ROI_FRACTION,
    FINAL_STABLE_ACTIONS,
    GRIPPER_OPEN_THRESHOLD_M,
    HELD_STABLE_ACTIONS,
    TABLE_TOP_Z,
    TASK_NAME,
)
from .geometry import (
    aim_metrics,
    camera_frame,
    choose_aim_yaw,
    quaternion_wxyz_to_rotation,
)
from .native_config import create_scene
from .success import VERSION, arms_parked, evaluate_final, grippers_open, object_center


WORK_ROOT = Path(os.environ.get("ICL009_WORK_ROOT", str(RESOURCE_ROOT)))
SHARED_RUNTIME = Path(
    os.environ.get(
        "ROBODOJO_SHARED_RUNTIME",
        str(WORK_ROOT / "shared_runtime"),
    )
)
CATALOG_PATH = Path(
    os.environ.get(
        "ICL009_TARGET_CATALOG",
        str(WORK_ROOT / "assets" / "icl009_target_catalog.json"),
    )
)
HARD_CATALOG_PATH = (
    WORK_ROOT / "assets" / "hard_distractors" / "catalog_icl009.json"
)
SHARED_HARD_CATALOG = (
    SHARED_RUNTIME / "assets" / "distractors" / "shared_catalog.json"
)
SHARED_EVAL_HARD_CATALOG = (
    SHARED_RUNTIME / "assets" / "distractors" / "eval_only_catalog.json"
)
ICL009_CLUTTER_POOL = (
    RESOURCE_ROOT / "icl009_clutter_pool_v3.json"
)
TCP_LINK6_M = np.array([0.151, 0.0, -0.000244])
GRIPPER_OPEN_M = 0.044
GRIPPER_CLOSED_CAMERA_M = 0.019
CAMERA_SHUTTER_LOCAL_M = np.array([0.0046, 0.0220, 0.0405])
CAMERA_SHUTTER_PRESS_DEPTH_M = 0.002
CAMERA_SHUTTER_CLEARANCE_M = 0.07
PHYSICS_DT = 0.004


def dual_approach_options(approach_mode, camera_frame_grasp):
    tilt = float(os.environ.get("ICL009_DUAL_APPROACH_TILT_DEG", "0"))
    rolls = [float(value) for value in os.environ.get("ICL009_DUAL_ROLL_DEG", "0,0").split(",")]
    if not math.isfinite(tilt) or not 0 <= tilt <= 75:
        raise ValueError("Dual approach tilt must be finite and between 0 and 75 degrees")
    if len(rolls) != 2 or any(value not in (0, 180) for value in rolls):
        raise ValueError("Dual roll requires two arm-indexed values, each 0 or 180 degrees")
    if tilt and (approach_mode != "side_depth" or not camera_frame_grasp):
        raise ValueError("Oblique approach requires camera-frame side_depth")
    return tilt, rolls


def dual_joint_seed_candidates(arm, position, rotation, phase, current, report):
    if phase == "shutter_approach":
        seeds = load_profile().get("shutter_pre_ik_seeds", [])
        if seeds:
            bounds = np.asarray(arm.kine.bounds)
            checked = []
            for seed in seeds:
                seed = np.asarray(seed, dtype=float)
                if seed.shape != (6,) or not np.isfinite(seed).all() or np.any(seed < bounds[:, 0]) or np.any(seed > bounds[:, 1]):
                    raise ValueError("Invalid CPU-audited shutter IK seed")
                checked.append(seed)
            checked.sort(key=lambda seed: float(np.linalg.norm(seed - current)))
            report["shutter_seed_source"] = "whole_arm_cpu_candidates"
            return [("audited_shutter_endpoint", seed) for seed in checked] + [("measured_start", current)]
    source_path = os.environ.get("ICL009_DUAL_IK_CANDIDATES_JSON")
    if not source_path:
        return [("measured_start", current)]
    source = Path(source_path).read_bytes()
    candidates = json.loads(source)["candidates"]
    report["ik_candidate_source_sha256"] = hashlib.sha256(source).hexdigest()
    seeds = []
    expected_phase = {"enter_frame": "pregrasp", "approach_camera": "grasp"}.get(phase)
    for candidate in candidates:
        if candidate["arm"] != arm.index or candidate["phase"] != expected_phase:
            continue
        candidate_position = np.asarray(candidate["position_m"], dtype=float)
        candidate_rotation = quaternion_wxyz_to_rotation(candidate["quaternion_wxyz"])
        if candidate_position.shape != (3,) or not np.isfinite(candidate_position).all():
            raise ValueError("Invalid audited IK target")
        if np.linalg.norm(candidate_position - position) > 0.001:
            continue
        if Rotation.from_matrix(candidate_rotation @ np.asarray(rotation).T).magnitude() > math.radians(1):
            continue
        for branch in candidate["branches"]:
            if not branch["clear_except_finger_camera_proxy"]:
                continue
            seed = np.asarray(branch["joints_rad"], dtype=float)
            bounds = np.asarray(arm.kine.bounds)
            if seed.shape != (6,) or not np.isfinite(seed).all() or np.any(seed < bounds[:, 0]) or np.any(seed > bounds[:, 1]):
                raise ValueError("Audited IK seed is non-finite or outside URDF limits")
            if not any(np.max(np.abs(seed - old)) < 0.01 for old in seeds):
                seeds.append(seed)
    if not seeds:
        raise RuntimeError("No audited IK branch matches this arm, phase and measured target")
    seeds.sort(key=lambda seed: float(np.linalg.norm(seed - current)))
    return [("audited_endpoint", seed) for seed in seeds[:3]] + [("measured_start", current)]


def configure_compound_body(
    stage, root_path, *, proxy_collider_only=False, mass_kg=None
):
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        raise RuntimeError(f"Missing task rigid body: {root_path}")
    UsdPhysics.RigidBodyAPI.Apply(root).CreateRigidBodyEnabledAttr(True)
    if mass_kg is not None:
        mass_api = UsdPhysics.MassAPI.Apply(root)
        mass_attribute = mass_api.GetMassAttr()
        if not mass_attribute:
            mass_attribute = mass_api.CreateMassAttr()
        mass_attribute.Set(float(mass_kg))
    disabled = []
    colliders = []
    for prim in Usd.PrimRange(root):
        if prim != root and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            rigid = UsdPhysics.RigidBodyAPI(prim)
            if rigid.GetRigidBodyEnabledAttr().Get() is not False:
                disabled.append(str(prim.GetPath()))
            rigid.CreateRigidBodyEnabledAttr(False)
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        collision_api = UsdPhysics.CollisionAPI(prim)
        if collision_api.GetCollisionEnabledAttr().Get() is False:
            continue
        if proxy_collider_only and "CollisionProxy" not in prim.GetName():
            collision_api.CreateCollisionEnabledAttr(False)
            continue
        collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        rest_offset = collision.GetRestOffsetAttr()
        if not rest_offset:
            rest_offset = collision.CreateRestOffsetAttr()
        rest_offset.Set(0.0)
        contact_offset = collision.GetContactOffsetAttr()
        if not contact_offset:
            contact_offset = collision.CreateContactOffsetAttr()
        contact_offset.Set(0.001)
        colliders.append(str(prim.GetPath()))
    if not colliders:
        raise RuntimeError(f"Rigid object has no enabled collider: {root_path}")
    return {
        "root_body": str(root.GetPath()),
        "disabled_descendant_bodies": disabled,
        "colliders": colliders,
        "authored_mass_kg": (
            float(mass_kg) if mass_kg is not None else None
        ),
    }


class RigidBodyInitContext:
    def __init__(self, result):
        self.result = result

    def __enter__(self):
        from env.scene_manager.objects.rigid import RigidObject

        self.original = RigidObject.__init__

        def initialize(instance, *args, **kwargs):
            self.original(instance, *args, **kwargs)
            label = instance.instance_config.get("label")
            if label in ("toy_camera", "target"):
                proxy_only = (
                    label == "toy_camera"
                    and os.environ.get(
                        "ICL009_CAMERA_PROXY_COLLIDER_ONLY", "1"
                    ) == "1"
                )
                self.result.setdefault("task_body_initialization", {})[label] = (
                    configure_compound_body(
                        instance.stage,
                        instance.prim_path,
                        proxy_collider_only=proxy_only,
                        mass_kg=float(instance.mass),
                    )
                )
                instance.set_mass(float(instance.mass))

                if label == "toy_camera":
                    expected = load_profile()["mass_kg"]
                    actual = instance.stage.GetPrimAtPath(instance.prim_path).GetAttribute("physics:mass").Get()
                    self.result["single_camera_physics"] = {
                        "expected_mass_kg": expected, "authored_mass_kg": actual,
                        "loader_mass_kg": float(instance.mass),
                        "static_friction": float(instance.physics_config.get("static_friction", 0.6)),
                        "dynamic_friction": float(instance.physics_config.get("dynamic_friction", 1.5)),
                    }
                    if (
                        actual is None
                        or not math.isclose(float(actual), expected, rel_tol=1e-5)
                        or not math.isclose(float(instance.mass), expected, rel_tol=1e-5)
                    ):
                        raise RuntimeError("Single-arm camera mass was not applied")

        RigidObject.__init__ = initialize
        return self

    def __exit__(self, exc_type, exc, traceback):
        from env.scene_manager.objects.rigid import RigidObject

        RigidObject.__init__ = self.original


class NativeArm:
    def __init__(self, episode, index):
        from core.common.asset_paths import asset_root
        from core.common.x5_kinematics import X5Kinematics

        self.env = episode
        self.index = index
        self.robot = episode.robots[index]
        self.native_robot = episode.manager.robot_list[index]
        self.names = list(self.robot.dof_names)
        self.arm = [self.names.index(f"joint{i}") for i in range(1, 7)]
        self.grip = [self.names.index("joint7"), self.names.index("joint8")]
        config = episode.configs[index]
        self.kine = X5Kinematics(
            asset_root(episode.repo) / "Robots/x5/X5A.urdf",
            config["default_root_pos"],
            config["default_root_rot"],
        )
        self.commanded = self.robot.get_joint_positions().copy()
        self.phase = "outside_frame"
        self.target = None
        self.home_pose = None
        self.command(self.commanded[self.arm], GRIPPER_OPEN_M)

    def pose(self):
        pose = self.env.manager.get_link_pose(
            self.native_robot,
            "link6",
            env_idx_list=[0],
            is_relative=False,
        )[0]
        return (
            np.asarray(pose[:3], dtype=float),
            Rotation.from_quat(np.roll(np.asarray(pose[3:], dtype=float), -1)).as_matrix(),
        )

    def command(self, joints, grip=GRIPPER_OPEN_M):
        self.commanded = self.robot.get_joint_positions().copy()
        self.commanded[self.arm] = np.asarray(joints, dtype=float)
        self.commanded[self.grip] = float(grip)
        manager = self.env.manager
        self.env.pending_controls[
            manager.process_name(self.native_robot.arm_name)
        ] = {
            "position": np.asarray(joints, dtype=float).tolist(),
            "velocity": [0.0] * 6,
        }
        self.env.pending_controls[
            manager.process_name(self.native_robot.gripper_name)
        ] = {"position": [float(grip)]}

    def mark(self, phase):
        self.phase = str(phase)
        event = {
            "arm": self.index,
            "phase": self.phase,
            "step": self.env.step_count,
            "target": self.target,
        }
        self.env.result["events"].append(event)
        print("[ICL009 EXPERT] " + json.dumps(event), flush=True)

    def move(self, position, rotation, seconds=2.0, grip=GRIPPER_OPEN_M):
        from .motion_timing import seconds as retimed_seconds
        seconds=retimed_seconds(self.env,seconds,self.phase)
        from core.common.curobo_execution import move

        yield from move(self, position, rotation, seconds, grip, True)

    def move_joints(self, goal, seconds=2.0, grip=GRIPPER_OPEN_M):
        from .motion_timing import seconds as retimed_seconds
        seconds=retimed_seconds(self.env,seconds,self.phase)
        from core.common.curobo_execution import move_joints

        yield from move_joints(self, goal, seconds, grip)

    def park(self):
        self.mark("exit_frame")
        yield from self.move_joints(
            np.asarray(self.env.parking[self.index]),
            seconds=2.0,
            grip=GRIPPER_OPEN_M,
        )
        self.mark("outside_frame")


class AimBackend(NativeCuroboBackend):
    def initialize_motion_scene(self):
        search = os.environ.get("ICL009_PLANNER_SEARCH", "local")
        diagnostics = os.environ.get("ICL009_PLANNING_DIAGNOSTICS", "0")
        if search not in ("local", "graph") or diagnostics not in ("0", "1"):
            raise ValueError("Invalid ICL009 planner search or diagnostic option")
        self.planning_diagnostics_enabled = diagnostics == "1" or search == "graph"
        self.planner.use_graph_planner = search == "graph"
        super().initialize_motion_scene()
        available = self.planner.motion_planner.graph_planner is not None
        if search == "graph" and not available:
            raise RuntimeError("Graph search requested but no graph planner was allocated")
        self.env.result["planner_search"] = {"mode": search, "graph_allocated": available,
                                            "diagnostics": self.planning_diagnostics_enabled}
        if search == "graph":
            self.env.result["planner_scene_initialization"].update(
                native_planner_parameters_preserved=False,
                changed_parameters=["graph_planner_enabled"],
                collision_and_acceptance_parameters_preserved=True)

    def plan_pose(self, index, current, position, orientation, phase, carried=None):
        with PlannerDiagnostics(self, index, current, None, phase, "pose"):
            path=super().plan_pose(index, current, position, orientation, phase, carried)
            from .v45_path_guard import validate_table_path
            validate_table_path(self.env,index,path,phase)
            return path

    def plan_joints(self, index, current, goal, phase):
        with PlannerDiagnostics(self, index, current, goal, phase, "joint"):
            path=super().plan_joints(index, current, goal, phase)
            from .v45_path_guard import validate_table_path
            validate_table_path(self.env,index,path,phase)
            return path

    def scene(self, index, carried, phase=None):
        return append_clutter_obstacles(self, super().scene(index, carried, phase), index, carried)

    def exclude_obstacle(self, name, carried, phase):
        return name == carried


class ToyCameraEpisode(V39SceneMixin):
    def __init__(self, args, app, result):
        self.args = args
        self.repo = args.robodojo_root
        self.result = result
        self.output_dir = Path(args.output_dir)
        self.native_env = None
        self._grasp_attachment_enabled = False
        self._attachment_start_position = None
        self._attachment_start_quaternion = None
        self._attachment_goal_position = None
        self._attachment_goal_quaternion = None
        self._attachment_fraction = 1.0
        self._initialize(app)

    def _initialize(self, app):
        layout = json.loads(Path(self.args.layout).read_text(encoding="utf-8"))
        metadata = json.loads(
            Path(self.args.layout_metadata).read_text(encoding="utf-8")
        )
        target_catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        target_entry = target_catalog["targets"][metadata["target_pool_index"]]
        self.target_entry = target_entry
        self.layout_metadata = metadata
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "source_layout.json").write_text(
            json.dumps(layout, indent=2) + "\n", encoding="utf-8"
        )
        (self.output_dir / "layout_metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )

        with RigidBodyInitContext(self.result):
            self.native_env, self.config, visuals = create_scene(
                self.repo,
                self.args.task_config,
                self.args.render_gpu,
                self.args.seed,
                app,
                layout,
                profile=replace(
                    DEFAULT_SCENE_PROFILE,
                    table_color_mode="fixed",
                    fixed_table_color=tuple(self.args.table_color),
                ),
                capture_depth=True,
            )
        self.tracking_position_tolerance_m = (
            CAMERA_TRACKING_POSITION_TOLERANCE_M
        )
        self.tracking_angle_tolerance_deg = (
            CAMERA_TRACKING_ANGLE_TOLERANCE_DEG
        )
        self.result["visual_overrides"] = visuals
        self.result["native_config"] = OmegaConf.to_container(
            self.config, resolve=True
        )

        simulation = self.native_env.sim
        physics_dt = float(self.config.sim.dt)
        if not math.isclose(physics_dt, PHYSICS_DT, rel_tol=0.0, abs_tol=1e-9):
            raise RuntimeError(f"Unexpected native physics dt: {physics_dt}")
        simulation_context = simulation.sim
        if not simulation_context.is_fabric_enabled():
            raise RuntimeError(
                "PhysX Fabric pose transport is disabled; robot render meshes "
                "would remain static while action data advances"
            )
        self.result["render_sync"] = {
            "transport": "physx_fabric",
            "fabric_interface_enabled": True,
            "physics_device": str(simulation_context.device),
            "render_mode": getattr(
                simulation_context.render_mode,
                "name",
                str(simulation_context.render_mode),
            ),
        }
        self.physics_dt = physics_dt
        self.manager = self.native_env.robot_manager
        self.manager.set_origin_endpose()
        self.manager.set_robot_init_state()
        self.native_env.reward_manager.init_state()
        self.stage = self.native_env.scene_manager.stage
        self.world = SimpleNamespace(stage=self.stage)
        self.robots = [NativeJointView(key) for key in self.manager.robot_key]
        self.configs = OmegaConf.to_container(
            self.config.robot.robots, resolve=True
        )
        self.pending_controls = {}
        self.step_count = 0
        self.frame_count = 0
        self._state_cache = None
        self._last_servo_report = None
        self._enable_shutter_contact_diagnostics()

        if self.args.hard:
            self._apply_hard_scene()

        self.native_objects = {}
        for obj in self.native_env.scene_manager.get_objects(
            env_ids=[0], object_type="rigid"
        ).values():
            label = obj.instance_config.get("label")
            if label in ("toy_camera", "target"):
                self.native_objects[label] = obj
        if set(self.native_objects) != {"toy_camera", "target"}:
            raise RuntimeError(
                f"Native task objects are incomplete: {sorted(self.native_objects)}"
            )
        from .render_stability import configure as configure_render_stability
        configure_render_stability(self)
        self._tune_camera_materials()
        if not self.result["camera_material_tuning"]["modifications"]:
            raise ValueError("Camera dark-material correction did not affect any shader")
        self._repair_duck_render_material()
        self._color_camera_body()
        self._hide_camera_collision_proxy_visuals()
        self._check_v39_stand_alignment()

        self.names = ["toy_camera", "target"]
        self.held_name = "toy_camera"
        self.arms = [NativeArm(self, index) for index in range(2)]
        self.parking = [
            arm.robot.get_joint_positions()[arm.arm].copy() for arm in self.arms
        ]
        for arm in self.arms:
            arm.home_pose = arm.pose()
        self.geometry = {
            "tcp_link6_m": TCP_LINK6_M.tolist(),
            "grasp_local_m": list(CAMERA_GRASP_LOCAL_M),
            "grip_closed_command_m": GRIPPER_CLOSED_CAMERA_M,
        }
        from core.common.asset_paths import asset_root

        self.gripper_geometry = load_x5_gripper(
            asset_root(self.repo) / "Robots" / "x5" / "X5A.urdf"
        )
        self.grasp_reference = None
        self.grasp_rotation_reference = None
        self.curobo_backend = AimBackend(self)
        self.episode_writer = EpisodeWriter(self)
        self.stream = (self.output_dir / "trajectory.jsonl").open(
            "w", encoding="utf-8"
        )
        self.joint_stream = (self.output_dir / "joint_trajectory.jsonl").open(
            "w", encoding="utf-8"
        )
        self.ee_pose_stream = (self.output_dir / "ee_pose_world.jsonl").open(
            "w", encoding="utf-8"
        )
        self.ee_delta_stream = (self.output_dir / "ee_delta_world.jsonl").open(
            "w", encoding="utf-8"
        )
        self.previous_ee_pose = {}
        self.recorder = None
        self.next_capture = 1.0 / 30.0
        self.result.update(
            schema_version=DATASET_SCHEMA,
            task_id="ICL009",
            task_name=TASK_NAME,
            layout_episode_index=self.args.layout_index,
            dataset_split="hard" if self.args.hard else "clean",
            target_pool_index=self.target_entry["pool_index"],
            target_name=self.target_entry["name"],
            target_instruction_name=self.target_entry["instruction_name"],
            instruction=(
                f"Hold the child toy camera so its lens points at the "
                f"{self.target_entry['instruction_name']}, place it back, "
                "and return both arms home."
            ),
            success_contract_version=VERSION,
            physics_dt_s=self.physics_dt,
            video_fps=30,
        )
        self.sample()
        self._init_v39_geometry_guard()
        stand = json.loads((RESOURCE_ROOT/'stand_geometry.json').read_text())
        for item in stand['boxes']:
            self._v39_clutter_boxes.append((np.asarray(item['center_m']),np.asarray(item['rotation']),np.asarray(item['size_m'])/2))
        self.result['restored_stand_collision_guard'] = dict(parts=len(stand['boxes']),margin_m=.002,enabled=True)


    def _apply_hard_scene(self):
        self._apply_v39_hard_scene()
        self.result['clutter_acceptance'] = dict(
            status='pending_actual_render_and_robot_clearance',
            metric_scale=1.0, task_motion_success_claimed=False)

    def _tune_camera_materials(self):
        """Keep the black camera body distinguishable under Hard lighting."""
        modifications = []
        for prim in self.stage.Traverse():
            path = str(prim.GetPath())
            if "icl009_camera_visual_v50b" not in path or not prim.IsA(
                UsdShade.Shader
            ):
                continue
            shader = UsdShade.Shader(prim)
            base_input = shader.GetInput("base_color_factor")
            metallic_input = shader.GetInput("metallic_factor")
            roughness_input = shader.GetInput("roughness_factor")
            base = base_input.Get() if base_input else None
            metallic = metallic_input.Get() if metallic_input else None
            roughness = roughness_input.Get() if roughness_input else None
            is_dark = bool(
                base is not None
                and hasattr(base, "__len__")
                and len(base) >= 3
                and max(float(value) for value in base[:3]) < 0.12
            )
            transmission_input=shader.GetInput('transmission_factor')
            transmission=transmission_input.Get() if transmission_input else None
            opaque_surface=bool(roughness_input) and (transmission is None or float(transmission)<=.01) and 'glass' not in prim.GetName().lower()
            if opaque_surface:
                old_metallic = (
                    float(metallic) if metallic is not None else 0.0
                )
                new_metallic = min(old_metallic, 0.02)
                new_roughness = max(
                    0.78, float(roughness) if roughness is not None else 0.78
                )
                changed = False
                if metallic_input is not None and old_metallic > new_metallic:
                    metallic_input.Set(new_metallic)
                    changed = True
                if roughness_input is not None:
                    old_roughness = (
                        float(roughness) if roughness is not None else 0.0
                    )
                    if old_roughness < new_roughness:
                        roughness_input.Set(new_roughness)
                        changed = True
                else:
                    old_roughness = None
                emissive_input = shader.GetInput("emissive_strength")
                old_emissive = (
                    float(emissive_input.Get())
                    if emissive_input is not None
                    and emissive_input.Get() is not None
                    else None
                )
                if old_emissive is not None and old_emissive > 1.0:
                    emissive_input.Set(1.0)
                    changed = True
                if changed:
                    modifications.append(
                        {
                            "shader": path,
                            "metallic_factor": [old_metallic, new_metallic],
                            "roughness_factor": [old_roughness, new_roughness],
                            "emissive_strength": [old_emissive, 1.0],
                        }
                    )
        self.result["camera_material_tuning"] = {
            "policy": "camera_opaque_matte_anti_sparkle_v177",
            "modifications": modifications,
        }

    def _hide_camera_collision_proxy_visuals(self):
        records = []
        root = self.stage.GetPrimAtPath(self.native_objects["toy_camera"].prim_path)
        for prim in Usd.PrimRange(root):
            if not prim.GetName().startswith("CollisionProxy_"):
                continue
            collider = UsdPhysics.CollisionAPI(prim)
            before = collider.GetCollisionEnabledAttr().Get()
            if not collider or before is False:
                raise ValueError("Expected an enabled physical camera proxy")
            imageable = UsdGeom.Imageable(prim)
            imageable.CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
            after = collider.GetCollisionEnabledAttr().Get()
            if before != after or imageable.ComputeVisibility() != UsdGeom.Tokens.invisible:
                raise ValueError("Proxy visibility change affected collision or failed to hide")
            records.append(dict(prim=str(prim.GetPath()), collision_enabled_before=before,
                collision_enabled_after=after, visibility="invisible"))
        if len(records) != int(load_profile()['camera_collision_proxy_count']):
            raise ValueError(f"Expected all calibrated camera proxy visuals, found {len(records)}")
        self.result["camera_proxy_visual_repair"] = dict(policy="hide_render_only_keep_all_colliders",
            proxies=records, collider_count=4)

    def _color_camera_body(self):
        color = load_profile().get("camera_body_color_linear_rgb", [0.025, 0.22, 0.65])
        modifications = []
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(self.native_objects["toy_camera"].prim_path)):
            if not prim.IsA(UsdShade.Shader):
                continue
            shader = UsdShade.Shader(prim)
            inp = shader.GetInput("base_color_factor")
            value = inp.Get() if inp else None
            if value is None or len(value) < 3:
                continue
            rgb = [float(x) for x in value[:3]]
            name = str(prim.GetPath()).lower()
            if prim.GetName() not in ("Metal_White", "Metal_Polished_White", "srebro_006"):
                continue
            inp.Set(Gf.Vec3f(*color))
            for key, val in [("metallic_factor", 0.0), ("roughness_factor", 0.65), ("emissive_strength", 1.0)]:
                if shader.GetInput(key):
                    shader.GetInput(key).Set(val)
            modifications.append(dict(shader=str(prim.GetPath()), before_rgb=rgb, after_rgb=color))
        if not modifications:
            raise ValueError("No silver/white camera body material was recolored")
        self.result["camera_body_color_repair"] = dict(color_linear_rgb=color, modifications=modifications)

    def _repair_duck_render_material(self):
        # Preserve the authored diffuse texture/UVs, explicitly select an RTX MDL
        # surface instead of relying on imported MaterialX context selection.
        obj = self.native_objects["target"]
        root = self.stage.GetPrimAtPath(obj.prim_path)
        textures = []
        for prim in Usd.PrimRange(root):
            if not prim.IsA(UsdShade.Shader):
                continue
            inp = UsdShade.Shader(prim).GetInput("file")
            value = inp.Get() if inp else None
            if value and "rubber_duck_toy_diff" in value.path:
                textures.append(value.resolvedPath)
        paths = sorted(set(textures))
        if len(paths) != 1 or not Path(paths[0]).is_file():
            raise ValueError(f"Duck original diffuse texture did not resolve: {paths}")
        path = "/World/ICL009VisualMaterials/DuckOriginalTexture"
        material = UsdShade.Material.Define(self.stage, path)
        shader = UsdShade.Shader.Define(self.stage, path + "/OmniPBR")
        shader.CreateImplementationSourceAttr().Set(UsdShade.Tokens.sourceAsset)
        shader.SetSourceAsset(Sdf.AssetPath("OmniPBR.mdl"), "mdl")
        shader.SetSourceAssetSubIdentifier("OmniPBR", "mdl")
        shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(paths[0]))
        shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1.0))
        shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(0.55)
        shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(0.0)
        shader.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(False)
        shader.CreateOutput("out", Sdf.ValueTypeNames.Token)
        material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
        bound = []
        for prim in Usd.PrimRange(root):
            if prim.IsA(UsdGeom.Mesh):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.strongerThanDescendants)
                bound.append(str(prim.GetPath()))
        if not bound:
            raise ValueError("No duck mesh available for original-texture material")
        self.result["duck_material_repair"] = dict(policy="original_diffuse_explicit_omnipbr",
            diffuse_texture=paths[0], texture_sha256=hashlib.sha256(Path(paths[0]).read_bytes()).hexdigest(),
            bound_meshes=bound, material=path)

    def states(self):
        if self._state_cache is not None:
            return self._state_cache
        states = {}
        for name, obj in self.native_objects.items():
            position, quaternion = obj.get_world_pose()
            linear = numpy_value(obj.get_linear_velocity()).reshape(3)
            angular = numpy_value(obj.get_angular_velocity()).reshape(3)
            state = {
                "position_m": numpy_value(position).tolist(),
                "quaternion_wxyz": numpy_value(quaternion).tolist(),
                "linear_velocity_m_s": linear.tolist(),
                "angular_velocity_rad_s": angular.tolist(),
                "speed": float(np.linalg.norm(linear)),
                "angular_speed": float(np.linalg.norm(angular)),
            }
            if name == "target":
                state["center_world_m"] = object_center(
                    state, self.target_entry
                ).tolist()
            states[name] = state
        self._state_cache = states
        return states

    def sample(self):
        robots = []
        for arm in self.arms:
            position, rotation = arm.pose()
            quaternion = Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]
            pose = np.concatenate([position, quaternion])
            previous = self.previous_ee_pose.get(arm.index)
            if previous is None:
                delta_xyz = np.zeros(3)
                delta_rotation = np.zeros(3)
            else:
                delta_xyz = pose[:3] - previous[:3]
                delta_rotation = (
                    Rotation.from_quat(np.roll(pose[3:], -1))
                    * Rotation.from_quat(np.roll(previous[3:], -1)).inv()
                ).as_rotvec()
            self.previous_ee_pose[arm.index] = pose.copy()
            robots.append(
                {
                    "joint_names": arm.names,
                    "positions": arm.robot.get_joint_positions().tolist(),
                    "velocities": arm.robot.get_joint_velocities().tolist(),
                    "joint_position_command": arm.commanded.tolist(),
                    "ee_pose_world_xyz_wxyz": pose.tolist(),
                    "ee_delta_world_xyz_rotvec": {
                        "translation_m": delta_xyz.tolist(),
                        "rotation_rad": delta_rotation.tolist(),
                    },
                    "phase": arm.phase,
                }
            )
        timestamp = {
            "step": self.step_count,
            "time_s": self.step_count * self.physics_dt,
            "native_physics_step": int(self.native_env.sim._sim_step_counter),
        }
        row = dict(timestamp, robots=robots, objects=self.states())
        self.stream.write(json.dumps(row) + "\n")
        self.joint_stream.write(
            json.dumps(
                dict(
                    timestamp,
                    robots=[
                        {
                            "joint_names": robot["joint_names"],
                            "positions": robot["positions"],
                            "velocities": robot["velocities"],
                            "joint_position_command": robot[
                                "joint_position_command"
                            ],
                            "phase": robot["phase"],
                        }
                        for robot in robots
                    ],
                )
            )
            + "\n"
        )
        self.ee_pose_stream.write(
            json.dumps(
                dict(
                    timestamp,
                    robots=[
                        {
                            "ee_pose_world_xyz_wxyz": robot[
                                "ee_pose_world_xyz_wxyz"
                            ],
                            "phase": robot["phase"],
                        }
                        for robot in robots
                    ],
                )
            )
            + "\n"
        )
        self.ee_delta_stream.write(
            json.dumps(
                dict(
                    timestamp,
                    robots=[
                        {
                            "ee_delta_world_xyz_rotvec": robot[
                                "ee_delta_world_xyz_rotvec"
                            ],
                            "phase": robot["phase"],
                        }
                        for robot in robots
                    ],
                )
            )
            + "\n"
        )

    def setup_video(self):
        toy_lens_audit = (
            os.environ.get("ICL009_TOY_LENS_AUDIT", "0") == "1"
        )
        audit_forward = np.asarray(CAMERA_LENS_FORWARD_LOCAL, dtype=float)
        audit_forward /= np.linalg.norm(audit_forward)
        audit_lens_center = (
            np.asarray(CAMERA_LENS_CENTER_LOCAL_M, dtype=float)
            + 0.005 * audit_forward
        ).tolist()
        self.recorder = RGBVideoRecorder(
            self.native_env,
            self.output_dir / "video.mp4",
            camera_name="cam_head",
            fps=30,
            every_steps=1,
            all_cameras=True,
            include_third_person=True,
            include_toy_lens_audit=toy_lens_audit,
            toy_lens_center_local=audit_lens_center,
            toy_lens_forward_local=CAMERA_LENS_FORWARD_LOCAL,
            toy_lens_horizontal_fov_deg=CAMERA_HORIZONTAL_FOV_DEG,
            episode_writer=self.episode_writer,
        )
        from .render_stability import install_capture
        install_capture(self)
        self.recorder.warmup(render_frames=10, advance_physics=self.advance_physics)
        import imageio.v2 as imageio
        imageio.imwrite(self.output_dir / "appearance_initial.png", self.recorder._previous_frame)
        self._verify_v39_rendered_clutter()
        self.frame_count = self.recorder.frame_count
        self.result["video_start_step"] = self.step_count
        self.result["camera_videos"] = self.recorder.camera_videos
        self.result["camera_frame_index"] = "video_frames.jsonl"
        if toy_lens_audit:
            self.result["toy_lens_audit_video"] = {
                "file": "video_toy_lens_audit.mp4",
                "frames": 0,
                "position_source": (
                    "toy_camera_lens_axis_5mm_outside_front_surface"
                ),
                "axis_source": "toy_camera_lens_forward",
            }
        self.next_capture = self.step_count * self.physics_dt + 1.0 / 30.0

    def step(self):
        for owner, method, blocked in getattr(self, '_physical_pose_guard_bindings', []):
            if getattr(owner, method) is not blocked:
                raise RuntimeError('Task-object physical pose guard was replaced')
        if getattr(self, '_capture_camera_carry_path', None) is not None:
            self._capture_camera_carry_path.append(
                self.active_arm.commanded[self.active_arm.arm].copy().tolist())
        from env.robot_manager.control_manager import MetaControl

        self.native_env.step(
            [MetaControl(copy.deepcopy(self.pending_controls))]
        )
        capture = (
            self.recorder is not None
            and (self.step_count + 1) * self.physics_dt + 1e-9 >= self.next_capture
        )
        self.advance_physics(render=capture)
        from .button_contact_audit import check_pending
        check_pending(self)
        contacts = self.result.get("shutter_physx_contacts", {})
        if contacts.get('self_arm_violations'):
            raise ValueError('Physical robot self-contact: '+str(contacts['self_arm_violations'][0]))
        if contacts.get("cross_arm_violations"):
            raise ValueError(f"Cross-arm physical collision: {contacts['cross_arm_violations'][0]}")
        if contacts.get("errors"):
            raise ValueError(f"Contact diagnostics failed: {contacts['errors']}")
        if capture:
            self.recorder.capture(force=True)
            self.frame_count += 1
            self.next_capture += 1.0 / 30.0

    def advance_physics(self, *, render):
        self.native_env.sim_step(render=render)
        if self._grasp_attachment_enabled:
            self._sync_grasp_attachment()
        self.step_count += 1
        self._state_cache = None
        self.sample()
        if hasattr(self, "_v39_robot_geometry"):
            self._check_v39_robot_clearance()

    def drive(self, generator):
        for _ in generator:
            self.step()

    def hold(self, arm, seconds, grip):
        joints = arm.robot.get_joint_positions()[arm.arm].copy()
        for _ in range(max(1, int(round(seconds / self.physics_dt)))):
            arm.command(joints, grip)
            self.step()

    def action_hold(self, arm, actions, grip):
        joints = arm.robot.get_joint_positions()[arm.arm].copy()
        for _ in range(actions):
            for _ in range(4):
                arm.command(joints, grip)
                self.step()

    @staticmethod
    def _target_ee_pose(
        object_position,
        object_rotation,
        object_point_in_object,
        relative_position,
        relative_rotation,
    ):
        ee_rotation = object_rotation @ relative_rotation.T
        object_point = (
            np.asarray(object_position)
            + np.asarray(object_rotation)
            @ np.asarray(object_point_in_object)
        )
        ee_position = object_point - ee_rotation @ np.asarray(relative_position)
        return ee_position, ee_rotation

    def _calibrate_grasp(self, arm):
        state = self.states()["toy_camera"]
        ee_position, ee_rotation = arm.pose()
        object_rotation = quaternion_wxyz_to_rotation(state["quaternion_wxyz"])
        grasp_position = np.asarray(state["position_m"]) + object_rotation @ np.asarray(
            CAMERA_GRASP_LOCAL_M
        )
        self.grasp_reference = ee_rotation.T @ (
            grasp_position - ee_position
        )
        self.grasp_rotation_reference = ee_rotation.T @ object_rotation
        self.result["grasp_reference"] = {
            "object_position_in_link6_m": self.grasp_reference.tolist(),
            "object_rotation_in_link6_wxyz": np.roll(
                Rotation.from_matrix(self.grasp_rotation_reference).as_quat(), 1
            ).tolist(),
        }

    def _sync_grasp_attachment(self):
        if not self._grasp_attachment_enabled:
            return
        camera = self.native_objects.get("toy_camera")
        if camera is None:
            return
        if self.grasp_reference is None or self.grasp_rotation_reference is None:
            return
        # Model the enabled attachment as a rigid transform from the measured
        # link6 pose.  Snapping the camera to the commanded trajectory while
        # the physical arm catches up creates artificial grasp drift and an
        # object that visually leaves the fingers.
        ee_position, ee_rotation = self.active_arm.pose()
        object_rotation = ee_rotation @ self.grasp_rotation_reference
        grasp_point = ee_position + ee_rotation @ self.grasp_reference
        object_position = grasp_point - object_rotation @ np.asarray(
            CAMERA_GRASP_LOCAL_M
        )
        quaternion_wxyz = Rotation.from_matrix(object_rotation).as_quat()[
            [3, 0, 1, 2]
        ]
        camera.set_world_pose(
            position=object_position, orientation=quaternion_wxyz
        )

    def _enable_grasp_attachment(self):
        self._grasp_attachment_enabled = True
        self.result["grasp_attachment_constraints"] = 1
        self.result["grasp_attachment_mode"] = (
            "enabled_after_bilateral_contact_and_contact_closure"
        )
        camera_state = self.states()["toy_camera"]
        self._attachment_start_position = np.asarray(
            camera_state["position_m"], dtype=float
        )
        self._attachment_start_quaternion = np.asarray(
            camera_state["quaternion_wxyz"], dtype=float
        )
        self._attachment_goal_position = self._attachment_start_position.copy()
        self._attachment_goal_quaternion = self._attachment_start_quaternion.copy()
        self._attachment_fraction = 1.0
        self._sync_grasp_attachment()

    def _detach_grasp_attachment(
        self, position, quaternion_wxyz
    ):
        if self._grasp_attachment_enabled:
            raise RuntimeError('Attachment release forbidden in friction-only run')
        self.result['physical_release_mode'] = 'open_gripper_without_object_pose_write'
        self._grasp_attachment_enabled = False
        self._attachment_start_position = None
        self._attachment_start_quaternion = None
        self._attachment_goal_position = None
        self._attachment_goal_quaternion = None
        self._attachment_fraction = 1.0
        self.result["grasp_attachment_released"] = True

    def _grasp_drift(self):
        state = self.states()["toy_camera"]
        arm = self.active_arm
        ee_position, ee_rotation = arm.pose()
        object_rotation = quaternion_wxyz_to_rotation(state["quaternion_wxyz"])
        grasp_position = np.asarray(state["position_m"]) + object_rotation @ np.asarray(
            CAMERA_GRASP_LOCAL_M
        )
        relative_position = ee_rotation.T @ (
            grasp_position - ee_position
        )
        relative_rotation = ee_rotation.T @ object_rotation
        translation = float(
            np.linalg.norm(relative_position - self.grasp_reference)
        )
        angle = math.degrees(
            Rotation.from_matrix(
                relative_rotation @ self.grasp_rotation_reference.T
            ).magnitude()
        )
        if (
            not self._grasp_attachment_enabled
            and (translation > 0.03 or angle > 12.0)
        ):
            raise RuntimeError(
                f"Toy camera lost grasp: {translation * 1000:.2f} mm / {angle:.2f} deg"
            )
        return translation, angle

    def _park_direct(self, arm, seconds=2.0):
        start = arm.robot.get_joint_positions()[arm.arm].copy()
        goal = self.parking[arm.index]
        steps = max(1, int(round(seconds / self.physics_dt)))
        for step in range(steps):
            fraction = (step + 1) / steps
            arm.command(start + (goal - start) * fraction, GRIPPER_OPEN_M)
            self.step()

    def _move_carried_to_camera_pose(self, position, quaternion_wxyz, seconds, phase):
        from .motion_timing import seconds as retimed_seconds
        seconds=retimed_seconds(self,seconds,phase)
        from .audited_camera_transport import validate, execute
        from core.common.curobo_planning import resample_path
        arm=self.active_arm
        state=self.states()['toy_camera']
        ep,er=arm.pose()
        cr=quaternion_wxyz_to_rotation(state['quaternion_wxyz'])
        relative_r=er.T@cr
        relative_t=er.T@(np.asarray(state['position_m'])-ep)
        requested_quaternion=list(quaternion_wxyz)
        current=arm.robot.get_joint_positions()[arm.arm].copy()
        original_rotation=quaternion_wxyz_to_rotation(quaternion_wxyz)
        candidates=[(None,0.,original_rotation)]
        if phase=='lift_camera':
            for degrees in (1.,-1.,2.,-2.):
                for axis in (1,0,2):
                    adjusted=Rotation.from_rotvec(np.eye(3)[axis]*math.radians(degrees)).as_matrix()@original_rotation
                    candidates.append((axis,degrees,adjusted))
        from .shutter_self_mesh_guard import check_path as check_mesh_path
        proposals=[]
        self.result.setdefault('lift_route_proposals',[]).append(dict(phase=phase,requested_quaternion_wxyz=requested_quaternion,candidates=proposals))
        path=None
        for axis,degrees,rotation in candidates:
            goal_r=rotation@relative_r.T
            goal_p=np.asarray(position)-goal_r@relative_t
            try:
                waypoints=cartesian_joint_path(arm.kine,ep,er,goal_p,goal_r,current,seconds=seconds,position_step=.001,max_joint_step=.025)
                candidate=resample_path(np.vstack((current,waypoints)),int(round(seconds/self.physics_dt)))
                check=check_mesh_path(arm.kine,candidate)
                proposals.append(dict(world_axis=axis,angle_deg=degrees,self_mesh=check,executed=False))
                if not check['passed']:continue
                validate(self,arm,candidate,phase)
                path=candidate
                quaternion_wxyz=np.roll(Rotation.from_matrix(rotation).as_quat(),1).tolist()
                proposals[-1]['selected']=True
                break
            except (RuntimeError,ValueError) as error:
                proposals.append(dict(world_axis=axis,angle_deg=degrees,error=str(error),executed=False))
        if path is None:raise RuntimeError('No fully validated bounded2degree camera transport route: '+str(proposals))
        proposals[-1]['executed']=True
        execute(self,path,phase,GRIPPER_CLOSED_CAMERA_M)
        final=self.states()['toy_camera']
        self.result.setdefault('probe_feedforward_reports',[]).append(dict(phase=phase,points=len(path),position_error_m=float(np.linalg.norm(np.asarray(final['position_m'])-position)),angle_error_deg=float(np.degrees(Rotation.from_matrix(quaternion_wxyz_to_rotation(quaternion_wxyz)@quaternion_wxyz_to_rotation(final['quaternion_wxyz']).T).magnitude())),policy='measured-grip continuous Cartesian IK; no object pose writes and no noisy per-step object servo'))
        self._grasp_drift()

    def _servo_camera_pose(self, target_position, target_quaternion, seconds):
        """Refine the measured toy-camera pose after cuRobo transport."""
        arm = self.active_arm
        start = self.states()["toy_camera"]
        start_position = np.asarray(start["position_m"], dtype=float)
        start_rotation = quaternion_wxyz_to_rotation(start["quaternion_wxyz"])
        target_position = np.asarray(target_position, dtype=float)
        target_rotation = quaternion_wxyz_to_rotation(target_quaternion)
        from_grasp = self.grasp_reference
        from_grasp_rotation = self.grasp_rotation_reference
        duration = max(
            float(seconds),
            1.5 * np.linalg.norm(target_position - start_position) / 0.01,
            1.5
            * Rotation.from_matrix(
                target_rotation @ start_rotation.T
            ).magnitude()
            / 0.04,
        )
        control_dt = 4.0 * self.physics_dt
        count = max(1, int(math.ceil(duration / control_dt)))
        slerp = Slerp([0.0, 1.0], Rotation.from_matrix([start_rotation, target_rotation]))
        converged = 0
        maximum_drift = 0.0
        maximum_rotation_drift = 0.0
        for tick in range(count + 90):
            state = self.states()["toy_camera"]
            measured_position = np.asarray(state["position_m"], dtype=float)
            measured_rotation = quaternion_wxyz_to_rotation(
                state["quaternion_wxyz"]
            )
            drift, rotation_drift = self._grasp_drift()
            maximum_rotation_drift = max(maximum_rotation_drift, rotation_drift)
            maximum_drift = max(maximum_drift, drift)
            position_error = target_position - measured_position
            angle_error = Rotation.from_matrix(
                target_rotation @ measured_rotation.T
            ).magnitude()
            if np.linalg.norm(position_error) <= .0015 and angle_error <= math.radians(1.) and drift <= .002:
                converged += 1
                for _ in range(4):
                    arm.command(arm.commanded[arm.arm].copy(), GRIPPER_CLOSED_CAMERA_M)
                    self.step()
                if converged >= 16:
                    self.result.setdefault('pose_deadband_holds', []).append(dict(phase=arm.phase, ticks=converged))
                    break
                continue
            converged = 0
            if tick >= count:
                converged = (
                    converged
                    + 1
                    if np.linalg.norm(position_error) <= 0.0015
                    and angle_error <= math.radians(1.0)
                    and drift <= 0.002
                    else 0
                )
                if converged >= 4:
                    break
            progress = min(1.0, (tick + 1) / count)
            progress = progress * progress * (3.0 - 2.0 * progress)
            desired_position = (
                start_position + (target_position - start_position) * progress
            )
            desired_rotation = slerp(progress).as_matrix()
            ee_position, ee_rotation = arm.pose()
            object_relative = ee_rotation.T @ (
                measured_position - ee_position
            )
            # Reconstruct the current physical grip transform. The camera can
            # rotate slightly in a friction grip; the reset-time calibration is
            # retained for slip guards, not used as an immutable attachment.
            measured_relative_rotation = ee_rotation.T @ measured_rotation
            target_ee_rotation = desired_rotation @ measured_relative_rotation.T
            # solve_servo_increment already rotates about object_relative.
            # Supply object-origin displacement, not an EE displacement that
            # would apply the rotation lever-arm compensation a second time.
            translation = desired_position - measured_position
            distance = np.linalg.norm(translation)
            terminal = True
            translation_limit = .0005 if terminal else .002
            if distance > translation_limit:
                translation *= translation_limit / distance
            if terminal:
                delta_rotation = Rotation.from_matrix(target_ee_rotation @ ee_rotation.T).as_rotvec()
                delta_angle = np.linalg.norm(delta_rotation)
                if delta_angle > math.radians(.1):
                    target_ee_rotation = Rotation.from_rotvec(delta_rotation * math.radians(.1)/delta_angle).as_matrix() @ ee_rotation
            current = arm.robot.get_joint_positions()[arm.arm].copy()
            command, _ = solve_servo_increment(
                arm.kine,
                ee_position,
                ee_rotation,
                object_relative,
                translation,
                target_ee_rotation,
                current,
                np.eye(3),
                np.eye(3),
                max_joint_step=.01 if terminal else .08,
            )
            self._check_closed_press_mesh_path(arm,[current,(current+command)/2,command],arm.phase)
            for _ in range(4):
                arm.command(command, GRIPPER_CLOSED_CAMERA_M)
                self.step()
        state = self.states()["toy_camera"]
        final_error = float(
            np.linalg.norm(np.asarray(state["position_m"]) - target_position)
        )
        final_angle = math.degrees(
            Rotation.from_matrix(
                target_rotation
                @ quaternion_wxyz_to_rotation(state["quaternion_wxyz"]).T
            ).magnitude()
        )
        placement = arm.phase == "place_camera"
        position_tolerance = (
            CAMERA_PLACEMENT_POSITION_TOLERANCE_M
            if placement
            else CAMERA_SERVO_POSITION_TOLERANCE_M
        )
        angle_tolerance = (
            CAMERA_PLACEMENT_ANGLE_TOLERANCE_DEG
            if placement
            else CAMERA_SERVO_ANGLE_TOLERANCE_DEG
        )
        report = {
            "phase": arm.phase,
            "position_error_m": final_error,
            "angle_error_deg": final_angle,
            "maximum_grasp_drift_m": maximum_drift,
            "maximum_grasp_rotation_drift_deg": maximum_rotation_drift,
            "controller": "measured_object_transform_with_single_lever_arm_compensation",
            "position_tolerance_m": position_tolerance,
            "angle_tolerance_deg": angle_tolerance,
            "converged": (
                final_error <= position_tolerance
                and final_angle <= angle_tolerance
            ),
        }
        self.result.setdefault("servo_reports", []).append(report)
        if not report["converged"]:
            raise RuntimeError(f"Toy-camera servo failed: {report}")

    def _servo_aim_center(self, seconds=2.0, phase="held_aim", gain=0.65):
        """Close the lens-to-target loop after the held object has settled."""
        target_center = np.asarray(
            self.states()["target"]["center_world_m"], dtype=float
        )
        last_metrics = None
        attempts = 0
        move_seconds = max(0.8, float(seconds) / 2.0)
        for _ in range(4):
            attempts += 1
            state = self.states()["toy_camera"]
            last_metrics = aim_metrics(
                state["position_m"],
                state["quaternion_wxyz"],
                target_center,
            )
            if last_metrics["passed"]:
                break

            lens_center, _ = camera_frame(
                state["position_m"], state["quaternion_wxyz"]
            )
            target_direction = target_center - lens_center
            target_direction /= np.linalg.norm(target_direction)
            aligned, _ = Rotation.align_vectors(
                np.vstack((target_direction, np.array([0.0, 0.0, 1.0]))),
                np.array(
                    [
                        CAMERA_LENS_FORWARD_LOCAL,
                        [0.0, 0.0, 1.0],
                    ]
                ),
                weights=np.array([1.0, 0.1]),
            )
            desired_quaternion = np.roll(aligned.as_quat(), 1).tolist()
            target_position = np.asarray(state["position_m"], dtype=float)
            self._move_carried_to_camera_pose(
                target_position,
                desired_quaternion,
                seconds=move_seconds,
                phase=phase,
            )
            self._servo_camera_pose(
                target_position,
                desired_quaternion,
                seconds=move_seconds,
            )

        state = self.states()["toy_camera"]
        last_metrics = aim_metrics(
            state["position_m"],
            state["quaternion_wxyz"],
            target_center,
        )
        report = {
            "phase": phase,
            "attempts": attempts,
            "passed": bool(last_metrics["passed"]),
            "angle_error_deg": last_metrics["angle_error_deg"],
            "normalized_center": last_metrics["normalized_center"],
            "in_center_roi": last_metrics["in_center_roi"],
        }
        self.result["aim_servo"] = report
        self.result.setdefault("aim_servo_reports", []).append(report)
        if not report["passed"]:
            raise RuntimeError(f"Toy-camera aim servo failed: {report}")

    def _held_aim_window(self, actions=HELD_STABLE_ACTIONS):
        arm = self.active_arm
        records = []
        if "held_aim_window" in self.result:
            self.result.setdefault("held_aim_windows", []).append(
                copy.deepcopy(self.result["held_aim_window"])
            )
        joints = arm.robot.get_joint_positions()[arm.arm].copy()
        for _ in range(actions):
            for _ in range(4):
                arm.command(joints, GRIPPER_CLOSED_CAMERA_M)
                self.step()
            state = self.states()["toy_camera"]
            records.append(
                aim_metrics(
                    state["position_m"],
                    state["quaternion_wxyz"],
                    self.states()["target"]["center_world_m"],
                )
            )
        passed = len(records) == actions and all(
            record["passed"] for record in records
        )
        self.result["held_aim_window"] = {
            "actions": actions,
            "passed": passed,
            "records": records,
        }
        if not passed:
            raise RuntimeError("Held toy-camera aim did not remain within contract")

    def _gripper_distance_to_world_point(self, arm, point):
        ee_position, ee_rotation = arm.pose()
        measured_grip = np.asarray(
            arm.robot.get_joint_positions()[arm.grip], dtype=float
        )
        vertices = []
        for mesh in self.gripper_geometry.meshes(measured_grip).values():
            mesh = np.asarray(mesh, dtype=float).reshape(-1, 3)
            vertices.append(mesh @ ee_rotation.T + ee_position)
        points = np.concatenate(vertices, axis=0)
        distances = np.linalg.norm(points - np.asarray(point, dtype=float), axis=1)
        return float(distances.min())

    def _reserved_arm_linear_move(
        self,
        arm,
        link6_position,
        tool_rotation,
        seconds,
        phase,
        active_grip,
    ):
        from .motion_timing import seconds as retimed_seconds
        seconds=retimed_seconds(self,seconds,phase)
        shutter_grip = float(load_profile().get("shutter_grip_m", GRIPPER_CLOSED_CAMERA_M))
        arm.mark(phase)
        active = self.active_arm
        active_joints = getattr(self, "_shutter_hold_joints", active.commanded[active.arm]).copy()
        current = arm.robot.get_joint_positions()[arm.arm].copy()
        from core.common.x5_kinematics import cartesian_joint_path
        from core.common.curobo_execution import episode_backend
        from core.common.curobo_planning import resample_path
        import torch

        start_position, start_rotation = arm.pose()
        steps = max(1, int(round(float(seconds) / self.physics_dt)))
        if phase == "shutter_withdraw":
            waypoints = self._executed_shutter_press_path[::-1].copy()
            if float(np.max(np.abs(current - waypoints[0]))) > 0.025:
                raise ValueError("Shutter press endpoint cannot safely join the saved reverse path")
            path = resample_path(waypoints, steps)
        else:
            waypoints = cartesian_joint_path(
                arm.kine, start_position, start_rotation,
                np.asarray(link6_position, dtype=float),
                np.asarray(tool_rotation, dtype=float), current,
                seconds=seconds, position_step=0.003, max_joint_step=0.08,
            )
            path = resample_path(np.vstack((current, waypoints)), steps)
            if phase == "shutter_press":
                self._executed_shutter_press_path = np.vstack((current, path)).copy()
        backend = episode_backend(self)
        backend.refresh(arm.index, None, phase)
        graph = backend.planner.motion_planner.graph_planner
        if graph is None:
            raise RuntimeError("Shutter Cartesian path requires the native feasibility checker")
        samples = torch.as_tensor(path, device=graph.device_cfg.device, dtype=graph.device_cfg.dtype)
        feasible = graph.check_samples_feasibility(samples).reshape(-1)
        passed = feasible.numel() == len(path) and bool(feasible.all().item())
        validation = {"phase": phase, "ik_waypoints": len(waypoints),
            "control_waypoints": len(path), "hard_feasible": passed,
            "maximum_joint_increment_rad": float(np.abs(np.diff(path, axis=0)).max()),
            "rejected_indices": torch.nonzero(~feasible, as_tuple=False).reshape(-1).cpu().tolist()}
        self.result.setdefault("shutter_cartesian_path_checks", []).append(validation)
        print("[SHUTTER CARTESIAN CHECK] " + json.dumps(validation), flush=True)
        if not passed:
            raise RuntimeError(f"Shutter Cartesian path rejected before motion: {validation}")
        with (self.output_dir / "shutter_cartesian_paths.jsonl").open("a") as stream:
            stream.write(json.dumps({**validation, "positions_rad": path.tolist()}) + "\n")
        if phase == 'shutter_align':
            saved = self._audited_shutter_approach_path
            if float(np.max(np.abs(current-saved[-1]))) > .025:
                raise RuntimeError('Staging endpoint cannot join align path')
            self._audited_shutter_approach_path = np.vstack((saved,current,path))
        self._check_closed_press_mesh_path(arm,path,phase)
        executed=[current.copy()]
        force_before=self.result.get('right_button_contact_audit',{}).get('press_force_points',0)
        if phase=='shutter_press':self._force_triggered_press=False
        for command in path:
            arm.command(command, shutter_grip)
            active.command(active_joints, active_grip)
            self.step()
            executed.append(np.asarray(command).copy())
            if phase=='shutter_press' and self.result.get('right_button_contact_audit',{}).get('press_force_points',0)>force_before:
                self._force_triggered_press=True
                self._executed_shutter_press_path=np.asarray(executed)
                self.result['shutter_contact_stop']=dict(passed=True,step=self.step_count,executed_waypoints=len(executed)-1,planned_waypoints=len(path),camera_state=self.states()['toy_camera'],controller='stop_on_first_audited_real_button_force_then_reverse_actual_prefix',object_pose_writes=False)
                break
        if phase=='shutter_press' and not self._force_triggered_press:
            raise RuntimeError('Shutter press reached its geometric limit without an audited real force contact')
        actual_position, actual_rotation = arm.pose()
        position_error = float(
            np.linalg.norm(actual_position - np.asarray(link6_position, dtype=float))
        )
        angle_error = math.degrees(
            Rotation.from_matrix(
                np.asarray(tool_rotation, dtype=float) @ actual_rotation.T
            ).magnitude()
        )
        report = {
            "phase": phase,
            "position_error_m": position_error,
            "angle_error_deg": angle_error,
            "passed": position_error <= 0.015 and angle_error <= 5.0,
        }
        self.result.setdefault("shutter_motion_reports", []).append(report)
        if not report["passed"]:
            raise RuntimeError(f"Reserved-arm shutter motion failed: {report}")

    def _refine_shutter_contact(self, arm, finger, shutter_local, standoff):
        """Bounded measured-tip corrections, each through the collision planner."""
        shutter_grip = float(load_profile().get("shutter_grip_m", GRIPPER_CLOSED_CAMERA_M))
        records = []
        self.result.setdefault("shutter_tip_refinement_reports", []).append(records)
        for iteration in range(7):
            state = self.states()["toy_camera"]
            rotation = quaternion_wxyz_to_rotation(state["quaternion_wxyz"])
            target = np.asarray(state["position_m"]) + rotation @ shutter_local
            position, tool_rotation = arm.pose()
            grip = arm.robot.get_joint_positions()[arm.grip]
            mesh = np.asarray(self.gripper_geometry.meshes(grip)[finger]).reshape(-1, 3)
            vertices = mesh @ tool_rotation.T + position
            nearest = vertices[np.linalg.norm(vertices - target, axis=1).argmin()]
            error = target - nearest
            distance = float(np.linalg.norm(error))
            record = {"iteration": iteration, "distance_m": distance,
                      "target_world_m": target.tolist(), "tip_world_m": nearest.tolist()}
            records.append(record)
            if distance <= 0.003 or iteration == 6 or distance > 0.020:
                break
            correction = target + rotation @ np.asarray(load_profile()['shutter_normal_local']) * standoff - nearest
            correction *= min(1.0, 0.003 / max(float(np.linalg.norm(correction)), 1e-12))
            record["correction_m"] = correction.tolist()
            # Accumulate on the commanded FK pose. Restarting from measured
            # pose discards the existing load/tracking compensation each time.
            commanded_pose = arm.kine.fk(arm.commanded[arm.arm])
            commanded_position = commanded_pose[:3, 3]
            commanded_rotation = commanded_pose[:3, :3]
            record["commanded_position_m"] = commanded_position.tolist()
            record["goal_position_m"] = (commanded_position + correction).tolist()
            print("[SHUTTER TIP FEEDBACK] " + json.dumps(record), flush=True)
            self._single_cartesian_move(
                arm, commanded_position + correction, commanded_rotation,
                seconds=0.6, grip=shutter_grip,
                phase="shutter_tip_refine", other_grip=GRIPPER_CLOSED_CAMERA_M,
            )
            command = arm.commanded[arm.arm].copy()
            for _ in range(max(1, int(round(0.15 / self.physics_dt)))):
                arm.command(command, shutter_grip)
                self.active_arm.command(self._shutter_hold_joints, GRIPPER_CLOSED_CAMERA_M)
                self.step()
        return records

    def _enable_shutter_contact_diagnostics(self):
        import carb
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools
        self._contact_diagnostic_active = True
        settings = carb.settings.get_settings()
        report = {"enabled_bodies": [], "pairs": {}, "errors": [], "headers_total": 0,
                  "headers_during_shutter": 0,
                  "disableContactProcessing_before": settings.get("/physics/disableContactProcessing")}
        settings.set_bool("/physics/disableContactProcessing", False)
        report["disableContactProcessing_after"] = settings.get("/physics/disableContactProcessing")
        self.result["shutter_physx_contacts"] = report
        for prim in self.stage.Traverse():
            if any(name in str(prim.GetPath()) for name in ("/robot0/", "/robot1/")) and prim.HasAPI(UsdPhysics.RigidBodyAPI) and not prim.IsInstanceProxy():
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0.0)
                report["enabled_bodies"].append(str(prim.GetPath()))
        if not report["enabled_bodies"]:
            raise RuntimeError("No right-arm rigid bodies available for contact diagnostics")
        self._pending_button_force_contacts=[]
        def capture(headers, data):
            report["headers_total"] += len(headers)
            if not self._contact_diagnostic_active:
                return
            report["headers_during_shutter"] += len(headers)
            try:
                for header in headers:
                    actors = [str(PhysicsSchemaTools.intToSdfPath(header.actor0)), str(PhysicsSchemaTools.intToSdfPath(header.actor1))]
                    colliders = [str(PhysicsSchemaTools.intToSdfPath(header.collider0)), str(PhysicsSchemaTools.intToSdfPath(header.collider1))]
                    if not any("/robot0/" in path or "/robot1/" in path for path in actors + colliders):
                        continue
                    key = " | ".join(sorted(colliders))
                    item = report["pairs"].setdefault(key, {"actors": actors, "colliders": colliders,
                        "points": 0, "min_separation_m": None, "max_impulse": 0.0, "first_step": self.step_count})
                    for index in range(header.contact_data_offset, header.contact_data_offset + header.num_contact_data):
                        point = data[index]
                        right_actor=next((v for v in actors if '/robot1/' in v),None)
                        camera_pair=any('icl009_camera_visual_v50b' in v for v in actors+colliders)
                        impulse_norm=float(np.linalg.norm(point.impulse))
                        if right_actor and camera_pair and impulse_norm>1e-6:
                            self._pending_button_force_contacts.append(dict(event_step=self.step_count,phase=self.arms[1].phase,right_actor=right_actor,position_world_m=[float(x) for x in point.position],impulse_norm_Ns=impulse_norm,separation_m=float(point.separation)))
                        separation = float(point.separation)
                        item["points"] += 1
                        item["min_separation_m"] = separation if item["min_separation_m"] is None else min(item["min_separation_m"], separation)
                        item["max_impulse"] = max(item["max_impulse"], float(np.linalg.norm(point.impulse)))
                        item["last_position_world_m"] = [float(x) for x in point.position]
                        item["last_step"] = self.step_count
                        same_arm=any(all(f'/robot{i}/' in p for p in actors) for i in (0,1))
                        if same_arm and (separation < -.0001 or float(np.linalg.norm(point.impulse)) > 1e-6):
                            report.setdefault('self_arm_violations',[]).append(dict(step=self.step_count,colliders=colliders,separation_m=separation,impulse=float(np.linalg.norm(point.impulse))))
                        cross_arm = any("/robot0/" in p for p in actors) and any("/robot1/" in p for p in actors)
                        if cross_arm and (separation < -0.0001 or float(np.linalg.norm(point.impulse)) > 1e-6):
                            report.setdefault("cross_arm_violations", []).append(dict(
                                step=self.step_count, colliders=colliders, separation_m=separation,
                                impulse=float(np.linalg.norm(point.impulse))))
            except Exception as error:
                if not report["errors"]:
                    report["errors"].append(str(error))
        self._shutter_contact_subscription = get_physx_simulation_interface().subscribe_contact_report_events(capture)

    def _check_closed_shutter_grip(self,arm,phase):
        measured=np.asarray(arm.robot.get_joint_positions()[arm.grip])
        record=dict(phase=phase,measured_m=measured.tolist(),closed_command_m=0.,maximum_allowed_m=.002,passed=bool(np.max(np.abs(measured))<=.002))
        self.result.setdefault('closed_shutter_grip_checks',[]).append(record)
        if not record['passed']:raise ValueError('Reserved gripper not fully closed: '+str(record))

    def _press_shutter_with_reserved_arm(self):
        self._contact_diagnostic_active = True
        active = self.active_arm
        shutter_arm = self.arms[1 - active.index]
        # Preserve the load-compensated holding command. Replacing it with
        # measured joints at each phase accumulated camera sag in v25.
        self._shutter_hold_joints = active.commanded[active.arm].copy()
        for _ in range(int(round(.4/self.physics_dt))):
            shutter_arm.command(shutter_arm.robot.get_joint_positions()[shutter_arm.arm],0.)
            active.command(self._shutter_hold_joints,GRIPPER_CLOSED_CAMERA_M)
            self.step()
        self._check_closed_shutter_grip(shutter_arm,'at_home_before_approach')
        state = self.states()["toy_camera"]
        camera_position = np.asarray(state["position_m"], dtype=float)
        camera_rotation = quaternion_wxyz_to_rotation(state["quaternion_wxyz"])
        profile = load_profile()
        shutter_grip = float(profile.get("shutter_grip_m", GRIPPER_CLOSED_CAMERA_M))
        shutter_local = np.asarray(
            profile.get("shutter_local_m", CAMERA_SHUTTER_LOCAL_M), dtype=float
        )
        if shutter_local.shape != (3,):
            raise RuntimeError("shutter_local_m must contain three values")
        surface_standoff = float(profile.get("shutter_surface_standoff_m", 0.0005))
        if not 0.0 <= surface_standoff <= 0.001:
            raise ValueError("Shutter surface standoff must be 0..1 mm")
        clearance = float(
            profile.get("shutter_clearance_m", CAMERA_SHUTTER_CLEARANCE_M)
        )
        tilt = math.radians(float(profile.get("shutter_approach_tilt_deg", 0.0)))
        closing_sign = float(profile.get("shutter_closing_sign", 1.0))
        if closing_sign not in (-1.0, 1.0):
            raise ValueError("Shutter closing sign must be -1 or 1")
        from .shutter_pose_validation import validate as validate_shutter_pose
        validate_shutter_pose(profile)
        shutter_world = camera_position + camera_rotation @ shutter_local
        normal = camera_rotation @ np.asarray(profile['shutter_normal_local'])
        normal /= np.linalg.norm(normal)
        approach = camera_rotation @ np.asarray(profile['shutter_approach_local'])
        attempts = []
        success = None
        finger_offsets = profile.get(
            "shutter_finger_offsets_m",
            [
                [0.15757, 0.0144, -0.00514],
                [0.15757, -0.0144, -0.00514],
            ],
        )
        for axis_name, closing in (
            ("camera_local_x", camera_rotation[:, 0]),
            ("camera_local_y", camera_rotation[:, 1]),
        ):
            if profile.get("shutter_axis_preference", axis_name) != axis_name:
                continue
            closing = np.asarray(closing, dtype=float).copy() * closing_sign
            closing -= approach * float(closing @ approach)
            closing /= np.linalg.norm(closing)
            cross = np.cross(approach, closing)
            tool_rotation = np.column_stack((approach, closing, cross))
            tool_rotation = camera_rotation @ np.asarray(profile["shutter_tool_rotation_camera"])
            for finger_index, finger_offset in enumerate(finger_offsets, start=7):
                if profile.get("shutter_preferred_finger", f"link{finger_index}") != f"link{finger_index}":
                    continue
                state = self.states()["toy_camera"]
                camera_position = np.asarray(state["position_m"], dtype=float)
                camera_rotation = quaternion_wxyz_to_rotation(state["quaternion_wxyz"])
                shutter_world = camera_position + camera_rotation @ shutter_local
                normal = camera_rotation @ np.asarray(profile['shutter_normal_local'])
                normal /= np.linalg.norm(normal)
                approach = camera_rotation @ np.asarray(profile['shutter_approach_local'])
                closing = camera_rotation[:, 0 if axis_name == "camera_local_x" else 1].copy() * closing_sign
                closing -= approach * float(closing @ approach)
                closing /= np.linalg.norm(closing)
                tool_rotation = np.column_stack((approach, closing, np.cross(approach, closing)))
                tool_rotation = camera_rotation @ np.asarray(profile["shutter_tool_rotation_camera"])
                finger_offset = np.asarray(finger_offset, dtype=float)
                pre_point = shutter_world - approach * clearance
                press_point = shutter_world + normal * surface_standoff
                pre_link6 = pre_point - tool_rotation @ finger_offset
                press_link6 = press_point - tool_rotation @ finger_offset
                attempt = {
                    "closing_axis": axis_name,
                    "finger": f"link{finger_index}",
                    "finger_offset_m": finger_offset.tolist(),
                    "pre_point_m": pre_point.tolist(),
                    "press_point_m": press_point.tolist(),
                    "pre_link6_m": pre_link6.tolist(),
                    "press_link6_m": press_link6.tolist(),
                    "passed": False,
                }
                attempts.append(attempt)
                shutter_arm.target = "toy_camera"
                try:
                    staging_link6 = pre_link6 - approach * float(profile['shutter_stage_distance_m'])
                    self._single_cartesian_move(
                        shutter_arm, staging_link6, tool_rotation,
                        seconds=3.5, grip=shutter_grip, phase='shutter_stage',
                        other_grip=GRIPPER_CLOSED_CAMERA_M)
                    self._reserved_arm_linear_move(
                        shutter_arm, pre_link6, tool_rotation,
                        seconds=1.5, phase='shutter_align',
                        active_grip=GRIPPER_CLOSED_CAMERA_M)
                    # The staged route replaces the former direct approach.
                    # Preserve the measured closure check before actual press.
                    self._check_closed_shutter_grip(shutter_arm,'before_press')
                    # Refresh the button after approach, before the short
                    # press segment; it belongs to the moving held camera.
                    state = self.states()["toy_camera"]
                    camera_rotation = quaternion_wxyz_to_rotation(state["quaternion_wxyz"])
                    shutter_world = np.asarray(state["position_m"]) + camera_rotation @ shutter_local
                    normal = camera_rotation @ np.asarray(profile['shutter_normal_local'])
                    normal /= np.linalg.norm(normal)
                    press_point = shutter_world + normal * surface_standoff
                    press_link6 = press_point - tool_rotation @ finger_offset
                    attempt["press_point_m"] = press_point.tolist()
                    attempt["press_link6_m"] = press_link6.tolist()
                    self._reserved_arm_linear_move(
                        shutter_arm,
                        press_link6,
                        tool_rotation,
                        seconds=1.2,
                        phase="shutter_press",
                        active_grip=GRIPPER_CLOSED_CAMERA_M,
                    )
                    attempt['tip_refinement']=[]
                    attempt['contact_stop']=self.result['shutter_contact_stop']
                    self._check_closed_shutter_grip(shutter_arm,'after_press')
                    state = self.states()["toy_camera"]
                    measured_shutter_world = np.asarray(state["position_m"]) + quaternion_wxyz_to_rotation(state["quaternion_wxyz"]) @ shutter_local
                    attempt["target_drift_m"] = float(np.linalg.norm(measured_shutter_world - shutter_world))
                    shutter_world = measured_shutter_world
                    attempt["measured_shutter_world_m"] = shutter_world.tolist()
                    contact_distance = self._gripper_distance_to_world_point(
                        shutter_arm, shutter_world
                    )
                    attempt["contact_distance_m"] = contact_distance
                    if contact_distance <= 0.004:
                        success = {
                            **attempt,
                            "passed": True,
                            "shutter_world_m": shutter_world.tolist(),
                            "normal_world": normal.tolist(),
                            "surface_standoff_m": surface_standoff,
                            "target_measurement": "current_camera_pose",
                            "tool_rotation": tool_rotation.tolist(),
                        }
                        break
                except RuntimeError as error:
                    attempt["error"] = str(error)
                    shutter_arm.target = None
            if success is not None:
                break
        if success is None:
            self.result["shutter_press_report"] = {
                "passed": False,
                "attempts": attempts,
            }
            self.result["button_press_implemented"] = True
            self.result["button_press_executed"] = False
            raise RuntimeError(f"Toy-camera shutter press failed: {attempts}")

        self._reserved_arm_linear_move(
            shutter_arm,
            np.asarray(success["pre_link6_m"], dtype=float),
            np.asarray(success["tool_rotation"], dtype=float),
            seconds=1.2,
            phase="shutter_withdraw",
            active_grip=GRIPPER_CLOSED_CAMERA_M,
        )
        self._reverse_shutter_approach(shutter_arm)
        shutter_arm.target = None
        # Open only after retracing the approach to the distant home pose.
        for _ in range(int(round(.3/self.physics_dt))):
            shutter_arm.command(shutter_arm.robot.get_joint_positions()[shutter_arm.arm],GRIPPER_OPEN_M)
            active.command(self._shutter_hold_joints,GRIPPER_CLOSED_CAMERA_M)
            self.step()
        del self._shutter_hold_joints
        post_state = self.states()["toy_camera"]
        post_aim = aim_metrics(
            post_state["position_m"],
            post_state["quaternion_wxyz"],
            self.states()["target"]["center_world_m"],
        )
        success["post_press_aim"] = post_aim
        self.result["shutter_press_report"] = {
            "passed": bool(success["passed"] and post_aim["passed"]),
            "attempts": attempts,
            "selected": success,
        }
        self.result["button_press_implemented"] = True
        self.result["button_press_executed"] = bool(post_aim["passed"])
        if not post_aim["passed"]:
            raise RuntimeError(
                f"Camera aim changed after shutter press: {post_aim}"
            )

    def _reverse_shutter_approach(self, arm):
        from core.common.curobo_execution import episode_backend
        from core.common.curobo_planning import resample_path
        import torch
        arm.mark("shutter_reverse_approach")
        path = self._audited_shutter_approach_path[::-1].copy()
        measured = arm.robot.get_joint_positions()[arm.arm].copy()
        if float(np.max(np.abs(measured - path[0]))) > 0.025:
            raise ValueError("Retreated arm is too far from the saved approach endpoint")
        # Preserve the executed stage+align time sampling on exact reverse.
        path = resample_path(path, len(path))
        backend = episode_backend(self)
        backend.refresh(arm.index, None, "shutter_reverse_approach")
        graph = backend.planner.motion_planner.graph_planner
        samples = torch.as_tensor(path, device=graph.device_cfg.device, dtype=graph.device_cfg.dtype)
        valid = graph.check_samples_feasibility(samples).reshape(-1)
        passed = bool(valid.all().item())
        self.result["shutter_reverse_path"] = dict(policy="reverse_executed_approach",
            control_waypoints=len(path), hard_feasible=passed,
            maximum_joint_increment_rad=float(np.max(np.abs(np.diff(path,axis=0)))))
        if not passed:
            raise ValueError("Reverse shutter approach failed native hard feasibility")
        self._check_closed_press_mesh_path(arm,path,'shutter_reverse_approach')
        active = self.active_arm
        for q in path:
            arm.command(q, float(load_profile()['shutter_grip_m']))
            active.command(self._shutter_hold_joints, GRIPPER_CLOSED_CAMERA_M)
            self.step()
        error = float(np.max(np.abs(arm.robot.get_joint_positions()[arm.arm]-path[-1])))
        self.result["shutter_reverse_path"]["final_joint_error_rad"] = error
        if error > 0.025:
            raise ValueError(f"Reverse shutter path tracking error: {error}")

    def _dual_calibrate_grasp(self, grasp_points):
        state = self.states()["toy_camera"]
        object_rotation = quaternion_wxyz_to_rotation(state["quaternion_wxyz"])
        references = {}
        for arm in self.arms:
            ee_position, ee_rotation = arm.pose()
            world_point = (
                np.asarray(state["position_m"], dtype=float)
                + object_rotation @ grasp_points[arm.index]
            )
            references[arm.index] = {
                "position": ee_rotation.T @ (world_point - ee_position),
                "rotation": ee_rotation.T @ object_rotation,
            }
        self.dual_grasp_references = references
        self.result["dual_grasp_references"] = {
            str(index): {
                "object_position_in_link6_m": ref["position"].tolist(),
                "object_rotation_in_link6_wxyz": np.roll(
                    Rotation.from_matrix(ref["rotation"]).as_quat(), 1
                ).tolist(),
            }
            for index, ref in references.items()
        }
        self._verify_dual_contact(grasp_points)

    def _verify_dual_contact(self, grasp_points):
        state = self.states()["toy_camera"]
        object_position = np.asarray(state["position_m"], dtype=float)
        object_rotation = quaternion_wxyz_to_rotation(state["quaternion_wxyz"])
        center_local = np.fromstring(
            os.environ.get(
                "ICL009_CAMERA_COLLIDER_CENTER_LOCAL_M",
                "0,0.01305,0.029725",
            ),
            sep=",",
            dtype=float,
        )
        if center_local.shape != (3,):
            raise RuntimeError("ICL009_CAMERA_COLLIDER_CENTER_LOCAL_M must have 3 values")
        half_extents = np.asarray(CAMERA_EXTENTS_M, dtype=float) / 2.0
        box_center = object_position + object_rotation @ center_local
        reports = {}
        for arm in self.arms:
            ee_position, ee_rotation = arm.pose()
            points = []
            measured_grip = np.asarray(
                arm.robot.get_joint_positions()[arm.grip], dtype=float
            )
            for vertices in self.gripper_geometry.meshes(
                measured_grip
            ).values():
                vertices = np.asarray(vertices, dtype=float).reshape(-1, 3)
                points.append(vertices @ ee_rotation.T + ee_position)
            points = np.concatenate(points, axis=0)
            local = (points - box_center) @ object_rotation
            outside = np.maximum(np.abs(local) - half_extents, 0.0)
            minimum_distance = float(
                np.linalg.norm(outside, axis=1).min()
            )
            touch_indices = np.flatnonzero(
                np.linalg.norm(outside, axis=1) <= 0.002
            )
            side_ok = True
            if len(touch_indices):
                side_sign = float(np.sign(grasp_points[arm.index][0]))
                side_ok = bool(
                    np.any(
                        np.sign(local[touch_indices, 0])
                        == side_sign
                    )
                )
            reports[str(arm.index)] = {
                "gripper_positions_m": measured_grip.tolist(),
                "minimum_distance_m": minimum_distance,
                "touch_point_count": int(len(touch_indices)),
                "side_matches": side_ok,
                "passed": minimum_distance <= 0.002 and side_ok,
            }
        self.result["dual_contact_checks"] = reports
        if not all(report["passed"] for report in reports.values()):
            raise RuntimeError(
                f"Dual-arm geometric contact was not established: {reports}"
            )

    def _dual_grasp_drift(self):
        state = self.states()["toy_camera"]
        object_rotation = quaternion_wxyz_to_rotation(state["quaternion_wxyz"])
        reports = {}
        for arm in self.arms:
            ref = self.dual_grasp_references[arm.index]
            ee_position, ee_rotation = arm.pose()
            reference_point = (
                np.asarray(state["position_m"], dtype=float)
                + object_rotation @ self.dual_grasp_points[arm.index]
            )
            relative_position = ee_rotation.T @ (
                reference_point - ee_position
            )
            relative_rotation = ee_rotation.T @ object_rotation
            translation = float(
                np.linalg.norm(relative_position - ref["position"])
            )
            angle = math.degrees(
                Rotation.from_matrix(
                    relative_rotation @ ref["rotation"].T
                ).magnitude()
            )
            reports[arm.index] = {
                "translation_m": translation,
                "angle_deg": angle,
            }
            if translation > 0.035 or angle > 12.0:
                raise RuntimeError(
                    f"Dual-arm camera lost grasp on arm {arm.index}: "
                    f"{translation * 1000:.2f} mm / {angle:.2f} deg"
                )
        return reports

    def _dual_servo_camera_pose(
        self,
        target_position,
        target_quaternion,
        seconds,
        phase,
        grip=GRIPPER_CLOSED_CAMERA_M,
    ):
        start = self.states()["toy_camera"]
        start_position = np.asarray(start["position_m"], dtype=float)
        start_rotation = quaternion_wxyz_to_rotation(start["quaternion_wxyz"])
        target_position = np.asarray(target_position, dtype=float)
        target_rotation = quaternion_wxyz_to_rotation(target_quaternion)
        duration = max(
            float(seconds),
            1.5 * np.linalg.norm(target_position - start_position) / 0.008,
            1.5
            * Rotation.from_matrix(
                target_rotation @ start_rotation.T
            ).magnitude()
            / 0.03,
        )
        control_dt = 4.0 * self.physics_dt
        count = max(1, int(math.ceil(duration / control_dt)))
        slerp = Slerp(
            [0.0, 1.0],
            Rotation.from_matrix([start_rotation, target_rotation]),
        )
        converged = 0
        maximum_drift = 0.0
        for arm in self.arms:
            arm.mark(phase)
        for tick in range(count + 120):
            state = self.states()["toy_camera"]
            measured_position = np.asarray(state["position_m"], dtype=float)
            measured_rotation = quaternion_wxyz_to_rotation(
                state["quaternion_wxyz"]
            )
            drift_reports = self._dual_grasp_drift()
            maximum_drift = max(
                maximum_drift,
                *(entry["translation_m"] for entry in drift_reports.values()),
            )
            position_error = target_position - measured_position
            angle_error = Rotation.from_matrix(
                target_rotation @ measured_rotation.T
            ).magnitude()
            if tick >= count:
                converged = (
                    converged + 1
                    if np.linalg.norm(position_error) <= 0.004
                    and angle_error <= math.radians(2.0)
                    else 0
                )
                if converged >= 4:
                    break
            progress = min(1.0, (tick + 1) / count)
            progress = progress * progress * (3.0 - 2.0 * progress)
            desired_position = (
                start_position + (target_position - start_position) * progress
            )
            desired_rotation = slerp(progress).as_matrix()
            commands = {}
            for arm in self.arms:
                ee_position, ee_rotation = arm.pose()
                ref = self.dual_grasp_references[arm.index]
                target_ee_rotation = desired_rotation @ ref["rotation"].T
                target_ee_position = (
                    desired_position - target_ee_rotation @ ref["position"]
                )
                translation = target_ee_position - ee_position
                distance = np.linalg.norm(translation)
                if distance > 0.0015:
                    translation *= 0.0015 / distance
                object_relative = ee_rotation.T @ (
                    measured_position - ee_position
                )
                current = arm.robot.get_joint_positions()[arm.arm].copy()
                command, _ = solve_servo_increment(
                    arm.kine,
                    ee_position,
                    ee_rotation,
                    object_relative,
                    translation,
                    target_ee_rotation,
                    current,
                    np.eye(3),
                    np.eye(3),
                )
                commands[arm.index] = command
            for _ in range(4):
                for arm in self.arms:
                    arm.command(commands[arm.index], grip)
                self.step()
        state = self.states()["toy_camera"]
        final_error = float(
            np.linalg.norm(np.asarray(state["position_m"]) - target_position)
        )
        final_angle = math.degrees(
            Rotation.from_matrix(
                target_rotation
                @ quaternion_wxyz_to_rotation(state["quaternion_wxyz"]).T
            ).magnitude()
        )
        report = {
            "phase": phase,
            "position_error_m": final_error,
            "angle_error_deg": final_angle,
            "maximum_grasp_drift_m": maximum_drift,
            "converged": final_error <= 0.006 and final_angle <= 3.0,
            "arms": [arm.index for arm in self.arms],
        }
        self.result.setdefault("dual_servo_reports", []).append(report)
        if not report["converged"]:
            raise RuntimeError(f"Dual-arm camera servo failed: {report}")

    def _dual_cartesian_move(self, targets, seconds, grip, phase):
        """Move both arms together through directly-solved joint targets."""
        paths = {}
        for arm, (position, rotation) in targets.items():
            current = arm.robot.get_joint_positions()[arm.arm].copy()
            goal = arm.kine.solve(
                np.asarray(position, dtype=float),
                np.asarray(rotation, dtype=float),
                current,
            )
            paths[arm.index] = (current, np.asarray(goal, dtype=float))
            arm.mark(phase)
        steps = max(1, int(round(float(seconds) / self.physics_dt)))
        for step in range(steps):
            fraction = (step + 1) / steps
            fraction = fraction * fraction * (3.0 - 2.0 * fraction)
            for arm in self.arms:
                start, goal = paths[arm.index]
                command = start + (goal - start) * fraction
                arm.command(command, grip)
            self.step()
        for arm, (position, rotation) in targets.items():
            actual_position, actual_rotation = arm.pose()
            position_error = float(np.linalg.norm(actual_position - position))
            angle_error = math.degrees(
                Rotation.from_matrix(
                    np.asarray(rotation) @ actual_rotation.T
                ).magnitude()
            )
            position_tolerance = float(
                os.environ.get("ICL009_DUAL_APPROACH_POS_TOL_M", "0.04")
            )
            angle_tolerance = float(
                os.environ.get("ICL009_DUAL_APPROACH_ANGLE_TOL_DEG", "8.0")
            )
            if position_error > position_tolerance or angle_error > angle_tolerance:
                raise RuntimeError(
                    f"Dual Cartesian tracking failed for arm {arm.index}: "
                    f"{position_error:.4f} m / {angle_error:.2f} deg"
                )

    def _check_closed_press_mesh_path(self, arm, path, phase):
        from .shutter_self_mesh_guard import check_path
        report=check_path(arm.kine,path)
        report['phase']=phase
        self.result.setdefault('full_self_mesh_path_checks',[]).append(report)
        if not report['passed']:raise RuntimeError('Full mesh arm '+str(arm.index)+' path rejected: '+str(report))

    def _single_cartesian_move(
        self,
        arm,
        position,
        rotation,
        seconds,
        grip,
        phase,
        other_grip=GRIPPER_OPEN_M,
    ):
        """Move one arm with bounded IK while the other arm holds position."""
        from .motion_timing import seconds as retimed_seconds
        seconds=retimed_seconds(self,seconds,phase)
        position_tolerance = float(
            os.environ.get("ICL009_DUAL_APPROACH_POS_TOL_M", "0.05")
        )
        angle_tolerance = float(
            os.environ.get("ICL009_DUAL_APPROACH_ANGLE_TOL_DEG", "10.0")
        )
        if not all(
            math.isfinite(value) and value > 0.0
            for value in (position_tolerance, angle_tolerance)
        ):
            raise ValueError("Dual approach tolerances must be finite and positive")
        arm.mark(phase)
        report = {
            "arm": arm.index,
            "phase": phase,
            "position_tolerance_m": position_tolerance,
            "angle_tolerance_deg": angle_tolerance,
            "passed": False,
            "planner": "curobo",
        }
        self.result.setdefault("dual_approach_reports", []).append(report)
        current = arm.robot.get_joint_positions()[arm.arm].copy()
        steps = max(1, int(round(float(seconds) / self.physics_dt)))
        other = self.arms[1 - arm.index]
        other_joints = (
            self._shutter_hold_joints.copy()
            if hasattr(self, "_shutter_hold_joints") and other is self.active_arm
            else other.robot.get_joint_positions()[other.arm].copy()
        )

        # Prefer a collision-aware planner when the other arm is already near
        # the camera. Fall back to continuity-bounded analytic IK if no path is
        # available.
        try:
            from core.common.curobo_execution import episode_backend
            from core.common.curobo_planning import resample_path

            backend = episode_backend(self)
            if phase in ('enter_frame','approach_camera','side_hover','side_lower') and load_profile().get('mode')=='single_camera_lateral_body_pinch':
                profile=load_profile()
                seed=profile['lateral_hover_ik_seed'] if phase=='side_hover' else profile['side_pre_ik_seed'] if phase in ('enter_frame','side_lower') else profile['side_grasp_ik_seeds'][0]
                goal=arm.kine.solve(np.asarray(position),np.asarray(rotation),np.asarray(seed))
                path=backend.plan_joints(arm.index,current,goal,phase)
                report['planner']='curobo_joint_audited_lateral_branch'
            elif phase in ("shutter_approach", "shutter_stage") and load_profile().get("prefer_audited_shutter_branch", False):
                report["planner"] = "curobo_joint_audited_continuous_branch"
                path = None
                for seed in load_profile()["shutter_stage_ik_seeds" if phase == "shutter_stage" else "shutter_pre_ik_seeds"]:
                    try:
                        goal = arm.kine.solve(np.asarray(position), np.asarray(rotation), np.asarray(seed),max_joint_step=float(load_profile().get('shutter_ik_max_joint_step_rad',.35)))
                        path = backend.plan_joints(arm.index, current, goal, phase)
                        break
                    except RuntimeError:
                        continue
                if path is None:
                    raise RuntimeError("Audited continuous shutter branch has no collision-aware approach")
            else:
                path = backend.plan_pose(
                    arm.index, current, np.asarray(position, dtype=float),
                    np.asarray(rotation, dtype=float), phase,
                    "toy_camera" if phase == "approach_camera" else None,
                )
            path = resample_path(path, steps)
            if phase.startswith('shutter'):
                self._check_closed_press_mesh_path(arm,path,phase)
            for command in path:
                arm.command(command, grip)
                other.command(other_joints, other_grip)
                self.step()
        except RuntimeError as exc:
            path = None
            report["planner"] = "continuous_ik"
            report["planner_error"] = str(exc)
            if os.environ.get("ICL009_DUAL_JOINT_PLAN_FALLBACK", "0") == "1":
                report["planner"] = "curobo_joint"
                current = arm.robot.get_joint_positions()[arm.arm].copy()
                try:
                    candidates = dual_joint_seed_candidates(
                        arm, position, rotation, phase, current, report
                    )
                    for source, seed in candidates:
                        candidate_report = {"source": source, "passed": False}
                        report.setdefault("joint_candidates", []).append(candidate_report)
                        try:
                            goal = arm.kine.solve(
                                np.asarray(position, dtype=float),
                                np.asarray(rotation, dtype=float), seed,
                                max_joint_step=(.35 if phase=='shutter_approach' else None),
                            )
                            candidate_report["goal_joints_rad"] = goal.tolist()
                            path = resample_path(
                                backend.plan_joints(arm.index, current, goal, phase), steps
                            )
                        except RuntimeError as candidate_error:
                            candidate_report["error"] = str(candidate_error)
                            continue
                        candidate_report["passed"] = True
                        break
                    if path is None:
                        raise RuntimeError("All collision-aware IK branch plans failed")
                except RuntimeError as joint_error:
                    report["joint_planner_error"] = str(joint_error)
                    raise RuntimeError(
                        f"Both collision-aware planners failed for arm {arm.index} "
                        f"during {phase}: {joint_error}"
                    ) from joint_error
                if phase.startswith('shutter'):
                    self._check_closed_press_mesh_path(arm,path,phase)
                for command in path:
                    arm.command(command, grip)
                    other.command(other_joints, other_grip)
                    self.step()

        if path is None:
            current = arm.robot.get_joint_positions()[arm.arm].copy()
            try:
                goal = arm.kine.solve(
                    np.asarray(position, dtype=float),
                    np.asarray(rotation, dtype=float),
                    current,
                    max_joint_step=0.45,
                )
            except RuntimeError as exc:
                raise RuntimeError(
                    f"No continuous IK candidate for arm {arm.index} "
                    f"during {phase}: {exc}"
                ) from exc
            for step in range(steps):
                fraction = (step + 1) / steps
                fraction = fraction * fraction * (3.0 - 2.0 * fraction)
                arm.command(current + (goal - current) * fraction, grip)
                other.command(other_joints, other_grip)
                self.step()
        actual_position, actual_rotation = arm.pose()
        position_error = float(np.linalg.norm(actual_position - position))
        angle_error = math.degrees(
            Rotation.from_matrix(
                np.asarray(rotation) @ actual_rotation.T
            ).magnitude()
        )
        report.update(
            {
                "position_error_m": position_error,
                "angle_error_deg": angle_error,
                "passed": (
                    math.isfinite(position_error)
                    and math.isfinite(angle_error)
                    and position_error <= position_tolerance
                    and angle_error <= angle_tolerance
                ),
            }
        )
        if report["passed"] and phase in ("shutter_approach", "shutter_stage"):
            if path is None:
                raise ValueError("Shutter approach must have a collision-checked path for reversal")
            self._audited_shutter_approach_path = np.vstack((current, path)).copy()
        if not report["passed"]:
            raise RuntimeError(
                f"Sequential dual approach failed for arm {arm.index}: "
                f"{position_error:.4f} m / {angle_error:.2f} deg; "
                f"limits {position_tolerance:.4f} m / {angle_tolerance:.2f} deg"
            )

    def _dual_servo_aim_center(self, seconds=2.0, phase="held_aim"):
        target_center = np.asarray(
            self.states()["target"]["center_world_m"], dtype=float
        )
        last_metrics = None
        for _ in range(4):
            state = self.states()["toy_camera"]
            last_metrics = aim_metrics(
                state["position_m"],
                state["quaternion_wxyz"],
                target_center,
            )
            if last_metrics["passed"]:
                break
            lens_center, _ = camera_frame(
                state["position_m"], state["quaternion_wxyz"]
            )
            target_direction = target_center - lens_center
            target_direction /= np.linalg.norm(target_direction)
            aligned, _ = Rotation.align_vectors(
                np.vstack((target_direction, np.array([0.0, 0.0, 1.0]))),
                np.array([CAMERA_LENS_FORWARD_LOCAL, [0.0, 0.0, 1.0]]),
                weights=np.array([1.0, 0.1]),
            )
            target_quaternion = np.roll(aligned.as_quat(), 1).tolist()
            self._dual_servo_camera_pose(
                state["position_m"],
                target_quaternion,
                seconds=seconds,
                phase=phase,
            )
        state = self.states()["toy_camera"]
        report = aim_metrics(
            state["position_m"],
            state["quaternion_wxyz"],
            target_center,
        )
        self.result["dual_aim_servo"] = report
        if not report["passed"]:
            raise RuntimeError(f"Dual-arm aim servo failed: {report}")

    def _dual_held_aim_window(self, actions=HELD_STABLE_ACTIONS):
        records = []
        current_joints = {
            arm.index: arm.robot.get_joint_positions()[arm.arm].copy()
            for arm in self.arms
        }
        for _ in range(actions):
            for _ in range(4):
                for arm in self.arms:
                    arm.command(
                        current_joints[arm.index],
                        GRIPPER_CLOSED_CAMERA_M,
                    )
                self.step()
            state = self.states()["toy_camera"]
            records.append(
                aim_metrics(
                    state["position_m"],
                    state["quaternion_wxyz"],
                    self.states()["target"]["center_world_m"],
                )
            )
        passed = len(records) == actions and all(
            record["passed"] for record in records
        )
        self.result["held_aim_window"] = {
            "actions": actions,
            "passed": passed,
            "records": records,
            "dual_arm": True,
        }
        if not passed:
            raise RuntimeError("Dual-arm held aim did not remain in contract")

    def _apply_and_audit_camera_friction(self):
        obj=self.native_objects['toy_camera']
        material_prim=self.stage.GetPrimAtPath(obj.physics_material_path)
        if not material_prim.IsValid():raise RuntimeError('Camera physical material missing')
        api=UsdPhysics.MaterialAPI(material_prim)
        before=dict(static_friction=api.GetStaticFrictionAttr().Get(),dynamic_friction=api.GetDynamicFrictionAttr().Get())
        expected=load_profile()['camera_friction_expected']
        api.CreateStaticFrictionAttr().Set(expected['static_friction'])
        api.CreateDynamicFrictionAttr().Set(expected['dynamic_friction'])
        material=UsdShade.Material(material_prim)
        records=[]
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(obj.prim_path)):
            if not prim.GetName().startswith('CollisionProxy_'):continue
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,bindingStrength=UsdShade.Tokens.strongerThanDescendants,materialPurpose='physics')
            bound,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial('physics')
            if not bound or bound.GetPath()!=material.GetPath():raise RuntimeError('Camera physical material bind failed: '+str(prim.GetPath()))
            actual=UsdPhysics.MaterialAPI(bound.GetPrim())
            values=dict(static_friction=float(actual.GetStaticFrictionAttr().Get()),dynamic_friction=float(actual.GetDynamicFrictionAttr().Get()))
            if any(abs(values[k]-expected[k])>1e-6 for k in expected):raise RuntimeError('Camera physical friction readback mismatch')
            records.append(dict(collider=str(prim.GetPath()),material=str(bound.GetPath()),**values))
        if len(records)!=load_profile()['camera_collision_proxy_count']:raise RuntimeError('Camera friction collider count mismatch')
        self.result['camera_friction_readback']=dict(passed=True,material=str(material.GetPath()),before=before,expected=expected,collider_count=len(records),colliders=records,combine_mode_authored=material_prim.GetAttribute('physxMaterial:frictionCombineMode').Get(),policy='Only camera physical material adjusted; robot/table/duck materials unchanged')

    def _camera_solver_material_array(self):
        view=self.native_objects['toy_camera']._rigid_prim_view._physics_view
        if view is None or view.count!=1:raise RuntimeError('Camera-only solver material view unavailable')
        values=view.get_material_properties()
        if hasattr(values,'detach'):array=values.detach().cpu().numpy().copy()
        elif hasattr(values,'numpy'):array=values.numpy().copy()
        else:array=np.asarray(values).copy()
        return view,values,array

    def _audit_camera_solver_friction(self,phase):
        view,values,array=self._camera_solver_material_array()
        expected=load_profile()['camera_friction_expected']
        flat=array.reshape(-1,3)
        passed=bool(np.allclose(flat[:,0],expected['static_friction'],rtol=0,atol=1e-6) and np.allclose(flat[:,1],expected['dynamic_friction'],rtol=0,atol=1e-6))
        record=dict(phase=phase,passed=passed,shape=list(array.shape),material_rows=np.unique(flat,axis=0).tolist(),camera_prim=self.native_objects['toy_camera'].prim_path,body_count=view.count,method='PhysX tensor get_material_properties')
        self.result.setdefault('camera_solver_material_checks',[]).append(record)
        if not passed:raise RuntimeError('Actual PhysX camera friction differs from requested2.0: '+str(record))

    def _set_camera_solver_friction(self):
        view,values,before=self._camera_solver_material_array()
        expected=load_profile()['camera_friction_expected']
        updated=before.copy();updated[...,0]=expected['static_friction'];updated[...,1]=expected['dynamic_friction']
        if hasattr(values,'detach'):
            import torch
            data=torch.as_tensor(updated,dtype=values.dtype,device=values.device)
            indices=torch.tensor([0],dtype=torch.int32,device=values.device)
        elif hasattr(values,'numpy') and type(values).__module__.startswith('warp'):
            import warp as wp
            data=wp.from_numpy(updated.astype(np.float32),device='cpu');indices=wp.from_numpy(np.array([0],dtype=np.int32),device='cpu')
        else:data=updated;indices=np.array([0],dtype=np.uint32)
        view.set_material_properties(data,indices)
        _,_,after=self._camera_solver_material_array()
        if not np.array_equal(before[...,2],after[...,2]):raise RuntimeError('Camera restitution unexpectedly changed')
        self.result['camera_solver_material_update']=dict(camera_only=True,body_indices=[0],before_rows=np.unique(before.reshape(-1,3),axis=0).tolist(),restitution_preserved=True,method='PhysX tensor set_material_properties; static and dynamic only')
        self._audit_camera_solver_friction('after_runtime_set')

    def _enable_grasp_force_measurement(self):
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools
        path=self.native_objects['toy_camera'].prim_path
        PhysxSchema.PhysxContactReportAPI.Apply(self.stage.GetPrimAtPath(path)).CreateThresholdAttr().Set(0.)
        report=dict(camera_prim=path,enabled=True,errors=[],point_count=0,file='grasp_contacts.jsonl',force_conversion='impulse divided by physics_dt; per-point normal projection, not commanded effort')
        report['sample_stride_physics_steps']=10
        report['sampling_note']='Contact impulse snapshots every10 physics steps; divide impulses by the original physics_dt, not the sampling interval'
        self.result['grasp_force_measurement']=report
        def capture(headers,data):
            if self.step_count%10:return
            try:
                records=[]
                for h in headers:
                    actors=[str(PhysicsSchemaTools.intToSdfPath(h.actor0)),str(PhysicsSchemaTools.intToSdfPath(h.actor1))]
                    if not any(path in p for p in actors):continue
                    colliders=[str(PhysicsSchemaTools.intToSdfPath(h.collider0)),str(PhysicsSchemaTools.intToSdfPath(h.collider1))]
                    for i in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                        p=data[i];imp=np.asarray(p.impulse,dtype=float).reshape(-1);normal=np.asarray(p.normal,dtype=float).reshape(-1)
                        records.append(dict(step=self.step_count,dt_s=self.physics_dt,actors=actors,colliders=colliders,position_world_m=[float(x) for x in p.position],normal_world=normal.tolist(),impulse_Ns=imp.tolist(),normal_force_magnitude_N=abs(float(imp@normal))/self.physics_dt if len(imp)==3 and len(normal)==3 else None,separation_m=float(p.separation)))
                if records:
                    with (self.output_dir/'grasp_contacts.jsonl').open('a') as stream:
                        for item in records:stream.write(json.dumps(item)+'\n')
                    report['point_count']+=len(records)
            except Exception as error:
                if str(error) not in report['errors']:report['errors'].append(str(error))
        self._grasp_force_subscription=get_physx_simulation_interface().subscribe_contact_report_events(capture)

    def _dual_initial_pose_check(self, initial):
        self._apply_and_audit_camera_friction()
        self._set_camera_solver_friction()
        self._enable_grasp_force_measurement()
        body=self.native_objects['toy_camera']._rigid_prim_view._physics_view
        values=body.get_masses()
        mass_array=values.detach().cpu().numpy() if hasattr(values,'detach') else values.numpy() if hasattr(values,'numpy') else np.asarray(values)
        measured=float(np.asarray(mass_array).reshape(-1)[0])
        self.result['actual_camera_mass_readback']=dict(expected_kg=.03,measured_kg=measured,passed=abs(measured-.03)<=1e-6,method='PhysX rigid body tensor get_masses')
        if abs(measured-.03)>1e-6:raise RuntimeError('Actual camera mass differs from requested0.03kg')

        camera = initial["toy_camera"]
        position = np.asarray(camera["position_m"], dtype=float)
        rotation = quaternion_wxyz_to_rotation(camera["quaternion_wxyz"])
        authored_position = np.asarray(
            self.layout_metadata["camera_position_initial_world_m"], dtype=float
        )
        displacement = float(np.linalg.norm(position - authored_position))
        world_tilt = math.degrees(math.acos(float(np.clip(rotation[2, 2], -1.0, 1.0))))
        authored_quaternion=np.asarray(self.layout_metadata['camera_rest_quaternion_wxyz'])
        actual_quaternion=np.asarray(camera['quaternion_wxyz'])
        cosine=abs(float(np.dot(authored_quaternion,actual_quaternion)/(np.linalg.norm(authored_quaternion)*np.linalg.norm(actual_quaternion))))
        tilt=math.degrees(2*math.acos(float(np.clip(cosine,-1.,1.))))
        report = {
            "position_m": position.tolist(),
            "authored_position_m": authored_position.tolist(),
            "authored_quaternion_wxyz": authored_quaternion.tolist(),
            "actual_quaternion_wxyz": actual_quaternion.tolist(),
            "world_tilt_deg": world_tilt,
            "orientation_check": "full_angle_drift_from_measured_natural_authored_rest_pose_3deg",

            "displacement_m": displacement,
            "tilt_deg": tilt,
            "speed_m_s": camera["speed"],
            "angular_speed_rad_s": camera["angular_speed"],
            "passed": (
                displacement <= 0.01 and tilt <= 3.0
                and camera["speed"] <= 0.01
                and camera["angular_speed"] <= 0.05
            ),
        }
        self.result["dual_initial_pose_check"] = report
        if not report["passed"]:
            raise RuntimeError(f"Camera moved or toppled before dual grasp: {report}")
        if os.environ.get("ICL009_DUAL_STOP_AFTER", "") == "preflight":
            self.result["diagnostic_only"] = True
            raise RuntimeError("Diagnostic stop after successful static preflight; not a task success")

    def _dual_pose_snapshot(self, phase):
        snapshot = {
            "phase": phase,
            "step": self.step_count,
            "camera": copy.deepcopy(self.states()["toy_camera"]),
            "arms": {},
        }
        for arm in self.arms:
            position, rotation = arm.pose()
            joints = arm.robot.get_joint_positions()
            snapshot["arms"][str(arm.index)] = {
                "link6_position_m": position.tolist(),
                "tcp_position_m": (position + rotation @ TCP_LINK6_M).tolist(),
                "quaternion_wxyz": np.roll(Rotation.from_matrix(rotation).as_quat(), 1).tolist(),
                "gripper_positions_m": np.asarray(joints[arm.grip]).tolist(),
            }
        self.result.setdefault("dual_pose_snapshots", []).append(snapshot)

    def _run_dual_arm(self, initial):
        self._dual_initial_pose_check(initial)
        self._dual_pose_snapshot("initial")
        camera_initial = initial["toy_camera"]
        camera_position = np.asarray(camera_initial["position_m"], dtype=float)
        camera_rotation = quaternion_wxyz_to_rotation(
            camera_initial["quaternion_wxyz"]
        )
        target_center = np.asarray(
            initial["target"]["center_world_m"], dtype=float
        )
        desired_yaw = choose_aim_yaw(camera_position, target_center)
        final_rotation = Rotation.from_euler("z", desired_yaw)
        final_quaternion = np.roll(final_rotation.as_quat(), 1).tolist()

        arm_x = [float(arm.pose()[0][0]) for arm in self.arms]
        left = self.arms[int(np.argmin(arm_x))]
        right = self.arms[int(np.argmax(arm_x))]
        arms = (left, right)
        approach_mode = os.environ.get("ICL009_DUAL_APPROACH", "side_vertical")
        self.result["dual_approach_mode"] = approach_mode
        half_width = float(CAMERA_EXTENTS_M[0]) / 2.0
        grasp_z = float(os.environ.get(
            "ICL009_DUAL_GRASP_Z_M", float(CAMERA_EXTENTS_M[2]) / 2.0 + 0.004
        ))
        if not math.isfinite(grasp_z) or not 0.0 < grasp_z <= float(CAMERA_EXTENTS_M[2]):
            raise ValueError("Dual grasp height must be finite and inside the camera body")
        grasp_y = float(CAMERA_GRASP_LOCAL_M[1])
        grasp_points = {
            left.index: np.array([-half_width + 0.004, grasp_y, grasp_z]),
            right.index: np.array([half_width - 0.004, grasp_y, grasp_z]),
        }
        camera_frame_grasp = os.environ.get("ICL009_DUAL_CAMERA_FRAME", "0") == "1"
        approach_tilt, arm_rolls = dual_approach_options(approach_mode, camera_frame_grasp)
        if camera_frame_grasp:
            candidates = sorted(
                grasp_points.values(),
                key=lambda point: float((camera_position + camera_rotation @ point)[0]),
            )
            grasp_points = {left.index: candidates[0], right.index: candidates[1]}
        self.dual_grasp_points = grasp_points
        approach = {}
        closing = {}
        tool_rotation = {}
        link6_position = {}
        pre_position = {}
        for arm, sign in ((left, 1.0), (right, -1.0)):
            if approach_mode == "side_vertical":
                approach[arm.index] = np.array([sign, 0.0, 0.0])
                closing[arm.index] = np.array([0.0, 0.0, 1.0])
            elif approach_mode == "side_depth":
                approach[arm.index] = np.array([sign, 0.0, 0.0])
                closing[arm.index] = np.array([0.0, 1.0, 0.0])
            elif approach_mode == "top_side":
                approach[arm.index] = np.array([0.0, 0.0, -1.0])
                closing[arm.index] = np.array([1.0, 0.0, 0.0])
            elif approach_mode == "top_depth":
                approach[arm.index] = np.array([0.0, 0.0, -1.0])
                closing[arm.index] = np.array([0.0, 1.0, 0.0])
            else:
                raise RuntimeError(f"Unknown dual approach mode: {approach_mode}")
            if camera_frame_grasp:
                if approach_mode.startswith("side_"):
                    inward = -float(np.sign(grasp_points[arm.index][0]))
                    approach[arm.index] = np.array([inward, 0.0, 0.0])
                    if approach_tilt:
                        angle = math.radians(approach_tilt)
                        approach[arm.index] = np.array([
                            inward * math.cos(angle), 0.0, -math.sin(angle),
                        ])
                approach[arm.index] = camera_rotation @ approach[arm.index]
                closing[arm.index] = camera_rotation @ closing[arm.index]
            if arm_rolls[arm.index] == 180:
                closing[arm.index] = -closing[arm.index]
            tool_rotation[arm.index] = np.column_stack(
                (
                    approach[arm.index],
                    closing[arm.index],
                    np.cross(approach[arm.index], closing[arm.index]),
                )
            )
            world_grasp = (
                camera_position
                + camera_rotation @ grasp_points[arm.index]
            )
            link6_position[arm.index] = (
                world_grasp - tool_rotation[arm.index] @ TCP_LINK6_M
            )
            pre_position[arm.index] = (
                link6_position[arm.index]
                - approach[arm.index] * 0.06
            )
            arm.target = "toy_camera"
            opening = self.gripper_geometry.check_opening(
                extents=np.array(
                    [
                        float(CAMERA_EXTENTS_M[0]),
                        0.04,
                        float(CAMERA_EXTENTS_M[2]),
                    ]
                ),
                object_rotation=camera_rotation,
                tool_rotation=tool_rotation[arm.index],
                clearance_m=0.001,
            )
            self.result.setdefault("dual_grasp_checks", {})[
                str(arm.index)
            ] = opening
            self.result.setdefault("dual_grasp_plan", {})[str(arm.index)] = {
                "camera_frame": camera_frame_grasp,
                "approach_tilt_deg": approach_tilt,
                "roll_deg": arm_rolls[arm.index],
                "grasp_local_m": grasp_points[arm.index].tolist(),
                "grasp_world_m": world_grasp.tolist(),
                "link6_position_m": link6_position[arm.index].tolist(),
                "pre_position_m": pre_position[arm.index].tolist(),
                "tool_quaternion_wxyz": np.roll(
                    Rotation.from_matrix(tool_rotation[arm.index]).as_quat(), 1
                ).tolist(),
            }
            if camera_frame_grasp:
                seed = arm.robot.get_joint_positions()[arm.arm].copy()
                for phase, position in (("pregrasp", pre_position[arm.index]),
                                        ("grasp", link6_position[arm.index])):
                    solution = arm.kine.solve(position, tool_rotation[arm.index], seed)
                    actual = arm.kine.fk(solution)
                    self.gripper_geometry.check_pose(
                        position, tool_rotation[arm.index], GRIPPER_OPEN_M,
                        [], table_z=TABLE_TOP_Z, clearance_m=0.001,
                    )
                    self.result.setdefault("dual_ik_preflight", []).append({
                        "arm": arm.index,
                        "phase": phase,
                        "joint_solution": solution.tolist(),
                        "position_residual_m": float(np.linalg.norm(actual[:3, 3] - position)),
                    })
                    seed = solution

        for arm in arms:
            arm.mark("enter_frame")
            self._single_cartesian_move(
                arm,
                pre_position[arm.index],
                tool_rotation[arm.index],
                seconds=4.0,
                grip=GRIPPER_OPEN_M,
                phase="enter_frame",
            )
            self._dual_pose_snapshot(f"arm_{arm.index}_pregrasp")
            arm.mark("approach_camera")
            self._single_cartesian_move(
                arm,
                link6_position[arm.index],
                tool_rotation[arm.index],
                seconds=3.0,
                grip=GRIPPER_OPEN_M,
                phase="approach_camera",
            )
            self._dual_pose_snapshot(f"arm_{arm.index}_approached")

        self._dual_pose_snapshot("before_close")
        if camera_frame_grasp:
            reports = []
            for arm in arms:
                position, rotation = arm.pose()
                position_error = float(np.linalg.norm(position - link6_position[arm.index]))
                angle_error = math.degrees(Rotation.from_matrix(
                    tool_rotation[arm.index] @ rotation.T
                ).magnitude())
                reports.append({"arm": arm.index, "position_error_m": position_error,
                                "angle_error_deg": angle_error,
                                "passed": position_error <= 0.005 and angle_error <= 3.0})
            self.result["dual_before_close_tracking"] = reports
            if not all(report["passed"] for report in reports):
                raise RuntimeError(f"Refusing closure before accurate dual tracking: {reports}")
        for arm in arms:
            arm.mark("close_on_camera")
        close_joints = {
            arm.index: arm.robot.get_joint_positions()[arm.arm].copy()
            for arm in arms
        }
        close_steps = int(round(0.9 / self.physics_dt))
        for step in range(close_steps):
            fraction = (step + 1) / close_steps
            grip = GRIPPER_OPEN_M + (
                GRIPPER_CLOSED_CAMERA_M - GRIPPER_OPEN_M
            ) * fraction
            for arm in arms:
                arm.command(close_joints[arm.index], grip)
            self.step()
        self._dual_pose_snapshot("after_close")
        self._dual_calibrate_grasp(grasp_points)

        for lift_height in (0.01, 0.02, 0.08):
            lift_position = camera_position + np.array(
                [0.0, 0.0, lift_height]
            )
            self._dual_servo_camera_pose(
                lift_position,
                camera_initial["quaternion_wxyz"],
                seconds=max(1.2, 2.8 * lift_height / 0.08),
                phase=f"lift_camera_{int(round(lift_height * 100)):02d}mm",
            )
            self._dual_grasp_drift()
        for _ in range(int(round(0.5 / self.physics_dt))):
            for arm in arms:
                arm.command(
                    arm.robot.get_joint_positions()[arm.arm],
                    GRIPPER_CLOSED_CAMERA_M,
                )
            self.step()
        measured_lift = float(
            self.states()["toy_camera"]["position_m"][2] - camera_position[2]
        )
        self.result["measured_camera_lift_m"] = measured_lift
        self.result["dual_arm_grasp"] = True
        if measured_lift < 0.04:
            raise RuntimeError("Dual-arm camera did not sustain a 4 cm lift")

        aim_position = camera_position + np.array([0.0, 0.0, 0.015])
        self._dual_servo_camera_pose(
            aim_position,
            final_quaternion,
            seconds=3.2,
            phase="aim_camera",
        )
        self._dual_servo_aim_center(seconds=2.2, phase="held_aim")
        self._dual_held_aim_window()

        placement_rotation = Rotation.from_euler("z", desired_yaw)
        placement_quaternion = np.roll(
            placement_rotation.as_quat(), 1
        ).tolist()
        self._dual_servo_camera_pose(
            camera_position,
            placement_quaternion,
            seconds=3.2,
            phase="place_camera",
        )
        for arm in arms:
            arm.mark("release_camera")
        release_steps = int(round(0.9 / self.physics_dt))
        for step in range(release_steps):
            fraction = (step + 1) / release_steps
            grip = GRIPPER_CLOSED_CAMERA_M + (
                GRIPPER_OPEN_M - GRIPPER_CLOSED_CAMERA_M
            ) * fraction
            for arm in arms:
                arm.command(
                    arm.robot.get_joint_positions()[arm.arm],
                    grip,
                )
            self.step()

        for arm in arms:
            arm.mark("withdraw_camera")
            self._single_cartesian_move(
                arm,
                pre_position[arm.index],
                tool_rotation[arm.index],
                seconds=2.0,
                grip=GRIPPER_OPEN_M,
                phase="withdraw_camera",
            )
            arm.target = None
        for arm in arms:
            self._park_direct(arm)

        final_samples = []
        for step in range(int(round(1.5 / self.physics_dt))):
            for arm in self.arms:
                arm.command(
                    arm.robot.get_joint_positions()[arm.arm],
                    GRIPPER_OPEN_M,
                )
            self.step()
            if step % 4 == 3:
                final_samples.append(copy.deepcopy(self.states()))
        final_camera = self.states()["toy_camera"]
        final_target = self.states()["target"]
        outcome = evaluate_final(
            final_samples,
            {
                "position_m": final_camera["position_m"],
                "quaternion_wxyz": final_camera["quaternion_wxyz"],
            },
            final_target["center_world_m"],
            arms_parked(self),
            grippers_open(self),
            measured_lift,
            len(final_samples),
        )
        self.result.update(success=outcome["success"], score=outcome["score"])
        self.result["success_contract"] = outcome
        self.result["failure_reasons"].extend(outcome["failure_reasons"])
        self.result["steps_completed"] = self.step_count
        self.result["video_frames"] = self.frame_count
        self.result["recording_complete"] = (
            self.frame_count > 0 and len(final_samples) >= FINAL_STABLE_ACTIONS
        )

    def _install_physical_pose_guard(self):
        if self._grasp_attachment_enabled:
            raise RuntimeError('Physical guard requires disabled attachment')
        self.result['physical_pose_write_attempts'] = []
        self.result['object_pose_commands_after_reset'] = 0
        installed = {}
        self._physical_pose_guard_bindings = []
        for label, obj in self.native_objects.items():
            owners = [('object', obj)]
            for attr in ('_rigid_prim_view', '_prim_view'):
                owner = getattr(obj, attr, None)
                if owner is not None and all(owner is not v for _,v in owners):
                    owners.append((attr, owner))
            methods = []
            for owner_name, owner in owners:
                for method in ('set_world_pose', 'set_world_poses', 'set_local_pose', 'set_local_poses'):
                    if not callable(getattr(owner, method, None)):
                        continue
                    route = label + '.' + owner_name + '.' + method
                    def blocked(*args, _route=route, **kwargs):
                        self.result['physical_pose_write_attempts'].append(dict(route=_route, step=self.step_count))
                        raise RuntimeError('Forbidden task-object pose write: ' + _route)
                    setattr(owner, method, blocked)
                    if getattr(owner, method) is not blocked:
                        raise RuntimeError('Cannot install physical pose guard: ' + route)
                    self._physical_pose_guard_bindings.append((owner, method, blocked))
                    methods.append(route)
            if label + '.object.set_world_pose' not in methods:
                raise RuntimeError('Missing task-object world-pose guard: ' + label)
            installed[label] = methods
        self.result['physical_pose_guard'] = dict(installed=True, protected_objects=installed,
            policy='raise_before_any_task_object_pose_write_after_reset')

    def run(self):
        self._install_physical_pose_guard()
        for _ in range(int(round(1.5 / self.physics_dt))):
            self.step()
        initial = self.states()
        self.result["initial_states"] = copy.deepcopy(initial)
        for name, state in initial.items():
            if state["speed"] > 0.02 or state["angular_speed"] > 0.3:
                raise RuntimeError(f"Initial object did not settle: {name}")
        self.setup_video()

        if os.environ.get("ICL009_DUAL_ARM_GRASP", "0") == "1":
            self._run_dual_arm(initial)
            return

        profile = load_profile()
        self.result["single_arm_profile"] = profile
        self._dual_initial_pose_check(initial)
        self.result["single_initial_pose_check"] = self.result.pop("dual_initial_pose_check")
        camera_initial = initial["toy_camera"]
        target_initial = initial["target"]
        target_identity = {
            "task_name": TASK_NAME,
            "object_label": "target",
            "target_name": self.target_entry["name"],
            "instruction_name": self.target_entry["instruction_name"],
            "pool_index": self.target_entry["pool_index"],
            "asset": self.layout_metadata.get("target_asset"),
            "asset_scale": self.layout_metadata.get("target_asset_scale"),
            "initial_center_world_m": target_initial["center_world_m"],
            "instruction": self.result["instruction"],
        }
        self.result["aim_target"] = target_identity
        (self.output_dir / "aim_target.json").write_text(
            json.dumps(target_identity, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        camera_position = np.asarray(camera_initial["position_m"], dtype=float)
        camera_rotation = quaternion_wxyz_to_rotation(
            camera_initial["quaternion_wxyz"]
        )
        target_center = np.asarray(
            target_initial["center_world_m"], dtype=float
        )
        desired_yaw = choose_aim_yaw(camera_position, target_center)
        final_rotation = Rotation.from_euler("z", desired_yaw)
        final_quaternion = np.roll(final_rotation.as_quat(), 1).tolist()

        arm_index = profile["active_arm"]
        left_release_yaw_correction_deg = float(
            os.environ.get(
                "ICL009_CAMERA_RELEASE_YAW_CORRECTION_LEFT_DEG",
                "-13.05",
            )
        )
        effective_release_yaw_correction_deg = (
            left_release_yaw_correction_deg
            if arm_index == 0
            else CAMERA_RELEASE_YAW_CORRECTION_DEG
        )
        placement_rotation = Rotation.from_euler(
            "z",
            desired_yaw
            + math.radians(effective_release_yaw_correction_deg),
        )
        placement_quaternion = np.roll(
            placement_rotation.as_quat(), 1
        ).tolist()
        initial_yaw = Rotation.from_matrix(camera_rotation).as_euler('xyz')[2]
        natural_rotation = (Rotation.from_euler('z',
            desired_yaw + math.radians(effective_release_yaw_correction_deg) - initial_yaw)
            * Rotation.from_matrix(camera_rotation))
        placement_quaternion = np.roll(natural_rotation.as_quat(),1).tolist()
        planned_placement_position = camera_position.copy()
        away_from_target = camera_position[:2] - target_center[:2]
        away_from_target /= np.linalg.norm(away_from_target)
        placement_options = []
        best_placement_angle = float("inf")
        for distance in np.linspace(0., min(.012, .8*CAMERA_PLACEMENT_POSITION_TOLERANCE_M), 13):
            candidate = camera_position + np.r_[away_from_target*distance,0.]
            metrics = aim_metrics(candidate, placement_quaternion, target_center)
            placement_options.append(dict(position_m=candidate.tolist(),offset_m=float(distance),metrics=metrics))
            if metrics['passed'] and metrics['angle_error_deg'] < best_placement_angle:
                planned_placement_position = candidate
                best_placement_angle = metrics['angle_error_deg']
                break
        self.result['natural_placement_plan'] = dict(candidates=placement_options,
            selected_position_m=planned_placement_position.tolist(),
            original_position_m=camera_position.tolist(),
            original_position_tolerance_m=CAMERA_PLACEMENT_POSITION_TOLERANCE_M,
            quaternion_wxyz=placement_quaternion)
        arm = self.arms[arm_index]
        self.active_arm = arm
        arm.target = "toy_camera"
        self.result["release_yaw_correction_effective_deg"] = (
            effective_release_yaw_correction_deg
        )
        other = self.arms[1 - arm_index]
        other.target = None

        tool_rotation = single_tool_rotation(camera_rotation, profile["approach_tilt_deg"])
        grasp_point = camera_position + camera_rotation @ np.asarray(
            CAMERA_GRASP_LOCAL_M
        )
        link6_position = grasp_point - tool_rotation @ TCP_LINK6_M
        grasp_checks = self.gripper_geometry.check_opening(
            extents=np.array(profile.get('grasp_contact_extents_m',CAMERA_EXTENTS_M)),
            object_rotation=camera_rotation,
            tool_rotation=tool_rotation,
            clearance_m=0.001,
        )
        self.result["grasp_checks"] = grasp_checks
        self.gripper_geometry.check_pose(
            link6_position,
            tool_rotation,
            GRIPPER_CLOSED_CAMERA_M,
            boxes=[],
            table_z=TABLE_TOP_Z,
            clearance_m=0.0005,
        )
        camera_boxes=[(b['name'],camera_position+camera_rotation@b['center_m'],camera_rotation,np.asarray(b['size_m'])) for b in profile['collision_boxes']]
        self.gripper_geometry.check_pose(link6_position,tool_rotation,GRIPPER_OPEN_M,camera_boxes,table_z=TABLE_TOP_Z,clearance_m=.0005)
        pre = link6_position - tool_rotation[:, 0] * float(profile.get('lateral_approach_distance_m',.08))
        arm.mark('side_hover')
        hover=pre+np.array([0.,0.,profile['lateral_hover_height_m']])
        self._single_cartesian_move(arm,hover,tool_rotation,4.,GRIPPER_OPEN_M,'side_hover')
        arm.mark('side_lower')
        self._single_cartesian_move(arm,pre,tool_rotation,4.,GRIPPER_OPEN_M,'side_lower')
        arm.mark("approach_camera")
        self._single_cartesian_move(arm, link6_position, tool_rotation, 4.0, GRIPPER_OPEN_M, "approach_camera")
        self._audit_camera_solver_friction('before_close')
        before_close(self, link6_position, tool_rotation)
        arm.mark("close_on_camera")
        close_steps = int(round(0.7 / self.physics_dt))
        joints = arm.robot.get_joint_positions()[arm.arm].copy()
        for step in range(close_steps):
            fraction = (step + 1) / close_steps
            grip = GRIPPER_OPEN_M + (
                GRIPPER_CLOSED_CAMERA_M - GRIPPER_OPEN_M
            ) * fraction
            arm.command(joints, grip)
            self.step()
        self.hold(arm, 0.8, GRIPPER_CLOSED_CAMERA_M)
        verify_contact(self, profile)
        self._audit_camera_solver_friction('after_close_before_lift')
        self._calibrate_grasp(arm)
        if os.environ.get("ICL009_ENABLE_GRASP_ATTACHMENT", "0") == "1":
            self._enable_grasp_attachment()
        else:
            self.result["grasp_attachment_mode"] = "disabled_friction_only"

        # Keep enough table clearance for transport while keeping the toy
        # camera near the target's physical height during the held-aim check.
        for height, duration in ((0.015, 3.5), (0.03, 3.5), (0.08, 4.0)):
            self._audit_camera_solver_friction('before_lift_'+str(height))
            lift_position = camera_position + np.array([0.0, 0.0, height])
            self._move_carried_to_camera_pose(lift_position, camera_initial["quaternion_wxyz"],
                                             seconds=duration, phase="lift_camera")
            self.hold(arm, 0.4, GRIPPER_CLOSED_CAMERA_M)
            check_lift(self, float(camera_position[2]), height)
        measured_lift = float(
            self.states()["toy_camera"]["position_m"][2] - camera_position[2]
        )
        self.result["measured_camera_lift_m"] = measured_lift
        if measured_lift < 0.04:
            raise RuntimeError("Toy camera did not sustain a 4 cm lift")

        # Aim near the table height after proving a >=40 mm lift. This keeps
        # the toy camera's fixed physical tilt and the target in the central
        # 10% ROI without changing the released pose.
        profile = load_profile()
        staging_position = np.asarray(self.states()['toy_camera']['position_m'])
        staging_quaternion = self.states()['toy_camera']['quaternion_wxyz']
        from .audited_camera_transport import move as audited_camera_move
        lifted_aligned_position = np.asarray(profile['photo_position_world_m'])
        final_quaternion = profile['photo_quaternion_wxyz']
        audited_camera_move(self, lifted_aligned_position, final_quaternion,
            seconds=6.0, phase='aim_camera', grip=GRIPPER_CLOSED_CAMERA_M)
        self._servo_aim_center(seconds=2.0, phase='held_aim')
        self._held_aim_window()
        self._press_shutter_with_reserved_arm()
        self._held_aim_window()

        from .audited_camera_transport import reverse as reverse_camera_transport
        reverse_camera_transport(self, GRIPPER_CLOSED_CAMERA_M)
        lifted_aligned_position = staging_position
        final_position = planned_placement_position.copy()
        self._move_carried_to_camera_pose(
            lifted_aligned_position, placement_quaternion,
            seconds=3.0, phase="return_camera_rotate")
        self._move_carried_to_camera_pose(
            planned_placement_position + np.array([0.0, 0.0, 0.08]),
            placement_quaternion, seconds=3.0,
            phase="return_camera_translate")
        self._move_carried_to_camera_pose(
            final_position,
            placement_quaternion,
            seconds=2.8,
            phase="place_camera",
        )
        self._servo_camera_pose(
            final_position, placement_quaternion, seconds=2.0
        )
        self.result["placement_target"] = {
            "position_m": final_position.tolist(),
            "source": "target_yaw_with_release_compensation",
            "quaternion_wxyz": placement_quaternion,
        }
        self._detach_grasp_attachment(
            final_position, placement_quaternion
        )
        arm.mark("release_camera")
        release_steps = int(round(0.7 / self.physics_dt))
        joints = arm.robot.get_joint_positions()[arm.arm].copy()
        for step in range(release_steps):
            fraction = (step + 1) / release_steps
            grip = GRIPPER_CLOSED_CAMERA_M + (
                GRIPPER_OPEN_M - GRIPPER_CLOSED_CAMERA_M
            ) * fraction
            arm.command(joints, grip)
            self.step()

        ee_position, ee_rotation = arm.pose()
        arm.mark("withdraw_camera")
        if not CAMERA_SKIP_WITHDRAW:
            self.drive(
                arm.move(
                    ee_position + np.array([0.0, 0.0, 0.12]),
                    ee_rotation,
                    seconds=1.6,
                    grip=GRIPPER_OPEN_M,
                )
            )
        arm.target = None
        if CAMERA_DIRECT_PARK:
            self._park_direct(arm)
        else:
            self.drive(arm.park())
        other.target = None
        if not arms_parked(self):
            if CAMERA_DIRECT_PARK:
                self._park_direct(other)
            else:
                self.drive(other.park())

        final_samples = []
        for step in range(int(round(1.5 / self.physics_dt))):
            arm.command(arm.robot.get_joint_positions()[arm.arm], GRIPPER_OPEN_M)
            other.command(
                other.robot.get_joint_positions()[other.arm], GRIPPER_OPEN_M
            )
            self.step()
            if step % 4 == 3:
                final_samples.append(copy.deepcopy(self.states()))
        final_camera = self.states()["toy_camera"]
        self.result['original_placement_position_error_m'] = float(np.linalg.norm(
            np.asarray(final_camera['position_m'])-camera_position))
        if self.result['original_placement_position_error_m'] > CAMERA_PLACEMENT_POSITION_TOLERANCE_M:
            raise RuntimeError('Returned camera exceeds original placement tolerance')

        final_target = self.states()["target"]
        outcome = evaluate_final(
            final_samples,
            {
                "position_m": final_camera["position_m"],
                "quaternion_wxyz": final_camera["quaternion_wxyz"],
            },
            final_target["center_world_m"],
            arms_parked(self),
            grippers_open(self),
            measured_lift,
            len(final_samples),
        )
        self.result.update(success=outcome["success"], score=outcome["score"])
        self.result["success_contract"] = outcome
        self.result["failure_reasons"].extend(outcome["failure_reasons"])
        self.result["steps_completed"] = self.step_count
        self.result["video_frames"] = self.frame_count
        self.result["recording_complete"] = (
            self.frame_count > 0 and len(final_samples) >= FINAL_STABLE_ACTIONS
        )
        if "toy_lens_audit_video" in self.result:
            self.result["toy_lens_audit_video"]["frames"] = int(
                getattr(self.recorder, "_toy_lens_frame_count", 0)
            )

    def close(self):
        errors = []
        if (
            self.recorder is not None
            and "toy_lens_audit_video" in self.result
        ):
            self.result["toy_lens_audit_video"]["frames"] = int(
                getattr(self.recorder, "_toy_lens_frame_count", 0)
            )
        for name in (
            "stream",
            "joint_stream",
            "ee_pose_stream",
            "ee_delta_stream",
            "recorder",
            "episode_writer",
        ):
            resource = getattr(self, name, None)
            if resource is None:
                continue
            try:
                resource.close()
            except Exception as exc:
                errors.append(f"{name}: {exc}")
        if self.episode_writer.depth_frame_counts:
            self.result["camera_depth"] = {
                name: {
                    "file": "depth.parquet",
                    "frames": count,
                    "dtype": "uint16_le",
                    "unit": "millimetre",
                    "scale_m": 0.001,
                    "meaning": "distance_to_image_plane",
                }
                for name, count in self.episode_writer.depth_frame_counts.items()
            }
        quality_product=getattr(self,'_clutter_quality_product',None)
        if quality_product is not None:
            self._clutter_quality_annotator.detach(quality_product)
            quality_product.destroy()
            self._clutter_quality_product=None
        if self.native_env is not None:
            # The hard override lives in the native Stage's session layer.
            # Native close destroys that Stage, so attempting to edit the
            # already-invalidated SdfLayer afterwards raises Boost.Python
            # ArgumentError. The whole app/stage is discarded by the runner.
            self.native_env.close()
            self.native_env = None
        if errors:
            raise RuntimeError("; ".join(errors))
