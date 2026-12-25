"""Native RoboDojo Clean pilot for ICL010."""

import argparse
from collections import deque
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

from tasks.ICL010_place_dual_shoes.collection_tools.contract import (
    BOX_FLOOR, SHOES, SLOT_OFFSET, measure_shoe, pose_drift, rotation,
    seated_for_release, stable_release_pose,
)


TABLE_Z = 0.765
OPEN_GRIP = 0.044
CLOSED_GRIP = 0.009
MIN_HELD_GRIP_M = 0.017
FINGERTIP_STATIC_FRICTION = 1.15
FINGERTIP_DYNAMIC_FRICTION = 0.95
TCP_LINK6 = (0.151, 0.0, -0.000244)
BOX_SCALE = (1.16, 1.18, 1.0)
BOX_DISPLAY_COLOR_LINEAR_RGB = (0.045, 0.06, 0.10)
RELEASE_CLEARANCE = 0.002
BOX_APPROACH_HEIGHT = 0.105
RELEASE_HOLD_SECONDS = 0.20
# Open shoebox wall and floor solids, shared by PhysX and the motion planner.
BOX_COLLIDERS = (
    ((0.0, 0.0, 0.002), (0.172, 0.194, 0.004)),
    ((0.0, -0.09435, 0.032), (0.172, 0.004, 0.056)),
    ((0.0, 0.09425, 0.032), (0.172, 0.004, 0.056)),
    ((0.083, 0.0, 0.032), (0.004, 0.192, 0.056)),
    ((-0.083, 0.0, 0.032), (0.004, 0.192, 0.056)),
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def asset_metadata(repo, category, index):
    from core.common.asset_paths import official_object_paths

    return json.loads(official_object_paths(repo, category, index)["metadata"].read_text())


def task_layout(repo, *, shoe_starts=None, box_start=None, box_scale=BOX_SCALE):
    assets = {"box": ("box", 0)}
    assets.update({name: ("shoe", index) for name, (index, _) in SHOES.items()})
    starts = {"box": (0.0, -0.29, 90), "shoe_b": (-0.32, -0.25, -55), "shoe_a": (0.32, -0.25, 22)}
    if shoe_starts is not None:
        starts.update(shoe_starts)
    if box_start is not None:
        starts["box"] = box_start
    config, layout, corners = [], {"Rigid": {}, "Articulation": {}}, {}
    for name, (category, index) in assets.items():
        meta = asset_metadata(repo, category, index)
        corners[name] = meta["geometry"]["aligned_bbox"]["vertices"]
        x, y, yaw = starts[name]
        half = math.radians(yaw) / 2
        z = TABLE_Z - min(point[2] for point in corners[name]) + 0.001
        physics = {**meta["physics"], "type": "rigid"}
        if category == "shoe":
            dynamic = float(physics.get("friction", 0.75))
            physics.update(static_friction=dynamic + 0.10, dynamic_friction=dynamic)
        config.append({
            "common": {"relative_plane": "Table", "check_mode": "none", "place_tag": "up",
                       "xlim": [x, x], "ylim": [y, y], "rotate_rand": False},
            "category": [{"name": category, "index": [index]}],
            "select_mode": {"nums": 1, "mode": "unique", "label": [name]},
        })
        layout["Rigid"].setdefault(category, []).append({
            "category": category, "category_idx": index, "label": name,
            "default_pos": [x, y, z], "default_ori": [math.cos(half), 0, 0, math.sin(half)],
            "xlim": [x, x], "ylim": [y, y], "zlim": None, "rotate_deg": 0,
            "rotate_rand": False, "place_tag": "up", "check_mode": "none",
            "qpos": [1, 0, 0, 0],
            "scale": list(box_scale) if name == "box" else [1, 1, 1], "relative_plane": "Table",
            "group": None, "margin": 0.01, "need_check_stable": True, "visual": {},
            "physics": physics,
        })
    return {"Rigid": config}, layout, corners


def create_scene(repo, gpu, seed, app, task_config, layout, *, with_camera_stand=False):
    import yaml
    from omegaconf import OmegaConf
    from env.environment.task_env import TaskEnv
    import env.global_configs as paths
    import env.scene_manager.layout_manager as layout_manager
    from utils.pipeline_utils import process_config
    from core.common.asset_paths import asset_root, curobo_config_path
    from core.common.official_scene import create_official_scene
    from core.common.render_sync import configure_render_sync

    root = asset_root(repo)
    paths.ASSETS_PATH = str(root)
    paths.OBJECTS_PATH = str(root / "Object" / paths.BENCHMARK)
    paths.ROBOTS_PATH = str(root / "Robots")
    layout_manager.OBJECTS_PATH = paths.OBJECTS_PATH
    preset = yaml.safe_load((repo / "env_cfg/arx_x5.yml").read_text())
    settings = {
        section: yaml.safe_load((repo / "env_cfg" / section / (name + ".yml")).read_text())
        for section, name in preset["config"].items()
    }
    if with_camera_stand:
        from core.common.camera_stand import ensure_camera_stand

        table = dict(settings["scene"]["Table"])
        if "category_name" not in table:
            table["category_name"] = table["default"]
        layout.update(ensure_camera_stand({**layout, "Table": table}))
        stand = layout["Geometry"]["camera_stand"][0]
        x, y, z = stand["default_pos"]
        task_config["Geometry"] = [{
            "common": {"xlim": [x, x], "ylim": [y, y], "zlim": [z, z],
                       "qpos": stand["default_ori"], "rotate_rand": False,
                       "relative_plane": stand["relative_plane"]},
            "category": [{"name": stand["category"], "index": [stand["category_idx"]]}],
            "select_mode": {"nums": 1, "mode": "unique", "label": [stand["label"]]},
        }]
    settings.update(task_env=task_config, eval_cfg=preset)
    config, _ = process_config(OmegaConf.create(settings), "place_dual_shoes")
    configure_render_sync(config)
    config.sim.scene.num_envs = 1
    config.sim.seed = [seed]
    config.robot.planner_device = f"cuda:{gpu}"
    config.robot.planner_override_path = str(curobo_config_path(repo))
    config.camera.annotator.capture_device = f"cuda:{gpu}"

    class DualShoesTask(TaskEnv):
        def gen_instruction(self, env_idx):
            return ["Set the left shoe in the left slot and the right shoe in the right slot, toes pointing left."]

    return create_official_scene(
        repo, "place_dual_shoes", gpu, seed, app, layout,
        native_config=config, task_factory=DualShoesTask,
    )


def load_robodojo_utils(repo):
    """Keep Kit's OpenCV utils from shadowing RoboDojo's utils package."""
    shim = Path(os.environ["ROBODOJO_UTILS_SHIM"]) / "utils"
    sys.path[:] = [str(repo)] + [
        entry for entry in sys.path if entry != str(repo) and not entry.rstrip("/").endswith("/cv2/utils")
    ]
    for name in tuple(sys.modules):
        if name == "utils" or name.startswith("utils."):
            del sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        "utils", shim / "__init__.py", submodule_search_locations=[str(shim)],
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load RoboDojo utils from {shim}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["utils"] = module
    spec.loader.exec_module(module)


def object_states(objects):
    from core.common.native_x5 import numpy_value

    return {
        name: {
            "position": numpy_value(obj.get_world_pose()[0]).reshape(3).tolist(),
            "orientation": numpy_value(obj.get_world_pose()[1]).reshape(4).tolist(),
            "linear_velocity": numpy_value(obj.get_linear_velocity()).reshape(3).tolist(),
            "angular_velocity": numpy_value(obj.get_angular_velocity()).reshape(3).tolist(),
        }
        for name, obj in objects.items()
    }


def configure_shoebox(env, box, pieces=BOX_COLLIDERS):
    """Replace the reference carton flaps with a fixed, open shoebox."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = env.scene_manager.stage
    root = stage.GetPrimAtPath(box.prim_path)
    body = UsdPhysics.RigidBodyAPI(root)
    if not root.HasAPI(UsdPhysics.RigidBodyAPI):
        raise RuntimeError(f"Shoebox root has no rigid body: {box.prim_path}")
    body.CreateKinematicEnabledAttr(True)
    for part in Usd.PrimRange(root):
        if part.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(part).CreateCollisionEnabledAttr(False)
    for child in ("visual", "collision"):
        old = stage.GetPrimAtPath(f"{box.prim_path}/{child}")
        if old.IsValid():
            UsdGeom.Imageable(old).MakeInvisible()
    for index, (center, dimensions) in enumerate(pieces):
        solid = UsdGeom.Cube.Define(stage, f"{box.prim_path}/shoebox_part_{index}")
        solid.CreateSizeAttr(1.0)
        solid.AddTranslateOp().Set(Gf.Vec3d(*center))
        solid.AddScaleOp().Set(Gf.Vec3f(*dimensions))
        solid.CreateDisplayColorAttr([Gf.Vec3f(*BOX_DISPLAY_COLOR_LINEAR_RGB)])
        UsdPhysics.CollisionAPI.Apply(solid.GetPrim())
    for _ in range(20):
        env.sim_step(render=False)


def configure_fingertip_material(env, manager):
    """Bind the rubber-pad calibration to collision meshes in this stage only."""
    from pxr import PhysxSchema, Usd, UsdPhysics, UsdShade
    from core.common.native_x5 import robot_root

    stage = env.scene_manager.stage
    material = UsdShade.Material.Define(stage, "/World/ICL010FingertipMaterial")
    physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    physics.CreateStaticFrictionAttr().Set(FINGERTIP_STATIC_FRICTION)
    physics.CreateDynamicFrictionAttr().Set(FINGERTIP_DYNAMIC_FRICTION)
    physx = PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim())
    physx.CreateFrictionCombineModeAttr().Set("max")
    bound_paths = []
    for robot in manager.robot_key:
        root = robot_root(robot, stage)
        for link in ("link7", "link8"):
            finger = stage.GetPrimAtPath(f"{root}/{link}")
            colliders = [p for p in Usd.PrimRange(finger) if p.HasAPI(UsdPhysics.CollisionAPI)]
            if not colliders:
                raise RuntimeError(f"No collision shapes on {root}/{link}")
            for collider in colliders:
                binding = UsdShade.MaterialBindingAPI.Apply(collider)
                binding.Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants,
                             materialPurpose="physics")
                actual, _ = binding.ComputeBoundMaterial("physics")
                if not actual or actual.GetPath() != material.GetPath():
                    raise RuntimeError(f"Fingertip calibration did not bind to {collider.GetPath()}")
                bound_paths.append(str(collider.GetPath()))
    return {
        "static_friction": FINGERTIP_STATIC_FRICTION,
        "dynamic_friction": FINGERTIP_DYNAMIC_FRICTION,
        "combine_mode": "max",
        "colliders": bound_paths,
    }


def drive_episode(ep, corners, stream, recorder=None):
    import numpy as np
    from scipy.spatial.transform import Rotation
    from env.robot_manager.control_manager import MetaControl
    from core.common.curobo_execution import execute_path
    from core.common.native_curobo import NativeCuroboBackend
    from core.common.native_x5 import NativeX5Arm, numpy_value
    from core.common.x5_kinematics import cartesian_joint_path

    box_floor = ep.placement.get("floor_m", BOX_FLOOR)
    slot_offset = ep.placement.get("slot_offset_m", SLOT_OFFSET)

    class PlacementPlanner(NativeCuroboBackend):
        def scene(self, index, carried, phase=None):
            from core.common.curobo_planning import quaternion
            from core.common.hard_scene_usd import world_bounds

            model = super().scene(index, carried, phase)
            base = ep.arms[index].kine.base
            box_pos, box_quat = ep.native_objects["box"].get_world_pose()
            box_rot = rotation(numpy_value(box_quat).reshape(4))
            box_pos = numpy_value(box_pos).reshape(3)
            cuboids = model.setdefault("cuboid", {})
            for number, (local_center, dimensions) in enumerate(ep.box_pieces):
                world_center = box_pos + box_rot @ (np.asarray(local_center) * ep.box_scale)
                center = base[:3, :3].T @ (world_center - base[:3, 3])
                cuboids[f"shoe_box_part_{number}"] = {
                    "dims": (np.asarray(dimensions) * ep.box_scale).tolist(),
                    "pose": center.tolist() + quaternion(base[:3, :3].T @ box_rot),
                }
            for item in ep.result.get("hard_scene", {}).get("distractors", ()):
                low, high = world_bounds(ep.stage, item["prim_path"])
                center = base[:3, :3].T @ ((low + high) / 2 - base[:3, 3])
                cuboids[item["prim_path"].rsplit("/", 1)[-1]] = {
                    "dims": (high - low).tolist(),
                    "pose": center.tolist() + quaternion(base[:3, :3].T),
                }
            return model

        def exclude_obstacle(self, name, carried, phase):
            return name in {carried, "box"} or (phase == "grasp" and name == ep.active_shoe)

        def plan_pose(self, index, current, position, orientation, phase, carried=None):
            try:
                return super().plan_pose(index, current, position, orientation, phase, carried)
            except RuntimeError as failure:
                if phase not in {"align", "transfer", "preseat", "lower", "seat_recovery", "withdraw"} or "pose planning failed" not in str(failure):
                    raise
            # Resolve the near-singular wrist goal with the same X5 URDF,
            # then let cuRobo collision-check the joint trajectory against
            # the scene already loaded by the failed pose request.
            kine = ep.arms[index].kine
            goals = []
            initial = kine.fk(current)
            try:
                cartesian = cartesian_joint_path(
                    kine, initial[:3, 3], initial[:3, :3], position, orientation, current,
                    seconds=0.8, position_step=0.012, angle_step=0.04,
                )
                goals.append(cartesian[-1])
            except RuntimeError:
                pass
            for seed in (current, ep.parking[index], np.zeros(6)):
                try:
                    goals.append(kine.solve(position, orientation, seed))
                except RuntimeError:
                    continue
            for goal in goals:
                answer = self.planner.plan_joint(current, goal)
                if answer.get("status") != "Success":
                    continue
                path = np.asarray(answer["position"], dtype=float)
                if (
                    path.ndim == 2 and path.shape[1] == 6 and len(path) and np.isfinite(path).all()
                    and np.max(abs(path[0] - current)) <= 0.03 and np.max(abs(path[-1] - goal)) <= 0.03
                ):
                    ep.result.setdefault("joint_goal_replans", []).append(
                        {"arm": index, "phase": phase, "goal_joints_rad": goal.tolist()}
                    )
                    return path
            raise RuntimeError(f"{phase}: cuRobo could not execute either representation of the X5 goal")

    ep.arms = [NativeX5Arm(ep, index) for index in range(2)]
    ep.parking = [arm.robot.get_joint_positions()[arm.arm].copy() for arm in ep.arms]
    ep.active_shoe = None
    ep.curobo_backend = PlacementPlanner(ep)
    ep.step_count = 0
    stride = max(1, round(1 / (30 * ep.physics_dt)))
    first_recorded_frame = False

    def step(phase):
        nonlocal first_recorded_frame
        ep.native_env.step([MetaControl(ep.pending_controls.copy())])
        ep.step_count += 1
        capture = recorder is not None and ep.step_count % stride == 0
        ep.native_env.sim_step(render=capture)
        if capture:
            previous_frame_count = recorder.frame_count
            recorder.capture(force=True)
            if not first_recorded_frame and recorder.frame_count > previous_frame_count:
                (ep.args.output_dir / "first_frame.recorded").touch()
                first_recorded_frame = True
        if ep.step_count % stride == 0:
            stream.write(json.dumps({
                "time_s": ep.step_count * ep.physics_dt, "phase": phase,
                "objects": object_states(ep.native_objects),
                "gripper_joints_m": [
                    arm.robot.get_joint_positions()[arm.grip].tolist() for arm in ep.arms
                ],
            }) + "\n")

    def has_shoe(arm):
        return float(np.mean(arm.robot.get_joint_positions()[arm.grip])) > MIN_HELD_GRIP_M

    def drive(arm, phase, generator):
        arm.mark(phase)
        stream.flush()
        empty_samples = 0
        carrying = phase in {"align", "carry_raise", "carry_level", "transfer", "preseat", "lower", "seat_recovery"}
        for index, _ in enumerate(generator):
            step(phase)
            if carrying and index % stride == 0:
                empty_samples = 0 if has_shoe(arm) else empty_samples + 1
                if (empty_samples - 1) * stride * ep.physics_dt >= 0.06:
                    raise RuntimeError(f"{arm.target} slipped during {phase}; gripper was never opened")

    def hold(arm, grip, duration, phase):
        joints = arm.robot.get_joint_positions()[arm.arm].copy()
        for _ in range(round(duration / ep.physics_dt)):
            arm.command(joints, grip)
            step(phase)

    def move(arm, phase, pos, rot, grip=OPEN_GRIP, seconds=2.0):
        drive(arm, phase, arm.move(pos, rot, seconds=seconds, grip=grip))

    def tool_goal(arm, shoe, goal_shoe, goal_rotation):
        link_position, link_rotation = arm.pose()
        shoe_rotation = rotation(shoe["orientation"])
        link_to_shoe = link_rotation.T @ (np.asarray(shoe["position"]) - link_position)
        relative_rotation = link_rotation.T @ shoe_rotation
        goal_link_rotation = goal_rotation @ relative_rotation.T
        return np.asarray(goal_shoe) - goal_link_rotation @ link_to_shoe, goal_link_rotation

    def placement_goal(arm, shoe, box, shoe_corners, side, clearance):
        box_rotation = rotation(box["orientation"])
        heading = Rotation.from_euler("z", -90, degrees=True).as_matrix()
        goal_rotation = box_rotation @ heading
        sole_z = min((shoe_corners @ heading.T)[:, 2])
        goal_shoe = np.asarray(box["position"]) + box_rotation @ [
            side * slot_offset, 0.0, box_floor - sole_z + clearance,
        ]
        return tool_goal(arm, shoe, goal_shoe, goal_rotation)

    def carry_right_over_slot(arm, name, shoe_corners, side):
        if ep.grasp_point is not None:
            states = object_states(ep.native_objects)
            box = states["box"]
            pos, rot = placement_goal(arm, states[name], box, shoe_corners, side, BOX_APPROACH_HEIGHT)
            box_rotation = rotation(box["orientation"])
            box_position = np.asarray(box["position"])
            rim_z = box_position[2] + max((c[2] + s[2] / 2) * ep.box_scale[2] for c, s in ep.box_pieces)
            outer_extent = np.max([np.abs(c[:2]) + np.asarray(s[:2]) / 2
                                   for c, s in ep.box_pieces], axis=0) * ep.box_scale[:2]
            left = states["shoe_b"]
            left_points = np.asarray(corners["shoe_b"]) @ rotation(left["orientation"]).T + left["position"]
            left_low, left_high = left_points.min(axis=0), left_points.max(axis=0)

            def measured_transfer():
                for index, tick in enumerate(arm.move(pos, rot, seconds=4.5, grip=CLOSED_GRIP)):
                    yield tick
                    if index % stride:
                        continue
                    shoe = object_states({name: ep.native_objects[name]})[name]
                    points = shoe_corners @ rotation(shoe["orientation"]).T + shoe["position"]
                    in_box = (points - box_position) @ box_rotation
                    reaches_box = np.all(in_box[:, :2].min(axis=0) < outer_extent) and np.all(in_box[:, :2].max(axis=0) > -outer_extent)
                    clearance = np.maximum(points.min(axis=0) - left_high, left_low - points.max(axis=0))
                    if (reaches_box and points[:, 2].min() < rim_z + 0.008) or np.max(clearance) < 0.008:
                        raise RuntimeError(f"{name} lost clearance during planned transfer")

            drive(arm, "transfer", measured_transfer())
            return

        def move_cartesian(phase, target, orientation, seconds, minimum_z=None):
            current = arm.robot.get_joint_positions()[arm.arm].copy()
            transform = arm.kine.fk(current)
            path = cartesian_joint_path(
                arm.kine, transform[:3, 3], transform[:3, :3], target,
                orientation, current, seconds=1.0, position_step=0.006, angle_step=0.04,
            )

            def measured_path():
                for index, tick in enumerate(execute_path(arm, path, seconds, CLOSED_GRIP)):
                    yield tick
                    if minimum_z is not None and index % stride == 0:
                        shoe = object_states({name: ep.native_objects[name]})[name]
                        sole = (shoe_corners @ rotation(shoe["orientation"]).T)[:, 2].min()
                        if sole + shoe["position"][2] < minimum_z:
                            raise RuntimeError(f"{name} lost vertical clearance during level transfer")

            drive(arm, phase, measured_path())

        states = object_states(ep.native_objects)
        shoe, box = states[name], states["box"]
        shoe_position = np.asarray(shoe["position"])
        shoe_rotation = rotation(shoe["orientation"])
        left_shoe = states["shoe_b"]
        left_vertices = np.asarray(corners["shoe_b"]) @ rotation(left_shoe["orientation"]).T
        left_top = left_vertices[:, 2].max() + left_shoe["position"][2]
        sole_z = (shoe_corners @ shoe_rotation.T)[:, 2].min() + shoe_position[2]
        clearance_z = left_top + 0.042
        minimum_z = left_top + 0.010
        box_rotation = rotation(box["orientation"])
        slot = np.asarray(box["position"]) + box_rotation @ [side * slot_offset, 0, 0]
        tool_position, tool_rotation = arm.pose()
        if sole_z < clearance_z:
            move_cartesian("carry_raise", tool_position + [0, 0, clearance_z - sole_z],
                           tool_rotation, 1.0)
        states = object_states(ep.native_objects)
        shoe_position = np.asarray(states[name]["position"])
        offset = np.r_[slot[:2] - shoe_position[:2], 0.0]
        tool_position, tool_rotation = arm.pose()
        move_cartesian("carry_level", tool_position + offset, tool_rotation, 4.5,
                       minimum_z=minimum_z)

    def check_seated(arm, name, shoe_corners, side):
        joints = arm.robot.get_joint_positions()[arm.arm].copy()
        required = math.ceil(RELEASE_HOLD_SECONDS / (stride * ep.physics_dt)) + 1
        window = deque(maxlen=required)
        drift = None
        passed = False
        for index in range(math.ceil(1.0 / ep.physics_dt)):
            arm.command(joints, CLOSED_GRIP)
            step("seat_check")
            if index % stride:
                continue
            states = object_states(ep.native_objects)
            shoe = states[name]
            measured = measure_shoe(states["box"], shoe, shoe_corners, side, ep.placement)
            if not has_shoe(arm) or not seated_for_release(measured):
                window.clear()
                drift = None
                continue
            window.append(shoe)
            if len(window) == required:
                # While clamped, PhysX can report a nonzero instantaneous
                # angular velocity even when the sampled shoe poses are steady.
                drift = pose_drift(window)
                passed = stable_release_pose(drift)
                if passed:
                    break
        ep.result.setdefault("release_checks", []).append({
            "shoe": name, "slot": "left" if side < 0 else "right", "passed": passed,
            "samples": len(window), "pose_drift": drift, "measurements": measured,
            "has_shoe": has_shoe(arm),
            "step": ep.step_count,
        })
        return passed

    used = set()
    for name, (_, side) in SHOES.items():
        ep.active_shoe = name
        states = object_states(ep.native_objects)
        shoe = states[name]
        start = np.array(shoe["position"])
        arm = min(
            (arm for arm in ep.arms if arm.index not in used),
            key=lambda arm: np.linalg.norm(start - arm.kine.base[:3, 3]),
        )
        used.add(arm.index)
        arm.target = name

        def grasp_goal(state):
            shoe_rotation = rotation(state["orientation"])
            tool_x = np.array([0.0, 0.0, -1.0])
            tool_y = shoe_rotation[:, 1].copy()
            tool_y[2] = 0.0
            tool_y /= np.linalg.norm(tool_y)
            tool_rotation = np.column_stack((tool_x, tool_y, np.cross(tool_x, tool_y)))
            # Center the jaw on each upper's measured cross section and
            # keep the load near the middle to avoid a heel-heavy grasp.
            grasp_point = [0.012, -0.001, 0.008] if side > 0 else [0.012, 0, 0.019]
            if ep.grasp_point is not None:
                grasp_point = ep.grasp_point
            grasp = np.asarray(state["position"]) + shoe_rotation @ grasp_point
            return grasp - tool_rotation @ TCP_LINK6, tool_rotation

        down, tool_rotation = grasp_goal(shoe)
        move(arm, "approach_high", down + [0, 0, 0.14], tool_rotation)
        shoe = object_states(ep.native_objects)[name]
        start = np.array(shoe["position"])
        down, tool_rotation = grasp_goal(shoe)
        move(arm, "approach", down + [0, 0, 0.044], tool_rotation, seconds=1.4)
        move(arm, "grasp", down, tool_rotation, seconds=1.3)
        hold(arm, CLOSED_GRIP, 0.75, "close")
        lift_m = ep.result.get("right_lift_m", 0.19)
        if side < 0:
            lift_m = ep.result.get("left_lift_m", ep.result.get("hard_scene", {}).get("left_lift_m", 0.19))
        move(arm, "lift", down + [0, 0, lift_m], tool_rotation, CLOSED_GRIP, seconds=2.6)
        lifted = object_states(ep.native_objects)[name]
        if lifted["position"][2] < start[2] + 0.09 or not has_shoe(arm):
            raise RuntimeError(f"{name} did not lift with the gripper")
        shoe_corners = np.asarray(corners[name])
        box = object_states(ep.native_objects)["box"]
        if side > 0:
            # Turn above the pickup point before the right-arm translation.
            # The one-shot turn plus translation shook the right shoe loose.
            # Turn only in yaw while carrying. Correct pitch near the support
            # surface so the jaw does not apply a large rolling moment mid-air.
            measured_rotation = rotation(lifted["orientation"])
            measured_yaw = np.arctan2(measured_rotation[1, 0], measured_rotation[0, 0])
            box_rotation = rotation(box["orientation"])
            desired_yaw = np.arctan2(box_rotation[1, 0], box_rotation[0, 0]) - np.pi / 2
            aligned = Rotation.from_euler("z", desired_yaw - measured_yaw).as_matrix() @ measured_rotation
            pos, rot = tool_goal(arm, lifted, lifted["position"], aligned)
            move(arm, "align", pos, rot, CLOSED_GRIP, seconds=3.0)
            hold(arm, CLOSED_GRIP, 0.25, "align_hold")
            lifted = object_states(ep.native_objects)[name]
            if not has_shoe(arm):
                raise RuntimeError(f"{name} slipped while aligning above the pickup")
        if side > 0:
            carry_right_over_slot(arm, name, shoe_corners, side)
        else:
            pos, rot = placement_goal(arm, lifted, box, shoe_corners, side, BOX_APPROACH_HEIGHT)
            move(arm, "transfer", pos, rot, CLOSED_GRIP, seconds=2.5)
        states = object_states(ep.native_objects)
        pos, rot = placement_goal(arm, states[name], states["box"], shoe_corners, side, 0.018)
        move(arm, "preseat", pos, rot, CLOSED_GRIP, seconds=1.5)
        for attempt in range(3):
            states = object_states(ep.native_objects)
            pos, rot = placement_goal(arm, states[name], states["box"], shoe_corners, side, RELEASE_CLEARANCE)
            move(arm, "lower", pos, rot, CLOSED_GRIP, seconds=1.5)
            if check_seated(arm, name, shoe_corners, side):
                break
            if attempt < 2:
                # Lift slightly before correcting a tilted sole or side contact.
                actual_pos, actual_rot = arm.pose()
                move(arm, "seat_recovery", actual_pos + [0, 0, 0.02], actual_rot, CLOSED_GRIP, seconds=0.9)
        else:
            raise RuntimeError(f"{name} held: shoe did not settle in the assigned slot before release")
        arm.mark("release_authorized")
        hold(arm, OPEN_GRIP, 0.35, "open")
        actual_pos, actual_rot = arm.pose()
        move(arm, "withdraw", actual_pos + [0, 0, BOX_APPROACH_HEIGHT], actual_rot)
        drive(arm, "park", arm.move_joints(ep.parking[arm.index]))
        arm.target = None

    for _ in range(round(1.2 / ep.physics_dt)):
        step("released")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gpu", required=True, type=int)
    parser.add_argument("--seed", default=10, type=int)
    parser.add_argument("--scene-only", action="store_true")
    layout_mode = parser.add_mutually_exclusive_group()
    layout_mode.add_argument("--hard", action="store_true")
    layout_mode.add_argument("--paired-clean", action="store_true",
                             help="Use the Hard shoe starts, shared stand and lift height in a Clean scene.")
    parser.add_argument("--kangning-assets", action="store_true", help="Use the verified Franka demonstration geometry.")
    parser.add_argument("--video", action="store_true")
    args = parser.parse_args()
    from core.common.official_launch import launch_official_app, prepare_cuda_launch

    args.output.mkdir(parents=True, exist_ok=False)
    shoe_starts = None
    with_camera_stand = args.hard or args.paired_clean or args.kangning_assets
    if with_camera_stand:
        from tasks.ICL010_place_dual_shoes.collection_tools.hard_layout import LEFT_LIFT_M, sample_shoe_starts

        shoe_starts = sample_shoe_starts(args.seed)
    box_start, box_scale, box_pieces = None, BOX_SCALE, BOX_COLLIDERS
    placement = {"slots": {name: side for name, (_, side) in SHOES.items()}}
    source_assets = None
    grasp_point = None
    if args.kangning_assets:
        from tasks.ICL010_place_dual_shoes.collection_tools import kangning_assets as source

        box_pieces, source_assets = source.stage_assets(args.repo, args.output)
        shoe_starts, box_start, box_scale = source.SHOE_STARTS, source.BOX_START, (1., 1., 1.)
        placement.update(source.PLACEMENT)
        grasp_point = source.GRASP_POINT_M
    task_config, layout, corners = task_layout(args.repo, shoe_starts=shoe_starts, box_start=box_start, box_scale=box_scale)
    write_json(args.output / "layout.json", layout)
    write_json(args.output / "geometry.json", {
        **corners, "placement": placement,
    })
    selection = prepare_cuda_launch(args.gpu, isolate_cuda=True)
    portable = Path(os.environ["ROBODOJO_KIT_PORTABLE_ROOT"]).resolve()
    if not portable.is_relative_to(Path(__file__).resolve().parent):
        raise ValueError("Kit portable root must be inside the ICL010 project")
    app = launch_official_app(
        args.repo, args.gpu, isolate_cuda=True,
        isaaclab_root=os.environ.get("ROBODOJO_ISAACLAB_ROOT"),
        extra_kit_args="--/validate/iommu/enabled=false --/validate/p2p/enabled=false",
    )
    env = None
    recorder = None
    result = {"task": "ICL010", "split": "hard" if args.hard else "clean", "seed": args.seed, "events": []}
    if args.paired_clean:
        result.update(paired_clean=True, shoe_starts=shoe_starts, left_lift_m=LEFT_LIFT_M)
    if source_assets is not None:
        result.update(asset_provenance=source_assets, left_lift_m=LEFT_LIFT_M, right_lift_m=LEFT_LIFT_M)
    try:
        load_robodojo_utils(args.repo)
        env, config, visuals = create_scene(
            args.repo, selection["cuda_gpu"], args.seed, app, task_config, layout,
            with_camera_stand=with_camera_stand,
        )
        write_json(args.output / "layout.json", layout)
        result["visuals"] = visuals
        objects = {
            obj.instance_config.get("label"): obj
            for obj in env.scene_manager.get_objects(env_ids=[0], object_type="rigid").values()
        }
        if set(objects) != set(corners):
            raise RuntimeError(f"Unexpected native scene objects: {sorted(objects)}")
        configure_shoebox(env, objects["box"], box_pieces)
        result["shoebox_display_color_linear_rgb"] = BOX_DISPLAY_COLOR_LINEAR_RGB
        result["initial_objects"] = object_states(objects)
        result["fingertip_contact"] = configure_fingertip_material(env, env.robot_manager)
        result["scene_initialized"] = True
        print("[ICL010] native scene initialized", flush=True)
        if with_camera_stand:
            geometry = env.scene_manager.get_objects(env_ids=[0], object_type="geometry")
            stand = next((obj for obj in geometry.values()
                          if obj.instance_config.get("label") == "camera_stand"), None)
            if stand is None or not env.scene_manager.stage.GetPrimAtPath(stand.prim_path):
                raise RuntimeError("Shared camera stand was not loaded by RoboDojo")
            result["camera_stand"] = {**layout["Geometry"]["camera_stand"][0], "prim_path": stand.prim_path}
        if args.hard:
            from tasks.ICL010_place_dual_shoes.collection_tools.hard_layout import PLACEMENTS, apply_zoned_layout, qualify_head_view

            shading_layout = {}
            if source_assets is not None:
                shading_layout = {"placements": source.hard_placements(PLACEMENTS), "regions": source.HARD_REGIONS}
            result["hard_scene"] = apply_zoned_layout(env, args.output, args.seed, shoe_starts, **shading_layout)
            result["hard_layout_quality"] = qualify_head_view(
                env, result["hard_scene"], {**objects, "camera_stand": stand}, args.output,
            )
        if args.video:
            from core.common.tiled_video_capture import RGBVideoRecorder

            recorder = RGBVideoRecorder(
                env, args.output / "video_head.mp4", camera_name="cam_head",
                fps=30, every_steps=1, all_cameras=True, include_third_person=True,
            )
            recorder.warmup()
        if not args.scene_only:
            from omegaconf import OmegaConf
            from core.common.native_x5 import NativeJointView

            manager = env.robot_manager
            manager.set_origin_endpose()
            manager.set_robot_init_state()
            episode = SimpleNamespace(
                native_env=env, manager=manager, repo=args.repo,
                args=SimpleNamespace(output_dir=args.output),
                stage=env.scene_manager.stage, native_objects=objects,
                robots=[NativeJointView(key) for key in manager.robot_key],
                configs=OmegaConf.to_container(config.robot.robots, resolve=True),
                pending_controls={}, physics_dt=float(config.sim.dt), result=result,
                box_pieces=box_pieces, box_scale=box_scale, placement=placement, grasp_point=grasp_point,
            )
            with (args.output / "trajectory.jsonl").open("w") as stream:
                drive_episode(episode, corners, stream, recorder=recorder)
            result["motion_completed"] = True
    except Exception as exc:
        result["error"] = repr(exc)
        result["traceback"] = traceback.format_exc()
        print(result["traceback"], file=sys.stderr, flush=True)
        raise
    finally:
        try:
            if recorder is not None:
                recorder.close()
                result["video_frames"] = recorder.frame_count
        finally:
            write_json(args.output / "result.json", result)
            try:
                if env is not None:
                    env.close()
            finally:
                app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
