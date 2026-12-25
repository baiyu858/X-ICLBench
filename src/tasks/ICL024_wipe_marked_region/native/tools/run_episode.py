"""Collect one human-linked native RoboDojo wipe episode."""
import argparse
import copy
import faulthandler
import hashlib
import json
import os
import shutil
from pathlib import Path
import traceback
from types import SimpleNamespace
from unittest.mock import patch
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from collection_config import CLOTH_CATEGORY, CLOTH_USD, EDITION, LAYOUTS, PROFILE, REFERENCE_EDITION, motion_reference, restore_cloth_layout

ROOT = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("ROBODOJO_ROOT", Path(__file__).resolve().parents[5] / "third_party/RoboDojo"))
ASSETS = ROOT / "assets/objects"
TABLE_Z = .765
ANCHOR = np.array([0., -.13])


PHASE_SPAN_LIMIT = {
    "grasp_descend": .90, "cloth_lift": .90,
    "wipe_sweep": .90, "wipe_hover": 2.20, "wipe_touch": .75,
    "wipe_lift": .90, "wipe_transition": 2.20, "place_hover": 2.20,
    "place_descend": .90, "place_retreat": 1.20, "return": 2.50,
}

SHORT_CARTESIAN_PHASES = {
    "grasp_descend", "cloth_lift", "wipe_touch", "wipe_sweep", "wipe_lift",
    "place_descend", "place_retreat",
}

# During loaded descents the native X5 repeatedly stalled at about -2.218 rad
# on joint4 despite broader USD/URDF limits. Keep targets on this side of the
# observed stop so the planner can try a different height, yaw or tilt.
JOINT4_WIPE_MIN_RAD = -2.20


def local_pose_waypoints(start_transform, position, orientation):
    start = start_transform[:3, 3]
    delta = np.asarray(position, dtype=float) - start
    rotations = Rotation.from_matrix([start_transform[:3, :3], orientation])
    angle = (rotations[0].inv() * rotations[1]).magnitude()
    count = max(2, int(np.ceil(np.linalg.norm(delta) / .01)), int(np.ceil(angle / .12)))
    fractions = np.linspace(0., 1., count + 1)[1:]
    return zip(start + fractions[:, None] * delta, Slerp([0., 1.], rotations)(fractions).as_matrix())


def measure_joint_path(path, current, phase, *, limits=None):
    path = np.asarray(path, dtype=float)
    if (path.ndim != 2 or path.shape[1] != 6 or not len(path)
            or not np.isfinite(path).all() or np.max(np.abs(path[0] - current)) > .03):
        raise RuntimeError(f"{phase}: invalid or discontinuous joint route")
    if limits is not None:
        check_articulation_limits(path, limits, phase)
    span = np.ptp(np.vstack([current, path]), axis=0)
    travel = np.abs(np.diff(np.vstack([current, path]), axis=0)).sum(axis=0)
    limit = PHASE_SPAN_LIMIT.get(phase, 2.50)
    if max(span) > limit or max(travel) > limit * 1.25:
        raise RuntimeError(f"{phase}: winding joint route, span {max(span):.2f} rad, "
                           f"travel {max(travel):.2f} rad (span limit {limit:.2f})")
    return span, travel, limit


def check_articulation_limits(path, limits, phase, *, margin=.002):
    low,high = np.asarray(limits, dtype=float).T
    excursions = np.maximum(np.max(low-path,axis=0),np.max(path-high,axis=0))
    joint = int(np.argmax(excursions))
    if excursions[joint] > margin:
        raise RuntimeError(f"{phase}: joint{joint+1} exceeds articulation limits by {excursions[joint]:.3f} rad")


def particle_support_geometry(points):
    """Estimate the cloth's lower surface and the center of its low region."""
    z = points[:, 2]
    bottom, band = np.percentile(z, (5, 25))
    center = points[z <= band].mean(axis=0)
    return center, float(bottom)


def particle_box_hit(points, lower, upper, margin=0.):
    """Return the index of a box occupied by the rag, using world coordinates."""
    nearby = np.flatnonzero(np.all((points.max(0) >= lower-margin) &
                                   (points.min(0) <= upper+margin), axis=1))
    for i in nearby:
        if np.any(np.all((points >= lower[i]-margin) & (points <= upper[i]+margin), axis=1)):
            return int(i)
    return None


def carried_particles(points, pins, hand, rotation, goal):
    """Translate the suspended fabric with the pinch. Only attached points rotate rigidly."""
    tip = hand + .149*rotation[:, 0]
    target = goal[:3, 3] + .149*goal[:3, 0]
    prediction = points + (target-tip)
    prediction[pins] = (points[pins]-tip) @ rotation @ goal[:3, :3].T + target
    return prediction


def radial_wipe_pose(hand_rotation, baseward, tilt, roll):
    """Tilt the finger axis away from the mount while retaining the current wrist roll."""
    outward = np.r_[-baseward, 0.]
    down = np.array([0., 0., -1.])
    axis = down*np.cos(np.deg2rad(tilt)) + outward*np.sin(np.deg2rad(tilt))
    old = hand_rotation[:,0]
    cross = np.cross(old, axis)
    angle = np.arctan2(np.linalg.norm(cross), np.dot(old, axis))
    align = Rotation.from_rotvec(cross*(angle/max(np.linalg.norm(cross), 1e-9)))
    return Rotation.from_rotvec(axis*np.deg2rad(roll)).as_matrix() @ align.as_matrix() @ hand_rotation


def contact_steering(points, remaining, tabletop_z, max_step=.026):
    """Translate the grounded cloth toward the nearest remaining stain cells."""
    from scipy.spatial import cKDTree
    grounded = points[np.abs(points[:,2] - tabletop_z) <= .006, :2]
    if len(grounded) < 6 or not len(remaining):
        return np.zeros(2), None
    distances, indices = cKDTree(grounded).query(remaining)
    # Use a set of cells, keeping scattered particles and isolated dirt cells
    # from setting the steering direction by themselves.
    count = max(1, (len(remaining) + 1) // 2)
    use = np.argpartition(distances, count-1)[:count]
    error = np.median(remaining[use] - grounded[indices[use]], axis=0)
    distance = float(np.linalg.norm(error))
    if distance > max_step:
        error *= max_step / distance
    return error, float(np.median(distances))


def audit_measured_motion(trajectory_path, checks, steps):
    with trajectory_path.open() as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != steps + 1 or any(row["step"] != i for i, row in enumerate(rows)):
        raise RuntimeError("Measured joint trajectory is incomplete")
    joints = np.asarray([[arm["positions"][:6] for arm in row["robots"]] for row in rows])
    if joints.shape != (steps + 1, 2, 6) or not np.isfinite(joints).all():
        raise RuntimeError("Measured joint trajectory contains invalid samples")
    increment = float(np.max(np.abs(np.diff(joints, axis=0))))
    if increment > .06:
        raise RuntimeError(f"Measured joint jump of {increment:.3f} rad between physics samples")
    for check in checks:
        first, last = check["first_step"], check["last_step"]
        if not 0 <= first < last <= steps:
            raise RuntimeError("Motion check has an invalid sample interval")
        actual = joints[first:last+1, check["arm"]]
        span = float(np.ptp(actual,axis=0).max())
        travel = float(np.abs(np.diff(actual,axis=0)).sum(axis=0).max())
        check.update(measured_span_rad=span, measured_travel_rad=travel)
        limit = check["limit_rad"]
        if span > limit + .08 or travel > limit * 1.25 + .10:
            raise RuntimeError(f"{check['phase']}: measured winding motion, "
                               f"span {span:.2f} rad, travel {travel:.2f} rad")
    return {"passed": True, "max_sample_increment_rad": increment, "checked_paths":len(checks)}


def dump(path, data):
    staged = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    staged.write_text(json.dumps(data, indent=2) + "\n")
    staged.replace(path)


def args_for_run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--session", type=int, required=True, choices=range(75))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--asset-only", action="store_true")
    parser.add_argument("--arm", type=int, choices=(0,1))
    parser.add_argument("--flip", action="store_true")
    parser.add_argument("--grasp-style", choices=("auto","oblique"), default="auto")
    parser.add_argument("--offset", type=float, nargs=2, default=(0.,0.))
    parser.add_argument("--preload", type=float, default=.00032)
    parser.add_argument("--cloth-offset",type=float,nargs=2,default=(0.,0.))
    parser.add_argument("--cloth-yaw-offset-deg",type=float,default=0.)
    parser.add_argument("--layout-scale", type=float, default=1.)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--clearance-repair", type=Path)
    parser.add_argument("--flexible-cloth", action="store_true")
    parser.add_argument("--diagnose-cloth", action="store_true",
                        help="Record cloth stability metrics without stopping at their first failure")
    # Diagnostic captures still cannot pass the collection gates.
    args = parser.parse_args(argv)
    if args.flexible_cloth and not args.replay:
        parser.error("Flexible recording requires an existing motion plan")
    if args.clearance_repair and (PROFILE != "hard" or not args.replay or args.no_video):
        parser.error("Clearance repair requires a Hard recording replay")
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    if np.linalg.norm(args.offset) > .06:
        parser.error("Layout translation exceeds 6 cm")
    if np.linalg.norm(args.cloth_offset) > .16:
        parser.error("Cloth-only adjustment exceeds 16 cm")
    if abs(args.cloth_yaw_offset_deg) > 35.:
        parser.error("Cloth-only rotation exceeds 35 degrees")
    if not .77 <= args.layout_scale <= 1.:
        parser.error("Layout scale must be within [0.77, 1]")
    return args


def layout_for(args, human):
    if args.replay:
        layout=restore_cloth_layout(json.loads((args.replay / "source_layout.json").read_text()))
        if not args.flexible_cloth or (args.layout_scale == 1. and not any(args.offset)
                                      and not any(args.cloth_offset) and not args.cloth_yaw_offset_deg):
            return layout
        metadata=layout["_icl024"]
        human=metadata.get("source_layout")
        if human is None:
            if (args.layout_scale != 1. or np.linalg.norm(args.offset) > 1e-9
                    or np.linalg.norm(args.cloth_offset) > 1e-9 or args.cloth_yaw_offset_deg):
                raise ValueError("Cannot apply replay layout correction without its source layout")
            return layout
        cloth,=layout["Rigid"][CLOTH_CATEGORY]
        offset=ANCHOR+np.asarray(args.offset,dtype=float)
        cloth_xy=(np.asarray(human["cloth_center_m"],dtype=float)*args.layout_scale
                  +offset+args.cloth_offset)
        cloth["default_pos"][:2]=cloth_xy.tolist()
        heading=float(human["cloth_yaw_rad"])+np.deg2rad(args.cloth_yaw_offset_deg)
        orientation=np.roll(Rotation.from_euler("z",heading).as_quat(),1).tolist()
        cloth["default_ori"]=orientation
        cloth["qpos"]=orientation
        cloth["xlim"]=[float(cloth_xy[0])]*2
        cloth["ylim"]=[float(cloth_xy[1])]*2
        metadata["mark_polygons_world_m"]=[
            (np.asarray(poly,dtype=float)*args.layout_scale+offset).tolist()
            for poly in human["mark_polygons_m"]]
        points = np.concatenate(metadata["mark_polygons_world_m"])
        original = np.concatenate(human["mark_polygons_m"]) + ANCHOR
        displacement = max(np.linalg.norm(points-original,axis=1).max(),
                           np.linalg.norm(cloth_xy-(human["cloth_center_m"]+ANCHOR)))
        if displacement > .1551:
            raise ValueError("Layout landmark adjustment exceeds 15.5 cm")
        metadata["max_landmark_displacement_m"] = float(displacement)
        metadata["layout_translation_m"]=list(args.offset)
        metadata["layout_scale"]=args.layout_scale
        metadata["cloth_translation_m"]=list(args.cloth_offset)
        metadata["cloth_yaw_offset_deg"]=args.cloth_yaw_offset_deg
        return layout
    offset = ANCHOR + args.offset
    xy = (np.asarray(human["cloth_center_m"]) * args.layout_scale + offset + args.cloth_offset).tolist()
    dimensions = human["cloth_dimensions_m"]
    heading = float(human["cloth_yaw_rad"])+np.deg2rad(args.cloth_yaw_offset_deg)
    orientation = np.roll(Rotation.from_euler("z", heading).as_quat(), 1).tolist()
    scale = [dimensions[0]/.21, dimensions[1]/.17, 1.]
    instance = dict(category=CLOTH_CATEGORY, category_idx=0, label="cloth",
                    default_pos=[*xy,TABLE_Z+.001], default_ori=orientation,
                    qpos=orientation, relative_plane="Table", rotate_rand=False,
                    xlim=[xy[0]]*2, ylim=[xy[1]]*2, scale=scale, margin=0.,
                    physics={"mass": .046, "static_friction": .62, "dynamic_friction": .48, "size": [*dimensions,.034], "type":"rigid"},
                    visual={})
    polygons = [(np.array(polygon)*args.layout_scale+offset).tolist() for polygon in human["mark_polygons_m"]]
    original_points = np.concatenate(human["mark_polygons_m"])
    points = np.concatenate(polygons)
    max_displacement = float(max(
        np.linalg.norm(points-(original_points+ANCHOR),axis=1).max(),
        np.linalg.norm(np.asarray(xy)-(np.asarray(human["cloth_center_m"])+ANCHOR))))
    if max_displacement > .1551:
        raise ValueError("Layout landmark adjustment exceeds 15.5 cm")
    return {"Rigid":{CLOTH_CATEGORY:[instance]},
            "_icl024":{"profile":PROFILE, "seed":human["seed"],"source_id":human["source_id"],
                       "source_stream":human["source_stream"],"source_layout":human,
                       "layout_translation_m":list(args.offset),"table_anchor_xy_m":ANCHOR.tolist(),
                       "layout_scale":args.layout_scale,"cloth_translation_m":list(args.cloth_offset),
                       "cloth_yaw_offset_deg":args.cloth_yaw_offset_deg,
                       "max_landmark_displacement_m":max_displacement,
                       "edition":EDITION,"preload_m":args.preload,
                       "mark_polygons_world_m":polygons}}


def run(args, app, gpu, human, layout, result):
    import carb
    from env.environment.task_env import TaskEnv
    from env.robot_manager.control_manager import MetaControl
    from omegaconf import OmegaConf
    from pxr import Gf, PhysxSchema, Sdf, UsdPhysics
    from shared_runtime.fast30 import retime_path
    from shared_runtime.curobo_planning import quaternion
    from shared_runtime.lerobot_storage import DepthParquetWriter
    from shared_runtime.native_curobo import NativeCuroboBackend
    from shared_runtime.native_recording import NativeRecording
    from shared_runtime.native_x5 import NativeJointView, NativeX5Arm, numpy_value
    from shared_runtime.official_environment import load_official_config
    from shared_runtime.official_scene import create_official_scene
    from shared_runtime.x5_grasp_geometry import load_x5_gripper
    from shared_runtime.asset_paths import asset_root
    from task_packages.ICL038_retrieve_use_return_tool.tools.expert_support import robot_contact_reports
    from marks import MarkCoverage
    from contact import ClothContacts

    class WipeTask(TaskEnv):
        def reset(self, seed=None, options=None):
            if not args.flexible_cloth:
                return super().reset(seed=seed, options=options)
            # Retain the official scene/robot/camera reset sequence while
            # shortening the 300-step particle settling window. The folded rag
            # starts only 22 mm above the tabletop, so 120 steps (0.48 s) gives
            # it ample time to settle and avoids thousands of unnecessary
            # 41x81x4 cloth solver iterations before every episode.
            super(TaskEnv, self).reset(seed=seed, options=options)
            self.scene_manager.reload_scene()
            self.robot_manager.reset()
            for _ in range(120):
                self.sim_step(render=False)
            self.camera_manager.reset()
            self.capture_manager.reset()

        def setup_physics(self, sim):
            if not args.flexible_cloth:
                return super().setup_physics(sim)
            from omni.physx import acquire_physx_interface
            self.physics_interface = acquire_physx_interface()
            self.physics_interface.overwrite_gpu_setting(1)
            self.physics_context = sim.sim.get_physics_context()
            self.physics_context.enable_gpu_dynamics(True)

        def _post_setup_scene(self, sim):
            super()._post_setup_scene(sim)
            if args.flexible_cloth:
                from flexible_cloth import spawn
                spec, = layout["Rigid"][CLOTH_CATEGORY]
                yaw = Rotation.from_quat(np.roll(spec["default_ori"], -1)).as_euler("xyz", degrees=True)[2]
                owner, = [str(p.GetPath()) for p in self.stage.Traverse() if p.IsA(UsdPhysics.Scene)]
                self.flexible_cloth = spawn(self.stage, "/World/ICL024/FlexibleCloth",
                                            spec["default_pos"][:2], TABLE_Z,
                                            size_xy=spec["physics"]["size"][:2], yaw=yaw,
                                            simulation_owner=owner, create_grasp_frame=False)

        def sim_step(self, render=True):
            if args.flexible_cloth and hasattr(self,"flexible_cloth") and not getattr(self,"cloth_initialized",False):
                # PhysX tensor views are created by the first simulation step
                # after reload_scene. Initializing the particle prim before
                # that step leaves its physics view unset on Isaac Sim 5.1.
                result = super().sim_step(render=render)
                self.flexible_cloth.initialize()
                self.cloth_initialized = True
                return result
            return super().sim_step(render=render)

        def run_reward(self):
            return None

        def gen_instruction(self, env_idx):
            return ["Use the cloth to wipe completely over the marked dirty region."]

    class WipePlanError(RuntimeError):
        pass

    class ApproachNotReachable(WipePlanError):
        pass

    class MarkApproachUnreachable(WipePlanError):
        pass

    class WipeBackend(NativeCuroboBackend):
        def exclude_obstacle(self, name, carried, phase):
            return name == carried or (name == "cloth" and phase in
                {"grasp_approach_close","grasp_descend","place_retreat"})

        def check_path(self, index, path, current, phase):
            limits = self.env.arms[index].kine.bounds if args.flexible_cloth else None
            return measure_joint_path(path,current,phase,limits=limits)

        def local_cartesian_path(self, index, current, position, orientation, phase, carried):
            """Replan a short wipe segment in small Cartesian steps on one IK branch."""
            arm = self.env.arms[index]
            start_transform = arm.kine.fk(current)
            path = []
            seed = np.asarray(current, dtype=float)
            for target_position, target_rotation in local_pose_waypoints(start_transform, position, orientation):
                # Seed from the preceding segment and bound the IK search itself.
                # The native planner still checks each joint goal against the scene.
                try:
                    segment = self.plan_pose_via_ik(index, seed, target_position, target_rotation,
                                                    phase, carried, max_joint_step=.35)
                except RuntimeError:
                    segment = super().plan_pose(index, seed, target_position, target_rotation, phase, carried)
                if np.max(np.abs(segment - seed)) > .35:
                    raise WipePlanError(
                        f"{phase}: local Cartesian segment exceeds 0.35 rad from its seed"
                    )
                self.check_path(index,segment,seed,phase)
                path.extend(segment)
                seed = segment[-1]
            path = np.asarray(path)
            self.check_path(index,path,current,phase)
            with (self.env.args.output_dir/"curobo_nominal_paths.jsonl").open("a") as stream:
                stream.write(json.dumps({"arm":index,"phase":phase,
                    "plan_type":"continuous_cartesian_subsegments",
                    "positions_rad":path.tolist(),"carried_object":carried})+"\n")
            return path

        def plan_pose(self, index, current, position, orientation, phase, carried=None):
            if not args.flexible_cloth:
                try:
                    path = super().plan_pose(index,current,position,orientation,phase,carried)
                except RuntimeError as pose_error:
                    if "pose planning failed" not in str(pose_error):
                        raise
                    path = self.plan_pose_via_ik(index, current, position, orientation, phase, carried)
                if carried and np.max(np.ptp(path,axis=0)) > np.pi:
                    raise WipePlanError(f"{phase}: cuRobo path winds a joint while holding the cloth")
                return path
            try:
                path = super().plan_pose(index,current,position,orientation,phase,carried)
                self.check_path(index,path,current,phase)
                return path
            except RuntimeError as pose_error:
                pose_unsolved = "pose planning failed" in str(pose_error)
                if pose_unsolved and phase not in SHORT_CARTESIAN_PHASES:
                    try:
                        path = self.plan_pose_via_ik(index,current,position,orientation,phase,carried)
                        self.check_path(index,path,current,phase)
                        return path
                    except RuntimeError:
                        pass
                try:
                    return self.local_cartesian_path(index,current,position,orientation,phase,carried)
                except RuntimeError as local_error:
                    raise WipePlanError(f"{phase}: continuous local replan failed: {local_error}") from pose_error

        def plan_pose_via_ik(self, index, current, position, orientation, phase, carried, *, max_joint_step=None):
            arm = self.env.arms[index]
            goal = arm.kine.solve(position,orientation,current,max_joint_step=max_joint_step)
            self.refresh(index,carried,phase)
            solution = self.planner.plan_joint(current,goal)
            row = dict(arm=index, phase=phase, plan_type="urdf_ik_then_native_curobo_joint",
                       start_joints_rad=current.tolist(), goal_joints_rad=goal.tolist(),
                       goal_pose_wxyz=np.asarray(position).tolist()+quaternion(orientation),
                       ik_max_joint_step_rad=max_joint_step,
                       status=solution.get("status"), carried_object=carried,
                       diagnostics=solution.get("diagnostics"))
            with (self.env.args.output_dir/"curobo_planner_calls.jsonl").open("a") as stream:
                stream.write(json.dumps(row)+"\n")
            if solution.get("status") != "Success":
                raise RuntimeError(f"{phase}: cuRobo joint planning failed for the IK goal")
            path = np.asarray(solution["position"],dtype=float)
            if (path.ndim != 2 or path.shape[1] != 6 or not len(path)
                    or not np.isfinite(path).all() or np.max(np.abs(path[0]-current)) > .03
                    or np.max(np.abs(path[-1]-goal)) > .03):
                raise RuntimeError(f"{phase}: invalid native cuRobo joint trajectory or endpoints")
            with (self.env.args.output_dir/"curobo_nominal_paths.jsonl").open("a") as stream:
                stream.write(json.dumps({"arm":index,"phase":phase,"positions_rad":path.tolist(),
                    "carried_object":carried,"plan_type":row["plan_type"]})+"\n")
            return path

    class Episode(NativeRecording):
        def __init__(self, env, config, visuals):
            self.args = argparse.Namespace(output_dir=args.output)
            self.result, self.repo, self.native_env = result, REPO, env
            self.stage = env.scene_manager.stage
            self.manager = env.robot_manager
            self.configs = OmegaConf.to_container(config.robot.robots, resolve=True)
            self.robots = [NativeJointView(key) for key in self.manager.robot_key]
            self.pending_controls = {}
            self.step_count = self.frame_count = 0
            self.stream = self.recorder = self.depth_writer = self.video_index = None
            self.physics_dt = float(config.sim.dt)
            self.flexible = getattr(env, "flexible_cloth", None)
            if self.flexible:
                cloth = self.flexible
                self.points = cloth.world_positions()
                self.initial_points = self.points.copy()
                self.previous_points = None
                from cloth_stability import ClothStability
                self.cloth_stability = ClothStability(
                    cloth.rest_points, cloth.triangles, self.physics_dt, TABLE_Z)
                violations = self.cloth_stability.measure(0, self.initial_points)
                if violations and not args.diagnose_cloth:
                    result["cloth_stability"] = self.cloth_stability.report()
                    raise RuntimeError(f"Unstable cloth after settling: {violations}")
                self.contact_bins = None
                self.parked_bounds = None
                self.max_deformation = 0.
                self.max_lift = 0.
                self.max_pin_lift = 0.
                self.min_table_z = float(self.points[:,2].min())
                self.particle_history = []
                distractors = result.get("hard_scene", {}).get("distractors", [])
                self.clutter_bounds = np.asarray([item["actual_bounds_world_m"] for item in distractors])
                self.clutter_ids = [item["asset"]["id"] for item in distractors]
            else:
                objects = env.scene_manager.get_objects(env_ids=[0], object_type="rigid")
                cloth, = objects.values()
            self.native_objects = {"cloth": cloth}
            self.path = cloth.prim_path
            self.arms = [NativeX5Arm(self, i) for i in range(2)]
            if self.flexible:
                result["articulation_joint_limits_rad"] = {}
                result["planning_joint_limits_rad"] = {}
                for arm in self.arms:
                    actual = numpy_value(arm.robot.key.data.joint_pos_limits[0])[arm.arm]
                    urdf = np.asarray(arm.kine.bounds)
                    limits = np.column_stack((np.maximum(actual[:,0],urdf[:,0]),
                                              np.minimum(actual[:,1],urdf[:,1])))
                    result["articulation_joint_limits_rad"][str(arm.index)] = actual.tolist()
                    limits[3,0] = max(limits[3,0],JOINT4_WIPE_MIN_RAD)
                    if not np.isfinite(limits).all() or np.any(limits[:,0] >= limits[:,1]):
                        raise RuntimeError("Invalid native articulation joint position limits")
                    arm.kine.bounds = limits.tolist()
                    result["planning_joint_limits_rad"][str(arm.index)] = limits.tolist()
                print(f"X5 planning joint limits: {result['planning_joint_limits_rad']}",flush=True)
            self.table_path = visuals["table_path"]
            self.mark = MarkCoverage(self.stage, layout["_icl024"]["mark_polygons_world_m"], TABLE_Z)
            scale = np.asarray(layout["Rigid"][CLOTH_CATEGORY][0]["scale"])
            self.grasp_arm = None
            self.grasp_count = 0
            self.wipe_arms = set()
            if not self.flexible:
                cloth_material = PhysxSchema.PhysxMaterialAPI(self.stage.GetPrimAtPath(cloth.physics_material_path))
                if float(cloth_material.GetCompliantContactStiffnessAttr().Get()) != 2400.:
                    raise RuntimeError("Compliant cloth material did not initialize")
            self.half_size = np.asarray([.199,.159])*scale[:2]/2
            self.gripper = load_x5_gripper(asset_root(REPO) / "Robots/x5/X5A.urdf")
            self.wipe = self.held = False
            self.force = self.peak_force = 0.
            self.samples_in_contact = 0
            self.high_force_steps = 0
            self.previous_wipe_xy = None
            self.commands = None
            self.contacts = None if self.flexible else ClothContacts(
                self.stage,self.path,self.table_path,self.arms,self.physics_dt,args.output)
            self.backend = None
            result.update(physics_dt_s=self.physics_dt, scene=visuals,
                          force_guard={"peak_limit_n":35., "sustained_limit_n":20., "sustained_steps":3},
                          initial_mark_cells=self.mark.remaining(),
                          cloth_model="original static folded cloth mesh with the validated compliant contact proxy",
                          cloth_mesh_updates=0,
                          edition=EDITION,cloth_contact_stiffness_n_per_m=2400.,
                          cloth_contact_damping_n_s_per_m=8.)

            if self.flexible:
                for k in ("force_guard","cloth_contact_stiffness_n_per_m","cloth_contact_damping_n_s_per_m","cloth_mesh_updates"):
                    result.pop(k,None)
                result.update(cloth_model="ICL040 four-layer particle cloth", cloth_grasp="local contact-gated patch",
                              cloth_particle_count=len(self.points), cloth_contact_basis="moving particles in table support band")

        def cloth_pose(self):
            if self.flexible:
                reference = self.flexible.rest_points
                center = self.points.mean(axis=0)
                cov = (reference-reference.mean(axis=0)).T @ (self.points-center)
                a, _, b = np.linalg.svd(cov)
                a[:, -1] *= np.linalg.det(a @ b)
                return center, (a @ b).T
            p, q = self.native_objects["cloth"].get_world_pose()
            return numpy_value(p).reshape(3), Rotation.from_quat(np.roll(numpy_value(q).reshape(4),-1)).as_matrix()

        def state(self, label):
            p, r = self.cloth_pose()
            return {"position_m":p.tolist(), "quaternion_wxyz":quaternion(r)}

        def open_recording(self):
            super().open_recording()
            self.depth_writer.close()
            self.depth_writer = DepthParquetWriter(args.output/"depth.parquet",
                                                   buffer_frames_per_camera=8, compression_level=5)
            self.commands = (args.output/"commands.jsonl").open("w")
            if not args.no_video:
                from shared_runtime import tiled_video_capture
                recorder_type = tiled_video_capture.RGBVideoRecorder

                class BoundedVideoRecorder(recorder_type):
                    def __init__(self, *a, **kw):
                        super().__init__(*a, **kw)
                        from video_spool import DirectVideoWriter, VideoSpool
                        writer = DirectVideoWriter if PROFILE == "hard" or args.flexible_cloth else VideoSpool
                        self._imageio = SimpleNamespace(get_writer=writer)

                initial_step = self.native_env.sim_step
                self.native_env.sim_step = lambda *a, **k: None
                try:
                    with patch.object(tiled_video_capture,"RGBVideoRecorder",BoundedVideoRecorder):
                        self.setup_video()
                finally:
                    self.native_env.sim_step = initial_step

        def close_recording(self):
            if args.no_video or self.recorder is None:
                return super().close_recording()
            from shared_runtime.five_camera_dataset import export_trajectories

            errors = []
            for name in ("stream","video_index","depth_writer","recorder"):
                item = getattr(self,name,None)
                if item is None:
                    continue
                try:
                    item.close()
                except Exception as exc:
                    errors.append(f"{name}: {exc}")
            if self.stream is not None:
                self.result["trajectory_export"] = export_trajectories(args.output)
            if errors:
                raise RuntimeError("; ".join(errors))
            self.result["capture_pending_encoding"] = True

        def step(self):
            control = copy.deepcopy(self.pending_controls)
            if self.flexible and self.held:
                arm = self.arms[self.grasp_arm]
                p, r = arm.pose()
                self.flexible.move_contact_patch(p + r[:,0]*.149,quaternion(r),self.physics_dt)
            if self.contacts:
                self.contacts.begin_step(self.step_count+1)
            self.native_env.step([MetaControl(control)])
            self.native_env.sim_step(render=False)
            self.step_count += 1
            if self.flexible:
                self.update_flexible()
            elif self.wipe:
                self.force = self.contacts.table_force()
                self.peak_force = max(self.peak_force, self.force)
                self.high_force_steps = self.high_force_steps+1 if self.force > 20. else 0
                if self.force > 35. or self.high_force_steps >= 3:
                    raise RuntimeError(f"Excessive cloth/table force: {self.force:.2f} N"
                                       f" for {self.high_force_steps} consecutive samples above 20 N")
                p,r = self.cloth_pose()
                moving = (self.previous_wipe_xy is not None
                          and np.linalg.norm(p[:2]-self.previous_wipe_xy) >= .00002)
                if moving and self.force >= .06:
                    self.mark.update(p,r,self.half_size,self.force)
                    self.samples_in_contact += 1
                    self.wipe_arms.add(self.grasp_arm)
                self.previous_wipe_xy = p[:2].copy()
            else:
                self.previous_wipe_xy = None
                self.high_force_steps = 0
            self.commands.write(json.dumps({"control":control,"wipe":self.wipe,
                "phase":[arm.phase for arm in self.arms]})+"\n")
            if self.contacts and self.held and self.contacts.inactive_force(self.grasp_arm) > .1:
                raise RuntimeError("Cloth collided with the parked arm")
            self.capture_after_step()

        def update_flexible(self):
            from scipy.spatial import cKDTree
            self.previous_points,self.points = self.points,self.flexible.world_positions()
            self.particle_history.append(self.points.copy())
            violations = self.cloth_stability.measure(self.step_count, self.points, self.previous_points)
            if violations and not args.diagnose_cloth:
                raise RuntimeError(f"Unstable cloth at physics step {self.step_count}: {violations}")
            if self.held and self.parked_bounds is not None:
                low,high,names = self.parked_bounds
                hit = particle_box_hit(self.points,low,high)
                if hit is not None:
                    raise RuntimeError(f"Cloth intersects parked arm {names[hit]} at step {self.step_count}")
            if len(self.clutter_bounds):
                lows, highs = self.clutter_bounds[:,0], self.clutter_bounds[:,1]
                nearby = np.flatnonzero(np.all((self.points.max(axis=0)>lows) &
                                               (self.points.min(axis=0)<highs), axis=1))
                for i in nearby:
                    # Require observable penetration into the measured world
                    # bounds. Avoid rejecting boundary contact or roundoff.
                    inside = np.all((self.points > lows[i]+.003) &
                                    (self.points < highs[i]-.003), axis=1)
                    if np.count_nonzero(inside) >= 3:
                        height_band = self.points[(self.points[:,2]>=lows[i,2]-.010) &
                                                  (self.points[:,2]<=highs[i,2]+.010), :2]
                        result["cloth_clutter_failure"] = {
                            "asset_id":self.clutter_ids[i], "physics_step":self.step_count,
                            "inside_particles":int(np.count_nonzero(inside)),
                            "cloth_bounds_xy_m":np.r_[height_band.min(0)-.012,
                                                        height_band.max(0)+.012].tolist(),
                        }
                        raise RuntimeError(f"Cloth intersects Hard object bounds: {self.clutter_ids[i]} "
                                           f"at step {self.step_count}")
            self.min_table_z = min(self.min_table_z,float(self.points[:,2].min()))
            if self.held:
                self.max_lift = max(self.max_lift,float(np.percentile(self.points[:,2],10)-TABLE_Z))
                self.max_pin_lift = max(self.max_pin_lift,float(np.percentile(
                    self.points[self.flexible.pin_indices,2]-self.flexible.pin_initial_points[:,2],10)))
            if self.step_count % 10 == 0:
                p,r=self.cloth_pose()
                q=self.flexible.rest_points-self.flexible.rest_points.mean(0)
                rms=np.sqrt(np.mean(np.sum((self.points-p-q@r.T)**2,axis=1)))
                self.max_deformation=max(self.max_deformation,float(rms))
            if not (self.wipe and self.held):
                return
            contact = (np.abs(self.points[:,2]-TABLE_Z)<=.006) & (
                        np.linalg.norm(self.points[:,:2]-self.previous_points[:,:2],axis=1)>=.00002)
            if not np.any(contact):
                return
            self.samples_in_contact += 1
            self.wipe_arms.add(self.grasp_arm)
            active=np.flatnonzero(self.mark.active)
            distances,_=cKDTree(self.points[contact,:2]).query(self.mark.points[active])
            erased=active[distances<=.005]
            if len(erased):
                self.mark.active[erased]=False
                self.mark.sync()

        def wait(self, duration):
            for _ in range(round(duration/self.physics_dt)):
                self.step()

        def check_suspended(self, phase, hand, rotation, goal):
            pins = self.flexible.pin_indices
            predicted = carried_particles(self.points,pins,hand,rotation,goal)
            if predicted[pins,2].min() < TABLE_Z+.001:
                raise WipePlanError(f"{phase}: grasp patch path intersects the table")
            # A loose hem rests on the table as the hand descends.
            # Only the forecast is projected. Physics remains unconstrained.
            predicted[:,2] = np.maximum(predicted[:,2],TABLE_Z)
            lower,upper,_ = self.parked_bounds
            if particle_box_hit(predicted,lower,upper,.003) is not None:
                raise WipePlanError(f"{phase}: suspended cloth path intersects the parked arm")
            if len(self.clutter_bounds):
                hit = particle_box_hit(predicted,self.clutter_bounds[:,0],self.clutter_bounds[:,1])
                if hit is not None:
                    raise WipePlanError(f"{phase}: suspended cloth path intersects {self.clutter_ids[hit]}")

        def plan(self, arm, p, r, phase, carried=None, current=None):
            q = arm.robot.get_joint_positions()[arm.arm] if current is None else current
            transit = self.held and phase in {"wipe_hover","wipe_transition","place_hover"}
            try:
                if transit and self.flexible:
                    hand,rotation = arm.pose()
                    goal = np.eye(4)
                    goal[:3,3],goal[:3,:3] = p,r
                    # Skip blocked landings before expensive local IK subdivision.
                    self.check_suspended(phase,hand,rotation,goal)
                path = self.backend.plan_pose(arm.index,q,p,r,phase,carried)
                if transit:
                    indices = np.linspace(0,len(path)-1,min(len(path),45),dtype=int)
                    if self.flexible:
                        for index in indices:
                            self.check_suspended(phase,hand,rotation,arm.kine.fk(path[index]))
                        return path
                    local_p,local_r = self.held_transform
                    obstacles = [item for item in result["native_collision_proxies"][str(arm.index)].values()
                                 if item["object"].startswith("other_arm/")]
                    lower = np.stack([item["world_low_m"] for item in obstacles])
                    upper = np.stack([item["world_high_m"] for item in obstacles])
                    obstacle_centers = (lower+upper)/2
                    obstacle_half = (upper-lower)/2
                    pad_half = np.r_[self.half_size,.0035]
                    for index in indices:
                        transform = arm.kine.fk(path[index])
                        body = transform[:3,:3]@local_r
                        center = transform[:3,3]+transform[:3,:3]@local_p+body[:,2]*pad_half[2]
                        half_world = np.abs(body)@pad_half
                        if center[2]-half_world[2] < TABLE_Z+.001:
                            raise WipePlanError(f"{phase}: carried cloth path intersects the table")
                        delta = obstacle_centers-center
                        possible = np.all(np.abs(delta) < obstacle_half+half_world,axis=1)
                        if np.any(possible) and np.any(np.all(
                                np.abs(delta[possible]@body) < obstacle_half[possible]@np.abs(body)+pad_half,
                                axis=1)):
                            raise WipePlanError(f"{phase}: carried cloth path intersects the parked arm")
                return path
            except RuntimeError as error:
                raise WipePlanError(str(error)) from error

        def move(self, arm, p, r, phase, seconds=.36, carried=None, *, stop_force=None, path=None):
            arm.phase = phase
            print(f"{phase}: arm={arm.index}, goal={np.round(p,4)}", flush=True)
            if path is None:
                path = self.plan(arm,p,r,phase,carried)
            path = np.asarray(path, dtype=float)
            current = arm.robot.get_joint_positions()[arm.arm]
            try:
                span, travel, limit = self.backend.check_path(arm.index,path,current,phase)
            except RuntimeError as error:
                raise WipePlanError(str(error)) from error
            grip = float(arm.robot.get_joint_positions()[arm.grip[0]])
            indices = np.linspace(0,len(path)-1,min(len(path),31),dtype=int)
            try:
                for joints in path[indices]:
                    transform = arm.kine.fk(joints)
                    self.gripper.check_pose(transform[:3,3], transform[:3,:3], grip, [],
                                            table_z=TABLE_Z, clearance_m=.0002)
            except RuntimeError as error:
                raise WipePlanError(f"{phase}: {error}") from error
            timed = retime_path(path,seconds,self.physics_dt,carrying=bool(carried),
                                contact=self.wipe,velocity_limit=3.4 if self.wipe else 4.8,
                                acceleration_limit=100. if self.wipe else 140.)
            start = self.step_count
            check = dict(phase=phase, arm=arm.index, first_step=start,
                         max_joint_span_rad=float(max(span)), max_joint_travel_rad=float(max(travel)),
                         limit_rad=limit)
            result.setdefault("motion_path_checks", []).append(check)
            try:
                for target in timed:
                    arm.command(target,grip)
                    self.step()
                    if stop_force is not None and self.force >= stop_force:
                        return True
                for _ in range(18):
                    if np.max(np.abs(arm.robot.get_joint_positions()[arm.arm]-timed[-1])) <= .027:
                        break
                    self.step()
                    if stop_force is not None and self.force >= stop_force:
                        return True
            finally:
                check["last_step"] = self.step_count
            duration = (self.step_count-start)*self.physics_dt
            actual, orientation = arm.pose()
            position_error = float(np.linalg.norm(actual-p))
            angle_error = float(Rotation.from_matrix(r@orientation.T).magnitude())
            result.setdefault("moves",[]).append({"phase":phase,"error_m":position_error,
                                                   "error_rad":angle_error,"duration_s":duration})
            position_limit,angle_limit = ((.015,.14) if phase=="wipe_hover"
                                          else (.012,.18) if phase=="wipe_sweep"
                                          else (.012,.10))
            if position_error > position_limit or angle_error > angle_limit:
                message = f"{phase} motor tracking error: {position_error:.4f} m, {angle_error:.3f} rad"
                if phase.startswith("wipe_"):
                    raise WipePlanError(message)
                raise RuntimeError(message)

        def attach(self, arm, local_p, local_r, *, replaying=False):
            if self.grasp_count:
                raise RuntimeError("Single-gripper edition permits one grasp per episode")
            self.grip = float(arm.robot.get_joint_positions()[arm.grip[0]])
            if self.flexible:
                p,r=arm.pose()
                self.held_transform=(local_p.copy(),local_r.copy())
                grip=arm.robot.get_joint_positions()[arm.grip]
                pinch=p+r[:,0]*.149
                if self.gripper.opening(grip) > .034:
                    raise RuntimeError(f"Flexible cloth grasp requires closed fingers: {grip}")
                count=self.flexible.pin_contact_patch(pinch,quaternion(r),balanced_layers=False)
                result["cloth_grasp_patch"]={"count":count,"layers":self.flexible.pin_layer_counts,
                                            "finger_gap_m":self.gripper.opening(grip)}
                self.grasp_count += 1
                self.grasp_arm=arm.index
                parked = [v for v in result["native_collision_proxies"][str(arm.index)].values()
                          if v["object"].startswith("other_arm/")]
                self.parked_bounds = (np.stack([v["world_low_m"] for v in parked]),
                                      np.stack([v["world_high_m"] for v in parked]),
                                      [v["object"] for v in parked])
                result["parked_arm_guard"] = "held_particles_vs_parked_link_bounds"
                self.held=True
                arm.target="cloth"
                if not replaying:
                    self.commands.write(json.dumps({"attach":arm.index,"relative_p":local_p.tolist(),
                                                    "relative_r":local_r.tolist()})+"\n")
                print("Pinned cloth patch",result["cloth_grasp_patch"],flush=True)
                return
            self.grasp_count += 1
            self.grasp_arm = arm.index
            self.held_transform = (local_p.copy(),local_r.copy())
            joint = UsdPhysics.FixedJoint.Define(self.stage, "/World/ICL024/ClothGrasp")
            joint.CreateJointEnabledAttr(False)
            joint.CreateExcludeFromArticulationAttr(True)
            joint.CreateBody0Rel().SetTargets([Sdf.Path(arm.root_path+"/link6")])
            joint.CreateBody1Rel().SetTargets([Sdf.Path(self.path)])
            joint.CreateLocalPos0Attr(Gf.Vec3f(*local_p))
            w,x,y,z = quaternion(local_r)
            joint.CreateLocalRot0Attr(Gf.Quatf(w,Gf.Vec3f(x,y,z)))
            joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
            joint.CreateLocalRot1Attr(Gf.Quatf(1.,Gf.Vec3f(0.)))
            joint.GetJointEnabledAttr().Set(True)
            self.held = True
            arm.target = "cloth"
            if not replaying:
                self.commands.write(json.dumps({"attach":arm.index,"relative_p":local_p.tolist(),
                                                "relative_r":local_r.tolist()})+"\n")

        def pinch(self, arm):
            arm.phase = "pinch"
            q = arm.robot.get_joint_positions()[arm.arm]
            consecutive = 0
            for grip in np.r_[np.linspace(self.grip,0.,round(.33/self.physics_dt)),
                               np.zeros(round(.11/self.physics_dt))]:
                arm.command(q,float(grip))
                self.step()
                if self.flexible:
                    from flexible_cloth import select_contact_indices
                    p, r = arm.pose()
                    gap = self.gripper.opening(arm.robot.get_joint_positions()[arm.grip])
                    nearby, _ = select_contact_indices(self.points, p+r[:,0]*.149,
                                                       self.flexible.rest_points)
                    contact = gap <= .026 and len(nearby) >= 12
                    evidence = {"finger_gap_m":gap,"nearby_particles":len(nearby)}
                else:
                    forces = self.contacts.finger_forces(arm.index)
                    contact = min(forces) >= .025
                    evidence = {"force_n":forces}
                consecutive = consecutive+1 if contact else 0
                if consecutive >= 6:
                    self.grip = float(grip)
                    result["grasp"] = {"arm":arm.index,**evidence,"stable_steps":consecutive,
                                       "grip_m":self.grip}
                    return True
            q = arm.robot.get_joint_positions()[arm.arm]
            arm.command(q,.044)
            self.wait(.085)
            result.setdefault("pinch_misses",[]).append(evidence)
            return False

        def gripper_orientation(self, cloth_rotation, flip=False):
            y = cloth_rotation[:2,1].copy()
            y /= np.linalg.norm(y)
            closing_axis = np.r_[y,0.] * (-1. if flip else 1.)
            approach_axis = np.array([0.,0.,-1.])
            return np.column_stack((approach_axis,closing_axis,np.cross(approach_axis,closing_axis)))

        def grasp(self, arm, flip=False):
            self.grip = .044
            p,r = self.cloth_pose()
            pinch_point = np.r_[p[:2],TABLE_Z+.025]
            ridge = r[:2,0]
            inward = arm.kine.base[:2,3]-p[:2]
            cloth_distance = np.linalg.norm(inward)
            if cloth_distance > .545:
                waypoint = np.array([arm.kine.base[0,3]*.62,-.205,TABLE_Z+.236])
                for invert in (flip,not flip):
                    try:
                        self.move(arm,waypoint,self.gripper_orientation(r,invert),"grasp_staging",.35)
                        break
                    except WipePlanError:
                        continue
            ridge_limit = min(.084,.157/.199*self.half_size[0]-.007)
            grip_shift = ridge*np.clip(np.dot(ridge,inward),-ridge_limit,ridge_limit)
            targets = [self.mark.points[s].mean(axis=0) for s in self.mark.slices]
            longest_reach = max(np.linalg.norm(xy-arm.kine.base[:2,3]) for xy in targets)
            offsets = (np.zeros(2),grip_shift*.60,grip_shift)
            if cloth_distance < .225:
                near_end = ridge*.060*(1. if np.dot(ridge,inward) >= 0. else -1.)
                offsets = (-near_end,-near_end*.60,np.zeros(2),grip_shift*.60)
            elif longest_reach-max(self.half_size)*.65 > .44:
                if np.linalg.norm(grip_shift) < .033:
                    sign = 1. if np.dot(ridge,inward) >= 0. else -1.
                    grip_shift = ridge*.057*sign
                offsets = (grip_shift,grip_shift*.60,np.zeros(2))
            if self.flexible and .225 <= cloth_distance < .495:
                # The free end of an edge grasp hangs vertically after unfolding.
                # A central pinch keeps the supported patch closer to the fingers.
                offsets = (np.zeros(2), grip_shift*.55, grip_shift)
            options = [(offset,height,invert,0.,None) for offset in offsets
                       for height in (.055,.036,.023) for invert in (flip,not flip)]
            tilts = (-15.,15.,-22.,22.)
            if cloth_distance > .49:
                options.extend((grip_shift,.036,invert,tilt,yaw)
                               for tilt,yaw in ((25.,0.),(35.,0.),(43.,0.),
                                                (35.,-30.),(35.,30.),(42.,-24.),(42.,24.))
                               for invert in (flip,not flip))
                tilts += (-30.,30.,-40.,40.)
            elif .001 < cloth_distance < .225:
                options.extend((offsets[0],.036,invert,tilt,0.) for tilt in (-18.,-28.)
                               for invert in (flip,not flip))
            options.extend((grip_shift,.036,invert,tilt,None) for tilt in tilts
                           for invert in (flip,not flip))
            if args.grasp_style=="oblique" and cloth_distance > .001:
                options = ([(offset,.036,invert,tilt,yaw) for offset in offsets[:2]
                            for tilt,yaw in ((23.,0.),(30.,0.),(27.,-25.),(27.,25.))
                            for invert in (flip,not flip)] + options)
            candidates = [(*option,rise) for option in options
                          for rise in ((.007,.012,0.) if option[4] is not None else (0.,))]
            for index,(offset,height,invert,tilt,radial_yaw,rise) in enumerate(candidates):
                vertical = self.gripper_orientation(r,invert)
                if radial_yaw is None:
                    axis = vertical[:,1]
                else:
                    approach_xy = Rotation.from_euler("z",radial_yaw,degrees=True).apply(
                        np.r_[-inward/cloth_distance,0.])
                    axis = np.cross(vertical[:,0],approach_xy)
                orientation_offset = Rotation.from_rotvec(axis*np.deg2rad(tilt)).as_matrix()
                rot = orientation_offset @ vertical
                tool_axis = rot[:,0]
                grasp_point = pinch_point+np.r_[offset,rise]-.149*tool_axis
                try:
                    approach = grasp_point-height*tool_axis
                    phase = "grasp_approach_close" if radial_yaw is not None else "grasp_approach"
                    route = self.plan(arm,approach,rot,phase)
                    descend = self.plan(arm,grasp_point,rot,"grasp_descend",current=route[-1])
                    self.move(arm,approach,rot,phase,path=route)
                    current = arm.robot.get_joint_positions()[arm.arm]
                    self.move(arm,grasp_point,rot,"grasp_descend",.32,
                              path=descend if np.max(np.abs(current-descend[0])) <= .003 else None)
                    settled_p,settled_r = self.cloth_pose()
                    if (np.linalg.norm(settled_p[:2]-p[:2]) > .018
                            or Rotation.from_matrix(settled_r@r.T).magnitude() > .24):
                        raise RuntimeError("Grasp approach displaced the cloth before closing")
                    if not self.pinch(arm):
                        raise WipePlanError("No bilateral measured cloth grasp at the candidate position")
                    result.setdefault("grasp_choices",[]).append({
                        "arm":arm.index,"tilt_deg":tilt,"radial_yaw_deg":radial_yaw,
                        "fingertip_offset_m":offset.tolist(),"pinch_rise_m":rise})
                    break
                except WipePlanError as error:
                    result.setdefault("grasp_attempt_errors",[]).append(str(error).split(";")[0])
                    if index == len(candidates)-1:
                        raise ApproachNotReachable(str(error)) from error
            hand_p,hand_r = arm.pose()
            cloth_p,cloth_r = self.cloth_pose()
            local_p = hand_r.T@(cloth_p-hand_p)
            local_r = hand_r.T@cloth_r
            self.attach(arm,local_p,local_r)
            toward = arm.kine.base[:2,3]-hand_p[:2]
            toward *= .030/max(.030,np.linalg.norm(toward))
            lift_options = (np.array([0.,0.,.065]),np.array([0.,0.,.046]),np.r_[toward,.051])
            for index,delta in enumerate(lift_options):
                try:
                    self.move(arm,hand_p+delta,rot,"cloth_lift",.48 if self.flexible else .34,"cloth")
                    break
                except WipePlanError:
                    if index == len(lift_options)-1:
                        raise
            if (self.max_pin_lift < .020 if self.flexible else self.cloth_pose()[0][2] < TABLE_Z+.035):
                raise RuntimeError("Cloth did not physically lift")
            return rot,local_p,local_r

        def put_down(self, arm, point, rot, local_p):
            if self.flexible:
                center, bottom = particle_support_geometry(self.points)
                hand_position, hand_rotation = arm.pose()
                local_p = hand_rotation.T @ (center-hand_position)
                bottom_offset = max(0.,float(center[2]-bottom))
            else:
                bottom_offset = 0.
            options = ((.080,0.),(.060,0.),(.045,0.),(.033,25.),(.033,-25.),(.028,55.))
            if self.flexible:
                options += ((.055,-45.),(.055,45.),(.045,-65.),(.045,65.),(.060,90.),(.060,-90.))
            candidates = [(point, height, yaw, rot) for height,yaw in options]
            if self.flexible:
                # Keep the recorded return region. A folded cloth may hang
                # to either side of its wrist, so adjacent landing points
                # can clear joint4 and the parked arm with the same grasp.
                hand_position, hand_rotation = arm.pose()
                deltas = ((0.,.034), (0.,-.034), (.034,0.), (-.034,0.))
                for delta in deltas:
                    nearby = point + delta
                    candidates.extend((nearby,height,yaw,orientation)
                                      for height,yaw,orientation in
                                      ((.062,0.,hand_rotation),(.062,0.,rot),
                                       (.048,35.,rot),(.048,-35.,rot)))
                # When the free layers sag, a rotated rigid offset can put
                # the wrist outside the workspace. Try returning with the
                # measured drop below the pinch and a neutral wrist tilt.
                rigid_count = len(candidates)
                for delta in ((0.,0.),(0.,-.034),(.034,0.),(-.034,0.)):
                    landing = point + delta
                    inward = arm.kine.base[:2,3]-landing
                    inward /= max(1e-6,np.linalg.norm(inward))
                    for tilt in (18.,32.):
                        for roll in (0.,-42.,42.,-85.,85.):
                            rotated = radial_wipe_pose(hand_rotation,inward,tilt,roll)
                            candidates.append((landing,.045,0.,rotated))
            for index,(landing,height,yaw,orientation) in enumerate(candidates):
                placement = Rotation.from_euler("z",yaw,degrees=True).as_matrix() @ orientation
                correction = placement @ local_p
                if self.flexible and index >= rigid_count:
                    tip = hand_position+.149*hand_rotation[:,0]
                    lateral = center[:2]-tip[:2]
                    lateral *= min(1.,.04/max(1e-6,np.linalg.norm(lateral)))
                    correction = .149*placement[:,0]+np.r_[lateral,center[2]-tip[2]]
                above = np.r_[landing,TABLE_Z+height+bottom_offset] - correction
                support = np.r_[landing,TABLE_Z+bottom_offset+.001]-correction
                try:
                    route = self.plan(arm,above,placement,"place_hover","cloth")
                    if self.flexible and np.max(np.abs(
                            route[-1]-self.start_joints[arm.index])) > PHASE_SPAN_LIMIT["return"]-.035:
                        raise WipePlanError("place_hover: placement orientation leaves too far a return")
                    self.plan(arm,support,placement,"place_descend","cloth",current=route[-1])
                    self.move(arm,above,placement,"place_hover",.38,"cloth",path=route)
                    if self.flexible:
                        result["cloth_return_target_xy_m"] = np.asarray(landing).tolist()
                    break
                except WipePlanError:
                    if index == len(candidates)-1:
                        raise
                    if self.flexible:
                        center, bottom = particle_support_geometry(self.points)
                        hand_position, hand_rotation = arm.pose()
                        local_p = hand_rotation.T @ (center-hand_position)
                        bottom_offset = max(0.,float(center[2]-bottom))
            self.move(arm,support,placement,"place_descend",.34,"cloth")
            if self.flexible:
                for _ in range(3):
                    _, bottom = particle_support_geometry(self.points)
                    if bottom <= TABLE_Z+.008:
                        break
                    support = support.copy()
                    support[2] -= min(bottom-TABLE_Z-.003,.012)
                    self.move(arm,support,placement,"place_descend",.24,"cloth")
            bottom_z = float(self.points[:,2].min()) if self.flexible else self.cloth_pose()[0][2]
            if bottom_z < TABLE_Z-.005 or bottom_z > TABLE_Z+.030:
                raise RuntimeError("Refusing to release an unsupported cloth")
            self.detach(arm)
            arm.phase = "release"
            q = arm.robot.get_joint_positions()[arm.arm]
            for grip in np.linspace(self.grip,.044,round(.105/self.physics_dt)):
                arm.command(q,float(grip))
                self.step()
            self.grip = .044
            self.move(arm,above,placement,"place_retreat",.29)
            path = self.plan_return(arm,above,placement)
            timed = retime_path(path,.44,self.physics_dt,velocity_limit=4.9,acceleration_limit=150.)
            for target in timed:
                arm.command(target,.044)
                self.step()
            self.wait(.10)
            result["motion_path_checks"][-1]["last_step"] = self.step_count
            error = float(np.max(np.abs(arm.robot.get_joint_positions()[arm.arm]-self.start_joints[arm.index])))
            if error > .075:
                raise RuntimeError(f"Parking joint error {error:.3f} rad")

        def plan_return(self, arm, above, orientation):
            arm.phase = "return"
            goal = self.start_joints[arm.index]
            initial = arm.robot.get_joint_positions()[arm.arm].copy()
            first_step = self.step_count
            def checked_return_path(start, prefix=None):
                path = self.backend.plan_joints(arm.index,start,goal,"return")
                tested = path if prefix is None else np.vstack([prefix,path])
                span, travel, limit = self.backend.check_path(arm.index,tested,initial,"return")
                result.setdefault("motion_path_checks", []).append(dict(
                    phase="return", arm=arm.index, first_step=first_step,
                    max_joint_span_rad=float(max(span)), max_joint_travel_rad=float(max(travel)),
                    limit_rad=limit))
                return path
            try:
                return checked_return_path(initial)
            except RuntimeError as initial_error:
                current_position,current_rotation = arm.pose()
                goal_transform = arm.kine.fk(goal)
                goal_position,goal_rotation = goal_transform[:3,3],goal_transform[:3,:3]
                for clearance in (0.,.18):
                    try:
                        if clearance:
                            elevated = current_position + np.array([0.,0.,clearance])
                            first = self.backend.local_cartesian_path(
                                arm.index,initial,elevated,current_rotation,"return",None)
                            middle = first[-1]
                            second = self.backend.local_cartesian_path(
                                arm.index,middle,goal_position,goal_rotation,"return",None)
                            route = np.vstack([first,second])
                        else:
                            route = self.backend.local_cartesian_path(
                                arm.index,initial,goal_position,goal_rotation,"return",None)
                        if np.max(np.abs(route[-1]-goal)) > .03:
                            raise RuntimeError("Cartesian return ended on a different joint configuration")
                        span,travel,limit = self.backend.check_path(arm.index,route,initial,"return")
                        with (args.output/"curobo_nominal_paths.jsonl").open("a") as stream:
                            stream.write(json.dumps({"arm":arm.index,"phase":"return",
                                "plan_type":"continuous_cartesian_return",
                                "positions_rad":route.tolist(),"carried_object":None})+"\n")
                        result.setdefault("motion_path_checks", []).append(dict(
                            phase="return",arm=arm.index,first_step=first_step,
                            max_joint_span_rad=float(max(span)),max_joint_travel_rad=float(max(travel)),
                            limit_rad=limit))
                        return route
                    except RuntimeError:
                        continue
                toward_base = arm.kine.base[:2,3]-above[:2]
                toward_base *= .072/max(.072,np.linalg.norm(toward_base))
                alternatives = (np.array([0.,0.,.18]),np.r_[toward_base,.10])
                for delta in alternatives:
                    try:
                        if self.step_count != first_step:
                            raise initial_error
                        waypoint = self.plan(arm,above+delta,orientation,"return_clearance")
                        continuation = self.backend.plan_joints(arm.index,waypoint[-1],goal,"return")
                        self.backend.check_path(arm.index,np.vstack([waypoint,continuation]),initial,"return")
                    except RuntimeError:
                        continue
                    try:
                        self.move(arm,above+delta,orientation,"return_clearance",.30,path=waypoint)
                    except WipePlanError:
                        continue
                    arm.phase = "return"
                    current = arm.robot.get_joint_positions()[arm.arm]
                    try:
                        return checked_return_path(current, waypoint)
                    except RuntimeError:
                        continue
                raise initial_error

        def detach(self, arm, replaying=False):
            if self.flexible:
                self.flexible.release_contact_patch()
                self.held=False
                arm.target=None
                result["cloth_patch_released"]=True
                if not replaying:
                    self.commands.write(json.dumps({"detach":arm.index})+"\n")
                return
            joint = UsdPhysics.FixedJoint.Get(self.stage, "/World/ICL024/ClothGrasp")
            joint.GetJointEnabledAttr().Set(False)
            self.held = False
            arm.target = None
            if not replaying:
                self.commands.write(json.dumps({"detach":arm.index})+"\n")

        def approach_mark(self, arm, center, rotation, local_p, local_rotation, pad_height, staged=False,
                          coverage_pass=0):
            baseward = arm.kine.base[:2,3]-center
            distance = np.linalg.norm(baseward)
            baseward /= max(distance,1e-6)
            near = np.clip(distance-.385,0.,.14)
            heading = np.rad2deg(np.arctan2(baseward[1],baseward[0]))
            held = rotation @ local_rotation
            original = np.rad2deg(np.arctan2(held[1,0],held[0,0]))
            align = (heading-original+90.) % 180.-90.
            def tool_reach(yaw):
                rotated = Rotation.from_euler("z",yaw,degrees=True).as_matrix() @ rotation
                return float(baseward @ (rotated@local_p)[:2])
            if tool_reach(align+180.) < tool_reach(align):
                align += 180.
            options = [(align,.060,near),(align,.045,near),(0.,.040,near),
                       (align,.028,near),(0.,.032,near),(align,.030,max(0.,near-.018)),
                       (align,.023,near+.012),(-35.,.030,near),(35.,.030,near),
                       (align,.021,near+.035),(align+180.,.024,near+.024),
                       (align,.035,0.),(0.,.035,0.)]
            options.extend((align,height,near) for height in (.09,.12,.16,.20,.25,.30))
            if near > .025:
                options.extend((align+yaw,.018,near+.035) for yaw in (-20.,20.,-42.,42.))
            if distance < .33:
                options.extend((align+yaw,.029,shift) for shift in (-.038,-.061)
                               for yaw in (180.,90.,-90.,0.))
            approaches = [(yaw,height,shift,0.) for yaw,height,shift in options]
            if self.flexible:
                if coverage_pass:
                    # A reach-biased landing can leave a remote stain outside
                    # the grounded part of a hanging cloth. Try a centered
                    # target and a different yaw before repeating that approach.
                    yaw_bias = (0.,-23.,23.,-46.,46.,0.)[coverage_pass]
                    approaches[:0] = [(align+yaw_bias,.045,0.,tilt) for tilt in (0.,-14.,14.)]
                approaches.extend((align+yaw,.045,near,tilt) for tilt in (-12.,12.,-22.,22.)
                                  for yaw in (0.,-22.,22.))
            radial = []
            if self.flexible:
                hand, live = arm.pose()
                support, bottom = particle_support_geometry(self.points)
                tip = hand + .149*live[:,0]
                lateral = support[:2] - tip[:2]
                lateral *= min(1., .035/max(1e-6,np.linalg.norm(lateral)))
                drop = float(np.clip(tip[2]-bottom-.014, .047, .135))
                reach_angle = float(np.clip(23.+(distance-.39)*140., 16., 56.))
                for angle in (reach_angle, min(62.,reach_angle+13.),max(8.,reach_angle-15.)):
                    for roll in (0., 38., -38., 80., -80.):
                        radial.append((roll,.039,0.,angle))
                # Keep the free edge toward the stain when the direct landing
                # is blocked by the parked wrist or near full extension.
                for retreat in (.045, .078):
                    for roll in (0., 50., -50., 90., -90.):
                        radial.append((roll,.030,retreat,reach_angle))
                if distance < .385 and not coverage_pass:
                    radial = []
                parked = np.array([-arm.kine.base[0,3],-.265])
                away = center-parked
                separation = np.linalg.norm(away)
                away /= max(1.e-6,separation)
                protected_approaches = []
                if separation < .242:
                    # Keep the hanging side low and land on the open side of
                    # the stain. Let grounded particles approach the far edge.
                    for gap in (.049,.074,.028):
                        for roll in (0.,38.,-38.,80.,-80.):
                            protected_approaches.append((roll,.028,gap,reach_angle))
                    radial[:0] = protected_approaches
            approaches[:0] = radial
            for index,(yaw,height,shift,tilt) in enumerate(approaches):
                rot = Rotation.from_euler("z",yaw,degrees=True).as_matrix() @ rotation
                if tilt:
                    rot = Rotation.from_rotvec(rot[:,1]*np.deg2rad(tilt)).as_matrix() @ rot
                body = (rot @ local_rotation)[:2,:2]
                radial_in_pad = np.abs(baseward@body)
                margin = np.min((self.half_size-.022)/np.maximum(radial_in_pad,1e-6))
                margin = max(0.,margin)
                center_xy = center+np.clip(shift,-margin,margin)*baseward
                correction = rot@local_p
                tangent = np.array([-baseward[1],baseward[0]])
                direction = np.r_[tangent*.021,0.]
                bottom_offset = pad_height - (TABLE_Z - args.preload)
                above = np.r_[center_xy,TABLE_Z+height+bottom_offset]-correction
                touch = np.r_[center_xy,pad_height]-correction
                if index < len(radial):
                    # Only the grasp patch follows the wrist rigidly. Predict the
                    # hanging portion in world space, then refine on actual contact.
                    rot = radial_wipe_pose(live, baseward, tilt, yaw)
                    direction = np.r_[tangent*(.014 if coverage_pass%2==0 else -.014),0.]
                    landing = center-lateral+baseward*shift
                    if index < len(protected_approaches):
                        landing = center + away*shift - lateral*.35
                    touch = np.r_[landing,TABLE_Z+drop]-.149*rot[:,0]
                    above = touch + [0.,0.,height]
                try:
                    route = self.plan(arm,above-direction,rot,"wipe_hover","cloth")
                    touch_route = self.plan(arm,touch-direction,rot,"wipe_touch","cloth",current=route[-1])
                    # The X5 wrist roll is bounded to +/-pi. A locally valid
                    # approach can still leave it on the limit and make the
                    # next stain unreachable. Prefer an equivalent cloth yaw
                    # that keeps both hover and touch endpoints inside this
                    # margin so a sequence of wipes remains reachable.
                    wrist_roll = max(abs(float(route[-1,5])),abs(float(touch_route[-1,5])))
                    if wrist_roll > 2.82:
                        raise WipePlanError(
                            "wipe_hover: wrist roll "
                            f"{wrist_roll:.2f} rad leaves too little margin for the next mark"
                        )
                    duration = .94 if self.flexible and separation < .242 else .65
                    self.move(arm,above-direction,rot,"wipe_hover",duration,"cloth",path=route)
                    if self.flexible:
                        result.setdefault("wipe_landings",[]).append(dict(
                            step=self.step_count, radial=index<len(radial), tilt_deg=float(tilt),
                            offset_m=float(shift), center_xy_m=center.tolist()))
                    return rot,direction,above,touch
                except WipePlanError as reason:
                    if index < len(radial):
                        errors = result.setdefault("radial_approach_rejections", {})
                        key = str(reason).split(";")[0][:100]
                        errors[key] = errors.get(key, 0)+1
                    if index == len(approaches)-1:
                        if staged:
                            raise MarkApproachUnreachable(
                                f"No safe approach to mark center {np.round(center,4).tolist()} after staging"
                            )
                        hand_position,hand_rotation = arm.pose()
                        toward_base = arm.kine.base[:2,3]-hand_position[:2]
                        toward_base *= .065/max(.065,np.linalg.norm(toward_base))
                        waypoints = (hand_position+delta for delta in (
                            np.r_[toward_base,.045], np.r_[toward_base*.7,.075],
                            np.array([0.,0.,.065]), np.array([0.,0.,.11]),
                            np.array([0.,0.,.16])))
                        moved = False
                        for waypoint in waypoints:
                            try:
                                self.move(arm,waypoint,hand_rotation,"wipe_transition",.35,"cloth")
                                moved = True
                                break
                            except WipePlanError:
                                continue
                        if not moved:
                            raise MarkApproachUnreachable(
                                f"No safe approach to mark center {np.round(center,4).tolist()}"
                            )
                        if self.flexible:
                            hand_position,hand_rotation = arm.pose()
                            contact_center,bottom = particle_support_geometry(self.points)
                            local_p = hand_rotation.T @ (contact_center-hand_position)
                            local_rotation = hand_rotation.T @ self.cloth_pose()[1]
                            pad_height += max(0.,float(contact_center[2]-bottom))-bottom_offset
                        return self.approach_mark(arm,center,rotation,local_p,local_rotation,
                                                  pad_height,staged=True,coverage_pass=coverage_pass)

        def follow_contact(self, arm, stain, rot, sweep_direction, fallback):
            """Correct actual cloth contact, never counting unexecuted wipes."""
            region = self.mark.slices[stain]
            steering = result.setdefault("contact_steering", [])
            moved = False
            stalled = 0
            for iteration in range(13):
                if not self.mark.active[region].any():
                    break
                remaining = self.mark.points[region][self.mark.active[region]]
                error, distance = contact_steering(self.points, remaining, TABLE_Z)
                if distance is None:
                    break
                hand,_ = arm.pose()
                step_size = float(np.linalg.norm(error))
                if stalled >= 2:
                    # Break static friction and cross the remaining patch from
                    # another direction when the free edge lags the pinch point.
                    side = sweep_direction[:2]/max(np.linalg.norm(sweep_direction),1.e-6)
                    if iteration%2:
                        side = np.array([-side[1],side[0]])
                    error = .60*error + (.019 if iteration%4<2 else -.019)*side
                elif step_size < .001 or (step_size < .005 and len(remaining) > 8):
                    tangent = sweep_direction[:2] * (.35 if len(remaining) <= 8 else 1.)
                    lateral = remaining.mean(axis=0) - self.points[
                        np.abs(self.points[:,2]-TABLE_Z)<=.006,:2].mean(axis=0)
                    if np.dot(tangent,lateral) < 0:
                        tangent = -tangent
                    error = tangent
                _, bottom = particle_support_geometry(self.points)
                dz = float(np.clip(TABLE_Z+.0025-bottom, -.006, .001))
                if stalled and (hand+.149*rot[:,0])[2] > TABLE_Z+.060:
                    dz = min(dz,-.004)
                step = np.r_[error,dz]
                before = len(remaining)
                completed = False
                for fraction in (1.,.5):
                    try:
                        self.move(arm,hand+fraction*step,rot,"wipe_sweep",.40,"cloth")
                        completed = moved = True
                        break
                    except WipePlanError:
                        # A rejected route leaves the hand where it was. If
                        # tracking failed after issuing targets, rebase it.
                        hand,_ = arm.pose()
                after = int(self.mark.active[region].sum())
                stalled = stalled+1 if after >= before else 0
                steering.append({"mark":stain,"step":self.step_count,"before":before,
                                 "after":after,"median_distance_m":distance,"completed":completed})
                if not completed or stalled >= 6:
                    break
            if not moved:
                for fraction in (1.,.45,0.):
                    try:
                        self.move(arm,fallback+sweep_direction*fraction,rot,"wipe_sweep",.33,"cloth")
                        break
                    except WipePlanError:
                        if fraction == 0.:
                            raise

        def cover_marks(self, arm, grip_transform, indices):
            nominal,local_p,local_rotation = grip_transform
            previous_remaining = None
            for sweep in range(6 if self.flexible else 4):
                remaining = sum(self.mark.active[self.mark.slices[i]].sum() for i in indices)
                if sweep >= 4 and remaining == previous_remaining and remaining > 12:
                    break
                previous_remaining = remaining
                order = [(idx,self.mark.points[s][self.mark.active[s]].mean(axis=0))
                         for idx,s in enumerate(self.mark.slices)
                         if idx in indices and self.mark.active[s].any()]
                current = self.cloth_pose()[0][:2]
                acted = False
                last_unreachable = None
                while order:
                    pos = int(np.argmin([np.linalg.norm(c-current) for idx,c in order]))
                    index,target = order.pop(pos)
                    if not self.mark.active[self.mark.slices[index]].any():
                        continue
                    center = target
                    # Particle cloth can fold and shift its center of mass
                    # relative to the gripper. Re-estimate that transform
                    # before each mark so target placement follows the actual
                    # cloth shape rather than the rigid replay approximation.
                    hand_position,hand_rotation = arm.pose()
                    cloth_center,cloth_rotation = self.cloth_pose()
                    if self.flexible:
                        contact_center, bottom = particle_support_geometry(self.points)
                    else:
                        grounded = self.points[np.abs(self.points[:,2]-TABLE_Z) <= .012]
                        contact_center = (grounded.mean(axis=0) if len(grounded) >= 16
                                          else cloth_center)
                        bottom = TABLE_Z
                    local_p = hand_rotation.T @ (contact_center-hand_position)
                    local_rotation = hand_rotation.T @ cloth_rotation
                    bottom_offset = max(0.,float(contact_center[2]-bottom))
                    pad_height = TABLE_Z - args.preload - min(sweep,1)*.0003 + bottom_offset
                    # Keep the tool orientation stable through the episode.
                    # The live particle SVD can flip its yaw estimate when
                    # the folded cloth changes shape between marks.
                    rotation = nominal
                    try:
                        rot,direction,above,touch = self.approach_mark(
                            arm,center,rotation,local_p,local_rotation,pad_height,coverage_pass=sweep)
                    except MarkApproachUnreachable as error:
                        last_unreachable = error
                        continue
                    acted = True
                    self.wipe = True
                    # The local IK subsegments are deliberately short. Give
                    # contact moves enough time for the native position
                    # controller to track their denser joint-space curve.
                    touched = self.move(arm,touch-direction,rot,"wipe_touch",.68,"cloth",stop_force=3.5)
                    if self.flexible:
                        for _ in range(3):
                            _, measured_bottom = particle_support_geometry(self.points)
                            if measured_bottom <= TABLE_Z+.004:
                                break
                            touch = touch.copy()
                            touch[2] -= min(measured_bottom-TABLE_Z-.001,.009)
                            self.move(arm,touch-direction,rot,"wipe_touch",.24,"cloth")
                    if touched:
                        cloth_z = float(self.cloth_pose()[0][2])
                        touch = touch.copy()
                        touch[2] += np.clip(cloth_z-pad_height-.00010,-.00030,.0015)
                    if self.flexible:
                        self.follow_contact(arm,index,rot,direction,touch)
                        hand,_ = arm.pose()
                        retreat = np.r_[hand[:2],max(hand[2]+.040,above[2])]
                    else:
                        for fraction in (1.,.45,0.):
                            try:
                                self.move(arm,touch+direction*fraction,rot,"wipe_sweep",.33,"cloth")
                                break
                            except WipePlanError:
                                if fraction == 0.:
                                    raise
                        retreat = above+direction*fraction
                    self.wipe = False
                    self.retreat_from_wipe(arm,retreat,rot)
                    current = center
                if all(not self.mark.active[self.mark.slices[i]].any() for i in indices):
                    break
                if not acted and last_unreachable is not None:
                    raise last_unreachable

        def retreat_from_wipe(self, arm, position, orientation):
            baseward = arm.kine.base[:2,3] - position[:2]
            baseward *= .036 / max(.036, np.linalg.norm(baseward))
            options = (position,position+np.r_[baseward,-.005],position+np.r_[baseward*.5,-.016])
            retreat_options = [(goal, orientation) for goal in options]
            if self.flexible:
                current, live_orientation = arm.pose()
                inward = arm.kine.base[:2,3] - current[:2]
                inward /= max(1e-6, np.linalg.norm(inward))
                parked = np.array([-arm.kine.base[0,3],-.265])
                tip = current + .149*live_orientation[:,0]
                away = tip[:2]-parked
                if np.linalg.norm(away) < .245:
                    away /= max(1.e-6,np.linalg.norm(away))
                    retreat_options[:0] = [
                        (current+np.r_[shift*away,lift],live_orientation)
                        for shift,lift in ((.043,.038),(.026,.030),(.022,.021))]
                # A short, rising move can escape the near-extension region
                # when a long vertical lift is unavailable at the current yaw.
                for lift, shift in ((.026,.018),(.020,.032),(.016,.042),(.026,0.)):
                    goal = current + np.r_[shift * inward, lift]
                    retreat_options.append((goal, live_orientation))
                    for yaw in (-12.,12.):
                        rotated = Rotation.from_euler("z",yaw,degrees=True).as_matrix() @ live_orientation
                        retreat_options.append((goal, rotated))
            for index,(goal,rotation) in enumerate(retreat_options):
                try:
                    self.move(arm,goal,rotation,"wipe_lift",.40 if self.flexible else .32,"cloth")
                    if self.flexible and np.linalg.norm(goal-position) > .005:
                        result.setdefault("short_wipe_retreats", []).append({
                            "step": self.step_count, "goal_xyz_m": np.asarray(goal).tolist()})
                    return
                except WipePlanError:
                    if index == len(retreat_options)-1:
                        raise

        def execute(self):
            self.grip = .044
            self.wait(.12)
            cloth_xy = self.cloth_pose()[0][:2]
            self.start_joints = [arm.robot.get_joint_positions()[arm.arm].copy() for arm in self.arms]
            bases = np.stack([arm.kine.base[:2,3] for arm in self.arms])
            marks = np.stack([self.mark.points[s].mean(axis=0) for s in self.mark.slices])
            mark_distances = np.linalg.norm(marks[:,None,:]-bases[None,:,:],axis=-1)
            cloth_distances = np.linalg.norm(bases-cloth_xy,axis=-1)
            score = np.maximum(cloth_distances-.037,mark_distances.max(axis=0)-max(self.half_size)*.76)
            order = [args.arm] if args.arm is not None else np.argsort(score).tolist()
            self.backend = WipeBackend(self)
            for index, side in enumerate(order):
                arm = self.arms[side]
                start = self.step_count
                try:
                    grip_transform = self.grasp(arm,args.flip)
                    break
                except ApproachNotReachable:
                    if index == len(order)-1 or self.step_count != start:
                        raise
            result["mark_arm_assignment"] = {"arm":arm.index,"marks":list(range(len(marks)))}
            self.cover_marks(arm,grip_transform,range(len(marks)))
            if any(self.mark.remaining()):
                raise RuntimeError(f"Selected arm left uncovered marks: {self.mark.remaining()}")
            point = np.array([(-.095 if arm.index==0 else .095),-.19])
            self.put_down(arm,point,*grip_transform[:2])

        def replay(self):
            arm = None
            self.start_joints=[item.robot.get_joint_positions()[item.arm].copy() for item in self.arms]
            self.backend=WipeBackend(self)
            for line in (args.replay/"commands.jsonl").open():
                command = json.loads(line)
                if "attach" in command:
                    arm = self.arms[command["attach"]]
                    self.attach(arm,np.array(command["relative_p"]),
                                np.array(command["relative_r"]),replaying=True)
                    continue
                if "detach" in command:
                    self.detach(self.arms[command["detach"]],replaying=True)
                    continue
                self.wipe = command["wipe"]
                for arm, phase in zip(self.arms,command["phase"]):
                    arm.phase = phase
                    robot = arm.native_robot
                    arm_data = command["control"][self.manager.process_name(robot.arm_name)]
                    grip_data = command["control"][self.manager.process_name(robot.gripper_name)]
                    arm.command(arm_data["position"],grip_data["position"][0])
                self.step()

    cfg = load_official_config(REPO,"sweep_blocks",gpu,human["seed"],capture_depth=not args.no_video)
    if args.flexible_cloth:
        cfg.sim.device=f"cuda:{gpu}"
    cfg.task_env = OmegaConf.create({})
    if args.replay and not args.flexible_cloth:
        for robot in cfg.robot.robots:
            robot.need_planner = False
    settings = carb.settings.get_settings()
    settings.set_bool("/physics/updateToUsd",True)
    settings.set_bool("/physics/disableContactProcessing",False)
    import env.scene_manager.layout_manager as loader
    from env.scene_manager.objects.rigid import RigidObject
    initialize_rigid = RigidObject._setup_physics

    def initialize_compliant_cloth(obj):
        initialize_rigid(obj)
        if obj.instance_config.get("label") == "cloth":
            material = obj.stage.GetPrimAtPath(obj.physics_material_path)
            physics = PhysxSchema.PhysxMaterialAPI.Apply(material)
            physics.CreateCompliantContactStiffnessAttr(2400.)
            physics.CreateCompliantContactDampingAttr(8.)

    original = loader.OBJECTS_PATH
    loader.OBJECTS_PATH = str(ASSETS)
    env = episode = None
    try:
        with robot_contact_reports(), patch.object(RigidObject,"_setup_physics",initialize_compliant_cloth):
            env,cfg,visuals = create_official_scene(REPO,"sweep_blocks",gpu,human["seed"],app,
                {k:v for k,v in layout.items() if k != "_icl024" and (not args.flexible_cloth or k!="Rigid")},native_config=cfg,
                task_factory=WipeTask,capture_depth=not args.no_video)
        from isaacsim.core.api import SimulationContext
        SimulationContext.instance().get_physics_context().set_physx_update_transformations_settings(
            update_to_usd=True)
        settings.set_bool("/physics/disableContactProcessing",False)
        if settings.get("/physics/disableContactProcessing"):
            raise RuntimeError("PhysX contact reporting is disabled")
        print("Native wipe scene initialized", flush=True)
        if PROFILE == "hard" and not args.no_video:
            from hard_wipe_scene import apply_human_hard
            result["hard_scene"] = apply_human_hard(env,args,layout,TABLE_Z)
        episode = Episode(env,cfg,visuals)
        episode.open_recording()
        if args.replay and not args.flexible_cloth:
            episode.replay()
        else:
            episode.execute()
        result.update(remaining_mark_cells=episode.mark.remaining(),peak_force_n=episode.peak_force,
                      contact_steps=episode.samples_in_contact,frames=episode.frame_count,
                      physics_steps=episode.step_count)
        if episode.flexible:
            result.update(cloth_deformation_rms_max_m=episode.max_deformation,
                          cloth_lift_p10_max_m=episode.max_lift,
                          cloth_grasp_patch_lift_max_m=episode.max_pin_lift,
                          cloth_min_particle_z_m=episode.min_table_z)
            if PROFILE == "hard":
                result["cloth_clutter_clearance"] = {
                    "passed": True,
                    "policy": "particles_vs_inset_usd_world_bounds",
                    "distractors": len(episode.clutter_bounds),
                    "physics_steps": episode.step_count,
                }
            if episode.max_pin_lift < .020 or episode.max_deformation < .004 or not result.get("cloth_patch_released"):
                raise RuntimeError("Flexible cloth lift, deformation or release failed")
        result.update(grasp_count=episode.grasp_count,grasp_arm=episode.grasp_arm,
                      wipe_arms=sorted(episode.wipe_arms),duration_s=episode.step_count*episode.physics_dt)
        if episode.grasp_count != 1 or episode.wipe_arms != {episode.grasp_arm} or episode.held:
            raise RuntimeError("Expected one gripper for all wipes and a final release")
        if any(episode.mark.remaining()) or episode.samples_in_contact == 0:
            raise RuntimeError(f"Marks remain after wipe: {episode.mark.remaining()}")
        if args.flexible_cloth and PROFILE == "hard":
            from hard_wipe_scene import validate_hard_manifest
            hard_plan = validate_hard_manifest(args.output, result)
            result["hard_scene_validation"] = {
                "passed": True, "policy": "icl024_hard_manifest_v1",
                "distractor_count": len(hard_plan["distractors"]),
                "table_style": hard_plan["table"]["style"],
            }
        if args.flexible_cloth:
            motion_checks = result.get("motion_path_checks", [])
            phases = {check["phase"] for check in motion_checks}
            required = {"grasp_descend", "cloth_lift", "wipe_sweep", "place_descend", "return"}
            if not ({"grasp_approach", "grasp_approach_close"} & phases) or required - phases:
                raise RuntimeError("Motion check coverage is incomplete")
            if any(check["max_joint_span_rad"] > check["limit_rad"] for check in motion_checks):
                raise RuntimeError("Joint-motion guard rejected a path")
            result["motion_guard"] = {
                "policy": "phase_joint_span_v3",
                "checked_paths": len(motion_checks),
                "max_joint_span_rad": max(check["max_joint_span_rad"] for check in motion_checks),
                "passed": True,
            }
        if args.flexible_cloth and not episode.cloth_stability.report()["passed"]:
            raise RuntimeError("Cloth particle stability check failed")
        result["physics_pass"] = True
    finally:
        loader.OBJECTS_PATH = original
        try:
            if episode is not None:
                result.update(remaining_mark_cells=episode.mark.remaining(),
                              peak_force_n=episode.peak_force, contact_steps=episode.samples_in_contact)
                if episode.commands is not None:
                    episode.commands.close()
                active_failure = sys.exc_info()[0] is not None
                try:
                    episode.close_recording()
                except Exception as recording_error:
                    if not active_failure:
                        raise
                    result["recording_cleanup_error"] = str(recording_error)
                finally:
                    if episode.contacts:
                        episode.contacts.close()
                    if episode.flexible:
                        result["cloth_stability"] = episode.cloth_stability.report()
                    if episode.flexible and episode.particle_history:
                        history = [episode.initial_points,*episode.particle_history]
                        if active_failure:
                            frames = np.unique(np.r_[np.arange(0,len(history),25),len(history)-1])
                            output_name = "cloth_particles_diagnostic.npz"
                        else:
                            frames = np.arange(len(history))
                            output_name = "cloth_particles.npz"
                        np.savez_compressed(args.output/output_name,
                            positions_m=np.stack([history[idx] for idx in frames]),
                            triangles=episode.flexible.triangles,physics_steps=frames,
                            rest_points_m=episode.flexible.rest_points)
                if result.get("physics_pass") and not active_failure:
                    if args.flexible_cloth:
                        result["motion_guard"]["measured"] = audit_measured_motion(
                            args.output/"trajectory.jsonl", result["motion_path_checks"], episode.step_count)
                    if args.replay and not args.flexible_cloth:
                        for filename in ("commands.jsonl","curobo_planner_calls.jsonl",
                                         "curobo_nominal_paths.jsonl","curobo_scene_snapshots.jsonl"):
                            source_file = args.replay/filename
                            if source_file.is_file():
                                shutil.copyfile(source_file,args.output/filename)
                        result["replayed_from"] = str(args.replay)
                    result["passed"] = True
                    dump(args.output/"result.json",result)
        finally:
            if env is not None:
                env.close()


def run_one(args, app, selection):
    args.output.mkdir(parents=True, exist_ok=False)
    result = {"passed":False,"session":args.session,"gpu":selection,
              "requested_layout":dict(arm=args.arm,scale=args.layout_scale,
                                      offset=list(args.offset),cloth_offset=list(args.cloth_offset),
                                      cloth_yaw_offset_deg=args.cloth_yaw_offset_deg,
                                      grasp_style=args.grasp_style)}
    try:
        asset = CLOTH_USD
        if args.asset_only:
            result["passed"] = asset.is_file()
            return result["passed"]
        source = LAYOUTS/f"session_{args.session:03d}.json"
        human = json.loads(source.read_text())
        layout = layout_for(args,human)
        if args.flexible_cloth:
            from flexible_cloth import (rag_asset_path, FOLD_GAP_M,
                                        MAX_PARTICLE_VELOCITY_M_S, SPRING)
            rag_texture=rag_asset_path("rolled_blue_rag_diffuse.png")
            layout["_icl024"]["flexible_cloth_spawn"]={
                "reference":"ICL040 assisted_folded_cloth.spawn",
                "layers":4,"nx":41,"ny":81,
                "size_xy_m":list(layout["Rigid"][CLOTH_CATEGORY][0]["physics"]["size"][:2]),
                "height_above_table_m":.022,
                "texture_file":str(rag_texture),
                "texture_sha256":hashlib.sha256(rag_texture.read_bytes()).hexdigest(),
                "particle_solver_position_iterations":32,
                "fold_gap_m":FOLD_GAP_M,"fold_curve":"semicircular",
                "max_particle_velocity_m_s":MAX_PARTICLE_VELOCITY_M_S,
                "springs":SPRING,
                "particle_mass_kg":.05/(41*81),
                "grab":"closed-gripper local surface patch, 32 particles"}
        saved = args.output/"source_layout.json"
        dump(saved,layout)
        dump(args.output/"seed.json",{"seed":human["seed"],"profile":PROFILE,"source_id":human["source_id"]})
        result.update(source_id=human["source_id"],layout_sha256=hashlib.sha256(saved.read_bytes()).hexdigest(),
                      asset_sha256=hashlib.sha256(asset.read_bytes()).hexdigest(),
                      task_source_sha256={name:hashlib.sha256((ROOT/"tools"/name).read_bytes()).hexdigest()
                          for name in ("run_episode.py","contact.py","marks.py","video_spool.py",
                                       "flexible_cloth.py","cloth_stability.py")})
        if args.replay:
            prior = json.loads((args.replay/"result.json").read_text())
            if not prior["passed"] or prior["source_id"] != result["source_id"]:
                raise ValueError("Replay requires a passed plan from the same source")
            if PROFILE == "clean" and prior["edition"] == REFERENCE_EDITION:
                if args.replay.resolve() != motion_reference(args.session).resolve():
                    raise ValueError("Prior edition must be the validated motion reference for this source")
                if hashlib.sha256((args.replay/"source_layout.json").read_bytes()).hexdigest() != prior["layout_sha256"]:
                    raise ValueError("Reference layout digest changed")
            elif (prior["edition"] != EDITION
                  or prior["asset_sha256"] != result["asset_sha256"]):
                raise ValueError("Replay layout or asset provenance mismatch")
            if PROFILE == "hard" and prior["edition"] == EDITION:
                source_layout = args.replay/"source_layout.json"
                if not source_layout.is_file() or hashlib.sha256(source_layout.read_bytes()).hexdigest() != prior["layout_sha256"]:
                    raise ValueError("Hard replay source layout digest changed")
            result["replay_attempt_from"] = str(args.replay)
        run(args,app,selection["cuda_gpu"],human,layout,result)
    except Exception as exc:
        if result.get("passed"):
            result["shutdown_error"] = str(exc)
        else:
            result.update(error=str(exc),traceback=traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        dump(args.output/"result.json",result)
    return result["passed"]


def main():
    argv = sys.argv[1:]
    batch = len(argv) == 2 and argv[0] == "--batch"
    if batch:
        path = Path(argv[1]).resolve()
        path.relative_to(ROOT)
        jobs = [args_for_run(job) for job in json.loads(path.read_text())]
        if not jobs or len({arg.gpu for arg in jobs}) != 1 or any(arg.asset_only for arg in jobs):
            raise ValueError("Batch jobs must share one physical GPU and collect or replay episodes")
    else:
        jobs = [args_for_run(argv)]
    gpu = jobs[0].gpu
    from gpu_selection import selection_for
    from shared_runtime import official_launch
    selection = selection_for(gpu)
    kit_args = os.environ.get("ICL024_KIT_ARGS","")
    faulthandler.enable()
    app = official_launch.launch_official_app(REPO,gpu,gpu_selection=selection,isolate_cuda=True,
                              isaaclab_root=REPO/"third_party/IsaacLab",extra_kit_args=kit_args)
    print("Kit launch returned",flush=True)
    try:
        for job in jobs:
            if batch and PROFILE == "hard" and job.replay:
                planned = job.replay/"result.json"
                if not planned.is_file() or not json.loads(planned.read_text()).get("passed"):
                    print(f"Skipping {job.output.name}: physical plan did not pass", flush=True)
                    continue
            print(f"Starting {job.output.name}", flush=True)
            try:
                run_one(job,app,selection)
            except Exception as exc:
                if (not batch or "CUDA" in str(exc) or "camera" in str(exc).lower()
                        or "schema" in str(exc).lower() or "Physics Simulation View" in str(exc)):
                    raise
    finally:
        app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
