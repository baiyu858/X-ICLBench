"""Execute real inverted-cup pick and place with the shared native X5 planner."""
import json
import numpy as np
from scipy.spatial.transform import Rotation

from layouts import COLORS, CUP_Z
from shared_runtime.curobo_execution import execute_path
from shared_runtime.fast30 import retime_path
from shared_runtime.curobo_planning import quaternion, resample_path
from shared_runtime.native_curobo import NativeCuroboBackend
from shared_runtime.native_x5 import numpy_value
from task_packages.T32_sort_blocks_size.tools.t32_motion import (
    OPEN, TCP, fatal_runtime_error, measured_box_bounds, repose_bounds,
)

CLOSE = -.005
TABLE_Z = .765
LIFT = .095
CUP_PROFILE = np.array([.072, .072, .072])

def pose(obj):
    p, q = obj.get_world_pose()
    return numpy_value(p).reshape(3), numpy_value(q).reshape(4)

def rotation(q):
    return Rotation.from_quat(np.roll(q, -1)).as_matrix()

class CupPlanner(NativeCuroboBackend):
    index = 0

    def scene(self, index, carried, phase=None):
        self.index = index
        model = super().scene(index, carried, phase)
        base = self.env.arms[index].kine.base
        proxies = self.env.result["native_collision_proxies"][str(index)]
        for number, item in enumerate(getattr(self.env, "hard_distractors", ())):
            low, high = np.asarray(item["actual_bounds_world_m"])
            key = f"hard_clutter_{number:02d}"
            proxy = {"object": key, "prim_path": item["prim_path"],
                     "world_low_m": low.tolist(), "world_high_m": high.tolist(), "carried": False}
            if getattr(self.env, "hard_clutter_axis_aligned", False):
                # Reproduce the original Hard planner's measured world boxes.
                size = high - low + .010
                world_center = (low + high) / 2
                axes = np.eye(3)
            else:
                size = np.asarray(item["size_m"]) + .012
                world_center = np.asarray(item["position_xyz_m"]) + [0, 0, item["size_m"][2]/2]
                axes = Rotation.from_euler("z", item["yaw_deg"], degrees=True).as_matrix()
                proxy.update(center=world_center.tolist(), axes=axes.tolist(), size=size.tolist())
            center = base[:3, :3].T @ (world_center - base[:3, 3])
            model.setdefault("cuboid", {})[key] = {
                "dims": size.tolist(), "pose": center.tolist()+quaternion(base[:3, :3].T @ axes)}
            proxies[key] = proxy
        return model

    def planning_bounds(self, name, low, high):
        from pxr import Usd, UsdGeom
        ep = self.env
        if name in ep.native_objects:
            p, q = pose(ep.native_objects[name])
            if name.startswith("cup"):
                r = rotation(q)
                return measured_box_bounds(p + r @ [0, -.0002, -.002], r, CUP_PROFILE)
            return measured_box_bounds(p, rotation(q), [.025] * 3)
        if name.startswith("other_arm/"):
            other = 1 - self.index
            arm = ep.arms[other]
            link = name.split("/", 1)[1]
            anchor = link if link in ep.manager.robot_key[other].body_names else "link6"
            prim = self.stage.GetPrimAtPath(arm.root_path + "/" + anchor)
            old = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            live = ep.manager.get_link_pose(ep.manager.robot_list[other], anchor, env_idx_list=[0], is_relative=False)[0]
            live = numpy_value(live)
            actual = np.eye(4)
            actual[:3, :3] = rotation(live[3:])
            actual[:3, 3] = live[:3]
            return repose_bounds(low, high, old, actual)
        return low, high

class CupExpert:
    def __init__(self, ep, step, *, fast=False):
        self.ep = ep
        self.step = step
        self.fast = fast
        self.objects = ep.native_objects
        self.record = ep.result
        self.homes = [arm.robot.get_joint_positions()[arm.arm].copy() for arm in ep.arms]
        self.initial = {name: pose(obj)[0].copy() for name, obj in self.objects.items()}
        self.memory = {color: self.initial[color][:2].copy() for color in COLORS}
        self.left_to_right = sorted(COLORS, key=lambda color: self.memory[color][0])
        self.cover_assignments = {color: f"cup{i}" for i, color in enumerate(self.left_to_right)}
        self.record.update(left_to_right=self.left_to_right, memory={k:v.tolist() for k,v in self.memory.items()},
                           cover_assignments=self.cover_assignments, events=[], revealed=[],
                           observation_initial_xyz={k:v.tolist() for k,v in self.initial.items()})
        self.phase = "observe"
        self.expected_reveal = None
        self.all_previously_covered = False

    def sample(self):
        """Check object state while recording, including premature first reveals."""
        positions = {name: pose(obj)[0] for name, obj in self.objects.items()}
        covered = set()
        for color, xy in self.memory.items():
            if np.linalg.norm(positions[color] - self.initial[color]) > .010:
                raise RuntimeError(f"{self.phase}: {color} moved more than 10 mm")
            for name, point in positions.items():
                if name.startswith("cup") and np.linalg.norm(point[:2] - xy) < .024 and point[2] < CUP_Z + .027:
                    covered.add(color)
        if self.all_previously_covered:
            pending = set(COLORS) - set(self.record["revealed"])
            uncovered = pending - covered
            if uncovered:
                if uncovered != {self.expected_reveal}:
                    raise RuntimeError(f"{self.phase}: unexpected first reveal {sorted(uncovered)}")
                color = uncovered.pop()
                self.record["revealed"].append(color)
                self.event("first_reveal", color=color)
        return {"phase": self.phase, "covered": sorted(covered),
                "positions": {k:v.tolist() for k,v in positions.items()}}

    def event(self, name, **data):
        self.record["events"].append(dict(event=name, step=self.ep.step_count,
                                          frame=self.ep.frame_count, **data))

    def hold(self, seconds, arm=None, grip=None):
        for _ in range(max(1, round(seconds / self.ep.physics_dt))):
            if arm is not None:
                arm.command(arm.commanded[arm.arm].copy(), grip)
            self.step()

    def check_path(self, arm, path, target, carried, offset, cup_rotation, block, phase):
        for q in resample_path(path, 45):
            fk = arm.kine.fk(q)
            if carried is not None:
                center = fk[:3, 3] + fk[:3, :3] @ offset
                orientation = fk[:3, :3] @ cup_rotation
                if orientation[2, 2] > -.94:
                    raise RuntimeError(f"{phase}: carried cup tilted too far")
                low, high = measured_box_bounds(center + orientation @ [0, -.0002, -.002], orientation, CUP_PROFILE)
                if low[2] < TABLE_Z - .005:
                    raise RuntimeError(f"{phase}: carried cup would enter the table")
                for proxy in self.record["native_collision_proxies"][str(arm.index)].values():
                    name = proxy["object"]
                    if name == carried:
                        continue
                    if "axes" in proxy:
                        axes=np.asarray(proxy["axes"])
                        local_center=axes.T @ (center + orientation @ [0,-.0002,-.002] - proxy["center"])
                        half=np.abs(axes.T @ orientation) @ (CUP_PROFILE/2)
                        size=np.asarray(proxy["size"])/2
                        overlap=np.minimum(local_center+half,size)-np.maximum(local_center-half,-size)
                    else:
                        overlap = np.minimum(high, proxy["world_high_m"]) - np.maximum(low, proxy["world_low_m"])
                    if not np.all(overlap > .002):
                        continue
                    if name == block and np.linalg.norm(center[:2] - self.memory[block]) < .012:
                        continue
                    raise RuntimeError(f"{phase}: carried cup would strike {name}")

    def plan(self, arm, target, r, phase, carried=None, offset=None, cup_rotation=None, block=None,
             start_joints=None):
        p = np.array(target) - r @ TCP
        joints = arm.robot.get_joint_positions()[arm.arm].copy() if start_joints is None else start_joints
        path = self.ep.curobo_backend.plan_pose(arm.index, joints, p, r, phase, carried)
        self.check_path(arm, path, target, carried, offset, cup_rotation, block, phase)
        return path

    def execute(self, arm, path, duration, grip, phase, carried=False):
        if not self.fast:
            for _ in execute_path(arm, path, duration, grip, settle_steps=36):
                self.step()
            return

        contact = phase.rsplit(":", 1)[-1] in {"grasp", "trial_lift", "place"}
        if contact:
            pace, speed, acceleration, settle = .68, 2.3, 55., .11
        elif carried:
            pace, speed, acceleration, settle = .56, 3.4, 85., .09
        else:
            pace, speed, acceleration, settle = .49, 4.4, 120., .08
        dt = self.ep.physics_dt
        timed = retime_path(path, duration * pace, dt, velocity_limit=speed,
                            acceleration_limit=acceleration)
        for joints in timed:
            arm.command(joints, grip)
            self.step()
        self.hold(settle, arm, grip)
        self.event("retimed_path", phase=phase, arm=arm.index, duration_s=(len(timed)-1)*dt,
                   baseline_requested_s=duration, settle_s=settle,
                   peak_speed_rad_s=float(np.max(np.abs(np.diff(timed, axis=0)))/dt))

    def move(self, arm, target, r, phase, grip, duration, *, path=None, carried=None,
             offset=None, cup_rotation=None, block=None):
        self.phase = phase
        if path is None:
            path = self.plan(arm, target, r, phase, carried, offset, cup_rotation, block)
        self.execute(arm, path, duration, grip, phase, carried is not None)
        p, actual = arm.pose()
        error = float(np.linalg.norm(p + actual @ TCP - target))
        angle = float(np.degrees(Rotation.from_matrix(r @ actual.T).magnitude()))
        self.event("motion", phase=phase, position_error_m=error, rotation_error_deg=angle)
        if error > .012 or angle > 7.:
            raise RuntimeError(f"{phase}: tracking error {error:.4f} m, {angle:.2f} deg")

    def pickup(self, name, destination, color):
        source, source_q = pose(self.objects[name])
        grasp = source + [0, 0, .026]
        above = grasp + [0, 0, .068]
        arms = sorted(self.ep.arms, key=lambda arm: max(
            np.linalg.norm(source[:2] - arm.kine.base[:2, 3]),
            np.linalg.norm(destination[:2] - arm.kine.base[:2, 3])))
        # Order vertical poses by which way the wrist points as the elbow
        # clears the table. Full native route checks choose among these.
        errors = []
        span = np.linalg.norm(source[:2] - np.asarray(destination)[:2])
        pitches = (79., 90., 70.) if span > .155 else (90., 79., 70.)
        yaws = {0:(90.,35.,65.,125.,155.,0.,180.,-90.),1:(90.,145.,115.,55.,25.,180.,0.,-90.)}
        candidates = [(pitch,arm.index,yaw) for pitch in pitches for arm in arms for yaw in yaws[arm.index]]
        reference = getattr(self.ep,"hard_grasp_hints",{}).get((self.phase.startswith("cover:"),name))
        preferred_height = ()
        if reference is not None:
            preferred=(reference["pitch"],reference["arm"],reference["yaw"])
            candidates.insert(0,preferred)
            preferred_height=(reference["lift_m"],)
        for pitch,index,yaw in dict.fromkeys(candidates):
            arm=self.ep.arms[index]
            r = Rotation.from_euler("ZY", [yaw, pitch], degrees=True).as_matrix()
            try:
                path = self.plan(arm, above, r, "preflight:approach")
                reach = self.plan(arm, grasp, r, "preflight:grasp", start_joints=path[-1])
                nominal_offset = TCP + r.T @ (source - grasp)
                nominal_rotation = r.T @ rotation(source_q)
                payload = dict(carried=name, offset=nominal_offset, cup_rotation=nominal_rotation, block=color)
                trial = self.plan(arm, grasp+[0,0,.031], r, "preflight:trial_lift",
                                  start_joints=reach[-1], **payload)
                for height in dict.fromkeys((*preferred_height,.070,.095,.054,.120)):
                    try:
                        lift = self.plan(arm, grasp+[0,0,height], r, "preflight:lift",
                                         start_joints=trial[-1], **payload)
                        dest_tcp = np.asarray(destination) + [0, 0, .026]
                        transfer = self.plan(arm, dest_tcp+[0,0,height], r, "preflight:transfer",
                                             start_joints=lift[-1], **payload)
                        self.plan(arm, dest_tcp+[0,0,.003], r, "preflight:place",
                                  start_joints=transfer[-1], **payload)
                    except RuntimeError as error:
                        if fatal_runtime_error(error):
                            raise
                        errors.append(str(error)[:360])
                        continue
                    self.event("grasp_selected", cup=name, arm=arm.index, pitch=pitch,
                               yaw=yaw, lift_m=height)
                    return arm, r, grasp, above, height, path
            except RuntimeError as error:
                if fatal_runtime_error(error):
                    raise
                errors.append(str(error)[:360])
        raise RuntimeError(f"No full cup route for {name}: {errors[-4:]}")

    def park(self, arm):
        joints = arm.robot.get_joint_positions()[arm.arm].copy()
        path = self.ep.curobo_backend.plan_joints(arm.index, joints, self.homes[arm.index], "park")
        self.phase = "park"
        self.execute(arm, path, 1.1, OPEN, "park")
        if np.max(np.abs(arm.robot.get_joint_positions()[arm.arm] - self.homes[arm.index])) > .04:
            raise RuntimeError("Arm did not return to its initial configuration")

    def place_cup(self, color, covering):
        name = self.cover_assignments[color]
        start = pose(self.objects[name])[0].copy()
        destination = np.r_[self.memory[color], CUP_Z] if covering else self.initial[name].copy()
        verb = "cover" if covering else "uncover"
        self.phase = f"{verb}:{color}:planning"
        print(self.phase, name, start.tolist(), destination.tolist(), flush=True)
        arm, r, grasp, above, lift_height, approach = self.pickup(name, destination, color)
        self.move(arm, above, r, f"{verb}:{color}:approach", OPEN, 1.35, path=approach)
        self.move(arm, grasp, r, f"{verb}:{color}:grasp", OPEN, .85)
        self.hold(.38 if self.fast else .55, arm, CLOSE)
        p, actual = arm.pose()
        center, q = pose(self.objects[name])
        offset = actual.T @ (center - p)
        cup_rotation = actual.T @ rotation(q)
        def tcp(center):
            return np.asarray(center) + r @ (TCP - offset)
        payload = dict(carried=name, offset=offset, cup_rotation=cup_rotation, block=color)
        self.move(arm, tcp(center+[0,0,.031]), r, f"{verb}:{color}:trial_lift", CLOSE, .62, **payload)
        lifted, _ = pose(self.objects[name])
        if lifted[2] - start[2] < .018:
            raise RuntimeError(f"{name}: cup did not lift with physical grasp, displacement {lifted-start}")
        p, actual = arm.pose()
        center, q = pose(self.objects[name])
        offset = actual.T @ (center - p)
        cup_rotation = actual.T @ rotation(q)
        payload.update(offset=offset, cup_rotation=cup_rotation)
        height = CUP_Z + lift_height
        self.move(arm, tcp([start[0],start[1],height]), r, f"{verb}:{color}:lift", CLOSE, .68, **payload)
        self.move(arm, tcp([destination[0],destination[1],height]), r, f"{verb}:{color}:transfer", CLOSE, 1.05, **payload)
        self.move(arm, tcp(destination+[0,0,.003]), r, f"{verb}:{color}:place", CLOSE, .90, **payload)
        self.hold(.34 if self.fast else .48, arm, OPEN)
        settled, q = pose(self.objects[name])
        if (np.linalg.norm(settled[:2] - destination[:2]) > .011
                or abs(settled[2] - CUP_Z) > .007 or rotation(q)[2,2] > -.985):
            raise RuntimeError(f"{self.phase}: cup placed incorrectly at {settled.tolist()}")
        self.event(verb, color=color, cup=name, measured_xyz=settled.tolist())
        retreat = f"{verb}:{color}:retreat"
        for rise in dict.fromkeys((lift_height, .046, .032, .085)):
            goal = tcp(destination + [0, 0, rise])
            try:
                retreat_path = self.plan(arm, goal, r, retreat)
            except RuntimeError as error:
                if fatal_runtime_error(error):
                    raise
                continue
            self.move(arm, goal, r, retreat, OPEN, .68, path=retreat_path)
            break
        else:
            raise RuntimeError(f"{retreat}: no collision-aware retreat following release")
        self.park(arm)

    def run(self):
        self.hold(.85)
        self.event("observation_complete")
        for color in self.left_to_right:
            self.place_cup(color, True)
        self.phase = "memory_hold"
        if set(self.sample()["covered"]) != set(COLORS):
            raise RuntimeError("A fully covered state was not reached")
        self.all_previously_covered = True
        self.hold(.65)
        self.event("all_cups_covering")
        for color in COLORS:
            self.expected_reveal = color
            self.place_cup(color, False)
            if color not in self.record["revealed"]:
                raise RuntimeError(f"No physical reveal recorded for {color}")
        self.phase = "final"
        self.hold(1.0)
        if self.record["revealed"] != list(COLORS) or self.sample()["covered"]:
            raise RuntimeError("Wrong reveal order or a block remains covered")
        for name, obj in self.objects.items():
            p, q = pose(obj)
            if np.linalg.norm(numpy_value(obj.get_linear_velocity())) > .012:
                raise RuntimeError(f"Final object is moving: {name}")
            if name.startswith("cup") and (np.linalg.norm(p - self.initial[name]) > .014
                                         or rotation(q)[2, 2] > -.985):
                raise RuntimeError(f"Final cup left its staging position: {name}")
        opened = [float(arm.robot.get_joint_positions()[arm.grip].min()) for arm in self.ep.arms]
        if min(opened) < .04:
            raise RuntimeError(f"Final grippers are not open: {opened}")
        self.event("stable_final", gripper_min_m=opened)
