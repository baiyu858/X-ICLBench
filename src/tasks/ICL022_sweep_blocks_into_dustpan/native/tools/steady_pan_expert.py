"""ICL022 pilot retaining the native gripper on the dustpan during a sweep."""
from itertools import product
import json

import numpy as np
from scipy.spatial.transform import Rotation

import collect_episode as native
from build_scene import PAN_BOXES, PAN_HANDLE, TABLE_Z
from shared_runtime.asset_paths import asset_root
from shared_runtime.curobo_planning import quaternion
from shared_runtime.x5_grasp_geometry import load_x5_gripper, triangles_intersect_box


def pan_handle_reaches_both_fingers(wrist, wrist_rotation, pan, pan_rotation, closed_meshes):
    center = pan+pan_rotation@np.array([-.093,0.,.008])
    half_extents = np.array([.028,.009,.008])
    return all(triangles_intersect_box(
        (verts@wrist_rotation.T+wrist-center)@pan_rotation,half_extents).any()
        for verts in closed_meshes)


class SteadyPanEpisode(native.Episode):
    def check_pan_grasp_departure(self, arm, joints, wrist, wrist_rotation, pan, pan_rotation):
        return

    def proven_pan_grasp(self):
        if self.args.hard or self.args.layout_id!=30:
            return None
        attempts = native.ROOT/'reports/clean_batch/human_attempts'
        adjustment = self.result.get('layout_adjustment') or {}
        for path in sorted(attempts.glob('030_*/physics/result.json'),reverse=True):
            evidence = json.loads(path.read_text())
            old = evidence.get('layout_adjustment') or {}
            if (not evidence.get('pan_lift_before_brush') or
                    any(old.get(key)!=adjustment.get(key)
                        for key in ('translation_m','object','pan_yaw_deg'))):
                continue
            log = path.with_name('curobo_planner_calls.jsonl')
            if not log.is_file():
                continue
            goal = None
            with log.open() as stream:
                for line in stream:
                    call = json.loads(line)
                    if call['phase']=='grasp_pan' and call['status']=='Success':
                        goal = call['goal_pose_wxyz']
            if goal is not None:
                return np.asarray(goal[:3]),Rotation.from_quat(np.roll(goal[3:],-1)).as_matrix()
        return None

    def hold_pan(self, required_arm=None):
        p, r = self.pose('broom_shovel')
        handle = p+r@PAN_HANDLE
        brush_p, _ = self.pose('broom')
        yaw = float(np.arctan2(r[1,0], r[0,0]))
        arms = sorted(self.arms, key=lambda arm:
                      np.linalg.norm(handle[:2]-arm.kine.base[:2,3])
                      -.8*np.linalg.norm(brush_p[:2]-arm.kine.base[:2,3]))
        if required_arm is not None:
            arms = [self.arms[required_arm]]
        pitches = tuple(dict.fromkeys((*self.args.pan_grasp_pitches,50,40,30,90)))
        orientations = tuple(product((0.,-.26,.26,-.44,.44),pitches,(0.,np.pi),(0.,)))
        blocked_grasps = self.blocked_tool_grasps('grasp_pan',(
            'RuntimeError: grasp_pan: tracking','RuntimeError: Dustpan holding attempt'))
        proven = self.proven_pan_grasp()
        def goal(candidate):
            offset,pitch,flip,roll,dx,dz,_ = candidate
            wrist_rotation = native.rot(yaw+flip+offset) @ Rotation.from_euler(
                'YX',[pitch,roll],degrees=True).as_matrix()
            return handle+dx*r[:,0]+dz*r[:,2]-wrist_rotation@native.TCP,wrist_rotation

        for arm in arms:
            shifts = ((0.,0.),(-.009,.004),(.009,.004),(-.014,.008))
            across_workspace = handle[0]*(1 if arm.index==0 else -1)>.042
            arm_orientations = orientations
            clearances = (.062,)
            if across_workspace:
                along_handle = np.sign((arm.kine.base[:3,3]-handle)@r[:,0])
                shifts = ((-along_handle*.009,.004),(0.,.003),
                          (along_handle*.013,.004),(0.,.007),*shifts)
                fingers = load_x5_gripper(asset_root(self.repo)/'Robots/x5/X5A.urdf')
                closed = tuple(fingers.meshes(.0052).values())
                boxes = [(label,p+r@np.asarray(local),r,np.asarray(size)) for label,local,size in PAN_BOXES]
                extra_pitches = tuple(dict.fromkeys((*pitches,26,35,45)))
                arm_orientations = (*orientations,*product(
                    (-.59,.59,-.72,.72),extra_pitches,(0.,np.pi),(0.,)))
                if blocked_grasps:
                    rolled = product((.44,.59,-.44,-.59),(30,40,50),(np.pi,0.),(-20,20,-28,28))
                    arm_orientations = (*rolled,*arm_orientations)
                clearances = (.062,.045,.078)
                config = self.configs[arm.index]
                mount = config['default_root_pos']+config['default_root_rot']
            candidates = ((offset,pitch,flip,roll,dx,dz,clearance) for clearance in clearances
                          for dx,dz in shifts for offset,pitch,flip,roll in arm_orientations)
            if proven is not None:
                def distance(candidate):
                    wrist,rotation = goal(candidate)
                    return np.linalg.norm(wrist-proven[0])+.10*np.linalg.norm(rotation-proven[1])
                candidates = sorted(candidates,key=distance)
            current = self.joints(arm)
            measured = np.eye(4)
            measured[:3,3],measured[:3,:3] = arm.pose()
            correction = measured@np.linalg.inv(arm.kine.fk(current))
            checked_grasps = {}
            for candidate in candidates:
                offset,pitch,flip,roll,dx,dz,clearance = candidate
                wrist,wrist_r = goal(candidate)
                exact_proven = (proven is not None and np.linalg.norm(wrist-proven[0])<.002
                                and np.linalg.norm(wrist_r-proven[1])<.035)
                if not exact_proven and any(np.linalg.norm(wrist-position)<.045 and
                       Rotation.from_matrix(wrist_r@orientation.T).magnitude()<.16
                       for position,orientation in blocked_grasps):
                    continue
                high = wrist+native.UP*clearance
                if across_workspace:
                    grasp_key = offset,pitch,flip,roll,dx,dz
                    if grasp_key not in checked_grasps:
                        checked_grasps[grasp_key] = False
                        try:
                            fingers.check_pose(wrist,wrist_r,native.OPEN,boxes,
                                               table_z=TABLE_Z,clearance_m=.0005)
                        except RuntimeError:
                            continue
                        if pan_handle_reaches_both_fingers(wrist,wrist_r,p,r,closed):
                            ik = self.curobo_backend.planner.solve_ik_to_joint(
                                current,wrist.tolist()+quaternion(wrist_r),mount)
                            checked_grasps[grasp_key] = ik.get('status')=='Success'
                    if not checked_grasps[grasp_key]:
                        continue
                try:
                    plan = self.curobo_backend.plan_pose(arm.index,current,
                                                          high,wrist_r,'steady_pan_approach',None)
                    descent = self.curobo_backend.plan_pose(arm.index,plan[-1],wrist,
                                                            wrist_r,'grasp_pan',None)
                    if self.args.compact_motion:
                        self.check_motion_path(arm,'steady_pan_approach',plan)
                        self.check_motion_path(arm,'grasp_pan',descent)
                    if across_workspace:
                        for path in (plan,descent):
                            for index in np.unique(np.linspace(0,len(path)-1,24,dtype=int)):
                                transform = correction@arm.kine.fk(path[index])
                                fingers.check_pose(transform[:3,3],transform[:3,:3],native.OPEN,boxes,
                                                   table_z=TABLE_Z,clearance_m=.0005)
                        self.check_pan_grasp_departure(arm,descent[-1],wrist,wrist_r,p,r)
                except RuntimeError:
                    continue
                self.motion(arm,'steady_pan_approach',high,wrist_r,planned_path=plan)
                aligned = np.max(np.abs(descent[0]-self.joints(arm))) <= .020
                try:
                    self.motion(arm,'grasp_pan',wrist,wrist_r,.070,planned_path=descent if aligned else None)
                except RuntimeError as exc:
                    if not across_workspace or not str(exc).startswith('grasp_pan: tracking'):
                        raise
                    actual_p,actual_r = self.pose('broom_shovel')
                    actual_wrist,actual_rotation = arm.pose()
                    can_grip = pan_handle_reaches_both_fingers(
                        actual_wrist,actual_rotation,actual_p,actual_r,closed)
                    self.result['pan_grasp_tracking'] = dict(
                        handle_offset_m=[dx,dz],reason=str(exc),actual_jaws_enclose_handle=can_grip,
                        tcp_in_handle_frame_m=(r.T@(actual_wrist+actual_rotation@native.TCP-handle)).tolist())
                    if not can_grip or np.linalg.norm(actual_p-p)>.003:
                        raise
                before_close,before_rotation = self.pose('broom_shovel')
                before_wrist,before_wrist_r = arm.pose()
                before_tcp = before_wrist+before_wrist_r@native.TCP
                self.result['pan_motion_before_grip_m'] = float(np.linalg.norm(before_close-p))
                if self.result['pan_motion_before_grip_m']>.020:
                    raise RuntimeError('Dustpan holding attempt moved the tray during the open-finger approach')
                cube_positions = [self.pose(name)[0] for name in native.CUBES]
                self.close_gripper(arm,hold_measured=True,duration=.22 if across_workspace else .14)
                arm.target = 'broom_shovel'
                opened = arm.robot.get_joint_positions()[arm.grip]
                measured,pan_rotation = self.pose('broom_shovel')
                measured_wrist,measured_rotation = arm.pose()
                measured_tcp = measured_wrist+measured_rotation@native.TCP
                distance = float(np.linalg.norm(measured-p))
                pivoted_on_handle = False
                offset_in_handle = pan_rotation.T@(measured_tcp-measured)-PAN_HANDLE
                original_pivot = before_rotation.T@(before_tcp-before_close)
                pivot_error = np.linalg.norm(measured-(before_tcp-pan_rotation@original_pivot))
                centered_grip = (.006 < min(opened) and max(opened)<.012 and
                                 abs(offset_in_handle[1])<.010 and pivot_error<.014)
                if (across_workspace and .020<distance<=.072 and min(opened)>=.005
                        and (distance<=.045 or centered_grip)):
                    grasp_meshes = (closed if distance<=.045
                                    else tuple(fingers.meshes(float(np.mean(opened))).values()))
                    pivoted_on_handle = (
                        self.result['pan_motion_before_grip_m']<.002
                        and abs(measured[2]-TABLE_Z)<.004 and pan_rotation[2,2]>.992
                        and abs(offset_in_handle[1])<.018 and abs(offset_in_handle[2])<.018
                        and all(np.linalg.norm(self.pose(name)[0]-position)<.003
                                for name,position in zip(native.CUBES,cube_positions))
                        and pan_handle_reaches_both_fingers(
                            measured_wrist,measured_rotation,measured,pan_rotation,grasp_meshes))
                self.result['pan_grasp_contact'] = dict(
                    arm=arm.index,handle_offset_m=[dx,dz],grip=opened.tolist(),
                    pan_travel_m=distance,pivot_on_held_handle=bool(pivoted_on_handle),
                    pivot_residual_m=float(pivot_error),tcp_in_handle_frame_m=offset_in_handle.tolist())
                if (distance>.02 and not pivoted_on_handle) or np.min(opened)<.005:
                    raise RuntimeError('Dustpan holding attempt did not acquire its real handle')
                self.result.setdefault('pan_hold',[]).append(dict(arm=arm.index,
                   p=measured.tolist(),grip=opened.tolist(),step=self.step_count,
                   handle_offset_m=[dx,dz]))
                return arm
        raise RuntimeError('cuRobo could not safely reach the staged dustpan handle')

    def unhold_pan(self, arm):
        arm.command(self.joints(arm),native.OPEN)
        self.grips[arm.index] = native.OPEN
        arm.target = None
        self.wait(.32)
        self.finish_pan_retreat(arm)

    def finish_pan_retreat(self,arm):
        side = -1. if arm.index==0 else 1.
        routes = (native.UP*.065,np.array([side*.048,-.035,.054]),
                  np.array([side*.024,-.060,.080]))
        failures = []
        for displacement in routes:
            p,r = arm.pose()
            try:
                self.motion(arm,'retreat_steady_pan',p+displacement,r)
            except RuntimeError as exc:
                failures.append(str(exc)[:220])
                continue
            self.go_home(arm)
            return
        self.result['pan_retreat_failures'] = failures
        self.go_home(arm)

    def run(self):
        if self.args.replay:
            return super().run()
        self.open_recording()
        self.wait(.45)
        if self.args.stage_pan:
            self.stage_pan()
        holder = self.hold_pan()
        brush = self.grasp_broom(required_arm=1-holder.index)
        try:
            self.sweep(brush)
        except native.SweepUnreachable:
            self.unhold_pan(holder)
            self.release(brush,transfer=True)
            heading_arm = self.grasp_broom(required_arm=holder.index)
            self.sweep(heading_arm)
            self.release(heading_arm)
        else:
            self.release(brush)
            self.unhold_pan(holder)
        self.validate_success()


if __name__ == '__main__':
    native.Episode = SteadyPanEpisode
    raise SystemExit(native.main())
