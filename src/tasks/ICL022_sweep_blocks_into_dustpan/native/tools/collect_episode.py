"""Execute and record a fixed ICL022 clean layout using native RoboDojo cuRobo."""
import argparse
from collections import deque
from copy import deepcopy
from itertools import chain, product
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np
from scipy.spatial.transform import Rotation

from audit_sweep_motion import BRISTLE_BASE
from build_scene import (
    BRUSH_GRIP, CUBE_HALF, COLOR, PAN_BASE_Z, PAN_BOXES, PAN_HANDLE, PAN_INSIDE_Y, PAN_MOUTH_X,
    REPO, ROOT, TABLE_Z, local_assets,
)
from shared_runtime.curobo_execution import execute_path
from gpu_selection import selection_for
from layout_adjustment import apply_layout_adjustment, apply_object_translations, translation_limit
from shared_runtime.native_curobo import NativeCuroboBackend
from shared_runtime.native_x5 import NativeJointView, NativeX5Arm, numpy_value
from shared_runtime.official_scene import create_official_scene, launch_official_app

CUBES = tuple(name for name in COLOR if name.startswith('cube_'))
TCP = np.array([.151, 0., -.000244])
UP = np.array([0., 0., 1.])
BRUSH_FRONT = np.array([.070, 0., 0.])
OPEN = .044
CLOSE = .004


def atomic_json(path, data):
    temp = path.with_suffix('.new')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str)+'\n')
    temp.replace(path)


def vec(value):
    return numpy_value(value).reshape(-1).astype(float)


def rot(yaw):
    return Rotation.from_euler('z', yaw).as_matrix()


def local_coordinates(pose, point):
    p, r = pose
    return r.T @ (point-p)


def in_pan(pan_pose, cube_pose):
    position, orientation = cube_pose
    pan_position, pan_rotation = pan_pose
    local = pan_rotation.T @ (position - pan_position)
    extent = CUBE_HALF*np.abs(pan_rotation.T @ orientation).sum(axis=1)
    # Account for the rigid contacts at the walls, including the conservative
    # corner envelope of a rotated beveled block against the rear wall.
    return bool(local[0]-extent[0] > -.0635 and local[0]+extent[0] < .045
                and abs(local[1])+extent[1] <= PAN_INSIDE_Y + .001
                and abs(local[2]-extent[2]-PAN_BASE_Z) < .010)


def open_replay_controls(directory):
    path = directory/'control_250hz.jsonl'
    try:
        return path.open()
    except FileNotFoundError:
        return gzip.open(path.with_suffix('.jsonl.gz'),'rt')


class SweepUnreachable(RuntimeError):
    pass


class StrokeTrackingError(SweepUnreachable):
    def __init__(self,message,position_error,angle_error):
        super().__init__(message)
        self.position_error = position_error
        self.angle_error = angle_error


class BrushPoseChanged(SweepUnreachable):
    pass


class PanReseatNeeded(SweepUnreachable):
    pass


class SweepBackend(NativeCuroboBackend):
    def exclude_obstacle(self, name, carried, phase):
        if name == carried:
            return True
        if phase in ('grasp_broom', 'retreat_after_release'):
            return name == 'broom'
        if phase in ('grasp_pan', 'retreat_pan', 'retreat_steady_pan'):
            return name == 'broom_shovel'
        if phase and phase.startswith('contact:'):
            return name == phase.split(':', 1)[1]
        return False


class Episode:
    return_joint_speed = 1.45
    return_minimum_duration = .70
    return_settle_steps = 42
    brush_pitch_candidates = (0.,)
    brush_yaw_offsets = (0,32,-32,60,-60,90,-90,120,-120,155,-155,180)
    contact_waypoint_spacing = .055
    seat_bristles_before_contact = False
    continuous_contact_motion = False
    maximum_brush_withdraw_height = .30
    backend_class = SweepBackend

    def motion_timing(self, phase, speed):
        return speed, 1.8, .6, .28, 30

    def check_motion_path(self, arm, phase, path):
        pass

    def __init__(self, args, app, layout, result, session=None):
        from isaacsim.core.api import SimulationContext
        from omegaconf import OmegaConf

        self.args, self.repo, self.result = args, REPO, result
        self.pending_controls = {}
        self.record, self.modalities, self.recorder = False, None, None
        self.video_index = self.trajectory = self.control_log = None
        self.hard_trace_frame = 0
        self.step_count = self.frame_count = 0
        self.stability_samples = deque(maxlen=121)
        self.contact = {name: {'samples': 0, 'travel_near_brush_m': 0.} for name in CUBES}
        self.previous_cubes = {name: None for name in CUBES}
        self.held = None
        self.native_env = self.contact_view = None
        self.session = session
        try:
            if session is None or session.env is None:
                with local_assets(args.asset_profile) as loaded:
                    self.native_env,cfg,visuals = create_official_scene(
                        REPO,'sweep_blocks',args.cuda_gpu,args.seed,app,layout,capture_depth=True)
                if session is not None:
                    session.env,session.cfg,session.visuals = self.native_env,cfg,visuals
                    session.loaded,session.layout = deepcopy(loaded),deepcopy(layout)
                    session.asset_profile = args.asset_profile
                    result['scene_reset'] = dict(mode='initial_creation',scene_rebuilt=True,cameras_rebuilt=True)
            else:
                if session.asset_profile!=args.asset_profile:
                    raise ValueError('A persistent clean replay cannot change the asset profile')
                from task_packages.T32_sort_blocks_size.tools import t32_persistent
                self.native_env,cfg,visuals = session.env,session.cfg,session.visuals
                loaded = session.loaded
                pose_keys = t32_persistent.POSE_KEYS
                try:
                    t32_persistent.POSE_KEYS = (*pose_keys,'qpos')
                    result['scene_reset'] = t32_persistent.reset_layout(
                        session.env,session.layout,layout,session.episode.native_objects,args.seed)
                finally:
                    t32_persistent.POSE_KEYS = pose_keys
                session.layout = deepcopy(layout)
            if set(loaded) != set(COLOR):
                raise RuntimeError(f'asset loading incomplete: {loaded}')
            self.stage = self.native_env.scene_manager.stage
            physics_context = SimulationContext.instance().get_physics_context()
            physics_context.set_physx_update_transformations_settings(update_to_usd=True)
            self.physics_dt = float(cfg.sim.dt)
            self.manager = self.native_env.robot_manager
            self.manager.set_origin_endpose()
            self.manager.set_robot_init_state()
            self.native_env.reward_manager.init_state()
            self.configs = OmegaConf.to_container(cfg.robot.robots, resolve=True)
            self.robots = [NativeJointView(key) for key in self.manager.robot_key]
            self.native_objects = {o.instance_config['label']: o for o in self.native_env.scene_manager
                                   .get_objects(env_ids=[0], object_type='rigid').values()}
            if args.hard and args.record:
                from hard_scene_adapter import apply_scene
                result['hard_scene'] = apply_scene(self,layout)
            self.physx_contacts = {name: dict(samples=0, max_impulse_ns=0.) for name in CUBES}
            if session is not None:
                self.contact_view = getattr(session,'contact_view',None)
            if self.contact_view is None and not args.legacy_contact_reporting:
                from isaacsim.core.api.sensors.rigid_contact_view import RigidContactView
                from isaacsim.core.simulation_manager import SimulationManager
                self.contact_view = RigidContactView(
                    prim_paths_expr=self.native_objects['broom'].prim_path,
                    filter_paths_expr=[self.native_objects[name].prim_path for name in CUBES],
                    name='icl022_brush_cube_contacts', max_contact_count=64,
                    prepare_contact_sensors=True, disable_stablization=False)
                self.contact_view.initialize(SimulationManager.get_physics_sim_view())
                if session is not None:
                    session.contact_view = self.contact_view
            self.arms = [NativeX5Arm(self, i) for i in range(2)]
            self.parking = [self.joints(arm) for arm in self.arms]
            self.grips = [OPEN, OPEN]
            for arm in self.arms:
                arm.robot.key.write_joint_stiffness_to_sim(23000., joint_ids=arm.grip)
                arm.robot.key.write_joint_damping_to_sim(316., joint_ids=arm.grip)
                arm.command(self.joints(arm), OPEN)
            if args.restore_replay_state:
                self.restore_recorded_initial_state(args.physics_source['initial_state'])
            result.update(visuals=visuals, physics_dt_s=self.physics_dt, asset_overrides=loaded,
                          initial_state=self.snapshot())
            continuation = (getattr(args,'resume_pan_retreat',False) or
                            getattr(args,'resume_tool_return',False) or
                            getattr(args,'resume_held_sweep',False))
            self.curobo_backend = (None if args.replay and not continuation
                                   else self.backend_class(self))
            if session is not None:
                session.episode = self
        except BaseException:
            if session is not None:
                session.broken = True
            self.close()
            raise

    def pose(self, name):
        p, q = self.native_objects[name].get_world_pose()
        return vec(p), Rotation.from_quat(np.roll(vec(q), -1)).as_matrix()

    def restore_recorded_initial_state(self, state):
        import torch
        if self.step_count or set(state['objects']) != set(self.native_objects):
            raise RuntimeError('only the recorded initial rigid states may be restored')
        for name, data in state['objects'].items():
            obj = self.native_objects[name]
            p,q = obj.get_world_pose()
            tensor = lambda key,reference: torch.as_tensor(data[key],dtype=reference.dtype,device=reference.device)
            obj.set_world_pose(position=tensor('position',p),orientation=tensor('quaternion_wxyz',q))
            obj.set_linear_velocity(tensor('velocity',p))
            obj.set_angular_velocity(tensor('angular_velocity',p))
        expected = np.asarray(state['arm_joints'])
        measured = np.asarray([self.joints(arm) for arm in self.arms])
        if np.max(np.abs(expected-measured)) > .001:
            raise RuntimeError('initial robot joints differ from the recorded controls')

    def snapshot(self):
        objects = {}
        for name, obj in self.native_objects.items():
            p, q = obj.get_world_pose()
            objects[name] = dict(position=vec(p).tolist(), quaternion_wxyz=vec(q).tolist(),
                velocity=vec(obj.get_linear_velocity()).tolist(),
                angular_velocity=vec(obj.get_angular_velocity()).tolist())
        return dict(objects=objects,
                    arm_joints=[self.joints(arm).tolist() for arm in self.arms])

    def joints(self, arm):
        return arm.robot.get_joint_positions()[arm.arm].copy()

    def publish_initial_render_transforms(self):
        from omni.physx import get_physx_interface

        simulation = self.native_env.sim
        simulation.scene.write_data_to_sim()
        context = simulation.sim
        context.physics_sim_view.update_articulations_kinematic()
        get_physx_interface().update_transformations(False,True,False,False)
        context.forward()
        if self.result.get('scene_reset',{}).get('mode')=='pose_only':
            self.result['capture_start_protocol'] = 'reused_scene_published_physx_probe'
        else:
            self.result['capture_start_protocol'] = 'fresh_scene_published_physx_v1'

    def open_recording(self):
        self.control_log = (self.args.output_dir/'control_250hz.jsonl').open('w')
        if not self.args.record:
            if self.args.hard or self.args.compact_motion:
                self.trajectory = (self.args.output_dir/'object_state_30hz.jsonl').open('w')
                self.write_hard_physics_trace()
            return
        from shared_runtime.tiled_video_capture import RGBVideoRecorder
        from task_packages.T32_sort_blocks_size.tools.t32_dataset import T32Modalities
        if self.session is not None:
            from task_packages.T32_sort_blocks_size.tools.t32_persistent import recorder_type
            RGBVideoRecorder = recorder_type()

        self.video_index = (self.args.output_dir/'video_frames.jsonl').open('w')
        self.trajectory = (self.args.output_dir/'object_state_30hz.jsonl').open('w')
        self.modalities = T32Modalities(self)
        # The shared tiled recorder writes its camera metadata back through
        # the episode-writer interface. T32Modalities owns the parquet writer
        # and receives camera_videos from the recorder after construction.
        self.modalities.result = self.result
        self.modalities.camera_videos = {}
        self.recorder = RGBVideoRecorder(self.native_env, self.args.output_dir/'video.mp4',
            camera_name='cam_head', fps=30, every_steps=1, all_cameras=True,
            include_third_person=True, episode_writer=self.modalities)
        from video_writer import encoder_for
        self.recorder._imageio,self.result['encoder_backend'] = encoder_for(ROOT)
        self.modalities.configure()
        from compact_recording import CompactDepthRecording
        shared = self.modalities.writer
        writer = CompactDepthRecording(
            shared.output,shared.cameras,shared.joint_names,fps=shared.metadata['fps'],
            tcp_offset_m=shared.metadata['tcp_offset_m'],chunk_frames=10)
        writer.metadata.update(shared.metadata)
        writer.metadata['depth']['parquet_encoding'] = 'zstd12'
        self.modalities.writer = writer
        self.publish_initial_render_transforms()
        self.recorder.warmup(render_frames=10, advance_physics=lambda **_: self.native_env.render())
        if self.recorder.frame_count == 0:
            self.recorder.capture(force=True)
        self.record = True

    def write_hard_physics_trace(self):
        state = self.snapshot()
        wrists = [arm.pose() for arm in self.arms]
        state.update(step=self.step_count, timestamp=self.step_count*self.physics_dt,
                     wrists=[position.tolist() for position,_ in wrists])
        if self.args.compact_motion:
            state['wrist_quaternions_xyzw'] = Rotation.from_matrix(
                [orientation for _,orientation in wrists]).as_quat().tolist()
        self.trajectory.write(json.dumps(state)+'\n')
        self.hard_trace_frame += 1

    def step(self, replay_row=None):
        from env.robot_manager.control_manager import MetaControl

        if replay_row is not None:
            self.pending_controls = replay_row['control']
            for arm, target in zip(self.arms, replay_row['joints']):
                arm.commanded = np.asarray(target)
            self.held = replay_row['held']
        self.native_env.step([MetaControl(copy.deepcopy(self.pending_controls))])
        self.native_env.sim_step(render=False)
        self.step_count += 1
        self.verify_contact()
        self.control_log.write(json.dumps(dict(step=self.step_count, control=self.pending_controls,
            joints=[a.commanded.tolist() for a in self.arms], held=self.held))+'\n')
        if self.record and self.step_count >= round(self.frame_count/(30*self.physics_dt)):
            self.recorder.capture(force=True)
        if ((self.args.hard or self.args.compact_motion) and not self.args.record and self.trajectory and
                self.step_count >= round(self.hard_trace_frame/(30*self.physics_dt))):
            self.write_hard_physics_trace()
        if (replay_row is None and self.held == 'broom' and self.step_count%4 == 0
                and any(arm.phase.startswith('contact:') for arm in self.arms)):
            p,r=self.pose('broom_shovel')
            if abs(p[0])>.51 or not -.43<p[1]<.34 or p[2]<TABLE_Z-.012 or r[2,2]<.94:
                self.result.setdefault('pan_edge_guards', []).append(dict(step=self.step_count,
                    position=p.tolist(), upward_dot=float(r[2,2])))
                raise PanReseatNeeded('Measured dustpan is nearing the tabletop edge or tipping')

    def verify_contact(self):
        bp, br = self.pose('broom')
        impulses = np.zeros(len(CUBES))
        if self.held == 'broom' and self.contact_view is not None:
            tensor = self.contact_view.get_contact_force_matrix(clone=False)
            if tensor is not None:
                normals = numpy_value(tensor).reshape(-1,len(CUBES),3)
                impulses = np.linalg.norm(normals,axis=-1).max(axis=0)
        for name, impulse in zip(CUBES, impulses):
            cube, cube_r = self.pose(name)
            previous = self.previous_cubes[name]
            self.previous_cubes[name] = cube
            if previous is None or self.held != 'broom':
                continue
            x, y, z = br.T @ (cube - bp)
            size = CUBE_HALF*np.abs(br.T@cube_r).sum(axis=1)
            brush_min = np.array([.050,-.043,0.])
            brush_max = np.array([.071,.043,.024])
            in_contact_volume = bool(np.all(np.array([x,y,z])+size >= brush_min-.003)
                                     and np.all(np.array([x,y,z])-size <= brush_max+.003))
            distance = np.linalg.norm(cube-previous)
            if impulse > 2e-5:
                samples = self.physx_contacts[name]
                samples['samples'] += 1
                samples['max_impulse_ns'] = max(samples['max_impulse_ns'], float(impulse))
            if (in_contact_volume or impulse > 2e-5) and distance > .00008:
                self.contact[name]['samples'] += 1
                self.contact[name]['travel_near_brush_m'] += float(distance)

    def wait(self, seconds):
        for _ in range(round(seconds/self.physics_dt)):
            self.step()

    def close_gripper(self,arm,hold_measured=False,duration=.14):
        hold = self.joints(arm) if hold_measured else arm.commanded[arm.arm].copy()
        initial = self.grips[arm.index]
        increments = max(1,round(duration/self.physics_dt))
        for step in range(1,increments+1):
            progress = step/increments
            progress = progress*progress*(3-2*progress)
            grip = initial+(CLOSE-initial)*progress
            self.grips[arm.index] = grip
            arm.command(hold,grip)
            self.step()
        self.wait(.36-duration)

    def motion(self, arm, phase, target, orientation, speed=.18, grip=None, *, planned_path=None):
        current = self.joints(arm)
        try:
            if planned_path is None:
                planned = self.curobo_backend.plan_pose(
                    arm.index,current,target,orientation,phase,self.held)
            else:
                planned = np.asarray(planned_path)
                if np.max(np.abs(planned[0]-current))>.030:
                    raise RuntimeError('Measured brush joints changed after contact preflight')
        except RuntimeError as exc:
            if phase.startswith('contact:') or phase in ('approach_stroke', 'lower_brush'):
                raise SweepUnreachable(str(exc)) from exc
            raise
        self.check_motion_path(arm,phase,planned)
        arm.mark(phase)
        start, before_r = arm.pose()
        baseline_speed = speed
        speed, joint_speed, rotation_time, minimum_duration, settle = self.motion_timing(phase, speed)
        distance = float(np.linalg.norm(target-start))
        angle = float(Rotation.from_matrix(orientation @ before_r.T).magnitude())
        joint_distance = float(np.sum(np.linalg.norm(np.diff(planned, axis=0), axis=1)))
        duration = max(minimum_duration,distance/speed,rotation_time*angle,joint_distance/joint_speed)
        start_step = self.step_count
        if grip is not None:
            self.grips[arm.index] = grip
        for _ in execute_path(arm, planned, duration, self.grips[arm.index], settle_steps=settle):
            self.step()
        if speed != baseline_speed:
            self.result.setdefault('executed_timing',[]).append(dict(
                arm=arm.index,phase=phase,steps=self.step_count-start_step,
                baseline_planned_s=max(.28,distance/baseline_speed,.6*angle,joint_distance/1.8)+30/240,
                planned_s=duration+settle/240))
        end, actual_r = arm.pose()
        position_error = float(np.linalg.norm(end-target))
        angle_error = float(Rotation.from_matrix(orientation @ actual_r.T).magnitude())
        can_settle = (phase in ('return_broom_to_table','raise_pan_above_blocks','reposition_pan','grasp_pan')
                      or phase.startswith('contact:'))
        brush_parking_hold = phase=='clear_brush_for_pan' and self.held=='broom'
        can_settle = can_settle or brush_parking_hold
        if phase=='approach_stroke' and self.held=='broom':
            # A short hold lets a loaded wrist settle after fast transit.
            # Do not send any new command or repeat a visible approach.
            broom,rotation = self.pose('broom')
            bristles = broom[2]+BRISTLE_BASE@rotation[2]
            can_settle = bristles.min()>TABLE_Z+.025 and position_error<=.034
        if (self.args.compact_motion and not self.args.hard and self.args.layout_id==44
                and phase=='lower_brush' and self.held=='broom'):
            broom,rotation = self.pose('broom')
            bristles = broom[2]+BRISTLE_BASE@rotation[2]
            can_settle = bristles.min()>=TABLE_Z-.003
        max_settle_error = .034 if phase=='approach_stroke' else .022
        pan_rotation_hold = phase=='reposition_pan' and self.held=='broom_shovel'
        settle_angle = .24 if pan_rotation_hold or brush_parking_hold else .20
        loaded_approach_settle = (self.args.compact_motion and not self.args.hard and self.args.layout_id==44
                                  and can_settle and phase=='approach_stroke')
        if loaded_approach_settle:
            settle_angle = .24
        hard_transit_hold = self.args.hard and (
            (phase == 'approach_stroke' and can_settle)
            or brush_parking_hold
            or phase in ('steady_pan_approach','approach_broom','withdraw_brush','reposition_pan',
                         'raise_pan_above_blocks','place_near_block'))
        if hard_transit_hold:
            can_settle = True
            max_settle_error = max(max_settle_error,.029)
            settle_angle = max(settle_angle,.27)
        if (can_settle and position_error<=max_settle_error and angle_error<=settle_angle
                and (position_error>.014 or angle_error>.14)):
            # Keep the collision-checked hold target while the wrist settles.
            settling_seconds = .18 if pan_rotation_hold or brush_parking_hold or loaded_approach_settle else .12
            if hard_transit_hold:
                settling_seconds = .25
            self.wait(settling_seconds)
            end,actual_r = arm.pose()
            position_error = float(np.linalg.norm(end-target))
            angle_error = float(Rotation.from_matrix(orientation@actual_r.T).magnitude())
        position_limit,angle_limit = .014,.14
        if self.args.hard and brush_parking_hold:
            broom,rotation = self.pose('broom')
            if (broom[2]+BRISTLE_BASE@rotation[2]).min()>TABLE_Z+.056:
                position_limit,angle_limit = .029,.245
                if self.args.compact_motion:
                    angle_limit = .265
        if self.args.compact_motion and self.held=='broom_shovel' and phase=='place_near_block':
            pan,rotation = self.pose('broom_shovel')
            if pan[2]<=TABLE_Z+.0032 and rotation[2,2]>=.994:
                position_limit,angle_limit = .017,.175
        if self.args.compact_motion and phase=='approach_stroke' and self.held=='broom':
            broom,rotation = self.pose('broom')
            if (broom[2]+BRISTLE_BASE@rotation[2]).min()>TABLE_Z+.025:
                position_limit,angle_limit = .018,.180
        if (self.args.compact_motion and not self.args.hard and self.args.layout_id==44
                and phase=='lower_brush' and self.held=='broom'):
            broom,rotation = self.pose('broom')
            edge_height = (broom[2]+BRISTLE_BASE@rotation[2]).min()-TABLE_Z
            if -.003<=edge_height<=.013:
                position_limit = .019
        if self.args.compact_motion and phase=='lift_broom' and self.held=='broom':
            broom,rotation = self.pose('broom')
            if (broom[2]+BRISTLE_BASE@rotation[2]).min()>TABLE_Z+.025:
                position_limit,angle_limit = .016,.165
        if self.args.hard and pan_rotation_hold:
            pan,rotation = self.pose('broom_shovel')
            vertical = rotation[2,:]
            bottom = min(pan[2]+vertical@center-np.abs(vertical)@(np.asarray(size)/2)
                         for _,center,size in PAN_BOXES)
            if bottom > TABLE_Z+.008 and rotation[2,2] > .950:
                position_limit,angle_limit = .030,.280
                if .014 < position_error <= position_limit or .14 < angle_error <= angle_limit:
                    self.result.setdefault('hard_pan_transit_tracking',[]).append(
                        dict(step=self.step_count,position_error_m=position_error,
                             orientation_error_deg=float(np.degrees(angle_error))))
        if self.args.hard and phase.startswith('contact:') and angle_error <= .080:
            broom,rotation = self.pose('broom')
            edge_height = float((broom[2]+BRISTLE_BASE@rotation[2]).min()-TABLE_Z)
            if -.003 <= edge_height <= .014:
                position_limit = .017
                if .014 < position_error <= position_limit:
                    self.result.setdefault('hard_contact_endpoint_tracking',[]).append(
                        dict(phase=phase,step=self.step_count,position_error_m=position_error,
                             bristle_edge_above_table_m=edge_height))
        if position_error > position_limit or angle_error > angle_limit:
            error = f'{phase}: tracking {position_error:.4f} m/{np.degrees(angle_error):.2f} deg'
            if phase.startswith('contact:') or phase=='approach_stroke':
                raise StrokeTrackingError(error,position_error,angle_error)
            if phase=='lower_brush':
                raise SweepUnreachable(error)
            raise RuntimeError(error)

    def home_joint_goal(self,arm,current):
        home = self.parking[arm.index]
        return arm.kine.nearest_equivalent(np.round(home,9),current) if self.args.compact_motion else home

    def home_joint_path(self,arm,current):
        phase = 'return_to_origin'
        goals = [self.home_joint_goal(arm,current)]
        native_goal = np.asarray(self.parking[arm.index])
        if self.args.compact_motion and not np.allclose(goals[0],native_goal):
            goals.append(native_goal)
        for goal in goals:
            try:
                path = self.curobo_backend.plan_joints(arm.index,current,goal,phase)
                self.check_motion_path(arm,phase,path)
                return path
            except RuntimeError as error:
                if not self.args.compact_motion:
                    raise
                direct_error = error
        position,orientation = arm.pose()
        measured = np.eye(4)
        measured[:3,3],measured[:3,:3] = position,orientation
        estimate = measured@np.linalg.inv(arm.kine.fk(self.joints(arm)))@arm.kine.fk(current)
        position,orientation = estimate[:3,3],estimate[:3,:3]
        side = 2*arm.index-1
        for offset in ((0.,0.,.08),(side*.06,-.04,.085),(0.,0.,.14)):
            try:
                lift = self.curobo_backend.plan_pose(arm.index,current,position+offset,orientation,phase)
            except RuntimeError:
                continue
            for goal in goals:
                try:
                    finish = self.curobo_backend.plan_joints(arm.index,lift[-1],goal,phase)
                    path = np.concatenate([lift,finish[1:]])
                    self.check_motion_path(arm,phase,path)
                except RuntimeError:
                    continue
                return path
        raise direct_error

    def go_home(self, arm):
        path = self.home_joint_path(arm,self.joints(arm))
        arm.mark('return_to_origin')
        joint_distance = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
        duration = max(self.return_minimum_duration,joint_distance/self.return_joint_speed)
        start_step = self.step_count
        for _ in execute_path(arm,path,duration,OPEN,settle_steps=self.return_settle_steps):
            self.step()
        if self.return_joint_speed != 1.45:
            self.result.setdefault('executed_timing',[]).append(dict(
                arm=arm.index,phase='return_to_origin',steps=self.step_count-start_step,
                baseline_planned_s=max(.70,joint_distance/1.45)+42/240,
                planned_s=duration+self.return_settle_steps/240))

    def stage_pan(self, close_to_remaining=False):
        pan_p, pan_r = self.pose('broom_shovel')
        brush = self.pose('broom')[0][:2]
        remaining = [name for name in CUBES if not in_pan((pan_p, pan_r), self.pose(name))]
        if not remaining:
            return
        blocks = np.array([self.pose(name)[0][:2] for name in remaining])
        mean = blocks.mean(axis=0)
        position = pan_p+pan_r@PAN_HANDLE
        original_yaw = float(np.arctan2(pan_r[1,0], pan_r[0,0]))
        arms = sorted(self.arms, key=lambda a: np.linalg.norm(position[:2]-a.kine.base[:2,3])
                      - .80*np.linalg.norm(brush-a.kine.base[:2,3]))
        placed = None
        contacts = []
        for arm in arms:
            for pitch in (80, 68, 54):
                for twist in (0., np.pi):
                    grasp_r = rot(original_yaw+twist)@Rotation.from_euler('y', pitch, degrees=True).as_matrix()
                    wrist = position-grasp_r@TCP
                    try:
                        high = self.curobo_backend.plan_pose(arm.index, self.joints(arm), wrist+UP*.065,
                                                              grasp_r, 'approach_pan', None)
                        self.curobo_backend.plan_pose(arm.index, high[-1], wrist,
                                                      grasp_r, 'grasp_pan', None)
                    except RuntimeError as exc:
                        contacts.append(str(exc)[:180])
                        continue
                    self.motion(arm, 'approach_pan', wrist+UP*.065, grasp_r, .16)
                    self.motion(arm, 'grasp_pan', wrist, grasp_r, .09)
                    arm.command(self.joints(arm), CLOSE)
                    self.grips[arm.index] = CLOSE
                    self.wait(.38)
                    self.held = 'broom_shovel'
                    self.motion(arm, 'lift_pan', wrist+UP*.057, grasp_r, .08)
                    actual_p, actual_r = self.pose('broom_shovel')
                    if actual_p[2] < TABLE_Z+.032:
                        raise RuntimeError('Dustpan did not lift through gripper contact')
                    link_p, link_r = arm.pose()
                    relative_p = link_r.T@(actual_p-link_p)
                    relative_r = link_r.T@actual_r
                    placed = arm, relative_p, relative_r
                    break
                if placed:
                    break
            if placed:
                break
        if placed is None:
            raise RuntimeError(f'Dustpan handle unreachable: {contacts[-3:]}')
        arm, relative_p, relative_r = placed
        candidates = []
        preferred_x = -.20 if arm.index == 1 else .20
        headings = (np.pi/2, np.pi/3, 2*np.pi/3, .18, np.pi-.18, -np.pi/2)
        if close_to_remaining:
            headings = tuple(np.linspace(-np.pi,np.pi,16,endpoint=False))
        for heading in headings:
            travel = np.array([np.cos(heading), np.sin(heading)])
            lateral = np.array([-travel[1], travel[0]])
            projections = (blocks-mean)@travel
            for side_shift in (0.,-.04,.04,-.085,.085):
                for ahead in ((.075,.10,.125) if close_to_remaining else (.087,.123)):
                    xy = mean+travel*(max(projections)+ahead)+lateral*side_shift
                    if not (-.34 < xy[0] < .34 and -.25 < xy[1] < .18):
                        continue
                    if np.linalg.norm(xy-brush) < .13:
                        continue
                    score = abs(xy[0]-preferred_x)*.28 + abs(xy[1]+.045) + abs(side_shift)*.45
                    score += (1-np.sin(heading))*.14
                    if close_to_remaining:
                        score += .9*np.max(np.abs((blocks-xy)@lateral))
                        score += .17*np.linalg.norm(xy-pan_p[:2])
                    candidates.append((score, xy, heading+np.pi))
        chosen = None
        for _, xy, yaw in sorted(candidates, key=lambda row: row[0]):
            dst_r = rot(yaw)
            wrist_r = dst_r@relative_r.T
            wrist = np.r_[xy,TABLE_Z+.002] - wrist_r@relative_p
            start = self.joints(arm)
            try:
                high = self.curobo_backend.plan_pose(arm.index, start, wrist+UP*.07,
                                                      wrist_r, 'carry_pan', self.held)
                self.curobo_backend.plan_pose(arm.index, high[-1], wrist,
                                              wrist_r, 'place_pan', self.held)
            except RuntimeError:
                continue
            try:
                self.motion(arm, 'carry_pan', wrist+UP*.07, wrist_r, .12)
                self.motion(arm, 'place_pan', wrist, wrist_r, .065)
            except RuntimeError as exc:
                self.result.setdefault('pan_staging_failures', []).append(str(exc))
                hp, hr = arm.pose()
                op, _ = self.pose('broom_shovel')
                if np.linalg.norm(op - (hp+hr@relative_p)) > .035:
                    raise RuntimeError('Dustpan slipped during placement fallback') from exc
                continue
            chosen = wrist, wrist_r, xy, yaw
            break
        if chosen is None:
            raise RuntimeError('No collision-free staging position for the grasped dustpan')
        _, _, xy, yaw = chosen
        arm.command(self.joints(arm), OPEN)
        self.grips[arm.index] = OPEN
        self.wait(.38)
        self.held = None
        p, r = arm.pose()
        self.motion(arm, 'retreat_pan', p+UP*.065, r, .12)
        self.go_home(arm)
        measured_p, measured_r = self.pose('broom_shovel')
        reposition = dict(arm=arm.index, original_position=pan_p.tolist(),
            intended_xy=xy.tolist(), intended_yaw=yaw, actual_position=measured_p.tolist(),
            actual_yaw=float(np.arctan2(measured_r[1,0],measured_r[0,0])))
        self.result['pan_reposition'] = reposition
        self.result.setdefault('pan_repositions', []).append(reposition)
        if measured_r[2,2] < .98 or np.linalg.norm(measured_p[:2]-xy) > .03:
            raise RuntimeError('Dustpan did not settle at the planned tabletop staging position')

    def blocked_tool_grasps(self,phase,error_prefixes):
        prior = self.args.prior_unreachable
        if not prior:
            return []
        attempts = ROOT/('reports/hard_batch/attempts' if self.args.hard else 'reports/clean_batch/human_attempts')
        sources = sorted(attempts.glob(f'{self.args.layout_id:03d}_*/physics/result.json'),reverse=True)
        targets = []
        for source in dict.fromkeys([prior,*sources[:12]]):
            evidence = json.loads(source.read_text())
            if not str(evidence.get('error','')).startswith(error_prefixes):
                continue
            contact = evidence.get('pan_grasp_contact',{})
            if phase=='grasp_pan' and evidence.get('pan_motion_before_grip_m',1.)<.002:
                travel = contact.get('pan_travel_m',1.)
                grip = contact.get('grip',[0.])
                offset = contact.get('tcp_in_handle_frame_m',[1.,1.,1.])
                narrow_pivot = (not self.args.hard and self.args.layout_id==30 and travel<=.072 and
                                min(grip)>.006 and max(grip)<.012 and abs(offset[1])<.010)
                if (travel<=.045 and min(grip)>=.005) or narrow_pivot:
                    continue
            calls = source.with_name('curobo_planner_calls.jsonl')
            if not calls.is_file():
                continue
            goal = None
            with calls.open() as stream:
                for line in stream:
                    call = json.loads(line)
                    if call['phase']==phase and call['status']=='Success':
                        goal = call['goal_pose_wxyz']
            if goal and goal not in targets:
                targets.append(goal)
        if targets:
            self.result[f'{phase}_blocked_goals'] = targets
        return [(np.asarray(goal[:3]),Rotation.from_quat(np.roll(goal[3:],-1)).as_matrix())
                for goal in targets]

    def grasp_broom(self, required_arm=None):
        bp, br = self.pose('broom')
        grasp_point = (self.args.grip_at_x,BRUSH_GRIP[1],BRUSH_GRIP[2])
        point = bp + br @ grasp_point
        self.broom_pickup_pose = bp.copy(), br.copy()
        yaw = np.arctan2(br[1, 0], br[0, 0])
        pan = self.pose('broom_shovel')[0]
        arms = sorted(self.arms, key=lambda arm: np.linalg.norm(point[:2]-arm.kine.base[:2, 3]) +
                      .6*np.linalg.norm(pan[:2]-arm.kine.base[:2, 3]))
        if required_arm is not None:
            arms = [self.arms[required_arm]]
        elif self.args.arm is not None:
            arms = [self.arms[self.args.arm]]
        failures = []
        pitches = tuple(dict.fromkeys((*self.args.grasp_pitches,35,42,50,90)))
        blocked = self.blocked_tool_grasps('grasp_broom',(
            'RuntimeError: lift_broom:', 'RuntimeError: Brush was not physically lifted',
            'RuntimeError: Brush rolled in the grasp'))
        offsets = (0.,-.24,.24,-.45,.45) if blocked else (0.,-.24,.24)
        prefer_forward = getattr(self,'prefer_forward_grasp',False)
        if prefer_forward:
            offsets = tuple(dict.fromkeys((*offsets,-.45,.45,-.62,.62)))
        orientations = [(pitch,twist+offset) for offset in offsets
                        for pitch in pitches for twist in (0.,np.pi)]
        flip = getattr(self.args,'brush_grasp_flip',None)
        if flip is not None:
            orientations.sort(key=lambda option:(np.cos(option[1])<0.)!=bool(flip))
        elif prefer_forward:
            orientations.sort(key=lambda option:np.cos(option[1])<0.)
        for arm in arms:
            for pitch,twist in orientations:
                rotation = rot(yaw+twist) @ Rotation.from_euler('y', pitch, degrees=True).as_matrix()
                link = point - rotation @ TCP
                if any(np.linalg.norm(link-position)<.030 and
                       Rotation.from_matrix(rotation@previous.T).magnitude()<.16
                       for position,previous in blocked):
                    continue
                high = link + UP*.065
                try:
                    approach = self.curobo_backend.plan_pose(
                        arm.index,self.joints(arm),high,rotation,'approach_broom',None)
                    grasp = self.curobo_backend.plan_pose(
                        arm.index,approach[-1],link,rotation,'grasp_broom',None)
                    lift = self.curobo_backend.plan_pose(
                        arm.index,grasp[-1],high,rotation,'lift_broom','broom')
                    if self.args.compact_motion:
                        self.check_motion_path(arm,'approach_broom',approach)
                        self.check_motion_path(arm,'grasp_broom',grasp)
                        self.check_motion_path(arm,'lift_broom',lift)
                        self.check_brush_grasp_reach(arm,lift[-1],link,rotation,bp,br)
                except RuntimeError as exc:
                    failures.append(str(exc))
                    continue
                self.motion(arm, 'approach_broom', high, rotation, planned_path=approach)
                aligned = np.max(np.abs(grasp[0]-self.joints(arm)))<=.020
                self.motion(arm, 'grasp_broom', link, rotation, speed=.09,
                            planned_path=grasp if aligned else None)
                self.close_gripper(arm)
                self.held = 'broom'
                arm.target = self.held
                measured_joints = self.joints(arm)
                if np.max(np.abs(lift[0]-measured_joints))>.020:
                    try:
                        lift = self.curobo_backend.plan_pose(
                            arm.index,measured_joints,high,rotation,'lift_broom',self.held)
                    except RuntimeError as direct_error:
                        for offset in (UP*.032,UP*.042,np.array([0.,-.018,.035])):
                            try:
                                departure = self.curobo_backend.plan_pose(
                                    arm.index,measured_joints,link+offset,rotation,'lift_broom',self.held)
                                rise = self.curobo_backend.plan_pose(
                                    arm.index,departure[-1],high,rotation,'lift_broom',self.held)
                            except RuntimeError:
                                continue
                            lift = np.concatenate([departure,rise[1:]])
                            break
                        else:
                            raise direct_error
                self.motion(arm,'lift_broom',high,rotation,speed=.11,planned_path=lift)
                lifted, _ = self.pose('broom')
                if lifted[2] < TABLE_Z+.038:
                    raise RuntimeError('Brush was not physically lifted by the fingers')
                link_p, link_r = arm.pose()
                object_p, object_r = self.pose('broom')
                self.brush_link_p = link_r.T @ (object_p-link_p)
                self.brush_link_r = link_r.T @ object_r
                self.result['grasp'] = dict(arm=arm.index, phase='lift_broom',
                    wrist_pitch_deg=pitch, wrist_flip_rad=float(twist), handle_grip_x_m=self.args.grip_at_x,
                    lifted_m=float(lifted[2]-TABLE_Z), grip=vec(arm.robot.get_joint_positions()[arm.grip]).tolist(),
                    brush_up_dot=float(object_r[2,2]), brush_origin_in_link=self.brush_link_p.tolist())
                if object_r[2,2] < .75 or object_p[2] > link_p[2]-.07:
                    raise RuntimeError('Brush rolled in the grasp and cannot be carried with bristles down')
                return arm
        raise RuntimeError(f'No cuRobo brush grasp: {failures[-12:]}')

    def check_brush_grasp_reach(self,arm,joints,wrist,rotation,brush,brush_rotation):
        return

    def brush_target(self, front, yaw, tip, tilt=0.):
        brush_r = rot(yaw) @ Rotation.from_euler('y',tilt,degrees=True).as_matrix()
        brush_p = front - brush_r @ tip
        link_r = brush_r @ self.brush_link_r.T
        return brush_p - link_r @ self.brush_link_p, link_r

    def calibrate_brush_grip(self,arm):
        wrist,orientation = arm.pose()
        position,rotation = self.pose('broom')
        self.brush_link_p = orientation.T@(position-wrist)
        self.brush_link_r = orientation.T@rotation

    def brush_motion(self, arm, phase, front, yaw, speed=.15, *, tip=BRUSH_FRONT, tilt=0.,
                     planned_path=None):
        link_p, link_r = self.brush_target(front,yaw,tip,tilt)
        self.motion(arm,phase,link_p,link_r,speed=speed,planned_path=planned_path)
        actual_object, actual_r = self.pose('broom')
        actual_link, actual_link_r = arm.pose()
        drift = np.linalg.norm(actual_object-(actual_link+actual_link_r@self.brush_link_p))
        angular = Rotation.from_matrix(actual_r @ (actual_link_r @ self.brush_link_r).T).magnitude()
        if drift > .024 or angular > .32:
            if actual_r[2,2] < .68 or np.linalg.norm(actual_object-actual_link) > .26:
                raise RuntimeError(f'Brush lost in {phase}: {drift:.4f} m/{np.degrees(angular):.2f} deg')
            p, r = arm.pose()
            pan_p,_ = self.pose('broom_shovel')
            away = p-pan_p
            away[2] = 0.
            norm = np.linalg.norm(away)
            retreat = away/max(norm,.02)*.055
            recovery = (UP*.06,retreat+UP*.056,np.array([0.,-.05,.070]))
            for delta in recovery:
                try:
                    self.motion(arm,'recover_after_contact',p+delta,r,.075)
                except RuntimeError:
                    continue
                else:
                    break
            else:
                raise SweepUnreachable(f'No retreat route for the still-held brush after {phase}')
            link_p,link_r = arm.pose()
            object_p, object_r = self.pose('broom')
            if object_p[2] < TABLE_Z+.035 or object_r[2,2] < .68:
                raise RuntimeError('Brush failed the physical retention check after recovery')
            self.brush_link_p = link_r.T @ (object_p-link_p)
            self.brush_link_r = link_r.T @ object_r
            raise BrushPoseChanged(f'Brush grip corrected after {phase}: {drift:.4f} m')

    def stroke_geometry(self, start, end, runup=.036):
        difference = end - start
        distance = np.linalg.norm(difference)
        if distance < .002:
            raise RuntimeError('stroke too short for controlled contact')
        heading = difference / distance
        return heading, start - heading*runup, np.arctan2(heading[1], heading[0])

    def clear_pan_rim(self, front_points, yaw, tip, tilt=0., *, pan=None):
        pan_p, pan_r = self.pose('broom_shovel') if pan is None else pan
        tool_r = rot(yaw) @ Rotation.from_euler('y',tilt,degrees=True).as_matrix()
        extent = (.046,.046) if not self.args.hard and self.args.layout_id==30 else (.052,.043)
        corners = np.array([[x,y,0.] for x in (extent[0],.072) for y in (-extent[1],extent[1])])
        for point in front_points:
            local = (point - tool_r@tip - pan_p + corners@tool_r.T) @ pan_r
            x_min, y_min = local[:,:2].min(axis=0)
            x_max, y_max = local[:,:2].max(axis=0)
            if x_min > .054 or x_max < -.068 or y_min > .070 or y_max < -.070:
                continue
            if x_min < -.062 or y_min < -.062 or y_max > .062:
                return False
        return True

    def stroke_tip(self, offset):
        angle = np.deg2rad(offset)
        return np.array([.062+.008*np.cos(angle),-.034*np.sin(angle),0.])

    def clear_brush_landing(self, point, yaw, tip, tilt, cubes):
        rotation = rot(yaw)@Rotation.from_euler('y',tilt,degrees=True).as_matrix()
        origin = point-rotation@tip
        # The broom is a PhysX payload. cuRobo's wrist spheres alone do not
        # detect a loose block under its head, handle, or frame at touchdown.
        parts = ((.046,.071,-.045,.045),(-.007,.046,-.035,.035),
                 (-.080,-.007,-.008,.008))
        for position, orientation in cubes:
            local = rotation.T@(position-origin)
            extent = CUBE_HALF*np.abs(rotation.T@orientation).sum(axis=1)+.002
            for xmin,xmax,ymin,ymax in parts:
                if (xmin<local[0]+extent[0] and local[0]-extent[0]<xmax
                        and ymin<local[1]+extent[1] and local[1]-extent[1]<ymax):
                    return False
        return True

    def clear_brush_flanks(self, points, yaw, tip, tilt, cubes, target):
        if (self.args.hard or self.args.layout_id!=30) and not getattr(
                self,'strict_brush_flank_screening',False):
            return True
        rotation = rot(yaw)@Rotation.from_euler('y',tilt,degrees=True).as_matrix()
        origins = np.asarray(points)-rotation@tip
        for name,(position,_) in zip(CUBES,cubes):
            if name==target:
                continue
            local = (position-origins)@rotation
            x,y,z = local.T
            if np.any((.043<x)&(x<.080)&(.040<np.abs(y))&(np.abs(y)<.064)&(-.015<z)&(z<.031)):
                return False
        return True

    def brush_runups(self, preferred):
        if self.seat_bristles_before_contact:
            return tuple(dict.fromkeys((preferred,.021,.055,.075)))
        return (preferred,)

    def contact_route(self,arm,phase,positions,height,yaw,tip,tilt):
        joints = self.joints(arm)
        routes = []
        for point in positions:
            wrist,orientation = self.brush_target(np.r_[point,TABLE_Z+height],yaw,tip,tilt)
            path = self.curobo_backend.plan_pose(arm.index,joints,wrist,orientation,phase,self.held)
            self.check_motion_path(arm,phase,path)
            routes.append(path if not routes else path[1:])
            joints = path[-1]
        return np.concatenate(routes)

    def plan_brush_approach(self,arm,joints,target,orientation,try_waypoints):
        phase = 'approach_stroke'
        try:
            route = self.curobo_backend.plan_pose(arm.index,joints,target,orientation,phase,self.held)
            self.check_motion_path(arm,phase,route)
            return route
        except RuntimeError as direct_error:
            if not try_waypoints:
                raise
            current,current_orientation = arm.pose()
            halfway = (current+target)/2.
            halfway[2] = max(current[2],target[2])+.025
            options = ((halfway,current_orientation),(target+UP*.065,orientation),(halfway,orientation))
            if self.args.compact_motion and not self.args.hard and self.args.layout_id==44:
                mid_rotation = Rotation.from_matrix(orientation@current_orientation.T).as_rotvec()/2
                neutral = Rotation.from_rotvec(mid_rotation).as_matrix()@current_orientation
                higher = halfway+UP*.085
                options = ((higher,neutral),(higher+np.array([0.,-.055,0.]),neutral),*options)
            if self.args.hard and getattr(self,'screen_brush_approach',False):
                mid_rotation=Rotation.from_matrix(orientation@current_orientation.T).as_rotvec()/2
                neutral=Rotation.from_rotvec(mid_rotation).as_matrix()@current_orientation
                options=((halfway,neutral),*options)
            for point,rotation in options:
                try:
                    first = self.curobo_backend.plan_pose(arm.index,joints,point,rotation,phase,self.held)
                    last = self.curobo_backend.plan_pose(arm.index,first[-1],target,orientation,phase,self.held)
                    route = np.concatenate([first,last[1:]])
                    self.check_motion_path(arm,phase,route)
                except RuntimeError:
                    continue
                return route
            raise direct_error

    @staticmethod
    def brush_withdraw_points(end,heading,height):
        return (np.r_[end,TABLE_Z+height],
                np.r_[end-heading*.025,TABLE_Z+height+.017])

    def stroke(self, arm, name, start, end, height, approach_height=.065, *, runup=.036,
               preferred_configuration=None):
        heading, _, direction = self.stroke_geometry(start,end,runup)
        current = self.joints(arm)
        phase = f'contact:{name}'
        withdraw_height = min(approach_height,self.maximum_brush_withdraw_height)
        def positions(behind,stride,finish):
            distance = np.linalg.norm(finish-behind)
            count = int(np.ceil(distance/stride))
            return [behind+u*(finish-behind) for u in np.linspace(0.,1.,count+1)[1:]]

        stride = self.contact_waypoint_spacing
        strides = (stride,stride*.60) if self.continuous_contact_motion else (stride,)
        runups = self.brush_runups(runup)
        cubes = [self.pose(cube) for cube in CUBES]
        initial_cube = cubes[CUBES.index(name)][0]
        pan = self.pose('broom_shovel')
        audits = []
        chosen = None
        variants = product(self.brush_yaw_offsets,runups,strides,self.brush_pitch_candidates)
        if preferred_configuration is not None:
            offset,runup_m,tilt = preferred_configuration
            preferred = offset,runup_m,stride,tilt
            variants = chain((preferred,), (item for item in variants if item!=preferred))
        blocked_landings = [actual for cube,previous_start,previous_end,actual in
                            getattr(self,'failed_brush_landings',())
                            if cube==name and np.linalg.norm(start-previous_start)<.032
                            and np.linalg.norm(end-previous_end)<.038]
        for offset,runup_m,stride,tilt in variants:
            behind = start-heading*runup_m
            yaw = direction + np.deg2rad(offset)
            tip = self.stroke_tip(offset)
            high = np.r_[behind, TABLE_Z+approach_height]
            low = np.r_[behind, TABLE_Z+height]
            variant = dict(offset=offset,tilt_deg=tilt,runup_m=runup_m)
            if any(actual['offset']==offset and actual['tilt_deg']==tilt and
                   abs(actual['runup_m']-runup_m)<.007 for actual in blocked_landings):
                audits.append(dict(variant,failure='same bristle landing previously obstructed in PhysX'))
                continue
            if self.seat_bristles_before_contact and not self.clear_brush_landing(low,yaw,tip,tilt,cubes):
                audits.append(dict(variant,failure='brush landing overlaps a loose cube'))
                continue
            stroke_points = [np.r_[point,TABLE_Z+height] for point in positions(behind,stride,end)]
            if not self.clear_pan_rim([low,*stroke_points],yaw,tip,tilt):
                audits.append(dict(variant,failure='predicted bristle collision with pan rim'))
                continue
            if not self.clear_brush_flanks(np.linspace(low,np.r_[end,TABLE_Z+height],15),
                                           yaw,tip,tilt,cubes,name):
                audits.append(dict(variant,failure='predicted brush flank contact with another cube'))
                continue
            points = [high,low,*stroke_points]
            keys = ['approach_stroke','lower_brush']+[phase]*len(stroke_points)
            palm_poses = [self.brush_target(point,yaw,tip,tilt) for point in points]
            try:
                q = current
                approach_paths = []
                for (target, orientation), key in zip(palm_poses, keys):
                    if key=='approach_stroke':
                        try_waypoints = (preferred_configuration==(offset,runup_m,tilt) or
                                         getattr(self,'screen_brush_approach',False) and not audits)
                        path = self.plan_brush_approach(arm,q,target,orientation,try_waypoints)
                    else:
                        path = self.curobo_backend.plan_pose(arm.index,q,target,orientation,key,self.held)
                    self.check_motion_path(arm,key,path)
                    if len(approach_paths)<2:
                        approach_paths.append(path)
                    q = path[-1]
                for retreat in self.brush_withdraw_points(end,heading,withdraw_height):
                    wrist,orientation = self.brush_target(retreat,yaw,tip,tilt)
                    try:
                        self.curobo_backend.plan_pose(arm.index,q,wrist,orientation,'withdraw_brush',self.held)
                    except RuntimeError as exc:
                        retreat_error = exc
                    else:
                        break
                else:
                    raise retreat_error
            except RuntimeError as exc:
                audits.append(dict(variant,failure=str(exc)[:400]))
            else:
                chosen = yaw,tip,tilt,stride,behind,approach_paths
                audits.append(dict(variant,passed=True))
                break
        self.result.setdefault('stroke_preflight', []).append(dict(
            step=self.step_count, cube=name, start=start.tolist(), end=end.tolist(),
            runup_m=runup,variants=audits))
        if chosen is None:
            raise SweepUnreachable(f'No sweep route for {name}: {audits[-3:]}')
        yaw,tip,tilt,stride,behind,(approach,lower) = chosen
        approach_error = None
        try:
            self.brush_motion(arm,'approach_stroke',np.r_[behind,TABLE_Z+approach_height],yaw,
                              tip=tip,tilt=tilt,planned_path=approach)
        except StrokeTrackingError as exc:
            recovery_angle = .13
            if self.args.compact_motion and not self.args.hard and self.args.layout_id==44:
                recovery_angle = .24
            if (not self.seat_bristles_before_contact or exc.position_error>.026
                    or exc.angle_error>recovery_angle):
                raise
            approach_error = exc
        current_poses = [self.pose('broom_shovel'),*(self.pose(cube) for cube in CUBES)]
        scene_aligned = all(np.linalg.norm(bp-ap)<=.002 and np.linalg.norm(br-ar)<=.04
                            for (ap,ar),(bp,br) in zip([pan,*cubes],current_poses))
        if approach_error is not None:
            wrist,wrist_rotation = arm.pose()
            broom,broom_rotation = self.pose('broom')
            grip_drift = np.linalg.norm(broom-(wrist+wrist_rotation@self.brush_link_p))
            grip_rotation = Rotation.from_matrix(
                broom_rotation@(wrist_rotation@self.brush_link_r).T).magnitude()
            above_blocks = min(broom[2]+BRISTLE_BASE@broom_rotation[2])>TABLE_Z+.025
            if (not scene_aligned or not above_blocks or grip_drift>.015 or grip_rotation>.18
                    or min(arm.robot.get_joint_positions()[arm.grip])<.005):
                raise approach_error
            self.result.setdefault('brush_approach_tracking',[]).append(
                dict(cube=name,step=self.step_count,position_error_m=approach_error.position_error,
                     grip_drift_m=float(grip_drift)))
        lower_aligned = (approach_error is None and scene_aligned
                         and np.max(np.abs(lower[0]-self.joints(arm)))<=.02)
        lower_error = None
        try:
            self.brush_motion(arm,'lower_brush',np.r_[behind,TABLE_Z+height],yaw,.08,tip=tip,tilt=tilt,
                              planned_path=lower if lower_aligned else None)
        except SweepUnreachable as exc:
            if not self.seat_bristles_before_contact or not str(exc).startswith('lower_brush: tracking'):
                raise
            lower_error = exc
        if self.seat_bristles_before_contact:
            attempts = []
            used_lower_correction = False
            tilt_limit = 13. if self.args.compact_motion else 9.
            for _ in range(4):
                position,rotation = self.pose('broom')
                height_error = (position[2]+BRISTLE_BASE@rotation[2]).min()-TABLE_Z
                attempts.append(float(height_error))
                if lower_error and np.linalg.norm((position+rotation@tip)[:2]-behind)>.018:
                    raise lower_error
                if -.003<=height_error<=.013:
                    self.calibrate_brush_grip(arm)
                    break
                if (len(attempts)==4 or not -.020<height_error<.052
                        or rotation[2,2]<.82
                        or min(arm.robot.get_joint_positions()[arm.grip])<.005):
                    self.result.setdefault('bristle_placement_failures',[]).append(
                        dict(cube=name,step=self.step_count,edge_heights_m=attempts))
                    raise RuntimeError(f'Could not seat bristles for {name}; measured heights {attempts}')
                wrist,orientation = arm.pose()
                vertical_stalled = (height_error>.013 and tilt<tilt_limit and
                                    (lower_error or (len(attempts)>1 and attempts[-2]-height_error<.003)))
                if lower_error and (used_lower_correction or not vertical_stalled):
                    raise lower_error
                if vertical_stalled:
                    # Lower the leading bristle edge about the measured handle pivot.
                    # The wrist need not push the rest of the tool farther down.
                    lever = BRISTLE_BASE[:,0].max()-self.args.grip_at_x
                    tilt = min(tilt_limit,tilt+float(np.degrees((height_error-.007)/lever)))
                    desired = rot(yaw)@Rotation.from_euler('y',tilt,degrees=True).as_matrix()
                    pivot = np.asarray((self.args.grip_at_x,*BRUSH_GRIP[1:]))
                    grasp = orientation.T@(position-wrist)
                    object_in_wrist = orientation.T@rotation
                    wrist_rotation = desired@object_in_wrist.T
                    lowered = position+(rotation-desired)@pivot
                    if lower_error or self.args.compact_motion:
                        front = lowered+desired@tip
                        if (not self.clear_brush_landing(front,yaw,tip,tilt,[self.pose(cube) for cube in CUBES])
                                or not self.clear_pan_rim([front],yaw,tip,tilt)):
                            raise lower_error or SweepUnreachable('Measured bristle correction intersects a cube or the dustpan rim')
                    self.motion(arm,'lower_brush',lowered-wrist_rotation@grasp,wrist_rotation,.055)
                    if lower_error:
                        used_lower_correction = True
                        self.result.setdefault('brush_placement_corrections',[]).append(
                            dict(cube=name,step=self.step_count,pre_correction_height_m=float(height_error)))
                else:
                    correction = float(np.clip(.007-height_error,-.014,.012))
                    self.motion(arm,'lower_brush',wrist+UP*correction,orientation,.055)
        if self.continuous_contact_motion:
            errors = []
            measured_pan = self.pose('broom_shovel')
            end_local = local_coordinates(measured_pan,np.r_[end,TABLE_Z+height])
            finishes = [end]
            if -.040<end_local[0]<.026 and abs(end_local[1])<.040:
                # End earlier in the same lane if the deep path runs into
                # the holder. A trailing cube still has room to enter.
                for distance in (.024,.040):
                    short = end-heading*distance
                    local = local_coordinates(measured_pan,np.r_[short,TABLE_Z+height])
                    if local[0]<=.034 and np.dot(short-start,heading)>.025:
                        finishes.append(short)
            schedules = ((stride,height,end),(stride*.60,height,end),
                         (stride*.33,height,end),(stride*.33,height-.002,end))
            schedules += tuple((stride*.45,height,finish) for finish in finishes[1:])
            schedules = [(*schedule,tilt) for schedule in schedules]
            if self.seat_bristles_before_contact:
                # Seating can shift a compliant grip. Keep the leading edge
                # low while giving the wrist a small, measured pitch choice.
                _,seated_orientation = self.pose('broom')
                level = rot(yaw).T@seated_orientation
                seated_pitch = float(np.degrees(np.arctan2(-level[2,0],level[0,0])))
                if abs(seated_pitch-tilt)>.6 and abs(seated_pitch)<=13.:
                    schedules.extend((stride*.45,height,finish,seated_pitch) for finish in finishes)
                schedules.extend((stride*.45,height+.0025,finish,tilt) for finish in finishes)
            for distance_step,contact_height,finish,contact_pitch in schedules:
                waypoints = positions(behind,distance_step,finish)
                if not self.clear_pan_rim(
                        [np.r_[point,TABLE_Z+contact_height] for point in (behind,*waypoints)],
                        yaw,tip,contact_pitch,pan=measured_pan):
                    continue
                try:
                    path = self.contact_route(arm,phase,waypoints,contact_height,yaw,tip,contact_pitch)
                except RuntimeError as exc:
                    errors.append(str(exc))
                else:
                    break
            else:
                error = errors[-1] if errors else 'all candidates intersect the pan rim'
                raise RuntimeError(f'No plan remains in the measured bristle band for {name}: {error}')
            end = finish
            tilt = contact_pitch
            try:
                self.brush_motion(arm,phase,np.r_[end,TABLE_Z+contact_height],yaw,.09,tip=tip,tilt=tilt,
                                  planned_path=path)
            except StrokeTrackingError as exc:
                broom,rotation = self.pose('broom')
                edge = (broom[2]+BRISTLE_BASE@rotation[2]).min()-TABLE_Z
                cube = self.pose(name)
                travel = float(np.linalg.norm(cube[0][:2]-initial_cube[:2]))
                pan_pose = self.pose('broom_shovel')
                local = local_coordinates(pan_pose,cube[0])
                seated = in_pan(pan_pose,cube)
                on_ramp = .016<local[0]<.056 and abs(local[1])<.038 and .006<local[2]<.026
                advance = float((cube[0][:2]-initial_cube[:2])@heading)
                positioned = (getattr(self,'accept_preparatory_contact',False)
                              and advance>=.030 and advance>=.85*travel)
                self.result.setdefault('contact_tracking_check',[]).append(dict(
                    cube=name,step=self.step_count,travel_m=travel,bristle_height_m=float(edge),
                    end_position_error_m=exc.position_error,end_angle_error_rad=exc.angle_error,
                    cube_in_pan=seated,cube_on_entry_ramp=bool(on_ramp),
                    forward_preparation=bool(positioned)))
                if (exc.position_error>.018 or exc.angle_error>.10 or not -.004<=edge<=.015
                        or travel<.018 or not (seated or on_ramp or positioned)):
                    raise
        else:
            for point in positions(behind,stride,end):
                self.brush_motion(arm,phase,np.r_[point,TABLE_Z+height],yaw,.09,tip=tip,tilt=tilt)
        step = self.step_count
        direct,backward = self.brush_withdraw_points(end,heading,withdraw_height)
        try:
            self.brush_motion(arm,'withdraw_brush',direct,yaw,.10,tip=tip,tilt=tilt)
        except RuntimeError:
            if self.step_count!=step:
                raise
            self.brush_motion(arm,'withdraw_brush',backward,yaw,.10,tip=tip,tilt=tilt)

    def sweep_one(self, arm, name):
        pan = self.pose('broom_shovel')
        center, orientation = pan
        forward, lateral = orientation[:2, 0], orientation[:2, 1]
        cube = self.pose(name)[0]
        local = local_coordinates(pan, cube)
        route = dict(step=self.step_count, cube=name, initial_pan_local=local.tolist())
        self.result.setdefault('strokes', []).append(route)
        lane = float(np.clip(local[1], -.015, .015))
        entry = center[:2] + lateral*lane
        outside = entry + forward*(PAN_MOUTH_X+.072)
        if local[0] < -.005 or abs(local[1]) > .060:
            if local[0] < PAN_MOUTH_X+.018 and abs(local[1]) < .082:
                lateral_side = -1. if local[1] < 0 else 1.
                clear = center[:2] + forward*local[0] + lateral*lateral_side*.115
                self.stroke(arm, name, cube[:2], clear, .003)
                cube = self.pose(name)[0]
            self.stroke(arm, name, cube[:2], outside, .003)
            cube = self.pose(name)[0]
            center, orientation = self.pose('broom_shovel')
            forward, lateral = orientation[:2, 0], orientation[:2, 1]
            lane = float(np.clip(local_coordinates((center, orientation), cube)[1], -.015, .015))
            entry = center[:2]+lateral*lane
        before = self.pose(name)[0]
        before_local = local_coordinates(self.pose('broom_shovel'), before)
        if abs(before_local[1]) > .062:
            raise SweepUnreachable('Block remains outside the dustpan entrance lane')
        destination = entry-forward*.025
        entry_start = entry + forward*max(float(before_local[0]), .015)
        self.stroke(arm, name, entry_start, destination, .007)
        route['final_pan_local'] = local_coordinates(self.pose('broom_shovel'), self.pose(name)[0]).tolist()
        print('stroked', name, route, flush=True)

    def sweep(self, arm):
        for _ in range(9):
            pan = self.pose('broom_shovel')
            remaining = [name for name in CUBES if not in_pan(pan, self.pose(name))]
            if not remaining:
                return
            remaining.sort(key=lambda name: np.linalg.norm(self.pose(name)[0][:2]-pan[0][:2]))
            errors = {}
            for name in remaining:
                try:
                    self.sweep_one(arm, name)
                except PanReseatNeeded:
                    raise
                except BrushPoseChanged as exc:
                    self.result.setdefault('brush_recoveries', []).append(dict(name=name, message=str(exc)))
                except SweepUnreachable as exc:
                    errors[name] = str(exc)
            if len(errors) == len(remaining):
                raise SweepUnreachable(f'No remaining block reachable by arm {arm.index}: {errors}')
        raise SweepUnreachable('At least one target remains outside the dustpan after sweep retries')

    def brush_placement_yaws(self, pickup_yaw, current_yaw):
        return (pickup_yaw,)

    def release(self, arm, transfer=False):
        brush_p,brush_r = self.pose('broom')
        pan_p, _ = self.pose('broom_shovel')
        current_yaw = np.arctan2(brush_r[1,0], brush_r[0,0])
        if transfer:
            candidates = [(x, y, yaw) for x,y in ((0.,-.21),(.055,-.18),(-.055,-.18),(0.,-.12))
                          for yaw in (np.pi/2, -np.pi/2, current_yaw)]
        else:
            x = -.26 if arm.index == 0 else .26
            pickup, pickup_r = self.broom_pickup_pose
            pickup_yaw = np.arctan2(pickup_r[1,0], pickup_r[0,0])
            candidates = [(pickup[0],pickup[1],yaw)
                          for yaw in self.brush_placement_yaws(pickup_yaw,current_yaw)] + [
                (tx, ty, yaw) for tx,ty in ((x,-.20),(x,-.12),(x*.55,-.22),(0.,-.19),
                                            (x*1.34,-.16),(x*1.20,-.28),(x,-.29),(x*1.3,-.055))
                for yaw in (current_yaw, np.pi/2, -np.pi/2)]
            if self.args.compact_motion:
                side = 2*arm.index-1
                nearby = [(*np.add(brush_p[:2],offset),current_yaw)
                          for offset in ((0.,0.),(side*.075,-.07),(side*.105,-.025),(0.,-.095))]
                candidates.extend(nearby)
        others = [self.pose(name)[0][:2] for name in COLOR if name != 'broom']
        chosen = None
        for x, y, yaw in candidates:
            target = np.array([x, y, TABLE_Z+.003])
            if any(np.linalg.norm(target[:2]-p) < (.125 if np.allclose(p,pan_p[:2]) else .075)
                   for p in others):
                continue
            end = target+rot(yaw)@BRUSH_FRONT
            try:
                q = self.joints(arm)
                for z in (.07, 0.):
                    point, orientation = self.brush_target(end+UP*z, yaw, BRUSH_FRONT)
                    plan = self.curobo_backend.plan_pose(arm.index, q, point, orientation,
                                                        'return_broom_to_table', self.held)
                    if self.args.compact_motion:
                        self.check_motion_path(arm,'return_broom_to_table',plan)
                    q = plan[-1]
                if self.args.compact_motion and not transfer:
                    retreat = self.curobo_backend.plan_pose(arm.index,q,point+UP*.075,orientation,
                                                            'retreat_after_release')
                    self.home_joint_path(arm,retreat[-1])
            except RuntimeError:
                continue
            try:
                for dz in (.07, 0.):
                    self.brush_motion(arm, 'return_broom_to_table', end+UP*dz, yaw)
            except RuntimeError as exc:
                self.result.setdefault('brush_release_failures', []).append(str(exc))
                wp,wr = arm.pose()
                bp,_ = self.pose('broom')
                if np.linalg.norm(bp-(wp+wr@self.brush_link_p)) > .04:
                    raise RuntimeError('Brush slipped during tabletop return') from exc
                continue
            chosen = end, yaw
            break
        if chosen is None:
            raise RuntimeError('No reachable free tabletop location to return the brush')
        arm.command(self.joints(arm), OPEN)
        self.grips[arm.index] = OPEN
        self.wait(.3)
        arm.target = self.held = None
        p, r = arm.pose()
        self.motion(arm, 'retreat_after_release', p+UP*.075, r)
        self.go_home(arm)
        if transfer:
            self.result.setdefault('brush_transfers', []).append(dict(from_arm=arm.index,
                to_arm=1-arm.index, step=self.step_count, position=self.pose('broom')[0].tolist()))

    def validate_success(self):
        observations = []
        for _ in range(12):
            self.wait(.10)
            pan = self.pose('broom_shovel')
            observations.append({name: dict(inside=in_pan(pan, self.pose(name)),
                speed=float(np.linalg.norm(vec(self.native_objects[name].get_linear_velocity()))))
                for name in CUBES})
        final_positions = {name: local_coordinates(self.pose('broom_shovel'), self.pose(name)[0]).tolist()
                           for name in CUBES}
        strict = all(row[name]['inside'] and row[name]['speed'] < .025
                     for row in observations for name in CUBES)
        contacted = all(self.contact[name]['samples'] >= 2 and
                        self.contact[name]['travel_near_brush_m'] > .006 for name in CUBES)
        home_error = [self.joints(arm)-position for arm,position in zip(self.arms,self.parking)]
        if self.args.compact_motion:
            self.result['return_joint_turns'] = np.rint(np.asarray(home_error)/(2*np.pi)).astype(int).tolist()
            home_error = [np.angle(np.exp(1j*error)) for error in home_error]
        arm_return = float(np.max(np.abs(home_error))) < .055
        pan_pos, pan_rot = self.pose('broom_shovel')
        pan_upright = pan_rot[2,2] > .99 and abs(pan_pos[2]-TABLE_Z) < .008
        self.result.update(win_window=observations, brush_contact=self.contact,
                           physx_brush_contacts=self.physx_contacts, strict_success=strict,
                           arm_at_origin=arm_return, pan_upright=bool(pan_upright),
                           final_pan_local=final_positions, final_state=self.snapshot())
        if not strict or not contacted or not arm_return or not pan_upright:
            raise RuntimeError('Stable containment, brush interaction, pan support, or robot return failed')
        from env.reward_manager.reward_manager import RewardManager
        reward = RewardManager(self.native_env.num_envs)
        reward.initialize(self.native_env)
        reward.func_parser.pre_state = self.native_env.reward_manager.func_parser.pre_state
        reward.func_parser.robot_origin_endpose = self.native_env.reward_manager.func_parser.robot_origin_endpose
        reward.func_parser.icl022_contains_blocks = lambda _: float(strict)
        reward.final_check([reward.is_not_lift(label='broom_shovel', z_threshold=.01),
                            reward.is_axis_up(label='broom_shovel', axis=[0, 0, 1], threshold=5),
                            reward.all_robot_back_to_origin(), ('icl022_contains_blocks', {})])
        score = reward.get_reward()
        self.result['robodojo_reward'] = score
        if score != [1.0]:
            raise RuntimeError(f'RoboDojo task reward failed: {score}')
        self.result['success'] = True

    def run(self):
        self.open_recording()
        if self.args.replay:
            with open_replay_controls(self.args.replay) as source:
                for line in source:
                    self.step(json.loads(line))
            self.validate_success()
            return
        self.wait(.45)
        if self.args.stage_pan:
            self.stage_pan()
        arm = self.grasp_broom()
        for stage in range(2 if self.args.restage_pan else 1):
            try:
                try:
                    self.sweep(arm)
                except PanReseatNeeded:
                    raise
                except SweepUnreachable:
                    previous = arm.index
                    self.release(arm, transfer=True)
                    arm = self.grasp_broom(required_arm=1-previous)
                    self.sweep(arm)
            except SweepUnreachable:
                if not self.args.restage_pan or stage:
                    raise
                self.release(arm)
                self.stage_pan(close_to_remaining=True)
                arm = self.grasp_broom()
            else:
                self.release(arm)
                self.validate_success()
                return
        raise RuntimeError('Sweep did not complete after pan staging')

    def close(self):
        try:
            if self.recorder:
                self.recorder.close()
                self.result['camera_videos'] = self.recorder.camera_videos
                self.result['video_frames'] = self.frame_count
            if self.modalities:
                self.modalities.close()
        finally:
            for stream in (self.video_index, self.trajectory, self.control_log):
                if stream:
                    stream.close()
            if self.native_env is not None and self.session is None:
                self.contact_view = None
                self.native_env.close()
                self.native_env = None


def main(arguments=None,session=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--layout-id', type=int, choices=range(75), required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--record', action='store_true')
    parser.add_argument('--hard', action='store_true')
    parser.add_argument('--compact-motion', action='store_true')
    parser.add_argument('--layout-reference', type=Path)
    parser.add_argument('--skip-review-adjustment', action='store_true')
    parser.add_argument('--stage-pan', action='store_true')
    parser.add_argument('--restage-pan', action='store_true')
    parser.add_argument('--asset-profile', choices=('baseline','beveled'), default='baseline')
    parser.add_argument('--arm', type=int, choices=(0, 1))
    parser.add_argument('--grasp-pitches', type=int, nargs='+', default=[80, 67, 90, 55])
    parser.add_argument('--brush-grasp-flip',type=int,choices=(0,1))
    parser.add_argument('--pan-grasp-pitches',type=int,nargs='+',default=[80,68,55])
    parser.add_argument('--lift-pan-first',action='store_true')
    parser.add_argument('--near-sweep-first',action='store_true')
    parser.add_argument('--grip-at-x', type=float, default=BRUSH_GRIP[0])
    parser.add_argument('--diagnostic-layout', type=Path)
    parser.add_argument('--layout-shift-m', type=float, nargs=2, default=(0.,0.))
    parser.add_argument('--layout-pan-yaw-deg',type=float,default=0.)
    parser.add_argument('--layout-broom-yaw-deg',type=float,default=0.)
    parser.add_argument('--prior-unreachable', type=Path)
    parser.add_argument('--layout-object',choices=(*CUBES,'broom','broom_shovel'))
    parser.add_argument('--layout-translations',type=Path)
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--recheck-physical', action='store_true')
    parser.add_argument('--resume-pan-retreat',action='store_true')
    parser.add_argument('--resume-tool-return',action='store_true')
    parser.add_argument('--resume-held-sweep',action='store_true')
    parser.add_argument('--legacy-contact-reporting', action='store_true')
    parser.add_argument('--restore-replay-state', action='store_true')
    parser.add_argument('--startup-probe',action='store_true')
    args = parser.parse_args(arguments)
    if args.record and session is not None and session.env is not None and not args.startup_probe:
        parser.error('recording requires a fresh scene and render products for frame zero')
    object_translations = None
    if args.hard and not (args.replay or args.diagnostic_layout or args.layout_reference or args.skip_review_adjustment):
        correction_file = ROOT/'inputs/hard/reachability_corrections.json'
        corrections = json.loads(correction_file.read_text()) if correction_file.is_file() else {}
        selected = corrections.get(f'{args.layout_id:03}')
        if selected:
            object_translations = selected.get('object_translations_m')
            args.layout_shift_m = selected.get('translation_m',(0.,0.))
            args.layout_object = selected.get('object')
            args.layout_pan_yaw_deg = args.layout_broom_yaw_deg = 0.
            args.prior_unreachable = ROOT/selected['evidence']
            if args.layout_object=='broom_shovel':
                args.layout_pan_yaw_deg = selected['yaw_degrees']
            if args.layout_object=='broom':
                args.layout_broom_yaw_deg = selected['yaw_degrees']
    if args.layout_translations:
        if (args.hard or args.replay or args.record or args.layout_object or any(args.layout_shift_m)
                or args.layout_broom_yaw_deg):
            parser.error('A per-object clean correction cannot be combined with another layout correction')
        translation_file = args.layout_translations.resolve()
        translation_file.relative_to(ROOT)
        object_translations = json.loads(translation_file.read_text())
        if not isinstance(object_translations,dict) or not object_translations:
            parser.error('A per-object layout correction must move at least one object')
    adjustments = (*args.layout_shift_m,args.layout_pan_yaw_deg,args.layout_broom_yaw_deg)
    if not np.isfinite(adjustments).all():
        parser.error('layout adjustments require finite values')
    has_layout_adjustment = any(adjustments) or bool(object_translations)
    if args.layout_object and not has_layout_adjustment:
        parser.error('a named layout object requires a nonzero layout adjustment')
    if args.layout_pan_yaw_deg and (
            (args.layout_object!='broom_shovel' and 'broom_shovel' not in (object_translations or {}))
            or abs(args.layout_pan_yaw_deg)>12.):
        parser.error('dustpan yaw adjustment requires the dustpan as the selected object and is limited to 12 degrees')
    if args.layout_broom_yaw_deg and (
            args.layout_object!='broom' or abs(args.layout_broom_yaw_deg)>10.):
        parser.error('broom yaw adjustment requires the broom as the selected object and is limited to 10 degrees')
    if args.resume_pan_retreat and (not args.replay or args.record):
        parser.error('pan retreat recovery first requires a saved unrecorded physical rollout')
    if args.resume_tool_return and (not args.replay or args.record or args.resume_pan_retreat):
        parser.error('tool-return recovery requires a saved physics prefix and independent recording')
    if args.resume_held_sweep and (not args.replay or args.record or args.resume_tool_return
                                    or args.resume_pan_retreat):
        parser.error('sweep continuation requires a saved physics prefix and independent recording')
    if args.restore_replay_state and not args.replay:
        parser.error('initial-state restore requires a saved physics episode')
    if args.startup_probe and not args.record:
        parser.error('the startup probe requires recording')
    if not -.067 <= args.grip_at_x <= -.013:
        parser.error('brush grip must stay on the handle')
    args.output_dir = args.output.resolve()
    args.output_dir.relative_to(ROOT)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    args.seed = (122000 if args.hard else 22000)+args.layout_id
    args.layout_root = ROOT/('layouts/hard' if args.hard else 'layouts')
    source = args.layout_root/'source'/f'{args.layout_id:03d}.json'
    layout = args.layout_root/'official'/source.name
    if args.diagnostic_layout is not None:
        if args.record or args.replay:
            parser.error('diagnostic layouts are physics-only')
        args.diagnostic_layout.resolve().relative_to(ROOT)
        layout = args.diagnostic_layout
    if args.replay:
        args.replay = args.replay.resolve()
        args.replay.relative_to(ROOT)
        physical = json.loads((args.replay/'result.json').read_text())
        args.physics_source = physical
        args.asset_profile = physical.get('asset_profile', 'baseline')
        args.grip_at_x = physical.get('grip_at_x',args.grip_at_x)
        args.grasp_pitches = physical.get('grasp_pitches',args.grasp_pitches)
        args.pan_grasp_pitches = physical.get('pan_grasp_pitches',args.pan_grasp_pitches)
        args.legacy_contact_reporting |= 'physx_bristle_contacts' in physical
        preliminary = args.recheck_physical and all(physical.get(field) for field in
            ('strict_success','arm_at_origin','pan_upright'))
        if (args.recheck_physical and not preliminary and physical.get('result_complete')
                and physical.get('arm_at_origin') and physical.get('pan_upright')
                and physical.get('error')==
                'RuntimeError: Stable containment, brush interaction, pan support, or robot return failed'):
            ends = physical['final_state']['objects']
            measured = {name:(np.asarray(pose['position']),Rotation.from_quat(
                np.roll(pose['quaternion_wxyz'],-1)).as_matrix()) for name,pose in ends.items()}
            contacts = physical['brush_contact']
            window = physical['win_window']
            preliminary = (len(window)>=12 and all(
                in_pan(measured['broom_shovel'],measured[name]) and contacts[name]['samples']>=2
                and contacts[name]['travel_near_brush_m']>.006
                and all(sample[name]['speed']<.025 for sample in window) for name in CUBES))
        interrupted_retreat = (args.resume_pan_retreat and physical.get('result_complete')
                               and not physical.get('success') and
                               physical.get('error','').startswith('RuntimeError: retreat_steady_pan:') and
                               physical.get('events') and
                               physical['events'][-1]['phase']=='retreat_steady_pan')
        if args.resume_pan_retreat and not interrupted_retreat:
            parser.error('retreat recovery requires evidence of a completed sweep and failed pan-arm retreat')
        interrupted_return = False
        if args.resume_tool_return or args.resume_held_sweep:
            technique = physical.get('technique',{})
            ends = physical.get('incomplete_state',{}).get('objects',{})
            if (physical.get('result_complete') and not physical.get('success') and
                    set(technique.get('acquired',{}))=={'pan','brush'} and not technique.get('released')):
                if all(name in ends for name in (*CUBES,'broom_shovel')):
                    poses = {name:(np.asarray(item['position']),Rotation.from_quat(
                        np.roll(item['quaternion_wxyz'],-1)).as_matrix()) for name,item in ends.items()}
                    contained = sum(in_pan(poses['broom_shovel'],poses[name]) for name in CUBES)
                    interrupted_return = 0<contained<3 if args.resume_held_sweep else contained==3
                    if (args.resume_held_sweep and args.compact_motion and contained==0
                            and physical.get('resume_with_tools_held')):
                        interrupted_return = True
                elif args.resume_held_sweep and str(physical.get('error','')).startswith(
                        'RuntimeError: clear_brush_for_pan: tracking'):
                    interrupted_return = bool(technique.get('swept') and physical.get('pan_stroke_checks'))
            if not interrupted_return:
                parser.error('continuation requires evidence of previously contained blocks and both tools held')
        if ((not physical.get('success') and not preliminary and not interrupted_retreat
             and not interrupted_return)
                or physical.get('diagnostic_layout') or physical.get('layout_id')!=args.layout_id
                or physical.get('source_id')!=json.loads(source.read_text())['source_id']):
            parser.error('replay requires a successful physical attempt for the same human layout')
    layout_bytes = (args.replay/'layout.json').read_bytes() if args.replay else layout.read_bytes()
    adjustment = physical.get('layout_adjustment') if args.replay else None
    if args.layout_reference:
        if args.replay or args.record or args.diagnostic_layout or has_layout_adjustment:
            parser.error('A layout reference is for a new physical trial with a fixed layout')
        reference=args.layout_reference.resolve()
        reference.relative_to(ROOT)
        prior=json.loads((reference/'result.json').read_text())
        layout_bytes=(reference/'layout.json').read_bytes()
        if (not prior.get('success') or prior.get('source_id')!=json.loads(source.read_text())['source_id']
                or prior.get('layout_sha256')!=hashlib.sha256(layout_bytes).hexdigest()):
            parser.error('Reference layout must come from the same accepted human episode')
        from validate_clean import check_initial_layout
        check_initial_layout(prior,json.loads(layout_bytes))
        adjustment=prior.get('layout_adjustment')

    if args.replay is None and has_layout_adjustment:
        prior_path = args.prior_unreachable
        if not prior_path or np.linalg.norm(args.layout_shift_m) > translation_limit(args.layout_object)+.000001:
            parser.error('layout shifts require prior unreachable evidence and must fit the source correction limit')
        prior_path=prior_path.resolve()
        prior_path.relative_to(ROOT)
        prior=json.loads(prior_path.read_text())
        failure=str(prior.get('error','')).lower()
        retry_failures = ' '.join(
            str(item.get('error','')).lower() for item in prior.get('human_sweep_retries',[]))
        documented_failure = any(word in failure for word in (
            'unreachable','curobo','staging position','sweep route','grasp_pan: tracking',
            'steady_pan_approach: tracking','dustpan holding attempt',
            'no plan remains in the measured bristle band','overlapping workspace'))
        if args.hard:
            documented_failure = documented_failure or any(word in retry_failures for word in (
                'official brush ik rejected','curobo pose planning failed',
                'carried dustpan path intersects'))
        if prior.get('layout_id') != args.layout_id or prior.get('success') or not documented_failure:
            parser.error('prior result must show a reachability failure for the same person')
        dx,dy=args.layout_shift_m
        configured_layout = json.loads(layout_bytes)
        if object_translations:
            spec = apply_object_translations(configured_layout,object_translations)
            if args.layout_pan_yaw_deg:
                apply_layout_adjustment(spec,(0.,0.),'broom_shovel',args.layout_pan_yaw_deg)
        else:
            spec = apply_layout_adjustment(configured_layout,(dx,dy),args.layout_object,
                                           args.layout_pan_yaw_deg or args.layout_broom_yaw_deg)
        adjustment=dict(translation_m=[dx,dy,0.],justification='reachability failure on this human layout',
                        object=args.layout_object,prior_result=str(prior_path.relative_to(ROOT)),
                        original_sha256=hashlib.sha256(layout_bytes).hexdigest())
        if object_translations:
            adjustment['object_translations_m'] = object_translations
        if args.layout_pan_yaw_deg:
            adjustment['pan_yaw_deg'] = args.layout_pan_yaw_deg
        if args.layout_broom_yaw_deg:
            adjustment['broom_yaw_deg'] = args.layout_broom_yaw_deg
        layout_bytes=(json.dumps(spec,indent=2)+'\n').encode()
    (args.output_dir/'layout.json').write_bytes(layout_bytes)
    (args.output_dir/'source_layout.json').write_bytes(source.read_bytes())
    result_path = args.output_dir/'result.json'
    result = dict(success=False, result_complete=False, events=[], seed=args.seed, layout_id=args.layout_id,
                  source_id=json.loads(source.read_text())['source_id'], layout_sha256=hashlib.sha256(layout_bytes).hexdigest(),
                  record=args.record, replay=str(args.replay) if args.replay else None,
                  asset_profile=args.asset_profile, layout_adjustment=adjustment, grip_at_x=args.grip_at_x,
                  grasp_pitches=args.grasp_pitches,
                  pan_grasp_pitches=args.pan_grasp_pitches,
                  collector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  legacy_contact_reporting=args.legacy_contact_reporting,
                  restore_replay_state=args.restore_replay_state,
                  diagnostic_layout=str(args.diagnostic_layout) if args.diagnostic_layout else None)
    if args.compact_motion:
        result['arm_motion_protocol'] = 'compact_motion_v1'
    if args.hard:
        result['suite'] = 'hard'
    atomic_json(result_path, result)
    episode = app = None
    try:
        gpu = selection_for(args.gpu)
        args.cuda_gpu = gpu['cuda_gpu']
        app = session.app if session is not None else None
        if app is None:
            app = launch_official_app(REPO,args.gpu,gpu_selection=gpu,isolate_cuda=True,
                extra_kit_args='--/app/settings/persistent=false --/app/extensions/registryEnabled=false')
            if session is not None:
                session.app = app
        print('Isaac app ready',flush=True)
        episode = Episode(args,app,json.loads(layout_bytes),result,session)
        print('Official task and planner ready', flush=True)
        if args.startup_probe:
            episode.open_recording()
            episode.wait(.30)
            result['startup_probe_complete'] = True
        else:
            episode.run()
    except Exception as exc:
        result['success'] = False
        result['error'] = f'{type(exc).__name__}: {exc}'
        traceback.print_exc()
    finally:
        if episode is not None:
            result['steps'] = episode.step_count
            try:
                episode.close()
            except Exception as exc:
                result.update(success=False, cleanup_error=str(exc))
                traceback.print_exc()
        if result['success'] and args.record:
            try:
                from task_packages.T32_sort_blocks_size.tools.t32_dataset import validate_modalities
                result['dataset_validation'] = validate_modalities(args.output_dir, result)
            except Exception as exc:
                result.update(success=False, dataset_error=str(exc))
                traceback.print_exc()
        result['result_complete'] = True
        atomic_json(result_path, result)
    code = 0 if result['success'] or result.get('startup_probe_complete') else 1
    if app is not None and session is None:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    return code


if __name__ == '__main__':
    raise SystemExit(main())
