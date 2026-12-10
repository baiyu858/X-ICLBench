"""Shared X5 position control and synchronized episode capture."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
from core.common.camera_profile import RESOLUTION

class X5ArmExpert:

    def __init__(self, env, index):
        from core.common.asset_paths import asset_root
        import numpy as np
        from isaacsim.core.prims import RigidPrim
        from core.common.x5_kinematics import X5Kinematics
        self.env = env
        self.index = index
        self.robot = env.robots[index]
        self.names = list(self.robot.dof_names)
        self.arm = [self.names.index(f'joint{i}') for i in range(1, 7)]
        self.grip = [self.names.index('joint7'), self.names.index('joint8')]
        cfg = env.configs[index]
        self.kine = X5Kinematics(asset_root(env.repo) / 'Robots/x5/X5A.urdf', cfg['default_root_pos'], cfg['default_root_rot'])
        self.ee = RigidPrim(prim_paths_expr=f'/World/Robot_{index}/link6', name=f'expert_ee_{index}')
        self.ee.initialize()
        self.finger_views = {}
        for link in ('link7', 'link8'):
            view = RigidPrim(prim_paths_expr=f'/World/Robot_{index}/{link}', name=f'expert_{link}_{index}')
            view.initialize()
            self.finger_views[link] = view
        self.phase = 'outside_frame'
        self.target = None
        self.commanded = self.robot.get_joint_positions().copy()
        self.tcp = np.array([0.151, 0, -0.000244])
        self.world_reflection = np.diag([-1.0, 1.0, 1.0]) if index == 1 else np.eye(3)
        self.tool_reflection = np.diag([1.0, -1.0, 1.0]) if index == 1 else np.eye(3)

    def pose(self):
        import numpy as np
        from scipy.spatial.transform import Rotation
        (p, q) = self.ee.get_world_poses()
        return (p[0], Rotation.from_quat(np.roll(q[0], -1)).as_matrix())

    def command(self, q, grip=0.044):
        from isaacsim.core.utils.types import ArticulationAction
        self.commanded = self.robot.get_joint_positions().copy()
        self.commanded[self.arm] = q
        self.commanded[self.grip] = grip
        self.robot.apply_action(ArticulationAction(joint_positions=self.commanded))

    def move(self, pos, rot, seconds=2.0, grip=0.044, cartesian=True):
        from core.common.curobo_execution import move
        yield from move(self, pos, rot, seconds, grip, cartesian)

    def move_joints(self, goal, seconds=2.0, grip=0.044):
        from core.common.curobo_execution import move_joints
        yield from move_joints(self, goal, seconds, grip)

    def park(self):
        self.mark('exit_frame')
        yield from self.move_joints(self.env.parking[self.index], seconds=1.8)
        self.mark('outside_frame')

    def mark(self, phase):
        self.phase = phase
        item = {'arm': self.index, 'target': self.target, 'phase': phase, 'step': self.env.step_count}
        self.env.result['events'].append(item)
        print('[EXPERT] ' + json.dumps(item), flush=True)

    def servo_object(self, target_tip, seconds):
        """Full 3D measured-axis feedback, without planar Euler decomposition."""
        import numpy as np
        from scipy.spatial.transform import Rotation
        from core.common.x5_kinematics import solve_servo_increment
        state = self.env.tube_state(self.target)
        tip0 = np.asarray(state['tip'])
        axis0 = np.asarray(state['axis'])
        axis0 /= np.linalg.norm(axis0)
        target = np.asarray(target_tip, float)
        up = np.array([0.0, 0.0, 1.0])
        rotation_to_up = Rotation.align_vectors(up.reshape(1, 3), axis0.reshape(1, 3))[0].as_rotvec()
        dt = 4 / 240
        position_step = 0.002
        angle_step = 0.008
        duration = max(seconds, 1.5 * np.linalg.norm(target - tip0) / (position_step / dt * 0.9), 1.5 * np.linalg.norm(rotation_to_up) / (angle_step / dt * 0.9))
        count = max(1, int(np.ceil(duration / dt)))
        converged = 0
        start = self.env.step_count
        position_tolerance = float(getattr(self.env, 'servo_position_tolerance_m', 0.0015))
        angle_tolerance = float(getattr(self.env, 'servo_axis_tolerance_deg', 1.0))
        grasp_relative_start = None
        maximum_grasp_drift = 0.0
        for tick in range(count + 120):
            state = self.env.tube_state(self.target)
            tip = np.asarray(state['tip'])
            axis = np.asarray(state['axis'])
            axis /= np.linalg.norm(axis)
            (ep, er) = self.pose()
            relative = er.T @ (tip - ep)
            grasp_offset = float(getattr(self.env, 'grasp_offset_m', 0.1))
            grasp_relative = er.T @ (tip + grasp_offset * axis - ep)
            if grasp_relative_start is None:
                grasp_relative_start = grasp_relative.copy()
            grasp_drift = float(np.linalg.norm(grasp_relative - grasp_relative_start))
            maximum_grasp_drift = max(maximum_grasp_drift, grasp_drift)
            if grasp_drift > 0.02:
                self.env.result.setdefault('grasp_failures', []).append({'phase': self.phase, 'step': self.env.step_count, 'grasp_point_drift_m': grasp_drift})
                raise RuntimeError(f'Grasp point slipped {grasp_drift * 1000:.3f} mm relative to the gripper (limit 20 mm)')
            error = float(np.linalg.norm(target - tip))
            angle = float(np.degrees(np.arccos(np.clip(axis @ up, -1, 1))))
            if tick >= count:
                converged = converged + 1 if error <= position_tolerance and angle <= angle_tolerance else 0
                if converged >= 3:
                    break
            u = min(1.0, (tick + 1) / count)
            u = u * u * (3 - 2 * u)
            desired_tip = tip0 + (target - tip0) * u
            desired_axis = Rotation.from_rotvec(rotation_to_up * u).apply(axis0)
            delta = Rotation.align_vectors(desired_axis.reshape(1, 3), axis.reshape(1, 3))[0].as_rotvec()
            magnitude = np.linalg.norm(delta)
            if magnitude > angle_step:
                delta *= angle_step / magnitude
            desired_rotation = Rotation.from_rotvec(delta).as_matrix() @ er
            translation = desired_tip - tip
            distance = np.linalg.norm(translation)
            if distance > position_step:
                translation *= position_step / distance
            current = self.robot.get_joint_positions()[self.arm]
            (q, scale) = solve_servo_increment(self.kine, ep, er, relative, translation, desired_rotation, current, np.eye(3), np.eye(3))
            for _ in range(4):
                self.command(q, getattr(self.env, 'grasp_closure', 0.004))
                yield
        state = self.env.tube_state(self.target)
        error = float(np.linalg.norm(np.asarray(state['tip']) - target))
        angle = float(np.degrees(np.arccos(np.clip(np.asarray(state['axis']) @ up, -1, 1))))
        report = {'arm': self.index, 'phase': self.phase, 'start_step': start, 'end_step': self.env.step_count, 'position_error_m': error, 'axis_error_deg': angle, 'success': error <= position_tolerance and angle <= angle_tolerance, 'controller': 'full_3d_axis_feedback', 'maximum_grasp_point_drift_m': maximum_grasp_drift}
        self.env.result.setdefault('servo_reports', []).append(report)
        if not report['success']:
            raise RuntimeError(f'{self.phase}: object servo did not converge; position={error * 1000:.3f}mm, axis={angle:.3f}deg')

class CapturedEpisode:

    def setup_video(self):
        import numpy as np
        import imageio.v2 as imageio
        import omni.replicator.core as rep
        import carb
        settings = carb.settings.get_settings()
        for (key, value) in [('/exts/omni.replicator.core/Orchestrator/enabled', True), ('/app/asyncRendering', False), ('/omni/replicator/asyncRendering', False)]:
            settings.set_bool(key, value)
        self.product = rep.create.render_product('/World/D435iPreview', RESOLUTION)
        self.rgb = rep.AnnotatorRegistry.get_annotator('rgb')
        self.rgb.attach(self.product)
        self.segmentation = rep.AnnotatorRegistry.get_annotator('semantic_segmentation', init_params={'colorize': False})
        self.segmentation.attach(self.product)
        for _ in range(32):
            self.world.render()
        self.get_rgb()
        self.result['video_start_step'] = self.step_count
        self.video = imageio.get_writer(str(self.args.output_dir / 'video.mp4'), fps=30, codec='libx264', macro_block_size=1)
        self.video_index = (self.args.output_dir / 'video_frames.jsonl').open('w')

    def get_rgb(self):
        import numpy as np
        data = np.asarray(self.rgb.get_data())
        if data.shape not in ((RESOLUTION[1], RESOLUTION[0], 3), (RESOLUTION[1], RESOLUTION[0], 4)) or not data[:, :, :3].any():
            raise RuntimeError('Empty RTX frame')
        return data[:, :, :3].copy()

    def step(self):
        self.world.step(render=False)
        self.step_count += 1
        self.sample()
        if all((a.target is not None for a in self.arms)):
            self.result['parallel_active_steps'] = self.result.get('parallel_active_steps', 0) + 1
        if all((a.phase == 'insert' for a in self.arms)):
            self.result['simultaneous_insert_steps'] = self.result.get('simultaneous_insert_steps', 0) + 1
        if self.video is not None and self.step_count % 8 == 0:
            self.world.render()
            self.capture_frame()
            self.video_index.write(json.dumps({'frame': self.frame_count, 'step': self.step_count, 'time_s': self.step_count / 240}) + '\n')
            self.frame_count += 1

    def capture_frame(self):
        self.video.append_data(self.get_rgb())

    def close(self):
        self.stream.close()
        if self.video is not None:
            self.video.close()
        if self.video_index is not None:
            self.video_index.close()
        if self.product is not None:
            self.rgb.detach(self.product)
            self.segmentation.detach(self.product)
            self.product.destroy()
