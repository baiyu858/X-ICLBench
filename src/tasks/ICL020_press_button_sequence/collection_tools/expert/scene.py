"""Native RoboDojo scene and cuRobo execution for T20's four-color sequence."""
from __future__ import annotations
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import json
import random
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
ROOT = Path(__file__).resolve().parents[2]
REPO = Path(_public_path('${ROBODOJO_ROOT}'))

def install_task_asset_overlay():
    """Expose T20-only color variants through RoboDojo's official asset resolver."""
    import os
    from core.common.asset_paths import asset_root
    source = asset_root(REPO)
    task_assets = ROOT / 'assets/objects/spring_button'
    overlay = Path(tempfile.mkdtemp(prefix='t20_assets_'))
    for child in source.iterdir():
        if child.name != 'Object':
            (overlay / child.name).symlink_to(child, target_is_directory=True)
    object_root = overlay / 'Object/RoboDojo'
    object_root.mkdir(parents=True)
    source_object_root = source / 'Object/RoboDojo'
    for object_type in source_object_root.iterdir():
        if object_type.name != 'Articulation':
            (object_root / object_type.name).symlink_to(object_type, target_is_directory=True)
            continue
        articulation = object_root / 'Articulation'
        articulation.mkdir()
        for category in object_type.iterdir():
            if category.name != 'SpringButton':
                (articulation / category.name).symlink_to(category, target_is_directory=True)
                continue
            spring = articulation / 'SpringButton'
            spring.mkdir()
            for index in (2, 3):
                (spring / f'{index:05d}').symlink_to(category / f'{index:05d}', target_is_directory=True)
            for index in (4, 5):
                (spring / f'{index:05d}').symlink_to(task_assets / f'{index:05d}', target_is_directory=True)
    os.environ['ROBODOJO_ASSET_ROOT'] = str(overlay)
    return overlay

def generate_layout(seed: int, template: dict, rng: random.Random) -> dict:
    """Place buttons in a row and randomize which color occupies each slot."""
    layout = copy.deepcopy(template)
    layout.get('Geometry', {}).pop('number_card', None)
    button_template = layout['Articulation']['SpringButton'][0]
    points = [(-0.15, -0.16), (-0.05, -0.16), (0.05, -0.16), (0.15, -0.16)]
    rng.shuffle(points)
    buttons = []
    for index, (asset_index, (x, y)) in enumerate(zip((2, 3, 5, 4), points)):
        item = copy.deepcopy(button_template)
        item.update(label=f'button{index}', category_idx=asset_index,
                    xlim=[x, x], ylim=[y, y], default_pos=[x, y, 0.7652])
        buttons.append(item)
    layout['Articulation']['SpringButton'] = buttons
    return layout

def _layout_button_world(layout, item):
    position = np.asarray(item['default_pos'], dtype=float)
    quaternion = np.asarray(item.get('qpos', [1, 0, 0, 0]), dtype=float)
    rotation = Rotation.from_quat(np.roll(quaternion, -1)).as_matrix()
    return (position, rotation)

class SequenceTask:
    """Installed dynamically as a subclass of the upstream press_by_number task."""
    sequence = ('button0', 'button1', 'button2', 'button3')

    def run_reward(self):
        reward = self.reward_manager
        for label in self.sequence:
            reward.repeat([[reward.is_joint_position_below_ratio(label=label, percentage=0.5, tag='press')], [reward.is_joint_position_above_ratio(label=label, percentage=0.9, tag='press')]], [1])
        reward.check([reward.all_robot_back_to_origin()])

    def gen_instruction(self, env_idx):
        return ['Press the red, blue, yellow, and green buttons in that order.']

class T20CuroboBackend:
    """Official native planner with button collision proxies in its scene model."""

    def __new__(cls, episode):
        from core.common.native_curobo import NativeCuroboBackend

        class Backend(NativeCuroboBackend):

            def scene(self, index, carried, phase=None):
                model = super().scene(index, carried, phase)
                base = self.env.arms[index].kine.base
                target = None
                if phase:
                    target = next((item['label'] for item in self.env.layout['Articulation']['SpringButton'] if item['label'] in phase), None)
                for item in self.env.layout['Articulation']['SpringButton']:
                    if item['label'] == target:
                        continue
                    (position, rotation) = _layout_button_world(self.env.layout, item)
                    position = position + rotation @ np.array([0.0, 0.0, 0.0152])
                    local_position = base[:3, :3].T @ (position - base[:3, 3])
                    local_rotation = base[:3, :3].T @ rotation
                    half = np.array([0.036, 0.036, 0.02])
                    model.setdefault('cuboid', {})[f"t20_{item['label']}"] = {'dims': (2 * half).tolist(), 'pose': local_position.tolist() + self._quaternion(local_rotation)}
                return model

            @staticmethod
            def _quaternion(matrix):
                return np.roll(Rotation.from_matrix(matrix).as_quat(), 1).tolist()
        return Backend(episode)

class T20Episode:

    def __init__(self, args, app, result):
        repo_path = str(REPO.resolve())
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)
        from omegaconf import OmegaConf
        from core.common.official_environment import load_official_config
        from core.common.official_scene import create_official_scene, DEFAULT_SCENE_PROFILE
        (self.args, self.repo, self.result) = (args, REPO, result)
        self.step_count = 0
        self.physics_dt = 1 / 240
        self.frame_count = 0
        self.recorder = None
        self.modalities = None
        self.pending_controls = {}
        self.layout = None
        self.native_env = None

        from core.common.asset_paths import asset_root
        template_path = asset_root(self.repo) / 'Eval_Layout/RoboDojo/arx_x5/0/press_by_number_52.json'
        template = _public_loads(template_path.read_text())
        base_rng = random.Random(args.seed)
        self.layout_attempts = []
        try:
            self.replay = None
            if getattr(args, 'source_episode', None):
                from .replay import Replay
                self.replay = Replay(args.source_episode, args.time_scale, args.target_duration)
            first_layout = self.replay.layout if self.replay else generate_layout(args.seed, template, random.Random(base_rng.getrandbits(64)))
            cfg = load_official_config(self.repo, 'press_by_number', args.gpu, args.seed, camera_profile=DEFAULT_SCENE_PROFILE.camera, capture_depth=True)
            # The native task imports layout loaders that cache the configured asset paths.
            from task.RoboDojo.tasks.press_by_number import press_by_number

            class CustomSequenceTask(SequenceTask, press_by_number):
                pass

            (self.native_env, cfg, visuals) = create_official_scene(self.repo, 'press_by_number', args.gpu, args.seed, app, first_layout, profile=DEFAULT_SCENE_PROFILE, native_config=cfg, task_factory=CustomSequenceTask)
            self.manager = self.native_env.robot_manager
            self.manager.set_origin_endpose()
            self.manager.set_robot_init_state()
            self.native_env.reward_manager.init_state()
            self.physics_dt = float(cfg.sim.dt)
            self.configs = OmegaConf.to_container(cfg.robot.robots, resolve=True)
            self.stage = self.native_env.scene_manager.stage
            self.world = SimpleNamespace(stage=self.stage)
            self.robots = [self._joint_view(key) for key in self.manager.robot_key]
            if len(self.robots) != 2:
                raise RuntimeError(f'Expected official dual-X5 embodiment; found {len(self.robots)}')
            self.native_objects = {}
            self.layout = first_layout
            from core.common.native_x5 import NativeX5Arm
            self.arms = [NativeX5Arm(self, i) for i in range(2)]
            self.parking = [arm.robot.get_joint_positions()[arm.arm].copy() for arm in self.arms]
            self.active_arm_index = 0
            self.gripper_open = 0.044
            self.gripper_closed = 0.004
            self.gripper_settle_steps = 36
            self.tracking_position_tolerance_m = 0.008
            self.tracking_angle_tolerance_deg = 5.0
            self.result.update(environment='official', task='ICL020_press_button_sequence', video_fps=30, planner_backend='curobo', planner_instance='native RobotManager planner', scene_profile=visuals.get('scene_interface'), camera_profile=visuals.get('camera_profile'), visual_overrides=visuals, physics_dt_s=self.physics_dt, state_hz=1.0 / self.physics_dt, success_contract={'sequence': ['red', 'blue', 'yellow', 'green'], 'each_press_requires_depress_below_50_percent_and_release_above_90_percent': True, 'both_robots_return_to_origin': True})
            if self.replay is None:
                self.curobo_backend = T20CuroboBackend(self)
            self.recorder = None
            self.video_index = None
            self.next_capture = None
            self.previous_ee_pose = {}
            self.stream = (args.output_dir / 'trajectory.jsonl').open('w')
            if self.replay is None:
                self._select_reachable_layout(template, base_rng)
                if getattr(args, 'hard', False):
                    from core.common.task_hard import apply_scene
                    self.result['visual_overrides'] = apply_scene(
                        self, 'ICL020_press_button_sequence', visuals, include_articulations=True)
                    # The final button poses own the placement bounds. Rebuild
                    # the planner with room for the newly applied obstacles.
                    self.curobo_backend = T20CuroboBackend(self)
            else:
                self._validate_button_instances(self.layout)
                self.result['arm_assignment'] = self.replay.assignment
                (args.output_dir / 'source_layout.json').write_text(json.dumps(self.layout, indent=2) + '\n')
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _joint_view(key):
        from core.common.native_x5 import NativeJointView
        return NativeJointView(key)

    def mark(self, arm, phase):
        self.active_arm_index = arm.index
        arm.phase = phase
        self.result.setdefault('events', []).append({'step': self.step_count, 'arm': arm.index, 'phase': phase})

    def _press_targets(self, item):
        (position, rotation) = _layout_button_world(self.layout, item)
        cap_top_local = 0.03068531
        tcp_surface = position + rotation @ np.array([0.0, 0.0, cap_top_local])
        approach_tcp = tcp_surface + np.array([0.0, 0.0, 0.055])
        # Leave room for button contact deflection while keeping the native
        # depression/release reward and the shared motor tracking check.
        press_tcp = tcp_surface - np.array([0.0, 0.0, 0.0055])
        tool_rotation = Rotation.from_euler('y', 90, degrees=True).as_matrix()
        tcp_offset = np.array([0.151, 0.0, -0.000244])
        return (approach_tcp - tool_rotation @ tcp_offset, press_tcp - tool_rotation @ tcp_offset, tool_rotation)

    def _select_reachable_layout(self, template, rng):
        failures = []
        candidate = self.layout
        self._validate_button_instances(candidate)
        for attempt in range(self.args.layout_attempts):
            if attempt:
                candidate = generate_layout(self.args.seed, template, random.Random(rng.getrandbits(64)))
                try:
                    self._reload_button_layout(candidate)
                    self.manager.set_origin_endpose()
                    self.manager.set_robot_init_state()
                    self._validate_button_instances(candidate)
                    self.native_env.reward_manager.init_state()
                except Exception as exc:
                    failures.append({'attempt': attempt + 1, 'reason': f'layout_reload_{type(exc).__name__}: {exc}'})
                    self.result['layout_rejections'] = failures
                    print(f'[T20 LAYOUT RELOAD FAILED] attempt={attempt + 1} reason={exc}', flush=True)
                    raise RuntimeError('T20 layout reload failed; stopping structural-error retries') from exc
            try:
                current = [arm.robot.get_joint_positions()[arm.arm].copy() for arm in self.arms]
                assigned_counts = [0, 0]
                assignment = {}
                routes = []
                previous_arm = None
                previous_label = None
                for (sequence_index, item) in enumerate(self.layout['Articulation']['SpringButton']):
                    (approach, press, orientation) = self._press_targets(item)
                    preferred = sequence_index % 2
                    arm_order = sorted(range(2), key=lambda i: (assigned_counts[i], 0 if i == preferred else 1))
                    arm_errors = []
                    route = None
                    for arm_index in arm_order:
                        arm = self.arms[arm_index]
                        try:
                            phase = f"preflight_{item['label']}_arm{arm_index}"
                            if previous_arm is not None and previous_arm != arm_index:
                                self.curobo_backend.plan_joints(previous_arm, current[previous_arm], self.parking[previous_arm], f'preflight_return_to_origin_after_{previous_label}')
                            self.mark(arm, f'{phase}_approach')
                            path = self.curobo_backend.plan_pose(arm_index, current[arm_index], approach, orientation, arm.phase, None)
                            arm_current = np.asarray(path[-1])
                            self.mark(arm, f'{phase}_press')
                            path = self.curobo_backend.plan_pose(arm_index, arm_current, press, orientation, arm.phase, None)
                            arm_current = np.asarray(path[-1])
                            self.mark(arm, f'{phase}_retreat')
                            path = self.curobo_backend.plan_pose(arm_index, arm_current, approach, orientation, arm.phase, None)
                            arm_current = np.asarray(path[-1])
                            assignment[item['label']] = arm_index
                            assigned_counts[arm_index] += 1
                            if previous_arm is not None and previous_arm != arm_index:
                                current[previous_arm] = self.parking[previous_arm].copy()
                            current[arm_index] = arm_current.copy()
                            route = {'label': item['label'], 'arm_index': arm_index, 'approach_tcp_m': approach.tolist(), 'press_tcp_m': press.tolist(), 'curobo_status': 'Success', 'continues_previous_arm': previous_arm == arm_index}
                            (previous_arm, previous_label) = (arm_index, item['label'])
                            break
                        except Exception as exc:
                            arm_errors.append({'arm_index': arm_index, 'reason': f'{type(exc).__name__}: {exc}'})
                    if route is None:
                        raise RuntimeError(f"No arm can reach {item['label']}: {arm_errors}")
                    routes.append(route)
                self.curobo_backend.plan_joints(previous_arm, current[previous_arm], self.parking[previous_arm], f'preflight_return_to_origin_after_{previous_label}')
                if set(assignment.values()) != {0, 1}:
                    raise RuntimeError(f'Reachable layout does not use both arms: {assignment}')
                (self.args.output_dir / 'source_layout.json').write_text(json.dumps(self.layout, indent=2) + '\n')
                self.result.update(layout_seed=self.args.seed, layout_attempt=attempt + 1, layout_policy='seeded_button_row_random_color_slots_with_balanced_dual_arm_curobo_preflight', layout_reachability='ordered presses with continuous same-arm transitions; return on arm handover or sequence end; both arms required', arm_assignment=assignment, button_routes=routes, gripper_press_position=self.gripper_closed, layout_rejections=failures)
                return
            except Exception as exc:
                failures.append({'attempt': attempt + 1, 'reason': f'{type(exc).__name__}: {exc}'})
                self.result['layout_rejections'] = failures
                print(f'[T20 LAYOUT REJECTED] attempt={attempt + 1} reason={exc}', flush=True)
        raise RuntimeError(f'No cuRobo-reachable four-button layout after {self.args.layout_attempts} candidates')

    def _reload_button_layout(self, candidate):
        """Keep native articulation identities across the official saved-layout reset."""
        from core.common.official_scene import reset_official_scene, DEFAULT_SCENE_PROFILE
        scene = self.native_env.scene_manager
        manager = scene.layout_manager
        existing = {}
        for item in self.layout['Articulation']['SpringButton']:
            name = manager.get_instance_name(env_idx=0, label=item['label'])
            obj = manager.get_scene_object(env_idx=0, inst_name=name)
            if obj is None:
                raise RuntimeError(f"Cannot reuse missing T20 button {item['label']!r}")
            key = (0, 'SpringButton', item['category_idx'], 'articulation')
            if key in existing:
                raise RuntimeError('T20 reload requires distinct button model indices')
            existing[key] = (obj.prim_path, name, obj, item['label'])
        expected = {(0, 'SpringButton', item['category_idx'], 'articulation') for item in candidate['Articulation']['SpringButton']}
        if expected != set(existing):
            raise RuntimeError('T20 layout reload cannot change the button inventory')
        original = manager._generate_object_paths
        had_override = '_generate_object_paths' in vars(manager)
        previous_override = vars(manager).get('_generate_object_paths')

        def paths(env_idx, cat_name, model_idx, type):
            entry = existing.get((env_idx, cat_name, model_idx, type))
            return entry[:2] if entry else original(env_idx, cat_name, model_idx, type)
        for item in candidate['Articulation']['SpringButton']:
            entry = existing[0, 'SpringButton', item['category_idx'], 'articulation']
            (obj, label) = entry[2:]
            if item['label'] != label:
                raise RuntimeError('T20 layout reload cannot swap button labels')
            obj.default_pos = copy.deepcopy(item['default_pos'])
            obj.default_ori = copy.deepcopy(item['default_ori'])
        manager._generate_object_paths = paths
        try:
            scene.setup_scene = False
            reset_official_scene(self.native_env, candidate, self.args.seed, profile=DEFAULT_SCENE_PROFILE)
        finally:
            if had_override:
                manager._generate_object_paths = previous_override
            else:
                del manager._generate_object_paths
        self.layout = candidate

    def _validate_button_instances(self, layout):
        """Fail clearly if a reloaded layout has missing or unusable buttons."""
        layout_manager = self.native_env.scene_manager.layout_manager
        for item in layout['Articulation']['SpringButton']:
            label = item['label']
            inst_name = layout_manager.get_instance_name(env_idx=0, label=label)
            if not inst_name:
                raise RuntimeError(f'Reloaded T20 layout has no articulation instance for {label!r}')
            obj = layout_manager.get_scene_object(env_idx=0, inst_name=inst_name)
            if obj is None:
                raise RuntimeError(f'Reloaded T20 layout registered {label!r} as {inst_name!r}, but RoboDojo did not spawn that articulation')
            joint_info = obj.get_all_joints_info()
            if not joint_info:
                raise RuntimeError(f'T20 button {label!r} ({inst_name}) exposes no interactive joints')

    def _button_state(self, item):
        return {'label': item['label'], 'color': ('red', 'blue', 'yellow', 'green')[int(item['label'][-1])], 'model_index': int(item['category_idx']), 'position_m': item['default_pos']}

    def sample(self):
        from scipy.spatial.transform import Rotation
        from .dataset import TCP
        robots = []
        for index, arm in enumerate(self.arms):
            position, rotation = arm.pose()
            position = np.asarray(position) + np.asarray(rotation) @ TCP
            quaternion = np.roll(Rotation.from_matrix(rotation).as_quat(), 1)
            pose = np.r_[position, quaternion]
            previous = self.previous_ee_pose.get(index)
            translation = np.zeros(3) if previous is None else pose[:3] - previous[:3]
            rotation_delta = np.zeros(3) if previous is None else (
                Rotation.from_quat(np.roll(pose[3:], -1))
                * Rotation.from_quat(np.roll(previous[3:], -1)).inv()
            ).as_rotvec()
            self.previous_ee_pose[index] = pose.copy()
            robots.append({
                'arm': 'left' if index == 0 else 'right',
                'joint_names': arm.names,
                'positions': arm.robot.get_joint_positions().tolist(),
                'velocities': arm.robot.get_joint_velocities().tolist(),
                'joint_position_command': arm.commanded.tolist(),
                'ee_pose_world_xyz_wxyz': pose.tolist(),
                'ee_delta_world_xyz_rotvec': {
                    'translation_m': translation.tolist(),
                    'rotation_rad': rotation_delta.tolist(),
                    'reference': 'previous trajectory sample; first sample is zero',
                },
                'phase': arm.phase,
            })
        row = {'step': self.step_count, 'time_s': self.step_count * self.physics_dt, 'active_arm': self.active_arm_index if self.arms else None, 'active_phase': self.arms[self.active_arm_index].phase if self.arms else None, 'robots': robots, 'buttons': [self._button_state(item) for item in self.layout['Articulation']['SpringButton']]}
        self.stream.write(json.dumps(row) + '\n')

    def step(self):
        from env.robot_manager.control_manager import MetaControl
        self.native_env.step([MetaControl(copy.deepcopy(self.pending_controls))])
        capture = self.recorder is not None and (self.step_count + 1) * self.physics_dt + 1e-09 >= self.next_capture
        self.native_env.sim_step(render=capture)
        self.step_count += 1
        if getattr(self, 'hard_guard', None) is not None:
            self.hard_guard.check(check_view=capture)
        self.native_env.reward_manager.step()
        self.sample()
        if capture:
            self.recorder.capture(force=True)
            self.next_capture += 1 / 30

    def execute(self, generator):
        for _ in generator:
            self.step()

    def set_gripper(self, arm, position, steps=None):
        """Hold the arm still while opening or closing its native gripper."""
        q = arm.robot.get_joint_positions()[arm.arm].copy()
        for _ in range(self.gripper_settle_steps if steps is None else steps):
            arm.command(q, grip=position)
            self.step()

    def setup_video(self):
        from .persistent import recorder_type
        from .dataset import Modalities
        self.video_index = (self.args.output_dir / 'video_frames.jsonl').open('w')
        self.modalities = Modalities(self)
        self.recorder = recorder_type()(self.native_env, self.args.output_dir / 'video.mp4', camera_name='cam_head', fps=30, every_steps=1, all_cameras=True, include_third_person=True, episode_writer=self.modalities)
        self.modalities.configure()
        self.result['camera_videos'] = self.recorder.camera_videos
        for _ in range(32):
            self.native_env.render()
        self.recorder.capture(force=True)
        self.result['camera_frame_index'] = 'video_frames.jsonl'
        self.result['video_start_step'] = self.step_count
        self.next_capture = self.step_count * self.physics_dt + 1 / 30

    def run(self):
        self.native_env.run_reward()
        self.sample()
        self.setup_video()
        if getattr(self, 'replay', None) is not None:
            self.replay.run(self)
            self.finish_result()
            return
        buttons = self.layout['Articulation']['SpringButton']
        previous_arm = None
        for (sequence_index, item) in enumerate(buttons):
            (approach, press, orientation) = self._press_targets(item)
            label = item['label']
            arm_index = self.result['arm_assignment'][label]
            arm = self.arms[arm_index]
            if previous_arm != arm_index:
                self.mark(arm, f'close_gripper_{label}')
                self.set_gripper(arm, self.gripper_closed)
            self.mark(arm, f'approach_{label}')
            self.execute(arm.move(approach, orientation, seconds=1.5, grip=self.gripper_closed))
            self.mark(arm, f'press_{label}')
            self.execute(arm.move(press, orientation, seconds=1.2, grip=self.gripper_closed))
            for _ in range(48):
                self.step()
            self.mark(arm, f'retreat_{label}')
            self.execute(arm.move(approach, orientation, seconds=1.0, grip=self.gripper_closed))
            next_arm = self.result['arm_assignment'][buttons[sequence_index + 1]['label']] if sequence_index + 1 < len(buttons) else None
            if next_arm != arm_index:
                self.mark(arm, f'open_gripper_{label}')
                self.set_gripper(arm, self.gripper_open)
                self.mark(arm, f'return_to_origin_{label}')
                self.execute(arm.move_joints(self.parking[arm_index], seconds=1.5, grip=self.gripper_open))
            previous_arm = arm_index
        for arm in self.arms:
            current = arm.robot.get_joint_positions()[arm.arm].copy()
            if np.max(np.abs(current - self.parking[arm.index])) > 0.01:
                self.mark(arm, 'return_to_origin')
                self.execute(arm.move_joints(self.parking[arm.index], seconds=1.5, grip=self.gripper_open))
            else:
                self.mark(arm, 'return_to_origin')
        self.finish_result()

    def finish_result(self):
        reward = self.native_env.reward_manager.get_reward()
        import torch
        self.result['task_reward'] = reward.detach().cpu().tolist() if isinstance(reward, torch.Tensor) else np.asarray(reward).tolist()
        self.result['success'] = bool(np.asarray(self.result['task_reward']).reshape(-1)[0])
        if not self.result['success']:
            self.result.setdefault('failure_reasons', []).append('Four-color ordered press/release reward did not pass')
        if self.recorder is not None:
            compared = self.recorder.changed_frame_count + self.recorder.identical_frame_count
            self.result['video_frame_diagnostics'] = {'compared_frames': compared, 'changed_frames': self.recorder.changed_frame_count, 'identical_frames': self.recorder.identical_frame_count, 'changed_frame_fraction': self.recorder.changed_frame_count / compared if compared else None, 'camera': 'cam_head'}
        self.result.update(steps_completed=self.step_count, video_frames=self.frame_count, selected_layout=self.layout)
        duration = self.step_count * getattr(self, 'physics_dt', 1 / 250)
        self.result.update(task_duration_s=duration, duration_target_met=duration <= getattr(getattr(self, 'args', None), 'target_duration', 20.0))

    def restart_replay(self, args, result):
        """Reuse the native scene between recordings; reset only between tasks."""
        from .replay import Replay
        static = {key: copy.deepcopy(self.result[key]) for key in ('environment', 'task', 'video_fps', 'scene_profile', 'camera_profile', 'visual_overrides', 'physics_dt_s', 'state_hz', 'success_contract') if key in self.result}
        (self.args, self.result) = (args, result)
        self.result.update(static)
        from core.common.official_scene import DEFAULT_SCENE_PROFILE
        self.result['scene_profile'] = DEFAULT_SCENE_PROFILE.metadata(args.seed)
        self.result['visual_overrides']['scene_interface'] = self.result['scene_profile']
        self.replay = Replay(args.source_episode, args.time_scale, args.target_duration)
        self.step_count = self.frame_count = 0
        self.pending_controls = {}
        self.previous_ee_pose = {}
        from .persistent import reset_layout
        self.result['scene_reset'] = reset_layout(self, self.replay.layout)
        self.manager.set_origin_endpose()
        self.manager.set_robot_init_state()
        self.native_env.reward_manager.init_state()
        for (index, arm) in enumerate(self.arms):
            arm.robot.key = self.manager.robot_key[index]
            arm.native_robot = self.manager.robot_list[index]
            arm.phase = 'outside_frame'
            arm.command(arm.robot.get_joint_positions()[arm.arm], self.gripper_open)
        self.stream = (args.output_dir / 'trajectory.jsonl').open('w')
        self.result['arm_assignment'] = self.replay.assignment
        (args.output_dir / 'source_layout.json').write_text(json.dumps(self.layout, indent=2) + '\n')

    def close(self, *, close_environment=True):
        errors = []
        for name in ('recorder', 'modalities', 'stream', 'video_index'):
            resource = getattr(self, name, None)
            if resource is not None:
                try:
                    if name == 'recorder':
                        resource.close()
                    else:
                        resource.close()
                except Exception as exc:
                    errors.append(str(exc))
                setattr(self, name, None)
        if (self.args.output_dir / 'trajectory.jsonl').is_file():
            try:
                from core.common.five_camera_dataset import export_trajectories
                self.result['trajectory_export'] = export_trajectories(self.args.output_dir)
            except Exception as exc:
                errors.append(f'trajectory export: {exc}')
        if self.frame_count:
            try:
                from .dataset import validate_dataset
                self.result['video_frames'] = self.frame_count
                self.result['dataset_validation'] = validate_dataset(self.args.output_dir, self.result)
            except Exception as exc:
                errors.append(f'dataset: {exc}')
        if close_environment and self.native_env is not None:
            try:
                from .persistent import close_cameras
                close_cameras(self.native_env)
                if getattr(self, 'planner_clutter_paths', None):
                    from core.common.hard_scene import detach_hard_scene_layer
                    detach_hard_scene_layer(self.native_env)
                    # Removing the USD layer invalidates live PhysX views.
                    self.result['native_environment_teardown'] = 'delegated_to_kit_shutdown'
                else:
                    self.native_env.close()
            finally:
                self.native_env = None
        if errors:
            raise RuntimeError('; '.join(errors))
