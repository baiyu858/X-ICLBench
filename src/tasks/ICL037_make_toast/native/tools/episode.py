"""Run or replay the complete ICL037 clean workflow in native RoboDojo."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np

from layout import BREAD, INSTRUCTION, PLATE_SCALE_XY, RACK_OFFSETS_XY_M, ROOT, digest, sample, slot_probe
from revision import DATASET_REVISION
from shared_runtime.native_recording import NativeRecording
from shared_runtime.native_x5 import NativeJointView, NativeX5Arm, numpy_value

REPO = ROOT / 'runtime/RoboDojo'


def write(path, value):
    pending = path.with_suffix('.tmp')
    pending.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    pending.replace(path)


class Episode(NativeRecording):
    def __init__(self, env, cfg, out, result, capture=False):
        self.args = SimpleNamespace(output_dir=out)
        self.repo = REPO
        self.native_env = env
        self.stage = env.scene_manager.stage
        self.manager = env.robot_manager
        from omegaconf import OmegaConf
        self.configs = OmegaConf.to_container(cfg.robot.robots, resolve=True)
        self.robots = [NativeJointView(key) for key in self.manager.robot_key]
        self.pending_controls = {}
        self.physics_dt = float(cfg.sim.dt)
        result['physics_dt_s'] = self.physics_dt
        self.step_count = 0
        self.frame_count = 0
        self.result = result
        self.recorder = None
        self.stream = None
        self.commands = None
        self.capture = capture
        self.native_objects = {
            str(obj.instance_config['label']): obj
            for kind in ('articulation', 'rigid')
            for obj in env.scene_manager.get_objects(env_ids=[0], object_type=kind).values()
        }
        self.arms = [NativeX5Arm(self, index) for index in range(2)]

    def state(self, label):
        obj = self.native_objects[label]
        pos, rotation = obj.get_world_pose()
        state = {'position_m': numpy_value(pos).tolist(), 'quaternion_wxyz': numpy_value(rotation).tolist()}
        if label == 'toaster':
            state['joint_positions'] = numpy_value(obj.get_joint_positions()).tolist()
        return state

    def setup_video(self):
        from video import BufferedRGBRecorder

        # Prime the RTX products at the saved physical state so independent
        # motor replay starts from the same step as the recorded attempt.
        original = self.native_env.sim_step
        self.native_env.sim_step = lambda *args, **kwargs: None
        try:
            self.video_index = (self.args.output_dir / 'video_frames.jsonl').open('w')
            self.recorder = BufferedRGBRecorder(self.native_env, self.args.output_dir / 'video.mp4',
                camera_name='cam_head', fps=30, every_steps=1, all_cameras=True,
                include_third_person=True, episode_writer=self)
            self.recorder.warmup(render_frames=10)
            self.result['camera_videos'] = self.recorder.camera_videos
            if not self.recorder.frame_count:
                self.recorder.capture(force=True)
            self.frame_count = self.recorder.frame_count
            self.next_capture = self.step_count * self.physics_dt + 1 / 30
        finally:
            self.native_env.sim_step = original

    def close_recording(self):
        from video import use_frame_probe
        if os.environ.get('ICL037_DEFER_ENCODING') == '1' and self.stream is not None:
            for name in ('stream', 'video_index', 'recorder', 'depth_writer'):
                resource = getattr(self, name, None)
                if resource is not None:
                    resource.close()
            self.result.update(capture_pending_encoding=True, frames_captured=self.frame_count)
            return
        with use_frame_probe():
            super().close_recording()

    def step(self):
        from env.robot_manager.control_manager import MetaControl
        self.native_env.step([MetaControl(copy.deepcopy(self.pending_controls))])
        self.native_env.sim_step(render=False)
        self.step_count += 1
        if self.commands:
            self.commands.write(json.dumps(self.pending_controls, separators=(',', ':')) + '\n')
        if self.capture:
            self.capture_after_step()

    def functional(self, tag):
        layout = self.native_env.scene_manager.layout_manager
        name = layout.get_instance_name(0, 'toaster')
        meta = layout.get_instance_metadata(0, name)
        return np.stack(layout.get_functional_points(
            tag, 'passive', config=meta, ret='matrix', obj_name=name, env_idx=0))

    def lever_surface(self):
        from pxr import Usd, UsdGeom, UsdPhysics
        root_path = self.native_objects['toaster'].prim_path
        root = self.stage.GetPrimAtPath(root_path)
        link, = [prim for prim in Usd.PrimRange(root) if prim.GetName() == 'link_1']
        cache = UsdGeom.XformCache()
        points = np.array([list(cache.GetLocalToWorldTransform(prim).Transform(point))
                           for prim in Usd.PrimRange(link)
                           if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI)
                           for point in UsdGeom.Mesh(prim).GetPointsAttr().Get()])
        from layout import orientation
        outward = orientation(self.state('toaster')['quaternion_wxyz']).as_matrix()[:, 0]
        top = points[points[:, 2] >= points[:, 2].max() - .003]
        edge_distance = top @ outward
        edge = top[edge_distance >= edge_distance.max() - .008]
        contact = (edge.max(axis=0) + edge.min(axis=0)) / 2
        contact[2] = top[:, 2].max()
        return contact

    def report_scene(self):
        from pxr import Usd, UsdGeom, UsdPhysics
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy', 'guide'])
        objects = {}
        for label, obj in self.native_objects.items():
            root = self.stage.GetPrimAtPath(obj.prim_path)
            bounds = cache.ComputeWorldBound(root).ComputeAlignedRange()
            objects[label] = dict(self.state(label), low=list(bounds.GetMin()), high=list(bounds.GetMax()),
                                  prim_path=str(root.GetPath()))
            if label == 'toaster':
                objects[label]['links'] = [
                    {'path': str(prim.GetPath()),
                     'low': list(box.GetMin()), 'high': list(box.GetMax())}
                    for prim in Usd.PrimRange(root)
                    if prim.HasAPI(UsdPhysics.CollisionAPI)
                    for box in [cache.ComputeWorldBound(prim).ComputeAlignedRange()] if not box.IsEmpty()
                ]
        write(self.args.output_dir / 'object_inventory.json', objects)
        return {'objects': objects, 'lever_surface': self.lever_surface().tolist(), 'arms': [{'position': a.pose()[0].tolist(), 'rotation': a.pose()[1].tolist()}
                                             for a in self.arms],
                'toaster_functional': {key: self.functional(key).tolist()
                                       for key in ('toast_slot1', 'toast_slot2', 'toast_botton')}}


def run(args, app, result):
    import carb
    from omegaconf import OmegaConf
    from shared_runtime.official_environment import complete_native_fixture_layout, load_official_config
    from shared_runtime.official_scene import create_official_scene
    from task.RoboDojo.tasks.make_toast import make_toast

    class ToastAndPlateTask(make_toast):
        def gen_instruction(self, env_idx):
            return [INSTRUCTION]

    config = load_official_config(REPO, 'make_toast', 0, args.seed, capture_depth=args.capture)
    config.task_env = OmegaConf.create({})
    if args.smoke or args.replay:
        for robot in config.robot.robots:
            robot.need_planner = False
    config.sim.use_fabric = False
    source = args.replay or args.prefix or args.recenter_rack
    layout = (json.loads((source / 'layout.json').read_text()) if source
              else sample(args.seed, args.family, nominal=args.nominal, toaster_variant=args.toaster_variant))
    if args.recenter_rack:
        rack, = layout['Geometry']['bread_shelf']
        x, y, _ = rack['default_pos']
        from layout import orientation, set_pose
        from scipy.spatial.transform import Rotation
        dx, dy = RACK_OFFSETS_XY_M[args.rack_variant]
        delta = np.array([-.213+.35*(x+.25)-x+dx, -.076+.35*(y+.08)-y+dy, 0.])
        origin = np.array(rack['default_pos'])
        original_yaw = orientation(rack['default_ori']).as_euler('xyz', degrees=True)[2]
        # The documented family-zero pickup posture avoids the wrist branch
        # that the wider left-rack approach can select after translation.
        turn = (0., 0., .72, .90, .65, 1.)[args.rack_variant] * (1.-original_yaw)
        rotation = Rotation.from_euler('z', turn, degrees=True)
        for obj in [rack, *layout['Rigid']['bread']]:
            position = origin + delta + rotation.apply(np.asarray(obj['default_pos'])-origin)
            set_pose(obj, position, rotation * orientation(obj['default_ori']))
        result['rack_adjustment_m'] = delta.tolist()
        result['rack_adjustment_yaw_deg'] = float(turn)
        if args.rack_variant >= 4:
            # Move the serving plate to one of the qualified right-hand
            # regions to free the side of the rack for visible clutter.
            plate, = layout['Rigid']['plate']
            initial = np.asarray(plate['default_pos'])
            replacement = np.array([
                (.170 if args.rack_variant == 4 else .224) + .11*initial[0],
                (.035 if args.rack_variant == 4 else -.122) + .10*initial[1], initial[2]])
            plate['default_pos'] = replacement.tolist()
            result['plate_adjustment_m'] = (replacement-initial).tolist()
    if args.prefix_plate_xy:
        layout['Rigid']['plate'][0]['default_pos'][:2] = args.prefix_plate_xy
        layout['Rigid']['plate'][0]['scale'] = [PLATE_SCALE_XY, PLATE_SCALE_XY, 1.]
    if args.slot_probe or (args.plate_probe and not args.prefix):
        layout = slot_probe(layout)
    layout = complete_native_fixture_layout(layout, config.scene)
    write(args.output / 'layout.json', layout)
    result.update(seed=args.seed, family=args.family, layout_sha256=digest(layout), instruction=INSTRUCTION)
    result['toaster_variant'] = layout['Articulation']['toaster'][0]['category_idx']
    if result['toaster_variant'] == 2:
        appearance = ROOT / 'assets/usd/Articulation/toaster/00002/appearance.json'
        result['toaster_appearance'] = json.loads(appearance.read_text())

    settings = carb.settings.get_settings()
    settings.set_bool('/physics/updateToUsd', True)
    settings.set_bool('/physics/disableContactProcessing', False)
    settings.set_bool('/physics/updateVelocitiesToUsd', True)
    print('Creating official scene', flush=True)
    env, cfg, visuals = create_official_scene(REPO, 'make_toast', 0, args.seed, app, layout,
                                               native_config=config, task_factory=ToastAndPlateTask,
                                               capture_depth=args.capture)
    try:
        settings.set_bool('/physics/updateToUsd', True)
        result['scene_profile'] = visuals
        episode = Episode(env, cfg, args.output, result, args.capture)
        result['cycle_model'] = 'simulated timer with native toaster lever release'
        scene = episode.report_scene()
        episode.toaster_top = scene['objects']['toaster']['high'][2]
        plate_bounds = scene['objects']['plate']
        episode.plate_radius = min(np.asarray(plate_bounds['high'])[:2] - plate_bounds['low'][:2]) / 2
        if not (args.smoke or args.press_probe or args.plate_probe):
            observed = np.asarray(plate_bounds['position_m'])
            expected = np.asarray(layout['Rigid']['plate'][0]['default_pos'])
            if np.linalg.norm(observed[:2] - expected[:2]) > .020 or abs(observed[2] - expected[2]) > .026:
                raise RuntimeError(f'Initial serving plate was displaced during scene settlement: {observed.tolist()}')
        write(args.output / 'scene.json', scene)
        if args.hard_slot is not None:
            from hard_toast import applied
            applied(episode, scene, args.replay, args.hard_slot, args.hard_seed, args.hard_preflight)
        if args.slot_probe:
            for _ in range(200):
                episode.step()
            write(args.output / 'settled_slots.json', episode.report_scene())
        result['scene_smoke_passed'] = True
        if args.smoke:
            if args.capture:
                try:
                    episode.open_recording()
                    episode.setup_video()
                    for _ in range(100):
                        episode.step()
                finally:
                    episode.close_recording()
            return
        if args.press_probe or args.plate_probe:
            from expert import ToastExpert, test_plating_prefix
            if args.prefix:
                test_plating_prefix(ToastExpert(episode), args.prefix, plate_moved=bool(args.prefix_plate_xy))
                result['plate_probe_passed'] = True
            elif args.plate_probe:
                for _ in range(250):
                    episode.step()
                expert = ToastExpert(episode)
                expert.unload()
                expert.validate()
                result['plate_probe_passed'] = True
            else:
                expert = ToastExpert(episode)
                expert.press(require_slices=False)
                result['press_probe_passed'] = True
            return
        from expert import execute, execute_recentered, replay
        try:
            if args.capture:
                episode.open_recording()
                episode.setup_video()
            if args.replay:
                replay(episode, args.replay)
            else:
                with (args.output / 'commands.jsonl').open('w') as episode.commands:
                    if args.recenter_rack and args.rack_variant in (0, 2):
                        execute_recentered(episode, args.recenter_rack)
                    else:
                        execute(episode)
        except BaseException as original:
            try:
                episode.close_recording()
            except BaseException as recording_error:
                original.add_note(f'Recording cleanup also failed: {recording_error}')
                result['recording_cleanup_error'] = str(recording_error)
            raise
        else:
            episode.close_recording()
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--seed', type=int, default=37000)
    parser.add_argument('--family', type=int, default=0)
    parser.add_argument('--nominal', action='store_true')
    parser.add_argument('--capture', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--slot-probe', action='store_true')
    parser.add_argument('--toaster-variant', type=int, choices=(0, 1, 2), default=2)
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--recenter-rack', type=Path)
    parser.add_argument('--rack-variant', type=int, choices=range(len(RACK_OFFSETS_XY_M)), default=0)
    parser.add_argument('--hard-slot', type=int, choices=range(75))
    parser.add_argument('--hard-seed', type=int)
    parser.add_argument('--hard-preflight', type=Path)
    parser.add_argument('--press-probe', action='store_true')
    parser.add_argument('--plate-probe', action='store_true')
    parser.add_argument('--prefix', type=Path)
    parser.add_argument('--prefix-plate-xy', nargs=2, type=float)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.slot_probe and (not args.smoke or args.replay or args.capture):
        parser.error('--slot-probe is a no-recording scene diagnostic')
    if args.prefix_plate_xy and not args.prefix:
        parser.error('--prefix-plate-xy requires a diagnostic prefix')
    if args.prefix and not args.plate_probe:
        parser.error('--prefix is only available with --plate-probe')
    if args.recenter_rack and any((args.replay, args.prefix, args.hard_slot is not None,
                                     args.capture, args.smoke, args.slot_probe, args.plate_probe, args.press_probe)):
        parser.error('--recenter-rack creates a new motion plan for a Clean-source layout')
    source = args.replay or args.prefix or args.recenter_rack
    if source:
        source.resolve().relative_to(ROOT)
        original = json.loads((source / 'result.json').read_text())
        if args.replay and original.get('dataset_revision') != DATASET_REVISION:
            parser.error('Replay source belongs to a different dataset revision')
        args.seed, args.family = original['seed'], original['family']
        if original.get('profile') == 'hard':
            if args.hard_slot is None:
                args.hard_slot, args.hard_seed = original['hard_slot'], original['hard_seed']
            elif (args.hard_slot, args.hard_seed) != (original['hard_slot'], original['hard_seed']):
                parser.error('Hard replay requires the saved slot and visual seed')
    if args.hard_slot is not None and (not args.replay or args.hard_seed is None or args.hard_seed < 0):
        parser.error('Hard scenes require a verified replay source and a nonnegative visual seed')
    if args.hard_preflight:
        args.hard_preflight = args.hard_preflight.resolve()
        args.hard_preflight.relative_to(ROOT/'reports/hard_collection')
        preflight = json.loads((args.hard_preflight/'result.json').read_text())
        if not (args.capture and args.replay and args.hard_slot is not None
                and preflight.get('hard_quality_passed')
                and preflight['hard_slot'] == args.hard_slot and preflight['hard_seed'] == args.hard_seed
                and preflight['layout_sha256'] == original['layout_sha256']):
            parser.error('Capture preflight must be a passed Hard scene for the same slot, seed and layout')
    args.output = args.output.resolve()
    args.output.relative_to(ROOT)
    args.output.mkdir(parents=True, exist_ok=False)
    result = {'task_id': 'ICL037', 'profile': 'hard' if args.hard_slot is not None else 'clean', 'dataset_revision': DATASET_REVISION,
              'success': False, 'scene_smoke_passed': False,
              'source_sha256': {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in sorted((ROOT / 'tools').glob('*.py'))},
              'asset_manifest_sha256': hashlib.sha256((ROOT / 'configs/asset_provenance.json').read_bytes()).hexdigest()}
    app = None
    try:
        from shared_runtime.gpu_identity import resolve_gpu_selection
        from shared_runtime.official_launch import launch_official_app
        for attempt in range(4):
            try:
                selection = resolve_gpu_selection(args.gpu, graphics_order='kit_pci')
                break
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        result['gpu_selection'] = selection
        app = launch_official_app(REPO, args.gpu, gpu_selection=selection, isolate_cuda=True,
                                  isaaclab_root=REPO / 'third_party/IsaacLab',
                                  extra_kit_args='--/validate/p2p/enabled=false')
        run(args, app, result)
    except BaseException as error:
        result.update(success=False, error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        write(args.output / 'result.json', result)
        if app is not None:
            app.close(wait_for_replicator=False)
    key = next((name for enabled, name in ((args.smoke, 'scene_smoke_passed'),
                 (args.press_probe, 'press_probe_passed'), (args.plate_probe, 'plate_probe_passed')) if enabled), 'success')
    return int(not result.get(key))


if __name__ == '__main__':
    sys.exit(main())
