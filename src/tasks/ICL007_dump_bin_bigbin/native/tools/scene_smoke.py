"""Initialize one native ICL007 scene and inspect the liquid at rest."""
from xiclbench.paths import expand_path
import argparse
import json
import os
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
from scene_layout import OFFICIAL_ASSETS, ROOT, authored_scene
REPO = Path(expand_path('${ROBODOJO_SOURCE_ROOT}'))

def link_children(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    for child in source.iterdir():
        target = destination / child.name
        if not target.exists() and (not target.is_symlink()):
            target.symlink_to(child, target_is_directory=child.is_dir())

def overlay():
    local = ROOT / 'assets'
    local_objects = local / 'Object/RoboDojo'
    for category in ('Rigid', 'Fluid'):
        link_children(OFFICIAL_ASSETS / 'Object/RoboDojo' / category, local_objects / category)
    link_children(OFFICIAL_ASSETS / 'Object/RoboDojo', local_objects)
    link_children(OFFICIAL_ASSETS, local)
    return local

def run(args, scene):
    from shared_runtime.gpu_identity import resolve_gpu_selection
    from shared_runtime.official_launch import launch_official_app
    from shared_runtime.official_scene import create_official_scene
    selection = resolve_gpu_selection(args.gpu, graphics_order='kit_pci')
    if args.result_dir.exists():
        raise FileExistsError(args.result_dir)
    args.result_dir.mkdir()
    os.environ['ROBODOJO_ASSET_ROOT'] = str(overlay())
    app = launch_official_app(REPO, args.gpu, gpu_selection=selection, isolate_cuda=True, isaaclab_root=REPO / 'third_party/IsaacLab')
    env = recorder = None
    try:
        with ExitStack() as stack:
            if args.water_mass:
                from env.scene_manager.objects.fluid import particleUtils
                add_particles = particleUtils.add_physx_particleset_pointinstancer
                fluid = scene['native_layout']['Fluid']['icl007_liquid'][0]
                spacing = 2 * fluid['physics']['particle_system']['fluid_rest_offset']
                mass = 1000 * spacing ** 3

                def with_water_mass(*positional, **kwargs):
                    if 'icl007_liquid' in str(kwargs.get('path', '')):
                        kwargs['particle_mass'] = mass
                    return add_particles(*positional, **kwargs)
                stack.enter_context(patch.object(particleUtils, 'add_physx_particleset_pointinstancer', with_water_mass))
            env, config, visuals = create_official_scene(REPO, 'pour_liquid_into_cup', selection['cuda_gpu'], scene['seed'], app, scene['native_layout'], capture_depth=True)
        import numpy as np
        objects = env.scene_manager.get_objects(env_ids=[0], object_type='fluid')
        liquid, = objects.values()
        initial = len(liquid.get_particle_positions()[0])
        from pxr import UsdPhysics
        set_mass = UsdPhysics.MassAPI(liquid.point_instancer.GetPrim()).GetMassAttr().Get()
        if args.water_mass and (not np.isclose(set_mass, initial * mass)):
            raise RuntimeError(f'Expected liquid set mass {initial * mass}, got {set_mass}')
        for _ in range(75):
            env.sim_step(render=True)
        if args.hard:
            from hard_profile import apply_profile
            apply_profile(env, args.result_dir, scene, clutter_retry=args.clutter_retry)
        positions, _, _ = liquid.get_particle_positions()
        if initial == 0 or len(positions) != initial or (not np.isfinite(positions).all()):
            raise RuntimeError('Invalid PhysX particle state')
        scene.update(particle_count=initial, liquid_set_mass_kg=set_mass, water_mass=args.water_mass, scene_interface=visuals['scene_interface'], gpu_selection=selection, status='native_reset_and_particle_step_completed')
        (args.result_dir / 'scene_smoke.json').write_text(json.dumps(scene, indent=2) + '\n')
        if args.motion_probe or args.rim_probe:
            from shared_runtime.tiled_video_capture import RGBVideoRecorder
            if not args.dataset:
                recorder = RGBVideoRecorder(env, args.result_dir / 'video.mp4', camera_name='cam_head', fps=30, every_steps=1, all_cameras=True, include_third_person=True)
                recorder.warmup()
            if args.rim_probe:
                from rim_probe import probe
                motion = probe(env, config, REPO, args.result_dir, recorder, vertical=args.vertical_rim, rim_depth_mm=args.rim_depth_mm, holding_gains=args.holding_gains, hold_m=args.hold_mm / 1000, grasp_tab=args.grasp_tab, pour=args.pour, tab_pitch=args.tab_pitch, pour_yaw=args.pour_yaw, pour_direction=args.pour_direction, stiffness=args.grip_stiffness, dataset=args.dataset, axial_entry=args.axial_entry, joint_recovery=args.joint_recovery, check_clearance=args.bowl_clearance, near_side=args.near_side_pour, target_arm=args.target_arm, screen_ik=args.screen_pour_ik, wide_approach=args.wide_approach, smooth_transport=args.smooth_transport, clear_after_pour=args.clear_after_pour, route_skip=args.route_skip, rim_aim=args.rim_aim, transport_settle=args.transport_settle, retreat_before_upright=args.retreat_before_upright, final_tilt=args.final_tilt, aim_inset_mm=args.aim_inset_mm, hard_scene=scene.get('hard_scene'))
            else:
                from motion_probe import probe
                motion = probe(env, config, REPO, args.result_dir, recorder)
            if args.dataset:
                pour = json.loads((args.result_dir / 'pour_probe.json').read_text())
                scene['variant'].update(target_opening_diameter_m=pour['target_opening_diameter_m'], completion_ratio=pour['completion_ratio'])
                scene['status'] = 'validated'
                result = {**scene, **motion, 'motion_settings': {key: value for key, value in vars(args).items() if key not in {'gpu', 'result_dir', 'print_layout', 'session'}}}
                result_file = 'episode.json'
            else:
                result = {'motion': motion, 'rgb_frames': recorder.frame_count, 'camera_videos': recorder.camera_videos}
                result_file = 'motion_probe.json'
            (args.result_dir / result_file).write_text(json.dumps(result, indent=2) + '\n')
    except Exception as exc:
        import traceback
        (args.result_dir / 'failure.txt').write_text(traceback.format_exc())
        print(f'ICL007 probe failed: {exc}', flush=True)
        raise
    finally:
        try:
            if recorder is not None:
                recorder.close()
        finally:
            try:
                if env is not None:
                    env.close()
            finally:
                app.close(wait_for_replicator=False)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', default='session_009')
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--result-dir', type=Path)
    probes = parser.add_mutually_exclusive_group()
    probes.add_argument('--motion-probe', action='store_true')
    probes.add_argument('--rim-probe', action='store_true')
    parser.add_argument('--rim-bowl', action='store_true')
    parser.add_argument('--cup-source', action='store_true')
    parser.add_argument('--grasp-tab', action='store_true')
    parser.add_argument('--target-shift-x', type=float, default=0.0)
    parser.add_argument('--target-shift-y', type=float, default=0.0)
    parser.add_argument('--source-yaw', type=float, choices=(-110.0, -75.0, -45.0, -25.0, 0.0, 25.0, 45.0, 60.0, 65.0, 75.0, 85.0, 90.0, 95.0, 110.0), default=0.0)
    parser.add_argument('--tab-pitch', type=float, default=90.0)
    parser.add_argument('--axial-entry', action='store_true')
    parser.add_argument('--joint-recovery', action='store_true')
    parser.add_argument('--bowl-clearance', action='store_true')
    parser.add_argument('--near-side-pour', action='store_true')
    parser.add_argument('--target-arm', action='store_true')
    parser.add_argument('--screen-pour-ik', action='store_true')
    parser.add_argument('--wide-approach', action='store_true')
    parser.add_argument('--smooth-transport', action='store_true')
    parser.add_argument('--clear-after-pour', action='store_true')
    parser.add_argument('--route-skip', type=int, choices=(0, 1, 3), default=0)
    parser.add_argument('--rim-aim', action='store_true')
    parser.add_argument('--aim-inset-mm', type=int, choices=range(25, 56))
    parser.add_argument('--transport-settle', action='store_true')
    parser.add_argument('--retreat-before-upright', action='store_true')
    parser.add_argument('--final-tilt', type=int, choices=(75, 85, 95), default=95)
    parser.add_argument('--pour-yaw', type=float, default=0.0)
    parser.add_argument('--pour-direction', type=float)
    parser.add_argument('--pour', action='store_true')
    parser.add_argument('--dataset', action='store_true')
    parser.add_argument('--vertical-rim', action='store_true')
    parser.add_argument('--holding-gains', action='store_true')
    parser.add_argument('--grip-stiffness', type=float, default=23000.0)
    parser.add_argument('--water-mass', action='store_true')
    parser.add_argument('--hold-mm', type=int, choices=range(-10, 1), default=0)
    parser.add_argument('--rim-depth-mm', type=int, choices=range(0, 31), default=0)
    parser.add_argument('--print-layout', action='store_true')
    parser.add_argument('--hard', action='store_true')
    parser.add_argument('--clutter-retry', type=int, default=0)
    parser.add_argument('--hard-layout-scale', type=float, nargs=2, default=(0.72, 0.88))
    args = parser.parse_args()
    if not 1000 <= args.grip_stiffness <= 23000:
        parser.error('--grip-stiffness must be between 1000 and 23000')
    if args.pour and (not (args.rim_probe and args.grasp_tab and args.water_mass)):
        parser.error('--pour requires --rim-probe, --grasp-tab and --water-mass')
    if args.dataset and (not args.pour):
        parser.error('--dataset requires --pour')
    if args.rim_depth_mm and (not (args.rim_probe and args.vertical_rim)):
        parser.error('--rim-depth-mm requires --rim-probe and --vertical-rim')
    scene = authored_scene(args.session, rim_bowl=args.rim_bowl, cup_source=args.cup_source, grasp_tab=args.grasp_tab, target_shift_x=args.target_shift_x, target_shift_y=args.target_shift_y, source_yaw=args.source_yaw, hard=args.hard, hard_layout_scale=args.hard_layout_scale)
    if args.print_layout:
        print(json.dumps(scene, indent=2))
        return
    if args.gpu is None or args.result_dir is None:
        parser.error('Native smoke requires --gpu and --result-dir')
    args.result_dir = args.result_dir.resolve()
    if not args.result_dir.is_relative_to(ROOT):
        parser.error('--result-dir must be inside the ICL007 task')
    run(args, scene)
if __name__ == '__main__':
    main()
