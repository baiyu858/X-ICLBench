"""Launch one native ICL025 scene and run the cuRobo expert."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import traceback
from unittest.mock import patch

import numpy as np

from scene import (ASSETS, BASE_OPACITY, COLLECTION_REVISION, FOOT_OPACITY, COMPATIBLE_MOTION_REVISION, FILL_MAX, MARK_HALF_WIDTH, REPO, RIM_OPACITY,
                   ROOT, SHELL_OPACITY, TARGET_LEVEL, VESSEL_SHADER, make_layout, measured_cutoff_correction,
                   measured_level_shift, write_json)

DEFAULT_TARGET_PARTICLES = 2960
FLOW_PROFILE = 'fine_level_feedback_top_up'
HARD_FLOW_PROFILE = 'fine_level_feedback_top_up_with_smaller_hard_tilts'


def adapt_to_recorded_failures(args, record):
    attempts = ROOT / ('hard_collection' if args.hard else 'clean_collection') / 'attempts'
    history_path = attempts.parent / 'history.json'
    if args.replay or not args.output.is_relative_to(attempts):
        return
    from_history = json.loads(history_path.read_text()).get(args.session, []) if history_path.is_file() else []
    if not from_history and args.hard:
        return
    if not from_history:
        archives = ROOT / 'prior_collection'
        for batch in ('pre_native_overhead_outline_20261201', 'pre_darker_cup_and_more_fill_20261201', 'pre_human_cup_shape_20261201', 'pre_visible_contour_20261130',
                      'pre_gripper_optics_20261130'):
            hint = archives / batch / 'episodes' / args.session / 'episode.json'
            if not hint.is_file():
                continue
            reference = json.loads(hint.read_text())
            for name, value in reference['motion_settings'].items():
                if name in ('target_particles', 'grasp_height_offset_m'):
                    continue
                if value is not None and hasattr(args, name):
                    setattr(args, name, value)
            args.source_shift = reference['source_shift_xy_m']
            args.cup_shift = reference['cup_shift_xy_m']
            if reference.get('collection_revision') == COMPATIBLE_MOTION_REVISION:
                args.recapture_from = hint.parent
            break
        return
    errors = []
    for attempt in from_history:
        failure_path = Path(attempt['attempt']) / 'failure.txt'
        if failure_path.is_file():
            lines = failure_path.read_text(errors='replace').splitlines()
            if lines:
                errors.append(lines[-1])
    if not errors:
        return
    if args.hard and not any(args.grasp_height_offset_m):
        bottle_slips = sum('bottle slipped' in tail for tail in errors)
        cup_slips = sum('cup slipped' in tail for tail in errors)
        bottle_offset = (.012, .019, .007)[(bottle_slips-1) % 3] if bottle_slips else 0.
        cup_offset = (.008, .012, .005)[(cup_slips-1) % 3] if cup_slips else 0.
        args.grasp_height_offset_m = (bottle_offset, cup_offset)
    if args.hard and not any(args.source_shift):
        invalid_initial = sum('Initial liquid state invalid' in tail for tail in errors)
        if invalid_initial:
            args.source_shift = ((0., .008), (-.010, 0.), (.011, .015), (0., -.014))[
                (invalid_initial-1) % 4]
    if args.hard:
        pushed_bottle = sum('bottle: pushed during grasp entry' in tail for tail in errors)
        if pushed_bottle >= 2:
            direction = 1 if record['objects']['bottle']['table_xy_m'][0] >= 0. else -1
            alternate = (pushed_bottle-2) % 4
            args.yaw += direction * (11., -12., 19., -19.)[alternate]
            args.grasp_height_offset_m = ((-.007, .004, .014, -.004)[alternate],
                                           args.grasp_height_offset_m[1])
    args.staged_recovery = args.staged_recovery or any("'spill_at_most_two_percent': False" in tail
                               or "displaced or tilted during pour" in tail for tail in errors)
    pour_obstructions = [tail for tail in errors if
                         'Target cup displaced or tilted during pour' in tail
                         or ('cuRobo pose planning failed' in tail
                             and any(phase in tail for phase in ('tilt_', 'recover_', 'transport')))]
    args.screen_pour_corridor = args.screen_pour_corridor or bool(pour_obstructions)
    if pour_obstructions:
        alternates = ((57., -.027, .058, .080), (35., .031, .041, .076),
                      (62., -.044, .074, .092), (42., .043, .047, .083))
        (args.staged_cup_yaw_deg, args.staged_cup_y_shift_m, args.staged_cup_radius_m,
         args.staged_cup_height_m) = alternates[(len(pour_obstructions)-1) % len(alternates)]
    displaced = sum('Target cup displaced or tilted during pour' in line for line in errors)
    if displaced >= 2:
        args.rim_clearance = max(args.rim_clearance, .055)
    source_y = record['objects']['bottle']['table_xy_m'][1]
    if len(pour_obstructions) >= 3 and not any(args.source_shift):
        if source_y > .065:
            args.source_shift = (0., -.023)
        elif source_y < -.18:
            args.source_shift = (0., .020)
    args.stabilize_filled_cup |= any('lower_cup: cuRobo pose planning failed' in line
                                      or 'return_above_cup: cup slipped' in line
                                      or (args.hard and "'vessels_upright': False" in line) for line in errors)
    args.stabilize_source_return |= any('return_above_bottle: cuRobo pose planning failed' in line
                                          or "'bottle_returned': False" in line
                                          or (args.hard and ('lower_bottle: bottle slipped' in line
                                                             or 'return_above_bottle: bottle slipped' in line))
                                          for line in errors)
    failed_handoffs = sum('handoff' in line for line in errors)
    source_x = record['objects']['bottle']['table_xy_m'][0]
    if failed_handoffs >= 2 and args.arm is None and abs(source_x) < .17:
        side = 1 if source_x >= 0 else -1
        args.arm = 0 if side == 1 else 1
        args.source_first = True
        if len(errors) >= 5 and not any(args.source_shift):
            args.source_shift = (-side * .025, 0.)
        if any('No collision-free elevated receiving-cup pose' in line for line in errors):
            args.staged_cup_radius_m = .116
            args.staged_cup_height_m = .107
            args.staged_cup_y_shift_m = .010
            args.screen_pour_corridor = True
    for attempt in reversed(from_history):
        progress_path = Path(attempt['attempt']) / 'expert_progress.json'
        if not progress_path.is_file():
            continue
        progress = json.loads(progress_path.read_text())
        result = progress.get('results', {})
        checks = result.get('amount_checks', {})
        poured = result.get('after_pour')
        if args.hard and poured and poured['outside_count'] > .035 * poured['particle_total']:
            args.screen_pour_corridor = True
            if args.pour_aim_offset_m == .010:
                args.pour_aim_offset_m = (.004, -.003, .016)[(len(errors)-1) % 3]
        if args.hard and any(sample['target_count'] < 20 and sample['outside_count'] > .013 * sample['particle_total']
                             for sample in progress.get('fluid_samples', ())):
            args.stabilize_source_transport = True
        if (args.rule == 'target_level' and checks.get('at_black_mark') is False
                and all(value for name, value in checks.items() if name != 'at_black_mark')
                and args.target_particles == DEFAULT_TARGET_PARTICLES):
            saved = json.loads(progress_path.with_name('scene_smoke.json').read_text())
            settings = saved['motion_settings']
            for name, value in settings.items():
                if hasattr(args, name):
                    setattr(args, name, value)
            args.source_shift = saved['source_shift_xy_m']
            args.cup_shift = saved['cup_shift_xy_m']
            previous_level = result['final_fluid']['cup_level_m']
            level_shift = measured_level_shift(result)
            if level_shift is not None:
                args.settling_level_change_m = level_shift
            # Keep the successful grasp and placement. Adjust the flow cutoff
            # using the liquid level actually measured after the cup settled.
            correction = measured_cutoff_correction(progress)
            steepened = any(p['name'] in ('tilt_80', 'tilt_85', 'tilt_90')
                            for p in result.get('phase_report', ()))
            if not saved.get('flow_profile') and previous_level > FILL_MAX and steepened:
                # The finer controller already removes the old late angle jump.
                args.target_particles = DEFAULT_TARGET_PARTICLES
            else:
                args.target_particles = min(3380, max(2500, args.target_particles + correction))
            print(f'[ICL025] prior settled level {previous_level:.5f} m; '
                  f'new cutoff {args.target_particles} particles', flush=True)
            return
        if (checks.get('spill_at_most_two_percent') is False
                and result['final_fluid']['outside_count'] > result['after_pour']['outside_count'] + 60):
            args.stabilize_filled_cup = True
            if result['after_pour']['outside_count'] <= .020 * result['after_pour']['particle_total']:
                saved_path = progress_path.with_name('scene_smoke.json')
                if saved_path.is_file():
                    saved = json.loads(saved_path.read_text())
                    settings = saved['motion_settings']
                    if not settings.get('stabilize_filled_cup'):
                        # A previously measured airborne pour already succeeded.
                        # Reuse its layout and motion settings with the new placement.
                        for name, value in settings.items():
                            if name != 'stabilize_filled_cup' and hasattr(args, name):
                                setattr(args, name, value)
                        args.screen_pour_corridor = settings.get('screen_pour_corridor', False)
                        args.source_shift = saved['source_shift_xy_m']
                        args.cup_shift = saved['cup_shift_xy_m']
                        args.stabilize_source_return = (
                            result['after_pour']['source_count'] >
                            result['final_fluid']['source_count'] + 60)
                        return
            break
    if 'spill_at_most_two_percent' in errors[-1] and abs(args.pour_aim_offset_m - .010) < 1e-6:
        args.pour_aim_offset_m = .004
    args.raise_approach = any(term in errors[-1] for term in
                              ('touched before closure', 'measured joint error', 'screen_enter_'))
    blocked_cup_entry = sum(any(term in line for term in
                                ('screen_enter_cup', 'enter_grasp_cup: cuRobo pose planning failed',
                                 'enter_grasp_cup: measured', 'approach_cup: measured',
                                 'cup: pushed during grasp entry', 'cup: touched before closure'))
                            for line in errors)
    blocked_bottle_entry = sum('bottle: touched before closure' in line
                               or 'enter_grasp_bottle: measured' in line
                               or 'approach_bottle: cuRobo pose planning failed' in line
                               or 'approach_bottle: measured' in line for line in errors)
    cup_x = record['objects']['cup']['table_xy_m'][0]
    if (blocked_cup_entry >= 5 and args.arm is None and abs(cup_x) < .065 and abs(source_x) < .08
            and ('enter_grasp_cup' in errors[-1] or 'screen_enter_cup' in errors[-1])):
        side = 1 if source_x >= 0 else -1
        args.arm = 0 if side == 1 else 1
        args.source_first = True
        if not any(args.source_shift):
            args.source_shift = (-side * .018, 0.)
        if not any(args.cup_shift):
            args.cup_shift = (side * .025, 0.)
    for label, blocked in (('cup', blocked_cup_entry), ('bottle', blocked_bottle_entry)):
        key = 'source_shift' if label == 'bottle' else 'cup_shift'
        x, y = record['objects'][label]['table_xy_m']
        if blocked < 2 or any(getattr(args, key)):
            continue
        if label == 'cup' and abs(x) < .080:
            source_x = record['objects']['bottle']['table_xy_m'][0]
            side = -1 if source_x >= 0 else 1
            dx = .026 if blocked <= 3 else .035
            setattr(args, key, (side * dx, .009 if y < -.130 else 0.))
        elif label == 'bottle' and abs(x) < .050:
            side = -1 if x < 0 else 1
            setattr(args, key, (side * (.020 if blocked <= 3 else .035), 0.))
        elif args.hard and blocked >= 3:
            direction = -1 if x >= 0. else 1
            distance = .013 if blocked == 3 else .022
            setattr(args, key, (direction * distance, .016 if y < -.14 else -.011))
        elif y < -.135:
            setattr(args, key, (0., .019 if blocked == 2 else .030))



def run(args, record, *, shared_app=None):
    from shared_runtime.gpu_identity import resolve_gpu_selection
    from shared_runtime.official_launch import launch_official_app
    from shared_runtime.official_scene import create_official_scene

    if args.replay:
        source = json.loads((args.replay / 'episode.json').read_text())
        if source['human']['preview_video_id'] != record['preview_video_id']:
            raise ValueError('Replay source does not belong to the selected video')
        layout = args.replay / 'source_layout.json'
        if hashlib.sha256(layout.read_bytes()).hexdigest() != source['source_layout_sha256']:
            raise ValueError('Replay layout hash mismatch')
        for path, digest in source['asset_sha256'].items():
            if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
                raise ValueError(f'Replay asset hash mismatch: {path}')
        scene = {**source, 'layout': json.loads(layout.read_text())}
        if args.replay_controller:
            for name, setting in source['motion_settings'].items():
                if hasattr(args, name):
                    setattr(args, name, setting)
            for name, setting in args.replay_motion.items():
                setattr(args, name, setting)
            args.probe = True
    else:
        recapture_prior = (json.loads((args.recapture_from / 'episode.json').read_text())
                           if args.recapture_from else None)
        if recapture_prior:
            args.source_shift = tuple(recapture_prior['source_shift_xy_m'])
            args.cup_shift = tuple(recapture_prior['cup_shift_xy_m'])
            for name, setting in recapture_prior.get('motion_settings', {}).items():
                if hasattr(args, name):
                    setattr(args, name, setting)
            if args.recapture_controller and args.hard:
                # Only use feedback from failed attempts at this same layout.
                previous = sorted((f.parent for f in args.output.parent.glob(f'{args.session}_*/failure.txt')
                                   if (f.parent / 'recapture_attempt.json').is_file()
                                   and (f.parent / 'source_layout.json').read_bytes() ==
                                       (args.recapture_from / 'source_layout.json').read_bytes()),
                                  key=lambda d: (d / 'failure.txt').stat().st_mtime_ns)
                if any((d / 'expert_progress.json').is_file() for d in previous):
                    from replay_clean import feedback_overrides
                    args.replay_motion = feedback_overrides(previous)
                    for name, setting in args.replay_motion.items():
                        setattr(args, name, setting)
        scene = make_layout(record, source_shift=args.source_shift, cup_shift=args.cup_shift, rule=args.rule)
    result_dir = args.output
    result_dir.mkdir(parents=True)
    if args.recapture_from:
        write_json(result_dir / 'recapture_attempt.json',
                   {'prior_trajectory': str(args.recapture_from.relative_to(ROOT)), 'fresh_rtx_capture': True})
    write_json(result_dir / 'source_layout.json', scene['layout'])
    scene['source_layout_sha256'] = hashlib.sha256((result_dir / 'source_layout.json').read_bytes()).hexdigest()
    scene['asset_sha256'] = json.loads((ASSETS / 'manifest.json').read_text())
    scene['profile'] = 'hard' if args.hard else 'clean'
    scene['output_mode'] = args.mode
    scene['flow_profile'] = (source.get('flow_profile', FLOW_PROFILE) if args.replay
                             else HARD_FLOW_PROFILE if args.hard else FLOW_PROFILE)
    args.hard_fine_tilts = scene['flow_profile'] == HARD_FLOW_PROFILE
    if args.replay_motion:
        scene['replay_motion_overrides'] = args.replay_motion
    scene['motion_settings'] = {'yaw': args.yaw, 'pitch': args.pitch, 'arm': args.arm,
                                'source_first': args.source_first,
                                'rim_clearance': args.rim_clearance, 'tilt_sign': args.tilt_sign,
                                'pour_aim_offset_m': args.pour_aim_offset_m,
                                'target_particles': args.target_particles, 'staged_recovery': args.staged_recovery,
                                'settling_level_change_m': args.settling_level_change_m,
                                'staged_cup_yaw_deg': args.staged_cup_yaw_deg,
                                'staged_cup_y_shift_m': args.staged_cup_y_shift_m,
                                'staged_cup_radius_m': args.staged_cup_radius_m,
                                'staged_cup_height_m': args.staged_cup_height_m,
                                'raise_approach': args.raise_approach,
                                'stabilize_filled_cup': args.stabilize_filled_cup,
                                'screen_pour_corridor': args.screen_pour_corridor,
                                'stabilize_source_return': args.stabilize_source_return,
                                **({'stabilize_source_transport': args.stabilize_source_transport}
                                   if args.hard else {}),
                                'grasp_height_offset_m': list(args.grasp_height_offset_m)}
    write_json(result_dir / 'seed.json', {'seed': scene['seed'], 'profile': scene['profile']})
    os.environ['ROBODOJO_ASSET_ROOT'] = str(ASSETS)
    boot_id = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    gpu_cache = ROOT / 'cache' / f'gpu_identity_{args.gpu}.json'
    cached = json.loads(gpu_cache.read_text()) if gpu_cache.is_file() else None
    if (cached and cached['boot_id'] == boot_id and cached['selection']['physical_gpu'] == args.gpu
            and os.environ.get('ROBODOJO_GRAPHICS_GPU') is None):
        selection = cached['selection']
    else:
        selection = resolve_gpu_selection(args.gpu, graphics_order='kit_pci')
        temporary = gpu_cache.with_suffix(f'.{os.getpid()}.json')
        write_json(temporary, {'boot_id': boot_id, 'selection': selection})
        temporary.replace(gpu_cache)
    app = env = None
    try:
        app = shared_app.get('app') if shared_app is not None else None
        if app is None:
            app = launch_official_app(REPO, args.gpu, gpu_selection=selection, isolate_cuda=True,
                                      isaaclab_root=REPO / 'third_party/IsaacLab')
            if shared_app is not None:
                shared_app['app'] = app
        from env.scene_manager.objects.fluid import particleUtils

        create_particles = particleUtils.add_physx_particleset_pointinstancer

        def water_density(*positional, **kwargs):
            if 'icl025_drink' in str(kwargs.get('path', '')):
                kwargs['particle_mass'] = .000027
            return create_particles(*positional, **kwargs)

        with patch.object(particleUtils, 'add_physx_particleset_pointinstancer', water_density):
            env, config, visuals = create_official_scene(
                REPO, 'pour_liquid_into_cup', selection['cuda_gpu'], scene['seed'],
                app, scene['layout'], capture_depth=args.mode == "recorded",
            )
        import carb
        settings = carb.settings.get_settings()
        settings.set('/rtx/rendermode', 'RayTracedLighting')
        if not args.replay or source.get('collection_revision') == COLLECTION_REVISION:
            settings.set_bool('/rtx/raytracing/fractionalCutoutOpacity', True)

        stage = env.scene_manager.stage
        from pxr import Usd, UsdGeom, UsdShade
        gripper_materials = {}
        for index in (0, 1):
            for link in ('link6', 'link7', 'link8'):
                scope = stage.GetPrimAtPath(f'/World/envs/env_0/robot{index}/{link}/visuals')
                for mesh in (prim for prim in Usd.PrimRange(scope) if prim.IsA(UsdGeom.Mesh)):
                    binding, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
                    if not binding:
                        raise RuntimeError(f'Official X5 gripper mesh has no material: {mesh.GetPath()}')
                    gripper_materials[str(mesh.GetPath())] = str(binding.GetPath())
        if len(gripper_materials) != 6:
            raise RuntimeError('Missing official material on bilateral X5 gripper links')
        if not args.replay:
            shell_shaders = {}
            for model in env.scene_manager.get_objects(env_ids=[0], object_type='rigid').values():
                role = model.instance_config['label']
                if role not in ('bottle', 'cup'):
                    continue
                root = stage.GetPrimAtPath(model.prim_path)
                mark = root.GetChild('LevelMark')
                if role == 'bottle':
                    shell = root.GetChild('ShellMesh')
                    material, _ = UsdShade.MaterialBindingAPI(shell).ComputeBoundMaterial()
                    shader = material.GetPrim().GetChild('Shader')
                    opacity = shader.GetAttribute('inputs:opacity').Get()
                    if (shader.GetAttribute('info:id').Get() != 'UsdPreviewSurface' or opacity != 1.
                            or mark or not root.GetChild('InsidePink') or not root.GetChild('BottomPink')):
                        raise RuntimeError('The matte pink large cup was not loaded as authored')
                    shell_shaders[role] = {'shader': 'UsdPreviewSurface', 'opacity': float(opacity),
                                           'has_black_mark': False,
                                           'base_and_inner_wall': True}
                    continue
                contours = {}
                for part, expected in (('ShellMesh', SHELL_OPACITY), ('RimVisual', RIM_OPACITY),
                                       ('BottomVisual', FOOT_OPACITY), ('BottomGlass', BASE_OPACITY)):
                    mesh = root.GetChild(part)
                    material, _ = UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()
                    if part in ('RimVisual', 'BottomVisual'):
                        shader = material.GetPrim().GetChild('Shader')
                        opacity = shader.GetAttribute('inputs:opacity').Get()
                        label = 'UsdPreviewSurface'
                        authored = shader.GetAttribute('info:id').Get() == label
                    else:
                        shader = material.GetPrim().GetChild('Surface')
                        opacity = shader.GetAttribute('inputs:opacity_constant').Get()
                        label = 'OmniPBR'
                        authored = (shader.GetAttribute('info:mdl:sourceAsset:subIdentifier').Get() == label
                                    and shader.GetAttribute('inputs:enable_opacity').Get() is True
                                    and shader.GetAttribute('inputs:opacity_threshold').Get() == 0)
                    if not authored or abs(opacity - expected) > .00001:
                        raise RuntimeError(f'{role}: {part} did not get the intended material')
                    contours[part] = {'opacity': opacity, 'shader': label,
                                      'face_count': len(UsdGeom.Mesh(mesh).GetFaceVertexCountsAttr().Get())}
                points = UsdGeom.Mesh(mark).GetPointsAttr().Get()
                mark_planes = sorted({round(float(point[2]), 6) for point in points})
                material, _ = UsdShade.MaterialBindingAPI(mark).ComputeBoundMaterial()
                shader = material.GetPrim().GetChild('Shader')
                mark_color = list(shader.GetAttribute('inputs:diffuseColor').Get())
                if (mark_planes != [round(TARGET_LEVEL - MARK_HALF_WIDTH, 6),
                                    round(TARGET_LEVEL + MARK_HALF_WIDTH, 6)]
                        or max(mark_color) > .035 or shader.GetAttribute('inputs:opacity').Get() != 1.):
                    raise RuntimeError('The target cup black band does not match the physical stopping level')
                shell_shaders[role] = {'parts': contours, 'black_mark_edge_heights_m': mark_planes,
                                       'black_mark_diffuse': mark_color}
            if set(shell_shaders) != {'bottle', 'cup'}:
                raise RuntimeError('The two human-style vessels were not verified')
            scene['renderer'] = {'rendermode': settings.get('/rtx/rendermode'),
                                 'vessel_shader': VESSEL_SHADER, 'vessel_walls': shell_shaders,
                                 'fractional_cutout_opacity': settings.get_as_bool('/rtx/raytracing/fractionalCutoutOpacity'),
                                 'gripper_materials': gripper_materials}
            scene['collection_revision'] = COLLECTION_REVISION
        scene['scene_interface'] = visuals['scene_interface']
        scene['gpu'] = selection
        from expert import FluidState, object_pose, run_expert

        liquid = FluidState(env)
        if not args.native_warm_start:
            from pxr import Vt
            seeded = np.asarray([tuple(point) for point in liquid.fluid.init_particle_positions],
                                dtype=np.float32)
            liquid.fluid.set_particle_positions(seeded)
            liquid.fluid.point_instancer.CreateVelocitiesAttr().Set(
                Vt.Vec3fArray.FromNumpy(np.zeros_like(seeded)))
            scene['fluid_initialization'] = 'official generated particle lattice and zero velocities before settling'
        else:
            scene['fluid_initialization'] = 'native warm-start particle state'
        for count in (0, 25, 50, 110):
            for _ in range(count):
                env.sim_step(render=False)
            snapshot_bottle = object_pose(env, 'bottle')
            snapshot_cup = object_pose(env, 'cup')
            snap = liquid.read(snapshot_bottle, snapshot_cup)
            print(f'[ICL025] settle +{count} {snap}', flush=True)
            if args.smoke:
                positions = liquid.fluid.get_particle_positions()[0]
                np.savez_compressed(result_dir / f'particles_{count}.npz', positions=positions,
                                    transform=liquid.transform, bottle_position=snapshot_bottle[0],
                                    bottle_attitude=snapshot_bottle[1], cup_position=snapshot_cup[0])
        bottle = object_pose(env, 'bottle')
        cup = object_pose(env, 'cup')
        settled = liquid.read(bottle, cup)
        scene['initial'] = {'bottle_xyz_m': bottle[0].tolist(), 'cup_xyz_m': cup[0].tolist(),
                            **settled}
        if args.hard:
            if (args.mode == 'recorded' and
                    (settled['target_count'] or settled['source_count'] < .995 * settled['particle_total'])):
                write_json(result_dir / 'initial_fluid.json', scene['initial'])
                raise RuntimeError(f'Initial liquid state invalid: {settled}')
            from hard_profile import apply_profile, create_guard, inspect_render
            prior_hard_scene = args.replay or args.recapture_from
            if prior_hard_scene:
                prior_plan = json.loads((prior_hard_scene / 'hard_scene.json').read_text())
                scene['hard_placement_variant'] = prior_plan['placement_variant']
            else:
                scene['hard_placement_variant'] = args.hard_variant
            hard_plan = apply_profile(env, args, scene, record)
            args.hard_guard = create_guard(env, hard_plan, result_dir)
            if not args.replay:
                scene['hard_render_quality'] = inspect_render(env, hard_plan, args.hard_guard, result_dir)
        write_json(result_dir / 'scene_smoke.json', scene)
        print(f'[ICL025] settled {scene["initial"]}', flush=True)
        if args.empty_cup_png:
            from cup_qa import save_native_empty_view
            save_native_empty_view(env, result_dir)
        if args.replay_controller:
            actual = run_expert(env, config, args, liquid)
            level = actual['final_fluid']['cup_level_m']
            checks = {'same_source_layout_sha256': scene['source_layout_sha256'] == source['source_layout_sha256'],
                      'same_seed': scene['seed'] == source['seed'],
                      'strict_amount_and_two_arm_contract': all(actual['amount_checks'].values())}
            report = {'passed': all(checks.values()), 'method': 'closed_loop_from_saved_layout_and_seed',
                      'checks': checks, 'final_fluid': actual['final_fluid'],
                      'step_count': actual['steps_completed'],
                      'motion_overrides': args.replay_motion,
                      'level_difference_m': abs(level-source['final_fluid']['cup_level_m'])}
            write_json(result_dir / 'physics_replay.json', report)
            print(f'[ICL025] Physics controller replay {report}', flush=True)
            if not report['passed']:
                raise RuntimeError('Closed-loop replay missed the saved task contract')
        elif args.replay:
            from replay import replay
            replay(env, config, args.replay, result_dir, liquid, visibility_probe=args.visibility_probe,
                   optics_sweep=args.optics_sweep, hard_guard=getattr(args, 'hard_guard', None))
        elif args.recapture_from:
            prior = json.loads((args.recapture_from / 'episode.json').read_text())
            if (prior.get('collection_revision') not in (COLLECTION_REVISION, COMPATIBLE_MOTION_REVISION)
                    or prior['human']['preview_video_id'] != record['preview_video_id'] or prior['seed'] != scene['seed']
                    or prior['source_shift_xy_m'] != scene['source_shift_xy_m']
                    or prior['cup_shift_xy_m'] != scene['cup_shift_xy_m']):
                raise ValueError('Recapture must use the selected human layout and simulation seed')
            if args.recapture_controller:
                actual = run_expert(env, config, args, liquid)
                checks = {
                    'same_source_layout_sha256': scene['source_layout_sha256'] == prior['source_layout_sha256'],
                    'same_seed': scene['seed'] == prior['seed'],
                    'strict_amount_and_two_arm_contract': all(actual['amount_checks'].values()),
                }
                report = {'passed': all(checks.values()), 'method': 'closed_loop_from_saved_layout_and_seed',
                          'checks': checks, 'final_fluid': actual['final_fluid'],
                          'step_count': actual['steps_completed'],
                          'level_difference_m': abs(actual['final_fluid']['cup_level_m'] -
                                                    prior['final_fluid']['cup_level_m'])}
                write_json(result_dir / 'physics_replay.json', report)
                print(f'[ICL025] Recapture controller {report}', flush=True)
                if not report['passed']:
                    raise RuntimeError('Closed-loop recapture missed the saved task contract')
                scene.update(actual, recapture_controller_source=str(args.recapture_from.relative_to(ROOT)))
            else:
                from replay import replay
                scene.update(replay(env, config, args.recapture_from, result_dir, liquid, record=True,
                                    hard_guard=getattr(args, 'hard_guard', None)))
            if args.output.name.startswith('v12_pilot_'):
                from cup_qa import save_level_side_view
                save_level_side_view(env, object_pose(env, 'cup')[0], result_dir)
            scene['status'] = 'validated'
            write_json(result_dir / 'episode.json', scene)
        elif not args.smoke:
            scene.update(run_expert(env, config, args, liquid))
            scene['status'] = 'validated' if not args.probe else 'physics_probe_passed'
            write_json(result_dir / 'episode.json', scene)
    except BaseException:
        (result_dir / 'failure.txt').write_text(traceback.format_exc())
        raise
    finally:
        try:
            if env is not None:
                if args.hard:
                    from shared_runtime.hard_scene import close_hard_environment
                    close_hard_environment(env)
                else:
                    env.close()
        finally:
            if app is not None and shared_app is None:
                app.close(wait_for_replicator=False)


def parse_request(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('gpu', type=int)
    parser.add_argument('session')
    parser.add_argument('output', type=Path)
    parser.add_argument('--hard', action='store_true')
    parser.add_argument('--hard-variant', type=int, default=0)
    parser.add_argument('--rule', choices=('target_level', 'full_transfer'),
                        help='Override the human rule for a diagnostic run')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--smoke', action='store_true')
    parser.add_argument('--empty-cup-png', action='store_true')
    modes.add_argument('--probe', action='store_true')
    modes.add_argument('--replay', type=Path)
    parser.add_argument('--replay-controller', action='store_true')
    parser.add_argument('--replay-motion', type=json.loads, default={})
    parser.add_argument('--visibility-probe', action='store_true')
    parser.add_argument('--optics-sweep', action='store_true')
    parser.add_argument('--recapture-from', type=Path)
    parser.add_argument('--recapture-controller', action='store_true',
                        help='Regenerate the motion with the expert from the saved layout and seed')
    parser.add_argument('--grasp-height-offset-m', nargs=2, type=float, default=(0., 0.))
    parser.add_argument('--native-warm-start', action='store_true')
    parser.add_argument('--source-shift', nargs=2, type=float, default=(0., 0.))
    parser.add_argument('--cup-shift', nargs=2, type=float, default=(0., 0.))
    parser.add_argument('--arm', type=int, choices=(0, 1))
    parser.add_argument('--source-first', action='store_true')
    parser.add_argument('--yaw', type=float, default=0.)
    parser.add_argument('--pitch', type=float, default=12.)
    parser.add_argument('--rim-clearance', type=float, default=.035)
    parser.add_argument('--pour-aim-offset-m', type=float, default=.010)
    parser.add_argument('--target-particles', type=int, default=DEFAULT_TARGET_PARTICLES)
    parser.add_argument('--settling-level-change-m', type=float, default=.0009)
    parser.add_argument('--staged-recovery', action='store_true')
    parser.add_argument('--staged-cup-yaw-deg', type=float, default=46.)
    parser.add_argument('--staged-cup-y-shift-m', type=float, default=0.)
    parser.add_argument('--staged-cup-radius-m', type=float, default=.058)
    parser.add_argument('--staged-cup-height-m', type=float, default=.080)
    parser.add_argument('--raise-approach', action='store_true')
    parser.add_argument('--stabilize-filled-cup', action='store_true')
    parser.add_argument('--stabilize-source-return', action='store_true')
    parser.add_argument('--stabilize-source-transport', action='store_true')
    parser.add_argument('--screen-pour-corridor', action='store_true')
    parser.add_argument('--tilt-sign', choices=(-1, 1), type=int)
    args = parser.parse_args(argv)
    if args.hard and not args.replay:
        # Put down the loaded target almost vertically before the fast empty reset.
        args.stabilize_filled_cup = True
    if args.replay_controller and args.replay is None:
        parser.error('--replay-controller also requires --replay')
    replay_keys = {'target_particles', 'settling_level_change_m', 'stabilize_filled_cup', 'stabilize_source_return',
                   'screen_pour_corridor', 'staged_cup_yaw_deg', 'staged_cup_y_shift_m',
                   'staged_cup_radius_m', 'staged_cup_height_m', 'pour_aim_offset_m'}
    if (not isinstance(args.replay_motion, dict) or not set(args.replay_motion) <= replay_keys
            or (args.replay_motion and not args.replay_controller)):
        parser.error('--replay-motion requires --replay-controller and valid motion settings')
    if not 0. <= args.settling_level_change_m <= .0024:
        parser.error('The settling level change must be between 0 and 2.4 mm')
    args.mode = ('replay' if args.replay else 'smoke' if args.smoke else
                 'unrecorded' if args.probe else 'recorded')
    if args.empty_cup_png and not args.smoke:
        parser.error('--empty-cup-png requires --smoke')
    args.output = args.output.resolve()
    if args.replay:
        args.replay = args.replay.resolve()
        if not args.replay.is_relative_to(ROOT):
            parser.error('Replay must refer to an ICL025 project episode')
    if not args.output.is_relative_to(ROOT):
        parser.error('Output must be under the ICL025 project')
    if args.hard_variant < 0:
        parser.error('Hard placement variant must be nonnegative')
    records = json.loads((ROOT / 'layouts' / ('human_hard_layouts.json' if args.hard else 'human_layouts.json')).read_text())
    record = next(record for record in records if record['session_id'] == args.session)
    args.rule = args.rule or record['amount_rule']
    if args.recapture_from:
        args.recapture_from = args.recapture_from.resolve()
        if args.mode != 'recorded' or not args.recapture_from.is_relative_to(ROOT):
            parser.error('Recapture requires a prior recorded episode in the project')
    if args.recapture_controller and not args.recapture_from:
        parser.error('--recapture-controller requires --recapture-from')
    if not (args.smoke or args.probe) and args.rule != record['amount_rule']:
        parser.error('Recorded episodes must follow the identified human amount rule')
    adapt_to_recorded_failures(args, record)
    return args, record


if __name__ == '__main__':
    run(*parse_request())
