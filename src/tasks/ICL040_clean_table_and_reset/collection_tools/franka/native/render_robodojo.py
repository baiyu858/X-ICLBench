"""Render an initial sorting scene with RoboDojo assets and its Isaac launcher.

This is a stationary scene/material/camera inspection, NOT a sorting rollout.
Head composition is user approved; the other optics use the ICL053 snapshot.
Only --render launches Isaac. --prepare-only validates inputs without a GPU.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from core.common.franka.collection_tools.storage_guard import atomic_write

REPO = Path(os.environ.get('ROBODOJO_ROOT', '/data0/ouziyi/workspace/RoboDojo'))
NATIVE = Path('/data0/kangning/workspace/franka_validation_kn/native_tasks')
SHARED = Path('/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo')
TASK = Path(__file__).resolve().parent
COMMON_ROOT = Path(__file__).resolve().parents[1]
if not (COMMON_ROOT/'franka_config').is_dir(): COMMON_ROOT=TASK.parent
sys.path.insert(0,str(COMMON_ROOT))
from franka_config import load_config, save_snapshot, load_task_bundle, save_task_bundle, scene_robots, camera_scene_config, front_specs, sorting_table_config, physics_dt
for root in (REPO, SHARED, NATIVE):
    sys.path.insert(0, str(root))


def write(path, value):
    atomic_write(path, value)


def close_captures(captures):
    """Finalize every encoder before touching shared SyntheticData graph nodes.

Graph teardown can reference invalid nodes on this Kit build. Keep those
warnings separate from fatal encoder errors and never mask a render exception.
"""
    writer_errors, warnings = [], []
    for name, capture in captures.items():
        try:
            capture['writer'].close()
        except Exception as exc:
            writer_errors.append(dict(camera=name, operation='writer.close', error=repr(exc)))
    # Detach all annotators before destroying any render product: their graph
    # dependencies may be shared across cameras.
    for operation in ('detach', 'destroy'):
        for name, capture in captures.items():
            try:
                if operation == 'detach':
                    capture['rgb'].detach(capture['product'])
                else:
                    capture['product'].destroy()
            except Exception as exc:
                warnings.append(dict(camera=name, operation=operation, error=repr(exc)))
    return writer_errors, warnings


def resolve_object_usd(reference):
    usd = Path(reference)
    if usd.parts[:1] == ('assets',):
        relative = Path(*usd.parts[1:])
        if relative == Path('.') or '..' in relative.parts:
            raise ValueError(f'Expected a task asset path under assets/: {reference}')
        from assisted_folded_cloth import rag_asset_path
        return rag_asset_path(relative)
    if (usd.name == 'sponge_blue.usda'
            and usd.parent.parts[-2:] == ('ICL040_clean_table_and_reset', 'assets')
            and not usd.is_file()):
        from assisted_folded_cloth import rag_asset_path
        return rag_asset_path(usd.name)
    return usd


def prepare(args, scene=None):
    import yaml
    from shared_runtime.asset_paths import asset_root
    # camera_profile is a pure constant module; importing multi_camera_capture
    # would load Isaac too early, before AppLauncher.
    root = asset_root(REPO)
    snapshot = args.icl053_config.resolve()
    config = yaml.safe_load(snapshot.read_text())
    scene = json.loads(args.scene.read_text()) if scene is None else copy.deepcopy(scene)
    scene['target_region_visuals']={}
    bundle=load_task_bundle(config_path=getattr(args,'franka_config',None))
    common=bundle['common']
    scene['robots']=scene_robots(common)
    # Match the current ICL010 launcher: per-arm home overrides take priority.
    for side, robot in scene['robots'].items():
        robot['initial_joint_radians']=copy.deepcopy(common['robot']['arms'][side].get('initial_joint_pos', common['robot']['initial_joint_pos']))
    icl010=COMMON_ROOT/'native_tasks/icl010_shoebox_fast_v22'
    stand_source=icl010/'scene_icl010.yml'
    scene['camera_stand']=copy.deepcopy(common['camera_stand'] if 'camera_stand' in common else yaml.safe_load(stand_source.read_text())['camera_stand'])
    scene['camera_stand_source']=common['_source'] if 'camera_stand' in common else str(stand_source)
    scene['table']=sorting_table_config(common,scene['table'])
    config['cameras']=camera_scene_config(common)
    config['physics_dt_s']=physics_dt(common)
    head=copy.deepcopy(common['cameras']['head'])
    if getattr(args,'head_camera',None):
        approved=json.loads(args.head_camera.read_text())
        head.update(pos=approved['position_m'],quat_wxyz=approved['quaternion_wxyz'],
            resolution=approved['resolution'],focal_length_mm=approved['focal_length_mm'],
            horizontal_aperture_mm=approved['horizontal_aperture_mm'],vertical_aperture_mm=approved['vertical_aperture_mm'],
            clipping_range_m=approved['clipping_range_m'])
        print('[FRANKA CONFIG] Explicit --head-camera override: '+str(args.head_camera),flush=True)
    print('[FRANKA CONFIG] '+common['_source']+' sha256='+common['_sha256'],flush=True)
    save_task_bundle(args.out,bundle)
    objects = []
    for item in scene['objects']:
        name, kind = item['name'], item['category']
        usd = resolve_object_usd(item['usd'])
        scales = item.get('scale', [1., 1., 1.])
        if not usd.is_file():
            raise FileNotFoundError(usd)
        objects.append(dict(name=name, category=kind, usd=str(usd), scale=scales,
                            xy=item['initial'][:2],mass_kg=item.get('mass_kg',.08),
                            color_rgb=item.get('color_rgb')))
    hard=scene.get('hard_randomization',{})
    light=copy.deepcopy(hard.get('lighting') or config['lights']['presets'][config['lights']['active']])
    for spec in scene.get('distractors',[]):
        usd = resolve_object_usd(spec['usd'])
        if not usd.is_file():
            raise FileNotFoundError(usd)
        objects.append(dict(name='distractor_'+spec['name'],category='distractor',usd=str(usd),
            scale=spec['scale'],xy=spec['pos_xy_m'],yaw_deg=spec['yaw_deg'],mass_kg=spec['mass_kg']))
    required = [root / light['texture'], Path(common['robot']['usd_path']),
                root / config['environment']['room']['usd']]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    manifest = dict(kind='stationary_RoboDojo_Isaac_RTX_scene_preview', training_episode=False,
        physical_sorting_verified=False, rendered=False, seconds=args.seconds,
        fps=config['cameras']['fps'], physics_dt_s=physics_dt(common), head=head,
        head_policy='live common Franka config unless explicit --head-camera override', franka_config=common,
        icl053_snapshot=str(snapshot), icl053_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        icl053_cameras=copy.deepcopy(config['cameras']),
        front_cameras=front_specs(common),
        wrist_mount=dict(link=common['cameras']['wrist']['mount_link'],pos=common['cameras']['wrist']['pos'],quat_wxyz=common['cameras']['wrist']['quat_wxyz']),
        objects=objects, scene=scene, assets=str(root), light=light,
        note='No commanded sorting motion or formal depth/state recording in this render inspection.')
    return manifest, config


def render(args, manifest, config, episode_runner=None):
    import tempfile
    for variable, folder in [('TMPDIR', 'tmp'), ('XDG_CACHE_HOME', 'cache'), ('XDG_CONFIG_HOME', 'config')]:
        cache_root=os.environ.get('ICL040_CACHE_ROOT')
        path=Path(cache_root)/args.out.name/folder if cache_root else args.out/folder
        path.mkdir(parents=True)
        if cache_root:(args.out/folder).symlink_to(path,target_is_directory=True)
        os.environ[variable] = str(path)
    tempfile.tempdir = None
    os.environ.setdefault('SETUPTOOLS_SCM_PRETEND_VERSION', '0.0.0')
    from t04_launch import launch_app
    app = launch_app(REPO, args.gpu, args.out / 'kit.log', args.graphics_gpu)
    captures = {}
    try:
        import numpy as np
        import torch
        import imageio.v2 as imageio
        import omni.usd
        import omni.replicator.core as rep
        import carb
        import isaaclab.sim as sim_utils
        from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
        from pxr import Gf, Usd, UsdGeom, UsdPhysics, PhysxSchema
        import env.global_configs as paths
        paths.ROBOTS_PATH = str(REPO / 'Assets/Robots')
        from env.robot_manager.robot_config.franka import get_robot_config
        from env.scene_manager.objects.room import Room
        from env.scene_manager.objects.ground import Ground
        from env.scene_manager.objects.background import Background
        from shared_runtime.official_environment import apply_table_color
        from isaacsim.core.prims import SingleXFormPrim
        sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=manifest['physics_dt_s'], device='cuda:0'))
        stage = omni.usd.get_context().get_stage()
        settings=carb.settings.get_settings()
        for key,value in [('/exts/omni.replicator.core/Orchestrator/enabled',True),
                          ('/app/asyncRendering',False),('/omni/replicator/asyncRendering',False)]:
            settings.set_bool(key,value)
        table = manifest['scene']['table']
        top = table['surface_z_m']
        cfg = sim_utils.CuboidCfg(size=(table['width_m'], table['depth_m'], table.get('thickness_m',.05)),
            collision_props=sim_utils.CollisionPropertiesCfg() if episode_runner else None)
        cfg.func('/World/Table', cfg, translation=tuple(table.get('center_m',[0,0,top-table.get('thickness_m',.05)/2])))
        style=manifest['scene'].get('hard_randomization',{}).get('table_style','clean')
        if style=='clean':
            clean=next(t for t in config['appearance']['table_styles'] if t['name']=='clean')
            manifest['table_visual']=apply_table_color(stage,'/World/Table',tuple(clean['rgb']),SingleXFormPrim('/World/Table'))
        else:
            from shared_runtime.table_appearance import sample_table_appearance,apply_table_appearance
            appearance=sample_table_appearance(getattr(args,'seed',manifest['scene']['seed']),{'styles':[style]})
            # Texture a visual-only mesh; the authoritative table collision stays unchanged.
            cx,cy,_=table['center_m'];hx=table['width_m']/2;hy=table['depth_m']/2
            cloth=UsdGeom.Mesh.Define(stage,'/World/TableCloth')
            cloth.CreatePointsAttr([(cx-hx,cy-hy,top+.0003),(cx+hx,cy-hy,top+.0003),
                                    (cx+hx,cy+hy,top+.0003),(cx-hx,cy+hy,top+.0003)])
            cloth.CreateFaceVertexCountsAttr([4]);cloth.CreateFaceVertexIndicesAttr([0,1,2,3])
            cloth.CreateSubdivisionSchemeAttr('none')
            manifest['table_visual']=apply_table_appearance(stage,'/World/TableCloth',appearance,args.out)
        hard_scene = manifest['scene'].get('hard_randomization', {}).get('frozen_scene')
        if hard_scene:
            from shared_runtime.hard_scene_usd import spawn_distractor
            for item in hard_scene['distractors']:
                spawn_distractor(stage, item)
            manifest['hard_scene'] = hard_scene
        for name, region in manifest['scene'].get('target_regions',{}).items():
            visuals=manifest['scene']['target_region_visuals']
            color=tuple(visuals['colors_rgb'][name])
            hx, hy = region['half_extent_xy']
            mat = sim_utils.PreviewSurfaceCfg(diffuse_color=color,emissive_color=tuple(x*visuals['emission_strength'] for x in color),roughness=.85)
            cfg = sim_utils.CuboidCfg(size=(2*hx, 2*hy, .002), visual_material=mat,
                collision_props=sim_utils.CollisionPropertiesCfg() if episode_runner else None)
            cfg.func('/World/Region_'+name, cfg, translation=(*region['center_xy'], top+.001))
            # Visual borders only: preserve region collision, dimensions and success criteria.
            cx,cy=region['center_xy']
            black=visuals['border_black_width_m'];white=visuals['border_white_width_m']
            for tag,inset,width,rgb in [('black',0.,black,(.005,.005,.005)),('white',black,white,(1.,1.,1.))]:
                bx,by=hx-inset,hy-inset
                strips=[((2*bx,width,.0004),(cx,cy-by+width/2,top+.0023)),
                        ((2*bx,width,.0004),(cx,cy+by-width/2,top+.0023)),
                        ((width,2*by,.0004),(cx-bx+width/2,cy,top+.0023)),
                        ((width,2*by,.0004),(cx+bx-width/2,cy,top+.0023))]
                for j,(size,pos) in enumerate(strips):
                    border=sim_utils.CuboidCfg(size=size,visual_material=sim_utils.PreviewSurfaceCfg(
                        diffuse_color=rgb,emissive_color=tuple(x*.1 for x in rgb),roughness=1.))
                    border.func(f'/World/RegionBorder_{name}_{tag}_{j}',border,translation=pos)

        objects = {}
        for item in manifest['objects']:
            deformable=manifest['scene'].get('deformable_wipe_tool',{})
            if episode_runner and item['name']==deformable.get('name'):
                from assisted_folded_cloth import spawn
                objects[item['name']]=spawn(stage,'/World/Objects/'+item['name'],item['xy'],top,
                    layers=deformable.get('layers',4),nx=deformable.get('grid_x',41),ny=deformable.get('grid_y',81),
                    create_grasp_frame=deformable.get('kinematic_grasp_frame',False) and not deformable.get('local_particle_patch',False))
                item['physics_mode']='four-layer particle cloth with contact-gated assisted grasp'
                continue
            prim = stage.DefinePrim('/World/Objects/'+item['name'], 'Xform')
            prim.GetReferences().AddReference(item['usd'])
            if item.get('color_rgb') is not None:
                from pxr import UsdShade, Sdf
                material=UsdShade.Material.Define(stage,'/World/TaskMaterials/'+item['name'])
                shader=UsdShade.Shader.Define(stage,str(material.GetPath())+'/Surface')
                shader.CreateIdAttr('UsdPreviewSurface')
                shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*item['color_rgb']))
                shader.CreateInput('roughness',Sdf.ValueTypeNames.Float).Set(.35)
                material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(),'surface')
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(material,bindingStrength=UsdShade.Tokens.strongerThanDescendants)
            xf = UsdGeom.Xformable(prim)
            xf.ClearXformOpOrder()
            translate = xf.AddTranslateOp()
            if item.get('yaw_deg') is not None:
                import math
                theta=math.radians(item['yaw_deg'])/2
                xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble,opSuffix="sorting").Set(Gf.Quatd(math.cos(theta),Gf.Vec3d(0,0,math.sin(theta))))
            xf.AddScaleOp().Set(Gf.Vec3f(*item['scale']))
            # Reference geometry supplies real textures/materials. Compute its
            # imported bounds rather than assuming all asset pivots coincide.
            bounds = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default','render']).ComputeWorldBound(prim).ComputeAlignedRange()
            if bounds.IsEmpty():
                raise RuntimeError('Empty asset geometry: '+item['name'])
            xy=list(item['xy'])
            if item['category']=='distractor':
                xy=[xy[i]-(float(bounds.GetMin()[i])+float(bounds.GetMax()[i]))/2 for i in range(2)]
            translate.Set(Gf.Vec3d(*xy,top-float(bounds.GetMin()[2])+.002))
            # Deliberately stationary scene inspection, not a dynamic episode.
            bodies=[d for d in Usd.PrimRange(prim) if d.HasAPI(UsdPhysics.RigidBodyAPI)]
            if episode_runner:
                if not bodies: bodies=[prim];UsdPhysics.RigidBodyAPI.Apply(prim)
                if len(bodies)!=1: raise RuntimeError('Expected one rigid body for '+item['name'])
                body=bodies[0]
                api=UsdPhysics.RigidBodyAPI(body)
                api.CreateKinematicEnabledAttr(False);api.CreateRigidBodyEnabledAttr(True)
                PhysxSchema.PhysxRigidBodyAPI.Apply(body).CreateDisableGravityAttr(False)
                UsdPhysics.MassAPI.Apply(body).CreateMassAttr(item.get('mass_kg',.12 if item['category']=='bowl' else .08))
                colliders=[d for d in Usd.PrimRange(prim) if d.HasAPI(UsdPhysics.CollisionAPI)]
                if not colliders:
                    for d in Usd.PrimRange(prim):
                        if d.IsA(UsdGeom.Mesh):
                            UsdPhysics.CollisionAPI.Apply(d)
                            UsdPhysics.MeshCollisionAPI.Apply(d).CreateApproximationAttr('convexDecomposition')
                else:
                    for d in colliders: UsdPhysics.CollisionAPI(d).CreateCollisionEnabledAttr(True)
                objects[item['name']]=RigidObject(RigidObjectCfg(prim_path=str(prim.GetPath()),spawn=None))
                item['physics_mode']='dynamic rigid body; engineering mass; contact grasp verification required'
            else:
                for body in bodies: UsdPhysics.RigidBodyAPI(body).CreateKinematicEnabledAttr(True)
        root = Path(manifest['assets'])
        room_cfg = dict(config['environment']['room'])
        room_usd = root / room_cfg.pop('usd')
        Room('/World/Room', str(room_usd), room_cfg)
        ground_cfg = copy.deepcopy(config['environment']['ground'])
        spacing = ground_cfg.pop('env_spacing')
        Ground('/World/Ground', ground_cfg, env_spacing=spacing)
        light=manifest['light']
        cfg=sim_utils.DomeLightCfg(intensity=float(light['intensity']),color=tuple(float(x) for x in light.get('color_rgb',[1.,1.,1.])),texture_file=str(root/light['texture']))
        cfg.func('/World/Light',cfg)
        manifest['light_stage_readback']={'color_rgb':list(stage.GetPrimAtPath('/World/Light').GetAttribute('inputs:color').Get())}
        if not np.allclose(manifest['light_stage_readback']['color_rgb'],light.get('color_rgb',[1,1,1])):raise RuntimeError('Light RGB mismatch')
        from franka_config.icl010_head_stand import ensure_icl010_head_camera_stand
        manifest['camera_stand'] = ensure_icl010_head_camera_stand(stage, {'camera_stand': manifest['scene']['camera_stand'], 'cameras': {'head': manifest['head']}, 'table': manifest['franka_config']['table']}, sim_utils)
        arms = {}
        for side, robot in manifest['scene']['robots'].items():
            r=manifest['franka_config']['robot']
            initial=dict(zip(r['arm_joint_names'],robot['initial_joint_radians']))
            initial.update({name:r['gripper_open_m'] for name in r['finger_joint_names']})
            cfg = get_robot_config()
            cfg.spawn.usd_path=manifest['franka_config']['robot']['usd_path']
            arms[side] = Articulation(cfg.replace(prim_path='/World/Robot_'+side,
                init_state=cfg.init_state.replace(pos=tuple(robot['base_xyz']),
                rot=tuple(robot['base_quat_wxyz']), joint_pos=initial)))
        deformable=manifest['scene'].get('deformable_wipe_tool',{})
        if deformable.get('local_particle_patch',False):
            collider_paths=[]
            for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot_right'),Usd.TraverseInstanceProxies()):
                if p.HasAPI(UsdPhysics.CollisionAPI) and any(n in str(p.GetPath()) for n in ('panda_leftfinger','panda_rightfinger','panda_hand')):
                    collider_paths.append(p.GetPath())
            if not collider_paths:
                for body_name in ('panda_leftfinger','panda_rightfinger','panda_hand'):
                    body=stage.GetPrimAtPath('/World/Robot_right/'+body_name)
                    if not body.IsValid():raise RuntimeError('Could not resolve cloth grasp collision body '+body_name)
                    collider_paths.append(body.GetPath())
            system=stage.GetPrimAtPath('/World/Objects/'+deformable['name']+'_Particles')
            UsdPhysics.FilteredPairsAPI.Apply(system).CreateFilteredPairsRel().SetTargets(collider_paths)
            manifest['cloth_gripper_collision_filter']=[str(p) for p in collider_paths]
        sim.reset()
        for body in objects.values():
            if getattr(body,'is_deformable_cloth',False):body.initialize()
        for robot in arms.values():
            robot.write_joint_state_to_sim(robot.data.default_joint_pos, torch.zeros_like(robot.data.default_joint_pos))
            robot.set_joint_position_target(robot.data.default_joint_pos)

        if episode_runner:
            # Settle under physics before creating the recording timeline.
            settle=manifest['scene'].get('initial_settle',{})
            minimum=float(settle.get('minimum_seconds',1.0))
            maximum=float(settle.get('maximum_seconds',6.0))
            interval=max(1,round(.05/manifest['physics_dt_s']))
            stable_seconds=0.;previous_cloth={};settled=False
            for warm_step in range(1,round(maximum/manifest['physics_dt_s'])+1):
                for robot in arms.values():robot.write_data_to_sim()
                sim.step(render=False)
                for robot in arms.values():robot.update(manifest['physics_dt_s'])
                for body in objects.values():body.update(manifest['physics_dt_s'])
                if warm_step%interval:continue
                checks={}
                for name,body in objects.items():
                    if getattr(body,'is_deformable_cloth',False):
                        points=body.world_positions().copy();old=previous_cloth.get(name)
                        change=float(np.quantile(np.linalg.norm(points-old,axis=1),.95)) if old is not None else float('inf')
                        previous_cloth[name]=points
                        checks[name]=dict(stable=change<.001,particle_motion_p95_m=change if np.isfinite(change) else None)
                    else:
                        linear=float(torch.linalg.vector_norm(body.data.root_lin_vel_w[0]))
                        angular=float(torch.linalg.vector_norm(body.data.root_ang_vel_w[0]))
                        checks[name]=dict(stable=linear<.01 and angular<.08,linear_speed_m_s=linear,angular_speed_rad_s=angular)
                stable_seconds=stable_seconds+interval*manifest['physics_dt_s'] if all(v['stable'] for v in checks.values()) else 0.
                if warm_step*manifest['physics_dt_s']>=minimum and stable_seconds>=float(settle.get('stable_window_seconds',.4)):
                    settled=True;break
            manifest['pre_record_settle']=dict(passed=settled,seconds=warm_step*manifest['physics_dt_s'],checks=checks)
            write(args.out/'pre_record_settle.json',manifest['pre_record_settle'])
            if not settled:raise RuntimeError('Objects did not settle before recording')

        def camera(name, optics, pos, quat, parent='/World'):
            path=parent+'/'+name
            sensor=UsdGeom.Camera.Define(stage,path)
            xf=UsdGeom.Xformable(sensor.GetPrim())
            xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
            xf.AddOrientOp().Set(Gf.Quatf(float(quat[0]),Gf.Vec3f(*map(float,quat[1:]))))
            sensor.CreateFocalLengthAttr(float(optics['focal_length_mm']))
            sensor.CreateHorizontalApertureAttr(float(optics['horizontal_aperture_mm']))
            sensor.CreateVerticalApertureAttr(float(optics['vertical_aperture_mm']))
            sensor.CreateClippingRangeAttr(Gf.Vec2f(*optics['clipping_range_m']))
            product=rep.create.render_product(path,tuple(optics['resolution']))
            rgb=rep.AnnotatorRegistry.get_annotator('rgb');rgb.attach(product)
            writer=imageio.get_writer(str(args.out/(name+'.mp4')),fps=manifest['fps'],codec='libx264',macro_block_size=1,ffmpeg_params=['-threads','1'])
            captures[name]=dict(rgb=rgb, product=product, writer=writer, optics=optics, path=path)
            if episode_runner:
                depth=rep.AnnotatorRegistry.get_annotator('distance_to_image_plane')
                depth.attach(product);captures[name]['depth']=depth

        head=manifest['head']
        camera('cam_head',head,head['pos'],head['quat_wxyz'])
        wrist=manifest['wrist_mount']
        for side in arms:
            hand=[str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath('/World/Robot_'+side)) if p.GetName()==wrist['link']]
            if len(hand)!=1: raise RuntimeError(f'{side}: ambiguous Franka hand mount: {hand}')
            camera('cam_'+side+'_wrist',manifest['icl053_cameras']['wrist'],wrist['pos'],wrist['quat_wxyz'],hand[0])
        from scipy.spatial.transform import Rotation
        for name, spec in manifest['front_cameras'].items():
            optics={k:spec[k] for k in ('resolution','focal_length_mm','horizontal_aperture_mm','vertical_aperture_mm','clipping_range_m')}
            camera(name,optics,spec['pos'],spec['quat_wxyz'])
        for _ in range(64): sim.render()
        if manifest['scene'].get('initial_visibility_audit'):
            from initial_visibility import audit_initial_visibility
            manifest['initial_visibility']=audit_initial_visibility(stage,sim,rep,captures,
                [item['name'] for item in manifest['scene']['objects']],args.out)
        if episode_runner:
            episode_runner(args,manifest,config,sim,stage,arms,objects,captures)
        else:
            count=round(args.seconds*manifest['fps'])
            for index in range(count):
                sim.render()
                for name,capture in captures.items():
                    frame=np.asarray(capture['rgb'].get_data())[:,:,:3].copy()
                    width,height=capture['optics']['resolution']
                    if frame.shape!=(height,width,3) or not frame.any(): raise RuntimeError('Invalid RGB: '+name)
                    if index==0: imageio.imwrite(args.out/(name+'.png'),frame)
                    capture['writer'].append_data(frame)
            manifest.update(rendered=True,frames=count,status='rendered_video_validation_pending')
            if getattr(args,'palette_audit',False):
                from shared_runtime.table_appearance import sample_table_appearance,apply_table_appearance
                styles=['clean','red_white_diamond','sage_white_woven','yellow_white_woven','beige','purple','blue']
                palette_lights={'white':[1.,1.,1.],'red':[1.,.45,.45],'green':[.45,1.,.45],'blue':[.45,.45,1.]}
                audit=args.out/'palette_audit';audit.mkdir()
                target='/World/TableCloth' if stage.GetPrimAtPath('/World/TableCloth').IsValid() else '/World/Table'
                manifest['palette_audit_images']=[]
                previous=None
                for style in styles:
                    folder=audit/style;folder.mkdir()
                    if stage.GetPrimAtPath('/World/TableCloth').IsValid():
                        UsdGeom.Imageable(stage.GetPrimAtPath('/World/TableCloth')).MakeInvisible()
                    if previous:UsdGeom.Imageable(stage.GetPrimAtPath(previous)).MakeInvisible()
                    target='/World/AuditTable_'+style
                    mesh=UsdGeom.Mesh.Define(stage,target)
                    cx,cy,_=table['center_m'];hx=table['width_m']/2;hy=table['depth_m']/2
                    mesh.CreatePointsAttr([(cx-hx,cy-hy,top+.0004),(cx+hx,cy-hy,top+.0004),(cx+hx,cy+hy,top+.0004),(cx-hx,cy+hy,top+.0004)])
                    mesh.CreateFaceVertexCountsAttr([4]);mesh.CreateFaceVertexIndicesAttr([0,1,2,3]);mesh.CreateSubdivisionSchemeAttr('none')
                    previous=target
                    if style=='clean':
                        clean=next(t for t in config['appearance']['table_styles'] if t['name']=='clean')
                        apply_table_color(stage,target,tuple(clean['rgb']),SingleXFormPrim(target))
                    else:
                        appearance=sample_table_appearance(36,{'styles':[style]})
                        apply_table_appearance(stage,target,appearance,folder)
                    import time
                    for _ in range(48):app.update();sim.render();time.sleep(.02)
                    for label,rgb in palette_lights.items():
                        stage.GetPrimAtPath('/World/Light').GetAttribute('inputs:color').Set(Gf.Vec3f(*rgb))
                        for _ in range(24):app.update();sim.render();time.sleep(.01)
                        frame=np.asarray(captures['cam_head']['rgb'].get_data())[:,:,:3].copy()
                        imageio.imwrite(folder/(label+'.png'),frame)
                        manifest['palette_audit_images'].append(str(folder/(label+'.png')))
                print('Palette audit completed: seven table backgrounds x four light colors',flush=True)

        stage.GetRootLayer().Export(str(args.out/'scene.usda'))
    finally:
        for name,capture in captures.items():
            if 'depth' in capture:
                try: capture['depth'].detach(capture['product'])
                except Exception as exc: manifest.setdefault('depth_cleanup_warnings',[]).append(dict(camera=name,error=repr(exc)))
        writer_errors, warnings = close_captures(captures)
        if writer_errors:
            manifest['video_close_errors'] = writer_errors
        if warnings:
            manifest['cleanup_warnings'] = warnings
            print('[CLEANUP WARNINGS] '+json.dumps(warnings), flush=True)
    if writer_errors:
        raise RuntimeError('Video encoder close failed: '+json.dumps(writer_errors))
    # Read every encoded frame before declaring rendering successful.
    counts={}
    for name in captures:
        reader=imageio.get_reader(str(args.out/(name+'.mp4')))
        try:
            counts[name]=sum(1 for _ in reader)
            if counts[name]!=manifest['frames'] or abs(reader.get_meta_data()['fps']-manifest['fps'])>1e-6:
                raise RuntimeError('Video timeline mismatch: '+name)
        finally: reader.close()
    manifest.update(status='rendered_and_decoded',decoded_frames=counts)
    return app


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gpu',type=int,default=0)
    p.add_argument('--graphics-gpu',type=int)
    p.add_argument('--seconds',type=float,default=3)
    p.add_argument('--palette-audit',action='store_true',help='Static audit of seven tables under white and RGB light')
    p.add_argument('--scene',type=Path,default=TASK/'configs/scene_001.json')
    p.add_argument('--franka-config',type=Path,default=None)
    p.add_argument('--head-camera',type=Path,default=None,help='Explicit legacy override; normally edit franka_config/franka.yml')
    p.add_argument('--icl053-config',type=Path,default=NATIVE/'out/ICL053_coffee_gentle_fruit_plan/scene_config_snapshot.yml')
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--render',action='store_true')
    mode.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    if args.seconds<=0 or args.gpu<0: p.error('positive seconds and nonnegative GPU required')
    args.out=args.out.resolve();args.out.mkdir(parents=True,exist_ok=False)
    manifest={'rendered':False,'status':'preparing'}
    rc=1
    try:
        manifest,config=prepare(args)
        manifest['status']='inputs_validated'
        write(args.out/'render_manifest.json',manifest)
        if args.prepare_only:
            print('Assets and camera configuration validated; no RTX render launched.',flush=True)
            return 0
        gpu=subprocess.run(['nvidia-smi','-i',str(args.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,capture_output=True)
        if gpu.returncode or not gpu.stdout.strip():
            manifest.update(status='blocked_no_GPU_access',gpu_error=gpu.stderr.strip() or gpu.stdout.strip())
            print('RTX NOT STARTED: '+manifest['gpu_error'],flush=True)
            return 2
        if int(gpu.stdout.strip())<12288: raise RuntimeError('GPU requires at least 12288 MiB free')
        render(args,manifest,config)
        rc=0
    except Exception:
        manifest.update(status='failed',error=traceback.format_exc())
        print(manifest['error'],flush=True)
    finally:
        write(args.out/'render_manifest.json',manifest)
    if args.render:
        sys.stdout.flush();sys.stderr.flush()
        os._exit(rc)
    return rc


if __name__=='__main__':
    raise SystemExit(main())
