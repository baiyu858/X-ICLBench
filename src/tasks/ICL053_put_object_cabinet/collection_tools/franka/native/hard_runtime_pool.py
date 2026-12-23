"""Source-authored hard objects, pooled by USD and scale in the resident stage.

Not qualified until a complete physical case and independent validation pass.
All pose/visibility/physics enabling operations occur before recording only.
"""
import copy, hashlib, json, time
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation

def key(spec):
    return hashlib.sha256(json.dumps([spec['usd'],spec['scale']],sort_keys=True).encode()).hexdigest()[:20]

def compose_pool(task,case=None):
    import torch
    from env.scene_manager.objects.rigid import RigidObject
    specs={};physics_by_key={}
    # Inventory every source case once. Later scene switches must never add
    # rigid-body topology or discover a missing USD/scale halfway through batch.
    paths=[task/'inputs/franka'/case/'effective_scene.json'] if case else sorted((task/'inputs/franka/hard').glob('*/effective_scene.json'))
    if len(paths)!=(1 if case else 75):raise RuntimeError('Frozen hard input inventory mismatch')
    for path in paths:
        scene=json.loads(path.read_text())['runtime_source_scene_config']
        for spec in scene['hard_randomization']['objects']:
            digest=key(spec);physics=scene.get('fruit_physics',{})
            material={name:physics.get(name,default) for name,default in
                      (('static_friction',.6),('dynamic_friction',.5),('restitution',.05))}
            if digest in specs:
                previous=specs[digest]
                if any(previous.get(name)!=spec.get(name) for name in ('mass_kg','visual_color_rgb')) or physics_by_key[digest]!=material:
                    raise RuntimeError('Conflicting physical/appearance variants for pooled asset '+digest)
            specs[digest]=spec;physics_by_key[digest]=material
    pool={}
    for index,(digest,spec) in enumerate(sorted(specs.items())):
        category='icl053_pool_'+str(index)
        inst={'label':spec['name'],'category':category,'category_idx':0,
              'physics':{'type':'rigid','mass':spec['mass_kg'],**physics_by_key[digest]},
              'visual':{'color':spec.get('visual_color_rgb')}}
        ori=Rotation.from_euler('z',spec['yaw_deg'],degrees=True).as_quat()[[3,0,1,2]]
        obj=RigidObject('/World/ICL053Pool/'+category+'/'+category+'_0_0',spec['usd'],inst,
                        torch.zeros(3),[10.+index,10.,-10.],ori,spec['scale'])
        pool[digest]={'object':obj,'spec':copy.deepcopy(spec),'index':index,'instance_config':copy.deepcopy(inst)}
    return pool

def prepare_pool(c,case):
    if c.capture:
        raise RuntimeError('Cannot prepare objects while recording')
    if hasattr(c,'hard_pool'):
        requested=json.loads((c.TASK/'inputs/franka'/case/'effective_scene.json').read_text())['runtime_source_scene_config']['hard_randomization']['objects']
        missing=[spec['name'] for spec in requested if key(spec) not in c.hard_pool]
        if missing:raise RuntimeError('Resident hard asset pool is incomplete: '+str(missing))
        return
    import torch
    pool=getattr(c.env,'_icl053_precomposed_hard_pool',None)
    if pool is None:
        raise RuntimeError('Hard pool must be composed before initial GPU physics start')
    c.clean_target=c.rigid['target']
    # Materialize the complete fixed pool once, outside the activity workspace.
    # Complete actor composition before creating tensor views. The repository
    # RigidObject.initialize reuses the old SimulationManager view; after adding
    # 42 bodies it can leave stale topology. SDK views reproduce the qualified
    # recovery path used by the previous resident for hard000..009.
    c.env.sim_step(render=False);torch.cuda.synchronize();c.check_physics_health()
    from isaacsim.core.prims import SingleRigidPrim
    for record in pool.values():
        old=record['object']
        obj=SingleRigidPrim(prim_path=old.prim_path,name='icl053_pool_view_'+str(record['index']))
        obj.initialize();record['object']=obj
    c.env.sim_step(render=False);torch.cuda.synchronize();c.check_physics_health()
    for record in pool.values():
        obj=record['object']
        if not obj._rigid_prim_view.is_physics_handle_valid():raise RuntimeError('Hard pool physics view is not initialized')
        obj.set_linear_velocity(torch.zeros(3));obj.set_angular_velocity(torch.zeros(3))
        obj.disable_rigid_body_physics()
    c.clean_target.disable_rigid_body_physics();c.clean_target.set_visibility(False)
    c.clean_target.set_world_pose(torch.tensor([9.,10.,-10.]),torch.tensor([1.,0,0,0]))
    c.env.sim_step(render=False)
    from isaacsim.core.prims import SingleArticulation
    c.fixture=SingleArticulation('/World/Fixture',name='cabinet_pool_ready');c.fixture.initialize()
    c.hard_pool=pool
    c.clean_layout=copy.deepcopy(c.layout)
    c.clean_effective=copy.deepcopy(c.effective)

def target_geometry(c):
    from pxr import Usd,UsdGeom,Gf
    from scipy.spatial import ConvexHull
    obj=c.rigid['target'];root=c.stage.GetPrimAtPath(obj.prim_path)
    cache=UsdGeom.XformCache();cloud=[]
    root_inverse=cache.GetLocalToWorldTransform(root).GetInverse()
    root_scale=np.asarray(c.target_spec['scale'],dtype=float)
    for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        points=UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if not points:
            continue
        # Cancel the authored root pose before applying explicit model scale.
        # Fabric physics can update live body poses without authoring USD root
        # transforms, so mixing authored world coordinates with live poses is unsafe.
        tf=cache.GetLocalToWorldTransform(prim)*root_inverse
        local=np.array([tf.Transform(Gf.Vec3d(*point)) for point in points])
        cloud.append(local*root_scale)
    if not cloud:
        raise RuntimeError('Hard target has no mesh vertices')
    vertices=np.unique(np.concatenate(cloud).round(8),axis=0)
    if len(vertices)>8:
        vertices=vertices[ConvexHull(vertices).vertices]
    return {'format':'body_local_convex_hull_vertices_v1','vertices_m':vertices.tolist(),
            'low_m':vertices.min(0).tolist(),'high_m':vertices.max(0).tolist(),
            'source_target':c.target_spec}

def switch_barrier(c,phase):
    import torch
    from run_guard import atomic_json
    record={'phase':phase,'started':time.time(),'passed':False}
    atomic_json(c.RUNTIME/'hard_switch_barrier.json',record)
    c.env.sim_step(render=False);torch.cuda.synchronize();c.check_physics_health()
    record.update(passed=True,completed=time.time())
    atomic_json(c.RUNTIME/'hard_switch_barrier.json',record)

def select_hard(c,case,preflight_handle):
    if c.capture:
        raise RuntimeError('Cannot switch a recording scene')
    began=time.monotonic();prepare_pool(c,case)
    c.free_joint_speed=1.25;c.contact_joint_speed=1.0
    import torch
    from pxr import UsdLux,Sdf,Usd,UsdPhysics,PhysxSchema
    from franka_config import apply_native_home
    path=c.TASK/'inputs/franka'/case/'effective_scene.json'
    effective=json.loads(path.read_text());source=Path(effective['source_layout'])
    assert hashlib.sha256(source.read_bytes()).hexdigest()==effective['source_layout_sha256']
    assert effective['hardware_authority']['config_sha256']==c.common['_sha256']
    sc=effective['runtime_source_scene_config'];specs=sc['hard_randomization']['objects']
    target=next(s for s in specs if s['role']=='target')
    adjustments=c.TASK/'configs/layout_adjustments.json'
    adjustment=json.loads(adjustments.read_text()).get(case) if adjustments.exists() else None
    if adjustment:
        delta=np.asarray(adjustment['pos_xy_delta_m'],dtype=float)
        if adjustment.get('object')!='target' or delta.shape!=(2,) or np.linalg.norm(delta)>.040001:
            raise RuntimeError('Unsupported hard target minor adjustment')
        effective['original_target_spec']=copy.deepcopy(target)
        target['pos_xy_m']=(np.asarray(target['pos_xy_m'])+delta).tolist()
        effective['layout_adjustment']=copy.deepcopy(adjustment)
        effective['layout_fidelity']='user_authorized_minor_pose_adjustment'
    # Park only actors that were actually active in the previous episode.
    # Untouched inactive pool actors already have zero velocity and far poses.
    for previous,obj in getattr(c,'active_hard_objects',[]):
        if not obj._rigid_prim_view.is_physics_handle_valid():raise RuntimeError('Hard pool lost its physics view')
        record=c.hard_pool[key(previous)]
        obj.set_linear_velocity(torch.zeros(3));obj.set_angular_velocity(torch.zeros(3))
        obj.set_world_pose(torch.tensor([10.+record['index'],10.,-10.]),torch.tensor([1.,0,0,0]))
        obj.disable_rigid_body_physics();obj.set_visibility(False)
    switch_barrier(c,'previous_actors_parked')
    c.effective=effective;c.cab=effective['cabinet'];c.block=sc['objects']['block']
    c.target_spec=target;c.source_case=case;c.output_index=int(case.rsplit('_',1)[1])
    c.drawer_arm='left' if c.cab['pos_xy'][0]<0 else 'right'
    c.object_arm='left' if target['pos_xy_m'][0]<0 else 'right'
    apply_native_home(c.env,c.common,['left','right'])
    for side in c.robots:
        c.targets[side]=c.home[side].copy();c.grips[side]=.04
    root=np.r_[c.cab['pos_xy'],.767+.8032590483865325*c.cab['scale_z']]
    q=Rotation.from_euler('z',c.cab['rotate_z_deg'],degrees=True).as_quat()[[3,0,1,2]]
    old_p,old_q=c.fixture.get_world_pose()
    if np.linalg.norm(np.asarray(old_p)-root)>1e-5 or abs(float(np.dot(np.asarray(old_q),q)))<1-1e-7:
        c.fixture.set_world_pose(torch.tensor(root,dtype=torch.float32),torch.tensor(q,dtype=torch.float32))
    switch_barrier(c,'fixture_root_relocated')
    c.fixture.set_joint_positions(torch.zeros(3));c.fixture.set_joint_velocities(torch.zeros(3))
    switch_barrier(c,'fixture_joints_reset')
    c.active_hard_objects=[];rigid_layout={};contact_numerics=[]
    for spec in specs:
        record=c.hard_pool[key(spec)];obj=record['object']
        collision_prims=[prim for prim in Usd.PrimRange(c.stage.GetPrimAtPath(obj.prim_path)) if prim.HasAPI(UsdPhysics.CollisionAPI)]
        if 'source_rest_offsets' not in record:
            record['source_rest_offsets']={str(prim.GetPath()):PhysxSchema.PhysxCollisionAPI(prim).GetRestOffsetAttr().Get() for prim in collision_prims}
        wide_target=spec['role']=='target' and min(spec['extents_m'][:2])>.075 and spec['extents_m'][2]<.04
        if wide_target or record.get('contact_override_applied'):
            for prim in collision_prims:
                original=record['source_rest_offsets'][str(prim.GetPath())]
                api=PhysxSchema.PhysxCollisionAPI.Apply(prim)
                if wide_target:api.CreateRestOffsetAttr(-.0005)
                elif original is not None:api.CreateRestOffsetAttr(original)
                else:api.GetRestOffsetAttr().Clear()
        record['contact_override_applied']=wide_target
        if wide_target:
            contact_numerics.append({'object':spec['name'],'rest_offset_m':-.0005,'source_rest_offsets':record['source_rest_offsets'],'reason':'80mm target vs approximately 79.73mm full-open finger collision gap; sub-mm contact solver margin, no mesh/scale/hardware/friction changes'})
        ori=Rotation.from_euler('z',spec['yaw_deg'],degrees=True).as_quat()[[3,0,1,2]]
        pos=[*spec['pos_xy_m'],spec['initial_z_m']]
        obj.enable_rigid_body_physics()
        obj.set_world_pose(torch.tensor(pos,dtype=torch.float32),torch.tensor(ori,dtype=torch.float32))
        obj.set_linear_velocity(torch.zeros(3));obj.set_angular_velocity(torch.zeros(3))
        obj.set_visibility(True)
        c.active_hard_objects.append((spec,obj))
        if spec['role']=='target':
            c.rigid['target']=obj
        rigid_layout[spec['name']]=[{**copy.deepcopy(record['instance_config']),
                                   'label':spec['role'],'usd_path':spec['usd'],'scale':spec['scale'],
                                   'default_pos':pos,'default_ori':ori.tolist(),'source_spec':spec}]
    effective['contact_numerics']=copy.deepcopy(contact_numerics)
    switch_barrier(c,'source_actors_activated')
    c.layout=copy.deepcopy(c.clean_layout);c.layout['Rigid']=rigid_layout
    # Hard cases freeze the sampled appearance itself. Re-resolving the generic
    # defaults would discard the original per-episode style and texture seed.
    table_appearance=copy.deepcopy(sc['hard_randomization']['table'])
    from shared_runtime.table_appearance import apply_table_appearance
    table=c.env.scene_manager._tables[0]
    style_key=hashlib.sha256(json.dumps(table_appearance,sort_keys=True).encode()).hexdigest()[:20]
    cache=c.TASK/'assets/generated_tables'/style_key;cache.mkdir(parents=True,exist_ok=True)
    texture=cache/'table_texture.png'
    kwargs={'texture_path':texture} if texture.exists() else {}
    apply_table_appearance(c.stage,table.prim_path,table_appearance,cache,**kwargs)
    light=sc['lights']['presets'][sc['lights'].get('active',0)]
    c.layout['Background'].update(texture_path=light['texture'],category_name=light['texture'],
                                  intensity=light['intensity'],color=light.get('color_rgb',[1.,1.,1.]))
    c.layout['Table']['source_appearance']=table_appearance
    for prim in c.stage.Traverse():
        if prim.IsA(UsdLux.DomeLight):
            dome=UsdLux.DomeLight(prim);dome.GetTextureFileAttr().Set(Sdf.AssetPath(light['texture']))
            dome.GetIntensityAttr().Set(light['intensity']);dome.GetColorAttr().Set(tuple(light.get('color_rgb',[1.,1.,1.])))
    c.frames=0;c.step=0;c.origin=int(c.env.sim.sim.current_time_step_index)
    c.tick('hard_initial_settle',12);c.check_physics_health()
    # The warm-up step is for PhysX view stabilization only. Restore the exact
    # source-authored episode state afterward, before recording begins.
    for spec,obj in c.active_hard_objects:
        ori=Rotation.from_euler('z',spec['yaw_deg'],degrees=True).as_quat()[[3,0,1,2]]
        obj.set_world_pose(torch.tensor([*spec['pos_xy_m'],spec['initial_z_m']],dtype=torch.float32),
                           torch.tensor(ori,dtype=torch.float32))
        obj.set_linear_velocity(torch.zeros(3));obj.set_angular_velocity(torch.zeros(3))
    c.fixture.set_joint_positions(torch.zeros(3));c.fixture.set_joint_velocities(torch.zeros(3))
    actual,aq=c.fixture.get_world_pose();actual=np.asarray(actual);aq=np.asarray(aq)
    actual_rot=Rotation.from_quat(aq[[1,2,3,0]]).as_matrix();intended=Rotation.from_quat(q[[1,2,3,0]]).as_matrix()
    errors={'cabinet_position_m':float(np.linalg.norm(actual-root)),
            'cabinet_rotation_rad':float(Rotation.from_matrix(actual_rot@intended.T).magnitude()),
            'target_xy_m':float(np.linalg.norm(c.pose('target')[0][:2]-target['pos_xy_m']))}
    assert max(errors.values())<.002,errors
    preflight=preflight_handle(c)
    c.target_geometry=target_geometry(c)
    c.switch_receipt={'case':case,'errors':errors,'wall_s':time.monotonic()-began,
                      'active_scene_count':1,'object_count':len(specs),'inactive_pool_physics_disabled':len(c.hard_pool)-len(specs),'target_name':target['name'],
                      'contact_numerics':contact_numerics,'target_spec':target,'handle_preflight':preflight,'handle_roll_sign':c.handle_roll_sign,
                      'reused':['Kit','CUDA','robot articulations','cabinet articulation','planners','five camera products','hard USD/scale object pool'],
                      'source_layout_sha256':effective['source_layout_sha256'],
                      'initial_objects':[{'name':s['name'],'role':s['role'],'position':np.asarray(o.get_world_pose()[0]).tolist()} for s,o in c.active_hard_objects],
                      'appearance':table_appearance,'lights':light}
    return c.switch_receipt
