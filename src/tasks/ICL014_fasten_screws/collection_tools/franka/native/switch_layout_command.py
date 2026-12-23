"""Resident layout switch, retaining robots, render products and bounded rigid pool."""
assert not c.capture
if (RUNTIME/'CONTROLLER_UPGRADE_CHECKPOINT').exists():
 (RUNTIME/'CONTROLLER_UPGRADE_CHECKPOINT').unlink();raise RuntimeError('Controller upgrade checkpoint before opening media; scene and resident preserved')
began=time.perf_counter()
request=json.loads((RUNTIME/'episode_request.json').read_text());rel=request['delivery_relative']
effective=json.loads((TASK/'inputs/franka'/rel/'effective_scene.json').read_text())
had_hard_layer='hard_layer' in globals() and hard_layer.identifier in stage.GetSessionLayer().subLayerPaths
assert hashlib.sha256(Path(effective['original_layout']).read_bytes()).hexdigest()==effective['original_layout_sha256']
layout=copy.deepcopy(effective['effective_layout'])
for inst in layout['Rigid']['factory_nut']:
 for key in ('static_friction','dynamic_friction'):inst['physics'].setdefault(key,inst['physics']['friction'])
sm=env.scene_manager;lm=sm.layout_manager
from shared_runtime.official_environment import complete_native_fixture_layout,apply_table_color
lm.set_saved_layout(0,complete_native_fixture_layout(layout,lm.scene_config))
sm.config['env0']=lm.load_saved_layout(0)
if 'rigid_pool' not in globals():rigid_pool={int(o.instance_config['category_idx']):o for o in rigid.values()}
for obj in rigid_pool.values():obj.relocate_offscreen()
# Native fixture reload takes this source's material, dimensions and pose.
sm.reload_lights(0);sm.reload_ground(0);sm.reload_room(0);sm.reload_table(0)
# Geometry.destroy hides its root without disabling nested collider meshes.
# Clear valid registry handles first, then physically remove old static prims.
for old_key,old_obj in list(sm._geometry_objects[0].items()):
 if not stage.GetPrimAtPath(old_obj.usd_prim_path):del sm._geometry_objects[0][old_key]
sm.clear_scene_objects(0,exclude_types=['rigid','articulation'])
stale_bolt_root=stage.GetPrimAtPath('/World/envs/env_0/geometry/factory_bolt')
removed_static_bolts=[]
if stale_bolt_root:
 for old_prim in list(stale_bolt_root.GetChildren()):
  old_path=str(old_prim.GetPath());assert old_path.startswith('/World/envs/env_0/geometry/factory_bolt/factory_bolt_')
  stage.RemovePrim(old_path);removed_static_bolts.append(old_path)
sm.spawn_scene_objects(0,exclude_types=['rigid','articulation'])
for obj in sm.pending_initialization:obj.initialize()
sm.pending_initialization.clear()
rigid={}
for inst in sm.config['env0']['Rigid']['factory_nut']:
 idx=int(inst['category_idx']);asset=str(TASK/'assets/shared/Assets/Object/RoboDojo/Rigid/factory_nut'/f'{idx:05d}'/'object.usdz')
 if idx not in rigid_pool:
  obj=sm.create_scene_object(0,asset,inst['prim_path'],inst,inst['default_pos'],inst['default_ori'],inst['scale']);sm.register_scene_object(inst['inst_name'],0,obj)
  env.sim_step(render=False);obj.initialize();rigid_pool[idx]=obj
 obj=rigid_pool[idx];obj.default_pos=list(inst['default_pos']);obj.default_ori=list(inst['default_ori']);obj.scale=list(inst['scale']);obj.instance_config=copy.deepcopy(inst);obj.apply_saved_pose();rigid[inst['label']]=obj
geometry={o.instance_config.get('label'):o for o in sm.get_objects(env_ids=[0],object_type='geometry').values()}
sm._tables[0].apply_saved_pose()
for obj in geometry.values():obj.apply_saved_pose()
source_result=json.loads(Path(effective['original_result']).read_text());apply_table_color(stage,sm._tables[0].prim_path,source_result['visual_overrides']['color_rgb'],table_object=sm._tables[0])
apply_native_home(env,common,['left','right']);targets=copy.deepcopy(home);grips={s:.04 for s in robots}
from franka_config.level_table_stand import ensure_level_head_camera_stand
stand_common=copy.deepcopy(common);stand_common['camera_stand']['usd']=str(TASK/'assets/shared/localized_hardware/camera_stand.usdc')
if not stage.GetPrimAtPath('/World/CameraStand'):ensure_level_head_camera_stand(stage,stand_common)
for _ in range(20):env.sim_step(render=False)
env.sim.sim.forward();torch.cuda.synchronize()
common['table'].update(size_m=layout['Table']['scale'],center_m=layout['Table']['default_pos'])
# Remove HTTP shader dependencies before any render.
localized_materials=[]
for prim in stage.Traverse():
 for attr in prim.GetAttributes():
  if attr.GetTypeName()==Sdf.ValueTypeNames.Asset:
   value=attr.Get()
   if value and value.path.startswith(('https://','http://')):
    local=TASK/'assets/shared/http'/value.path.split('://',1)[1];assert local.is_file(),str(local);attr.Set(Sdf.AssetPath(str(local)));localized_materials.append({'source':value.path,'local':str(local)})
(RUNTIME/'localized_materials.json').write_text(json.dumps(localized_materials))
import hotload
hotload.load('contact_kinematics',TASK/'code/contact_kinematics.py');c=hotload.load('controls',TASK/'code/controls.py').Control(globals());hotload.load('planner_boundary',TASK/'code/planner_boundary.py').install(c)
if had_hard_layer:stage.GetSessionLayer().subLayerPaths.remove(hard_layer.identifier)
exec(compile((TASK/'code/apply_hard_command.py').read_bytes(),str(TASK/'code/apply_hard_command.py'),'exec'),globals())
# A sublayer composition change invalidates native tensor views; refresh once before measurements.
exec(compile((TASK/'code/refresh_physics_command.py').read_bytes(),str(TASK/'code/refresh_physics_command.py'),'exec'),globals())
initial_drift={label:{'configured_position':list(obj.default_pos),'settled_position':c.pose(label)[0].tolist(),'distance_m':float(np.linalg.norm(c.pose(label)[0]-np.asarray(obj.default_pos)))} for label,obj in rigid.items()}
(RUNTIME/'initial_physics_settling.json').write_text(json.dumps({'delivery':rel,'guard_m':.03,'objects':initial_drift,'configured_source_poses_unchanged':not bool(effective.get('authorized_pose_adjustments')),'authorized_pose_adjustments':effective.get('authorized_pose_adjustments',[])},indent=2))
assert all(row['distance_m']<.03 for row in initial_drift.values()),initial_drift
products=len(env.capture_manager.tiled_cameras);assert products==5
active_bolt_paths={str(o.usd_prim_path) for label,o in geometry.items() if label and label.startswith('bolt')}
actual_bolt_paths={str(p.GetPath()) for p in stage.GetPrimAtPath('/World/envs/env_0/geometry/factory_bolt').GetChildren()}
assert actual_bolt_paths==active_bolt_paths and len(actual_bolt_paths)==3,{'actual':sorted(actual_bolt_paths),'wanted':sorted(active_bolt_paths)}
active_nut_objects=set(id(o) for o in rigid.values())
assert all(np.linalg.norm(np.asarray(o.get_world_pose()[0])[:2])>10 for o in rigid_pool.values() if id(o) not in active_nut_objects),'Inactive pooled nut returned to workspace'
(RUNTIME/'scene_isolation_audit.json').write_text(json.dumps({'passed':True,'version':2,'delivery':rel,'removed_static_bolts':removed_static_bolts,'actual_bolt_paths':sorted(actual_bolt_paths),'active_nut_paths':sorted(str(o.usd_prim_path) for o in rigid.values()),'inactive_nuts_offscreen':True,'worker_pid':os.getpid(),'time':time.time()},indent=2))
(RUNTIME/'layout_switch.json').write_text(json.dumps({'passed':True,'delivery':rel,'source':effective['source_episode'],'wall_s':time.perf_counter()-began,'products':products,'rigid_pool_size':len(rigid_pool),'active_nuts':{k:{'asset':v.usd_path,'position':c.pose(k)[0].tolist()} for k,v in rigid.items()}},indent=2))
print('LAYOUT_SWITCH_COMPLETE',rel,time.perf_counter()-began,flush=True)
