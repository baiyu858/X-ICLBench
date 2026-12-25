assert not c.capture
for obj in rigid.values():PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(obj.usd_prim_path)).CreateThresholdAttr(0.)
for path in ['/World/envs/env_0/robot0/panda_leftfinger','/World/envs/env_0/robot0/panda_rightfinger']:PhysxSchema.PhysxContactReportAPI.Apply(stage.GetPrimAtPath(path)).CreateThresholdAttr(0.)
exec(compile((TASK/'code/refresh_physics_command.py').read_bytes(),str(TASK/'code/refresh_physics_command.py'),'exec'),globals())
import omni.physics.tensors as tensors
contact_sim=tensors.create_simulation_view('numpy');contact_sim.set_subspace_roots('/')
contact_sensor_paths=[rigid['nut0'].usd_prim_path,'/World/envs/env_0/robot0/panda_leftfinger','/World/envs/env_0/robot0/panda_rightfinger']
contact_filter_paths=[geometry['bolt0'].usd_prim_path+'/collision/model','/World/envs/env_0/robot0/panda_leftfinger','/World/envs/env_0/robot0/panda_rightfinger']
contact_view=contact_sim.create_rigid_contact_view(contact_sensor_paths,[contact_filter_paths]*3,max_contact_data_count=1024)
assert contact_view is not None
(RUNTIME/'contact_sensor_setup.json').write_text(json.dumps({'sensors':contact_sensor_paths,'filters':contact_filter_paths,'sensor_count':contact_view.sensor_count,'filter_count':contact_view.filter_count}))
