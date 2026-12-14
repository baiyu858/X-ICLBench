assert not c.capture
import omni.physics.tensors as tensors
contact_sim=tensors.create_simulation_view('numpy');contact_sim.set_subspace_roots('/')
bodypaths=[]
for prim in stage.Traverse():
 if prim.HasAPI(UsdPhysics.RigidBodyAPI) and '/robot0/' in str(prim.GetPath()):bodypaths.append(str(prim.GetPath()))
report={'robot_body_paths':bodypaths,'nut_path':rigid['nut0'].usd_prim_path,'bolt_path':geometry['bolt0'].usd_prim_path}
(RUNTIME/'contact_force_probe.json').write_text(json.dumps(report,indent=2))
contact_filters=[geometry['bolt0'].usd_prim_path]+[p for p in bodypaths if 'finger' in p]
try:
 contact_view=contact_sim.create_rigid_contact_view(rigid['nut0'].usd_prim_path,contact_filters,max_contact_data_count=1024)
 report.update(sensor_count=contact_view.sensor_count,filter_count=contact_view.filter_count,filters=contact_filters)
 env.sim_step(render=False);env.sim.sim.forward()
 report['forces']=np.asarray(contact_view.get_contact_force_matrix(.004)).tolist();data=contact_view.get_contact_data(.004);report['contact_data']=[np.asarray(d).tolist() for d in data]
except BaseException as exc:report['error']=repr(exc)
(RUNTIME/'contact_force_probe.json').write_text(json.dumps(report,indent=2))
