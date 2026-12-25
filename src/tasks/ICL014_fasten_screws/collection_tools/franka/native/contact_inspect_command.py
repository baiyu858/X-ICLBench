assert not c.capture
import inspect
ro=robots['left']
report={'robot_attrs':sorted(ro.__dict__),'rigid_attrs':sorted(rigid['nut0'].__dict__),'sim_attrs':sorted(env.sim.unwrapped.__dict__)}
import omni.physics.tensors as tensors
report['tensor_module']=tensors.__file__
report['contact_signature']='builtin'
report['contact_doc']=tensors.SimulationView.create_rigid_contact_view.__doc__
col=[]
for label,obj in list(rigid.items())+[(k,v) for k,v in geometry.items() if k and k.startswith('bolt')]:
 for prim in Usd.PrimRange(stage.GetPrimAtPath(obj.usd_prim_path)):
  if prim.HasAPI(UsdPhysics.CollisionAPI):col.append({'label':label,'path':str(prim.GetPath()),'attrs':{a.GetName():str(a.Get()) for a in prim.GetAttributes() if any(x in a.GetName().lower() for x in ('physics:','physx'))}})
report['colliders']=col
(RUNTIME/'contact_inspection.json').write_text(json.dumps(report,indent=2))
