import inspect,json
obj=c.rigid['tube0']
report={'object_type':str(type(obj)),'object_file':inspect.getfile(type(obj)),'object_fields':list(vars(obj)),'set_world_pose':inspect.getsource(obj.set_world_pose),'set_linear_velocity':inspect.getsource(obj.set_linear_velocity),'get_world_pose':inspect.getsource(obj.get_world_pose),'env_step':inspect.getsource(c.env.step),'env_sim_step':inspect.getsource(c.env.sim_step)}
(TASK/'reports/reset_api_inspection.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
