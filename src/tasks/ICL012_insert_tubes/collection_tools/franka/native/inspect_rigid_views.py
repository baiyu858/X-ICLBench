import inspect,json
obj=c.rigid['tube0'];report={}
for name in ('_prim_view','_rigid_prim_view'):
 view=getattr(obj,name);report[name]={'type':str(type(view)),'same_view':obj._prim_view is obj._rigid_prim_view,'valid':view.is_physics_handle_valid() if hasattr(view,'is_physics_handle_valid') else None,'set_world_poses':inspect.getsource(view.set_world_poses),'file':inspect.getfile(type(view))}
(TASK/'reports/rigid_view_inspection.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
