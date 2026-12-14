import importlib.util,sys,json,numpy as np,time
sys.path.insert(0,str(TASK/'code'))
def load_local(name):
 spec=importlib.util.spec_from_file_location('icl012_'+name,TASK/'code'/f'{name}.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
for name in ('table_clearance','pickup_clearance','self_clearance'):sys.modules[name]=load_local(name)
controller=load_local('control');strategy=load_local('strategy');c=controller.Control(globals());c.reset('clean/episode_063');c.env.sim.sim.forward();c.env.render();checks=[];started=time.monotonic()
for yaw in (-30,30,-45,45,-60,60,-15,15):
 c.repair_policy={'openings':{'tube2':.025},'offset_candidates_m':{'tube2':[.03,.04,.05,.07,.09,.11,.12]},'yaw_offsets_deg':{'tube2':yaw}};c.report={}
 try:
  info=strategy.prepare_pickup(c,'left','tube2');checks.append({'yaw_deg':yaw,'safe':True,'choice':c.report['pickup_choices'][-1]})
 except RuntimeError as exc:checks.append({'yaw_deg':yaw,'safe':False,'error':str(exc),'rack_rejections':len(c.report.get('pickup_rack_rejections',[])),'table_rejections':len(c.report.get('pickup_gripper_table_rejections',[]))})
 print('PICKUP_YAW_SCAN',json.dumps(checks[-1]),flush=True)
report={'source':'clean/episode_063','checks':checks,'motor_motion_frames':0,'wall_s':time.monotonic()-started};(TASK/'reports/layout063_pickup_yaw_geometry_scan.json').write_text(json.dumps(report,indent=2))
