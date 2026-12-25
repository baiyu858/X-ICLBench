import importlib.util,sys,json,numpy as np
sys.path.insert(0,str(TASK/'code'));importlib.invalidate_caches()
spec=importlib.util.spec_from_file_location('pickup_clearance',TASK/'code/pickup_clearance.py');native_pickup_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(native_pickup_module);sys.modules['pickup_clearance']=native_pickup_module
spec=importlib.util.spec_from_file_location('icl012_control',TASK/'code/control.py');controller=importlib.util.module_from_spec(spec);spec.loader.exec_module(controller);c=controller.Control(globals());c.reset('clean/episode_040');c.env.sim.sim.forward();c.env.render();c.tick('neighbor_check_readback',1)
checker=native_pickup_module.PickupRackClearance(c)
rows=[json.loads(l) for l in (TASK/'attempts/clean_episode_040_20261119T110840Z/task_trace.jsonl').read_text().splitlines()];initial_errors={label:float(np.linalg.norm(c.pose(label)[0]-np.asarray(rows[0]['tubes'][label]['tip']))) for label in c.rigid};assert max(initial_errors.values())<.003,initial_errors
checks=[]
for index in [40,55,66,67,75,81]:
 row=rows[index];hit=checker.collision_other_tubes('left',[row['joint_targets_rad']['left']],'tube0');checks.append({'frame':index,'phase':row['phase'],'predicted_collision':hit})
assert checks[-1]['predicted_collision'] is not None and checks[-1]['predicted_collision']['other_tube']=='tube2'
(TASK/'reports/layout040_neighbor_mesh_regression.json').write_text(json.dumps({'initial_errors_m':initial_errors,'checks':checks},indent=2));print('NEIGHBOR_CHECK',json.dumps(checks),flush=True)
