import time,json,torch,numpy as np
assert not c.capture
rebind_started=time.perf_counter();c.body_observer=None
stage_identity=id(c.stage);robot_identity={s:id(r) for s,r in c.robots.items()};camera_products=[str(x) for x in c.env.capture_manager.tiled_render_products]
c.env.sim.sim.reset()
for obj in c.rigid.values():obj.initialize()
c.env.sim.sim.step(render=False);torch.cuda.synchronize();c.env.sim.scene.update(dt=.004);c.env.sim.sim.forward()
for ro in c.robots.values():assert np.isfinite(np.asarray(c.rm.get_joint(ro)[0])).all()
from batched_observation import install
c.body_observer_qualified=install(c)
report={'passed':True,'worker_pid':__import__('os').getpid(),'same_stage':id(c.stage)==stage_identity,'same_robot_objects':robot_identity=={s:id(r) for s,r in c.robots.items()},'same_camera_products':camera_products==[str(x) for x in c.env.capture_manager.tiled_render_products],'wall_s':time.perf_counter()-rebind_started,'policy':'Stop/play current physics scene and rebind existing native views after USD visual layer recomposition; no new TaskEnv, stage, robots, planners or camera products'}
(TASK/'reports/hard_physics_view_recovery.json').write_text(json.dumps(report,indent=2));print('PHYSICS_REBOUND',json.dumps(report),flush=True)
