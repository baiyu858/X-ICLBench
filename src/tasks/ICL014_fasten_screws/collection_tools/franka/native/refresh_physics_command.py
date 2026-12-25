"""Refresh native tensor handles after a source visual layer composition change."""
assert not c.capture
began=time.perf_counter()
env.sim.sim.reset(soft=False)
for obj in rigid_pool.values():obj.initialize()
for obj in geometry.values():
 if hasattr(obj,'initialize'):obj.initialize()
apply_native_home(env,common,['left','right']);targets=copy.deepcopy(home);grips={s:.04 for s in robots}
# A hard tensor refresh restores every pooled actor, including inactive nuts.
# Move inactive actors out again after reset, before the first physics step.
active_ids={id(o) for o in rigid.values()}
for obj in rigid_pool.values():
 if id(obj) not in active_ids:obj.relocate_offscreen()
for obj in rigid.values():obj.apply_saved_pose()
for obj in geometry.values():obj.apply_saved_pose()
for _ in range(20):env.sim_step(render=False)
env.sim.sim.forward();torch.cuda.synchronize()
c.targets=targets;c.grips=grips
report={'passed':True,'wall_s':time.perf_counter()-began,'pairs':[c.metric(i) for i in range(3)],'products':len(env.capture_manager.tiled_cameras),'robot_joints':{s:np.asarray(rm.get_joint(ro)[0]).tolist() for s,ro in robots.items()}}
(RUNTIME/'tensor_refresh.json').write_text(json.dumps(report,indent=2))
print('TENSOR_HANDLES_REFRESHED',report['wall_s'],flush=True)
