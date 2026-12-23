assert not c.capture
import carb
settings=carb.settings.get_settings();rate={k:settings.get(k) for k in ['/app/runLoops/main/rateLimitEnabled','/app/runLoops/main/rateLimitFrequency','/app/runLoops/present/rateLimitEnabled']}
torch.cuda.synchronize();began=time.perf_counter()
for _ in range(250):env.sim_step(render=False)
torch.cuda.synchronize();physics_s=time.perf_counter()-began
render_s=0.;read_s=0.
for _ in range(10):
 began=time.perf_counter();env.sim.sim.forward();env.render();render_s+=time.perf_counter()-began
 began=time.perf_counter();data=env.capture_manager.step(env_ids=[0],cam_ids=list(range(5)));read_s+=time.perf_counter()-began
assert len(env.capture_manager.tiled_cameras)==5
(RUNTIME/'throughput_probe.json').write_text(json.dumps({'pid':os.getpid(),'rate_limits':rate,'physics_250steps_wall_s':physics_s,'simulated_physics_duration_s':1.,'render_10frames_wall_s':render_s,'read_10_five_camera_payloads_wall_s':read_s,'capture_products':5,'scope':'Post-episode static diagnostic only. No delivery timestamps, pixels or state files changed.'},indent=2))
