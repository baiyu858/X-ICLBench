"""Measure excluding the unused UI viewport while retaining five recording products."""
assert not c.capture
import omni.kit.viewport.utility as viewport_utility
viewport=viewport_utility.get_active_viewport();report={'passed':False,'reason':'No active UI viewport'}
if viewport is not None:
 previous=viewport.updates_enabled;paths=[str(v._render_product.path) for v in env.capture_manager.tiled_cameras];timings={}
 try:
  for enabled in (True,False):
   viewport.updates_enabled=enabled
   for _ in range(3):env.render()
   torch.cuda.synchronize();began=time.perf_counter()
   for _ in range(12):
    env.sim.sim.forward();env.render();payload=env.capture_manager.step(env_ids=[0],cam_ids=list(range(5)))
    assert len(payload)==5
    for item in payload:
     rgb=np.asarray(item['rgb'][0]['data']);depth=np.asarray(item['distance_to_image_plane'][0]['data']);assert rgb.shape[:2]==depth.shape[:2]==(480,640) and rgb.any() and depth.any()
   torch.cuda.synchronize();timings[str(enabled)]=time.perf_counter()-began
  assert paths==[str(v._render_product.path) for v in env.capture_manager.tiled_cameras]
  passed=timings['False']<timings['True']*.95;viewport.updates_enabled=False if passed else previous
  report={'passed':passed,'twelve_five_view_frames_wall_s':timings,'five_render_product_paths_unchanged':paths,'recording_camera_configuration_unchanged':True,'ui_viewport_updates_enabled':viewport.updates_enabled}
 except Exception as exc:
  viewport.updates_enabled=previous;report={'passed':False,'error':repr(exc),'original_viewport_state_restored':True}
(RUNTIME/'viewport_probe.json').write_text(json.dumps(report,indent=2));print('UI_VIEWPORT_PROBE',json.dumps(report),flush=True)
