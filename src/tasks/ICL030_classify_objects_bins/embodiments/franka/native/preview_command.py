import imageio.v3 as iio
for _ in range(10):env.render()
names=list(env.camera_manager.camera_names[0]);rows=env.capture_manager.step(env_ids=[0],cam_ids=[names.index('cam_head')])
frame=np.asarray(rows[0]['rgb'][0]['data'])[...,:3]
if frame.dtype!=np.uint8:frame=np.clip(frame*255,0,255).astype(np.uint8)
iio.imwrite(TASK/'reports/franka_initial_frame.png',frame)
print('ICL030_INITIAL_PREVIEW_SAVED',frame.shape,flush=True)
