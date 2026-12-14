"""Task-local adapter: reuse shared recorder with one native five-view read."""
from shared_runtime.tiled_video_capture import RGBVideoRecorder
from icl059_modalities import CAMERAS,VIDEO_FILES

class _FiveViewCallbacks:
 def __init__(self,writer):self.writer=writer
 def record_depth(self,name,depth):return self.writer.record_depth(name,depth)
 def record_frame(self,index,metadata=None):
  assert set(metadata or {})==set(CAMERAS),'Incomplete shared capture batch'
  for name in CAMERAS:self.writer.record_frame(index,{name:metadata[name]})

class FiveCameraRGBRecorder(RGBVideoRecorder):
 def __init__(self,env,output,*,fps,episode_writer):
  adapter=_FiveViewCallbacks(episode_writer)
  super().__init__(env,output,camera_name='cam_head',fps=fps,every_steps=1,episode_writer=adapter)
  names=list(env.camera_manager.camera_names[0])
  assert set(CAMERAS)<=set(names)
  self._camera_names=list(CAMERAS)
  self._native_camera_names=list(CAMERAS)
  self._camera_ids=[names.index(name) for name in CAMERAS]
  self.camera_videos={name:dict(file=VIDEO_FILES[name],frames=0) for name in CAMERAS}
  episode_writer.camera_videos=self.camera_videos

 def warmup(self,*,render_frames=10,advance_physics=None):
  # Original five recorders each advanced physics once before recording.
  # Preserve those five physical ticks when consolidating the RGB-D read.
  advance=self._task_env.sim_step if advance_physics is None else advance_physics
  for _ in range(4):
   for _ in range(render_frames):self._task_env.render()
   advance(render=True);self._task_env.render();self._task_env.render()
  return super().warmup(render_frames=render_frames,advance_physics=advance_physics)
