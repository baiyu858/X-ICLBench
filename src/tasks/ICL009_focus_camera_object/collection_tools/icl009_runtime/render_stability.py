"""Task-local camera appearance and temporal sampling; shared materials untouched."""
def configure(episode):
 import carb
 import omni.replicator.core as rep
 settings=carb.settings.get_settings();keys=['/rtx/post/aa/op','/rtx/post/dlss/execMode','/rtx-transient/dlssg/enabled'];before={key:settings.get(key) for key in keys};exposure_keys=['/rtx/post/tonemap/exposureBias','/rtx/post/tonemap/autoExposureMode'];exposure_before={key:settings.get(key) for key in exposure_keys}
 rep.settings.set_render_rtx_realtime(antialiasing='FXAA')
 settings.set_bool('/rtx-transient/dlssg/enabled',False)
 if {key:settings.get(key) for key in exposure_keys}!=exposure_before:raise RuntimeError('Anti-aliasing API unexpectedly altered exposure')
 episode.result['render_stability_profile']=dict(version='v183_late_initialized_FXAA',antialiasing='FXAA',frame_generation=False,settings_before=before,settings_after={key:settings.get(key) for key in keys},lighting_exposure_resolution_intrinsics_unchanged=True,camera_opaque_roughness_floor=.78,camera_opaque_metallic_ceiling=.02,render_samples_per_capture=2)
 episode.result['render_stability_profile']['configured_render_mode']=settings.get('/rtx/rendermode')

def install_capture(episode):
 from types import MethodType
 import carb
 import omni.replicator.core as rep
 settings=carb.settings.get_settings();key='/rtx/post/aa/op'
 profile=episode.result['render_stability_profile'];expected=profile['settings_after'][key];expected_mode=profile['configured_render_mode']
 profile.update(capture_aa_verified_frames=0,aa_reset_corrections=0,aa_reset_examples=[])
 def ensure(where):
  actual=settings.get(key)
  if actual!=expected or (expected_mode is not None and settings.get('/rtx/rendermode')!=expected_mode):
   rep.settings.set_render_rtx_realtime(antialiasing='FXAA')
   restored=settings.get(key)
   if restored!=expected:raise RuntimeError('Unable to restore capture anti-aliasing')
   profile['aa_reset_corrections']+=1
   if len(profile['aa_reset_examples'])<16:profile['aa_reset_examples'].append(dict(where=where,step=episode.step_count,before=actual,after=restored))
 ensure('capture_install_after_camera_setup')
 original_render=episode.recorder._render_with_joint_sync
 def stable_render(recorder):
  step=episode.step_count;native_sim=getattr(getattr(episode,'native_env',None),'sim',None);native_step=getattr(native_sim,'_sim_step_counter',None)
  ensure('before_render');original_render();original_render()
  if settings.get(key)!=expected or (expected_mode is not None and settings.get('/rtx/rendermode')!=expected_mode):
   ensure('after_render');original_render();original_render()
  if settings.get(key)!=expected or (expected_mode is not None and settings.get('/rtx/rendermode')!=expected_mode):raise RuntimeError('Capture anti-aliasing reset during rendering')
  if episode.step_count!=step or getattr(native_sim,'_sim_step_counter',None)!=native_step:raise RuntimeError('Render settling unexpectedly advanced physics')
 episode.recorder._render_with_joint_sync=MethodType(stable_render,episode.recorder)
 original_capture=episode.recorder.capture
 def verified_capture(recorder,*args,**kwargs):
  if 'late_aa_reinitialization' not in profile:
   # Force an effective setting change after render products have warmed up.
   before=settings.get(key);before_mode=settings.get('/rtx/rendermode');native_step=episode.native_env.sim._sim_step_counter
   rep.settings.set_render_rtx_realtime(antialiasing='Off')
   rep.settings.set_render_rtx_realtime(antialiasing='FXAA')
   if settings.get(key)!=expected or episode.native_env.sim._sim_step_counter!=native_step:raise RuntimeError('Late AA reinitialization failed or advanced physics')
   profile['late_aa_reinitialization']=dict(step=episode.step_count,before=before,after=settings.get(key),before_render_mode=before_mode,after_render_mode=settings.get('/rtx/rendermode'),no_frame_rendered_in_intermediate_mode=True)
  original_capture(*args,**kwargs)
  if settings.get(key)!=expected or (expected_mode is not None and settings.get('/rtx/rendermode')!=expected_mode):raise RuntimeError('Camera capture changed anti-aliasing after render')
  profile['capture_aa_verified_frames']+=1
  profile['final_observed_aa_op']=settings.get(key)
  profile['final_observed_render_mode']=settings.get('/rtx/rendermode')
 episode.recorder.capture=MethodType(verified_capture,episode.recorder)
