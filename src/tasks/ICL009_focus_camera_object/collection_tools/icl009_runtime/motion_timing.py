"""Task-only trajectory retiming. Physics dt, capture FPS and contact holds stay unchanged."""
import math
DEFAULT_FACTOR=.35
FACTORS={'approach_camera':.50,'place_camera':.45,'shutter_align':.50,'shutter_press':1.,'shutter_withdraw':1.}
def seconds(episode, original, phase):
 original=float(original);dt=float(episode.physics_dt)
 if not math.isfinite(original) or original<=0 or not math.isfinite(dt) or dt<=0:raise ValueError('Positive finite duration and physics dt required')
 factor=FACTORS.get(str(phase),DEFAULT_FACTOR)
 result=max(2,int(round(max(.08,original*factor)/dt)))*dt
 episode.result.setdefault('timing_profile',dict(version='v177_fast30',target_video_s=30.,default_motion_factor=DEFAULT_FACTOR,phase_factors=FACTORS,physics_dt_unchanged=True,fps_unchanged=True,contact_and_settle_holds_unchanged=True))
 episode.result.setdefault('motion_retiming_calls',[]).append(dict(phase=str(phase),original_seconds=original,requested_seconds=result,factor=factor))
 return result
