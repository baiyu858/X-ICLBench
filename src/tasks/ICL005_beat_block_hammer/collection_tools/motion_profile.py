"""Task-local timing profiles; never discard native cuRobo trajectory knots."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
PROFILES = {'reference': dict(version='native_reference_v3', smooth_segment_s=0.9, grasp_approach_s=0.8, grasp_close_s=0.8, table_return_segment_s=0.35, release_s=0.25, empty_retreat_s=0.6, home_target_s=1.2, home_settle_s=0.25, strike_contact_hold_s=0.08, return_segment_m=0.025, return_rotation_deg=8.0), 'fast': dict(version='native_fast_v4', smooth_segment_s=0.55, grasp_approach_s=0.5, grasp_close_s=0.5, table_return_segment_s=0.16, release_s=0.25, empty_retreat_s=0.4, home_target_s=0.8, home_settle_s=0.25, strike_contact_hold_s=0.08, return_segment_m=0.035, return_rotation_deg=15.0)}

def motion_profile(args):
    name = getattr(args, 'motion_profile', 'fast')
    result = copy.deepcopy(PROFILES[name])
    result.update(name=name, optimized_native_waypoints_preserved=True, strike_contact_and_settling_thresholds_unchanged=True)
    return result

def duration(env, key):
    return motion_profile(env.args)[key]
