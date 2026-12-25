"""041: add the observed0.6mm second-pair release rebound margin."""
from pathlib import Path
import hotload


def run(c, start_index=0):
    route = hotload.load('second_feed_release_route_v100', Path(__file__).resolve().parent / 'first_two_measured_feed_route_v96.py')
    c.report['second_feed_release_v100'] = {
        'changed_pair': 1, 'prior_held_depth_m': .008315555401018582,
        'prior_released_depth_m': .007706431579006523,
        'finish_depth_m': .0091, 'final_depth_requirement_m': .008,
        'first_pair_third_pair_source_route_collision_checks_unchanged': True,
        'maximum_causal_attempts': 1,
    }
    return route.run(c, start_index=start_index, second_finish_depth_m=.0091)
