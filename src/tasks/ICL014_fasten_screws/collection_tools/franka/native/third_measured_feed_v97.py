"""Keep the scoped open pickup route and add measured third-pair feed."""
from pathlib import Path
import hotload


def run(c, start_index=0):
    pickup = hotload.load('third_measured_pickup_v97', Path(__file__).resolve().parent / 'open_pickup_orientation_v95.py')
    return pickup.run(c, start_index=start_index, base_policy='third_measured_feed_route_v97.py')
