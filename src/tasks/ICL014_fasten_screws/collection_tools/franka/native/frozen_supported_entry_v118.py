"""clean043: reuse measured entry, then wait for supported hand convergence."""
from pathlib import Path
import hotload


def run(c, start_index=0):
    policy = hotload.load('frozen_supported_settle_v118', Path(c.TASK) / 'code/supported_regrasp_settle_v117.py')
    return policy.run(c, start_index=start_index, base_policy='frozen_supported_route_v118.py')
