"""041: retain checked pickup and measured feed with nut1 release margin."""
from pathlib import Path
import hotload


def run(c, start_index=0):
    assert c.effective['delivery_relative'] in ('clean/episode041', 'hard/episode041')
    branch = hotload.load('second_feed_release_branch_v100', Path(__file__).resolve().parent / 'open_handoff_branch_v94.py')
    branch.SOURCES[c.effective['delivery_relative']] = ('second_feed_release_route_v100.py', 'nut0_handoff_descend')
    return branch.run(c, start_index=start_index)
