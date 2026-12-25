"""Retain the checked open handoff branch while improving second-pair feed."""
from pathlib import Path
import hotload


def run(c, start_index=0):
    assert c.effective['delivery_relative'] in ('clean/episode041', 'hard/episode041')
    branch = hotload.load('two_feed_open_branch_v96', Path(__file__).resolve().parent / 'open_handoff_branch_v94.py')
    branch.SOURCES[c.effective['delivery_relative']] = (
        'first_two_measured_feed_route_v96.py', 'nut0_handoff_descend')
    return branch.run(c, start_index=start_index)
