"""041: retain open pickup branch validation and deepen physical entry only."""
from pathlib import Path
import hotload


def run(c, start_index=0):
    assert c.effective['delivery_relative'] in ('clean/episode041', 'hard/episode041')
    branch = hotload.load('measured_entry_branch_v101', Path(__file__).resolve().parent / 'open_handoff_branch_v94.py')
    branch.SOURCES[c.effective['delivery_relative']] = ('measured_entry_route_v101.py', 'nut0_handoff_descend')
    return branch.run(c, start_index=start_index)
