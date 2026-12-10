"""Native-only lift/transit/descent alternatives for a blocked held-tool sweep."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import time
import numpy as np
from .repair_policy import validate_bounded_path

def plan_held_clearance(native_plan, fk, check, index, current, position, orientation, phase, records, seconds=24.0):
    deadline = time.monotonic() + seconds
    start_pose = fk(current)
    for rise in (0.02, 0.04, 0.06):
        pieces = []
        joint = np.asarray(current).copy()
        goals = [(start_pose[:3, 3] + [0, 0, rise], start_pose[:3, :3], phase + '_clearance_raise'), (position + [0, 0, rise], orientation, phase + '_clearance_transit'), (position, orientation, phase)]
        try:
            for (target, rotation, label) in goals:
                if time.monotonic() >= deadline:
                    raise RuntimeError('Held clearance route search deadline')
                path = validate_bounded_path(native_plan(index, joint, target, rotation, label, 'mallet'), label)
                check(index, path, label)
                pieces.append(path)
                joint = path[-1]
            path = validate_bounded_path(np.concatenate([pieces[0]] + [p[1:] for p in pieces[1:]]), phase)
            check(index, path, phase)
            records.append(dict(phase=phase, rise_m=rise, passed=True, segments=3, trajectory_source='three native collision-checked pose solves; every waypoint preserved'))
            return path
        except RuntimeError as exc:
            if any((t in str(exc).lower() for t in ('out of memory', 'cuda error', 'illegal memory'))):
                raise
            records.append(dict(phase=phase, rise_m=rise, passed=False, error=str(exc)[:700]))
            if time.monotonic() >= deadline:
                break
    raise RuntimeError(phase + ': no fully checked held-tool lift/transit/descent route')
