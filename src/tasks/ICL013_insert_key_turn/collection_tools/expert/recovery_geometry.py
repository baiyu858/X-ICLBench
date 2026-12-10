"""Reject invisible reset layouts before IK/native startup; keep runtime guards."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from functools import lru_cache
from itertools import product
import numpy as np
from .geometry import quaternion_matrix_wxyz

@lru_cache(maxsize=1)
def lock_local_bounds():
    from pxr import Usd, UsdGeom
    from .padlock import author_padlock
    stage = Usd.Stage.CreateInMemory()
    (paths, *_) = author_padlock(stage, [0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render', 'proxy'])
    values = []
    for label in ('body', 'core', 'shackle'):
        box = cache.ComputeWorldBound(stage.GetPrimAtPath(paths[label])).ComputeAlignedRange()
        values.append((label, np.array(box.GetMin()), np.array(box.GetMax())))
    return values

def visible_reset(runtime, metadata, key_vertices, stand):
    from core.common.task_hard import head_rectangle, require_in_frame
    from .key_stand import stand_boxes
    key = next((x for group in runtime['Rigid'].values() for x in group if x.get('label') == 'key'))
    kp = np.asarray(key['default_pos'])
    kr = quaternion_matrix_wxyz(key['default_ori'])
    bounds = [('key', np.asarray(key_vertices) @ kr.T + kp)]
    lp = np.asarray(metadata['padlock_body_pose']['position_m'])
    lr = quaternion_matrix_wxyz(metadata['padlock_body_pose']['quaternion_wxyz'])
    for (label, lo, hi) in lock_local_bounds():
        bounds.append((label, np.asarray(list(product(*zip(lo, hi)))) @ lr.T + lp))
    sr = quaternion_matrix_wxyz(stand['quaternion_wxyz'])
    sp = np.asarray(stand['position_m'])
    for (name, center, size) in stand_boxes(stand):
        offsets = np.asarray(list(product(*[(-s / 2, s / 2) for s in size]))) + center
        bounds.append(('stand_' + name, offsets @ sr.T + sp))
    rectangles = {}
    for (name, points) in bounds:
        rect = head_rectangle(points.min(0) - 0.001, points.max(0) + 0.001)
        require_in_frame(rect, name, margin=0.03)
        rectangles[name] = rect.tolist()
    return dict(passed=True, margin=0.03, method='authored padlock and supported key projected bounds', rectangles=rectangles)
