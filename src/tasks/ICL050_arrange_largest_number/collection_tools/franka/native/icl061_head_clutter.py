"""Place original-size shared Hard assets around the equation in the head view."""
import hashlib
import json
import math
import random

import numpy as np


POLICY = 'shared_assets_head_perimeter_v1'
MIN_VISIBLE = 5
TOKEN_GAP_M = .04
CLUTTER_GAP_M = .035
SHEET = (-.26, -.18, .26, .06)
LOWER_CORNERS = ((-.52, -.43, -.16, -.16), (.16, -.43, .52, -.16))


def _point_to_box(x, y, box):
    return math.hypot(x - min(max(x, box[0]), box[2]),
                      y - min(max(y, box[1]), box[3]))


def _camera(head):
    w, h = head['resolution']
    fx = w * head['focal_length_mm'] / head['horizontal_aperture_mm']
    fy = h * head['focal_length_mm'] / head['vertical_aperture_mm']
    qw, qx, qy, qz = head['quat_wxyz']
    rot = np.array([
        [1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw), 2*(qx*qz+qy*qw)],
        [2*(qx*qy+qz*qw), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw)],
        [2*(qx*qz-qy*qw), 2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy)],
    ])
    return w, h, fx, fy, rot, np.asarray(head['pos'], dtype=float)


def head_box(item, head_camera):
    """Conservative projected box using the asset's true scale and footprint."""
    w, h, fx, fy, rotation, origin = head_camera
    x, y, z = item['position_xyz_m']
    radius = item['footprint_radius_m']
    top = z + item['size_m'][2]
    corners = np.array([[xx, yy, zz] for xx in (x-radius, x+radius)
                        for yy in (y-radius, y+radius) for zz in (z, top)])
    camera = (corners - origin) @ rotation
    depth = -camera[:, 2]
    if np.any(depth <= 0):
        return None
    u = w/2 + fx*camera[:, 0]/depth
    v = h/2 - fy*camera[:, 1]/depth
    return [float(u.min()), float(v.min()), float(u.max()), float(v.max())]


def visibility(item, head_camera):
    box = head_box(item, head_camera)
    if box is None:
        return None
    w, h = head_camera[:2]
    width = max(0., min(w, box[2]) - max(0., box[0]))
    height = max(0., min(h, box[3]) - max(0., box[1]))
    fraction = width * height / max(1., (box[2]-box[0])*(box[3]-box[1]))
    center = ((box[0]+box[2])/2, (box[1]+box[3])/2)
    if fraction < .80 or not (15 <= center[0] <= w-15 and 18 <= center[1] <= h-18):
        return None
    return {'pixel_bounds': box, 'visible_fraction': fraction}


def _safe_xy(item, xy, layout, *, head_perimeter=True):
    x, y = xy
    radius = item['footprint_radius_m']
    if head_perimeter and not (y >= .34 or abs(x) >= .48 or (abs(x) >= .34 and y <= -.05)):
        return False
    if not head_perimeter and not (y >= .34 or abs(x) >= .55 or y <= -.35):
        return False
    table = layout['Table']
    tx, ty = table['default_pos'][:2]
    sx, sy = table['scale'][:2]
    if not (tx-sx/2+radius+.02 <= x <= tx+sx/2-radius-.02
            and ty-sy/2+radius+.02 <= y <= ty+sy/2-radius-.02):
        return False
    if _point_to_box(x, y, SHEET) < radius + TOKEN_GAP_M:
        return False
    if any(_point_to_box(x, y, box) < radius + .005 for box in LOWER_CORNERS):
        return False
    for group in layout['Rigid'].values():
        for token in group:
            center = token['default_pos'][:2]
            if math.hypot(x-center[0], y-center[1]) < radius + .045 + TOKEN_GAP_M:
                return False
    return True


def _separated(item, xy, placed):
    return all(math.hypot(xy[0]-other['position_xyz_m'][0],
                          xy[1]-other['position_xyz_m'][1]) >=
               item['footprint_radius_m']+other['footprint_radius_m']+CLUTTER_GAP_M
               for other in placed)


def relocate_hard_plan(plan, layout, head):
    """Keep shared sampler's asset selection, scale, lighting and colors."""
    items = plan['distractors']
    if any(abs(item['scale']-1.) > 1e-8 for item in items):
        raise ValueError('ICL061 Hard distractors must retain original scale')
    camera = _camera(head)
    rng = random.Random(61061000 + plan['seed'])
    grid = [(round(-.62 + ix*.025, 4), round(-.24 + iy*.025, 4))
            for iy in range(32) for ix in range(51)]
    valid = []
    for item in items:
        places = []
        for xy in grid:
            if not _safe_xy(item, xy, layout):
                continue
            candidate = dict(item, position_xyz_m=[xy[0], xy[1], item['position_xyz_m'][2]])
            view = visibility(candidate, camera)
            if view is not None:
                places.append((xy, view))
        valid.append(places)
    best = ([], {})
    for trial in range(120):
        order = list(range(len(items)))
        if trial % 3 == 0:
            order.sort(key=lambda i: len(valid[i]))
        elif trial % 3 == 1:
            order.sort(key=lambda i: -items[i]['footprint_radius_m'])
        else:
            rng.shuffle(order)
        placed = []
        views = {}
        for index in order:
            choices = valid[index][:]
            rng.shuffle(choices)
            for xy, view in choices:
                if _separated(items[index], xy, placed):
                    item = dict(items[index], position_xyz_m=[xy[0], xy[1], items[index]['position_xyz_m'][2]])
                    placed.append(item)
                    views[index] = (xy, view)
                    break
        if len(views) > len(best[1]):
            best = (placed, views)
        if len(views) == len(items):
            break
    visible = best[1]
    if len(visible) < MIN_VISIBLE:
        raise ValueError(f'Only {len(visible)} of {len(items)} shared clutter assets fit in the head view')
    occupied = best[0][:]
    for index, (xy, _) in visible.items():
        items[index]['position_xyz_m'][:2] = list(xy)
    for index in sorted((i for i in range(len(items)) if i not in visible),
                        key=lambda i: -items[i]['footprint_radius_m']):
        item = items[index]
        # Keep the remaining shared assets at the table perimeter and away
        # from every moved item; the scene still has the standard 9–11 assets.
        choices = [tuple(item['position_xyz_m'][:2])]
        for _ in range(5000):
            choices.append((rng.uniform(-.86, .86), rng.uniform(-.81, .51)))
        for xy in choices:
            if _safe_xy(item, xy, layout, head_perimeter=False) and _separated(item, xy, occupied):
                item['position_xyz_m'][:2] = list(xy)
                occupied.append(item)
                break
        else:
            raise ValueError(f'Cannot place {item["asset"]["id"]}; {len(visible)}/{len(items)} head visible, {len(occupied)} occupied')
    boxes = {items[i]['asset']['id']: view for i, (_, view) in visible.items()}
    plan['head_visible_clutter'] = dict(policy=POLICY, count=len(visible),
        total=len(items), assets=boxes, original_scale=True,
        candidate_and_sheet_clearance_m=TOKEN_GAP_M)
    plan['plan_sha256'] = hashlib.sha256(json.dumps(
        {k: v for k, v in plan.items() if k != 'plan_sha256'}, sort_keys=True).encode()).hexdigest()
    return plan
