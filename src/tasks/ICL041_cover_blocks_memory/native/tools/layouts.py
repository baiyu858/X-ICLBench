"""Deterministic clean layouts with balanced, visibly distinct geometry."""
from itertools import combinations, permutations
import hashlib
import json
import math
import random

COLORS = ("red", "green", "blue")
CUP_Z = .765 + .034
CUBE_Z = .765 + .0125
CUBE_ASSETS = {"red": 4, "green": 6, "blue": 5}
PERMUTATIONS = tuple(permutations(COLORS))
# center x/y, target spacing, target angle, middle target stagger, cup lane y
FAMILIES = (
    ("wide_far", 0., -.080, .202, 2., .015, -.245),
    ("left_diagonal", -.055, -.111, .150, 24., -.018, -.264),
    ("right_diagonal", .055, -.107, .147, -24., .018, -.266),
    ("close_stagger", 0., -.182, .158, 6., .053, -.320),
    ("far_stagger", 0., -.057, .169, -5., -.057, -.202),
)

def layout_for(slot, attempt=0):
    seed = 41000 + slot + 1000 * attempt
    rng = random.Random(seed)
    name, cx, cy, gap, yaw, stagger, cup_y = FAMILIES[slot % len(FAMILIES)]
    colors = PERMUTATIONS[(slot + slot // 30) % len(PERMUTATIONS)]
    for _ in range(200):
        angle = math.radians(yaw + rng.uniform(-6., 6.))
        points = []
        cups = []
        for index in range(3):
            a = (index - 1) * (gap + rng.uniform(-.016, .016))
            b = (stagger if index == 1 else 0.) + rng.uniform(-.013, .013)
            x = cx + a * math.cos(angle) - b * math.sin(angle) + rng.uniform(-.012, .012)
            y = cy + a * math.sin(angle) + b * math.cos(angle) + rng.uniform(-.012, .012)
            points.append([round(x, 5), round(y, 5)])
            cups.append([round(x + rng.uniform(-.032, .032), 5),
                         round(cup_y + rng.uniform(-.020, .020), 5)])
        if min(math.dist(a, b) for a, b in combinations(points + cups, 2)) >= .087:
            break
    else:
        raise ValueError(f"Could not generate a separated layout for slot {slot}")
    return {"schema": "icl041_clean_v1", "slot": slot, "seed": seed, "family": name,
            "color_order_left_to_right": list(colors), "blocks_xy": dict(zip(colors, points)),
            "cups_xy": {f"cup{i}": p for i, p in enumerate(cups)}}

def native_layout(source):
    def item(category, asset, name, xy, z, q, mass):
        x, y = xy
        return dict(category=category, category_idx=asset, group=None, xlim=[x, x], ylim=[y, y],
                    zlim=None, qpos=q, rotate_deg=0, rotate_rand=False, relative_plane="Table",
                    place_tag="down" if category == "cup" else None, margin=.005,
                    check_mode="bbox", need_check_stable=True, label=name,
                    default_pos=[x, y, z], default_ori=q, scale=[1., 1., 1.],
                    physics={"mass": mass, "type": "rigid"})
    blocks = [item("cube", CUBE_ASSETS[color], color, source["blocks_xy"][color],
                   CUBE_Z, [1., 0., 0., 0.], .05) for color in COLORS]
    cups = [item("cup", 1, name, xy, CUP_Z, [0., 1., 0., 0.], .15)
            for name, xy in sorted(source["cups_xy"].items())]
    stand = dict(category="camera_stand", category_idx=0, group=None,
                 default_pos=[0., -.47, .765], default_ori=[.70710678, -.70710678, 0., 0.],
                 label="camera_stand", scale=[1., 1., 1.], physics={"type": "geometry"})
    return {"Rigid": {"cube": blocks, "cup": cups}, "Geometry": {"camera_stand": [stand]},
            "ProhibitedArea": []}

def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()
