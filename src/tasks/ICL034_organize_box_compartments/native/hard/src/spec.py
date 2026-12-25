"""ICL034 molded tool case, four fitted compartments and wide clean layouts."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PUBLISHED_DATASET = ROOT.parents[1] / "datasets/clean"
STAGING_DATASET = ROOT.parents[1] / "datasets/.clean_final_staging"
DATASET = STAGING_DATASET if STAGING_DATASET.exists() else PUBLISHED_DATASET
SLOT_GEOMETRY = ROOT / "assets/Object/RoboDojo/Articulation/toolbox/00000/slot_geometry.json"
TASK = "icl034_organize_box_compartments"
INSTRUCTION = "Put the hammer, screwdriver, tape roll and spare battery in their fitted toolbox compartments, then close the lid."
TABLE_Z = 0.765
RIM_Z = .042
FLOOR_Z = .0175
INSERT_TOP_Z = .0245
HINGE = (0., .082, .047)
OPEN_DEG = 105.
CLOSED_DEG = 3.
PROP_SCALE = {"hammer": (1.30, 1.30, 1.18), "screwdriver": (1.30, 1.30, 1.18),
              "tape_roll": (1.10, 1.10, 1.10), "battery": (1.10, 1.10, 1.10)}
TARGETS = {
    "hammer": {"size": (.035, .069, .018), "slot": (-.062, -.031), "yaw": 98.},
    "screwdriver": {"size": (.018, .070, .018), "slot": (.062, -.036), "yaw": 78.},
    "tape_roll": {"size": (.041, .041, .020), "slot": (-.065, .039), "yaw": None},
    "battery": {"size": (.022, .043, .019), "slot": (.062, .034), "yaw": 90.},
}
for label, target in TARGETS.items():
    target["size"] = tuple(round(side * scale, 6) for side, scale in zip(target["size"], PROP_SCALE[label]))

SHELL = {
    "floor": ((0, 0, FLOOR_Z - .004), (.256, .164, .008)),
    "rear": ((0, .078, .026), (.256, .008, .032)),
    "front": ((0, -.078, .026), (.256, .008, .032)),
    "left": ((-.124, 0, .026), (.008, .148, .032)),
    "right": ((.124, 0, .026), (.008, .148, .032)),
}
SLOT_BOUNDS = {
    "hammer": ((-.120, -.074), (-.003, .000)),
    "screwdriver": ((.003, -.074), (.120, .000)),
    "tape_roll": ((-.120, .0025), (-.003, .074)),
    "battery": ((.003, .0025), (.120, .074)),
}
LID = {
    "panel": ((0, -.080, 0), (.256, .160, .008)),
    "left_tab": ((-.146, -.080, .004), (.046, .036, .012)),
    "right_tab": ((.146, -.080, .004), (.046, .036, .012)),
}


def resolve_replay_source(path):
    source = path.resolve()
    if not (source.is_relative_to(ROOT) or source.is_relative_to(PUBLISHED_DATASET) or source.is_relative_to(STAGING_DATASET)):
        raise ValueError(f"Replay source is outside the revision and its clean dataset: {source}")
    return source


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def layout_for(seed):
    rng = np.random.default_rng(seed)

    def record(label, pos, yaw, articulation=False):
        quat = [math.cos(yaw / 2), 0., 0., math.sin(yaw / 2)]
        return {
            "category": label, "category_idx": 0, "label": label,
            "default_pos": pos, "default_ori": quat, "qpos": quat,
            "scale": [1., 1., 1.], "xlim": [pos[0]] * 2, "ylim": [pos[1]] * 2,
            "zlim": [pos[2]] * 2, "relative_plane": "Ground",
            "rotate_rand": False, "need_check_stable": not articulation,
            "physics": (
                {"type": "articulation", "fixed_base": True, "friction": .7, "collision": True}
                if articulation else
                {"type": "rigid", "mass": .035, "static_friction": .82,
                 "dynamic_friction": .72, "restitution": 0.}
            ),
        }

    styles = (
        ((-.227, -.192), (-.093, -.278), (.091, -.278), (.229, -.187)),
        ((-.246, -.053), (-.217, -.231), (-.063, -.285), (.131, -.265)),
        ((-.132, -.270), (.065, -.286), (.221, -.229), (.247, -.049)),
        ((-.242, -.071), (-.146, -.276), (.145, -.274), (.245, -.069)),
    )
    style = seed % len(styles)
    box_x = float(rng.uniform(-.032, .032)) if seed else 0.
    box_y = float(rng.uniform(-.142, -.098)) if seed else -.121
    box_yaw = float(rng.uniform(-.27, .27)) if seed else 0.
    source_slots = [styles[style][i] for i in rng.permutation(len(TARGETS))] if seed else styles[0]
    box = [box_x, box_y, TABLE_Z + .0005]
    output = {"Geometry": {}, "ProhibitedArea": [], "Rigid": {},
              "Articulation": {"toolbox": [record("toolbox", box, box_yaw, True)]}}
    occupied = []
    for index, (label, target) in enumerate(TARGETS.items()):
        radius = np.linalg.norm(np.asarray(target["size"][:2])) / 2
        for _ in range(120):
            x, y = source_slots[index]
            if seed:
                x += float(rng.uniform(-.037, .037))
                y += float(rng.uniform(-.026, .026))
            rel = np.array([x - box_x, y - box_y])
            c, sn = math.cos(box_yaw), math.sin(box_yaw)
            local = np.array([c * rel[0] + sn * rel[1], -sn * rel[0] + c * rel[1]])
            if abs(local[0]) < .128 + radius + .017 and abs(local[1]) < .082 + radius + .016:
                continue
            open_angle = math.radians(-OPEN_DEG)
            tab_y = HINGE[1] - .080 * math.cos(open_angle) - .004 * math.sin(open_angle)
            if abs(abs(local[0]) - .146) < .023 + radius + .018 and abs(local[1] - tab_y) < .011 + radius + .018:
                continue
            if any(np.linalg.norm(np.array([x, y]) - p) < radius + r + .020 for p, r in occupied):
                continue
            break
        else:
            raise ValueError(f"Layout {seed} has no clear {label} sample")
        occupied.append((np.array([x, y]), radius))
        pos = [x, y, TABLE_Z + target["size"][2] / 2 + .001]
        angle = float(rng.uniform(-math.pi, math.pi)) if seed else 0.
        output["Rigid"][label] = [record(label, pos, angle)]
    return output
