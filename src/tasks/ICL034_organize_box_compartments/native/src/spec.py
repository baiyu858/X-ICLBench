"""ICL034 clean semantics and calibrated candidate geometry in metres."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TASK = "icl034_organize_box_compartments"
INSTRUCTION = "Sort the tape roll, glue stick and stamp into their matching toolbox compartments, then close the lid."
TABLE_Z = 0.765
RIM_Z = 0.041
HINGE = (0.0, 0.072, RIM_Z + 0.004)
OPEN_DEG = 105.0
CLOSED_DEG = 3.0
TARGETS = {
    "tape_roll": {"size": (.041, .041, .022), "slot_x": -.081, "zone": (-.17, -.18)},
    "glue_stick": {"size": (.025, .066, .025), "slot_x": .000, "zone": (0., -.205)},
    "stamp": {"size": (.035, .043, .025), "slot_x": .081, "zone": (.17, -.18)},
}
SHELL = {
    "floor": ((0, 0, .004), (.252, .144, .008)),
    "rear": ((0, .068, .024), (.252, .008, .033)),
    "front": ((0, -.068, .024), (.252, .008, .033)),
    "left": ((-.122, 0, .024), (.008, .128, .033)),
    "right": ((.122, 0, .024), (.008, .128, .033)),
    "divider_left": ((-.041, 0, .023), (.005, .128, .030)),
    "divider_right": ((.041, 0, .023), (.005, .128, .030)),
}
def inside_faces(left_wall, right_wall):
    left_center, left_size = SHELL[left_wall]
    right_center, right_size = SHELL[right_wall]
    return left_center[0] + left_size[0] / 2, right_center[0] - right_size[0] / 2


SLOT_X_BOUNDS = {
    "tape_roll": inside_faces("left", "divider_left"),
    "glue_stick": inside_faces("divider_left", "divider_right"),
    "stamp": inside_faces("divider_right", "right"),
}
SLOT_Y_LIMIT = SHELL["rear"][0][1] - SHELL["rear"][1][1] / 2
LID = {
    "panel": ((0, -.070, 0), (.253, .140, .007)),
    "handle": ((0, -.132, .009), (.070, .013, .012)),
    "left_tab": ((-.148, -.080, .004), (.051, .036, .012)),
    "right_tab": ((.148, -.080, .004), (.051, .036, .012)),
}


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
        ((-.222, -.177), (0., -.285), (.224, -.172)),
        ((-.243, -.038), (-.144, -.271), (.115, -.276)),
        ((-.136, -.272), (.124, -.277), (.244, -.038)),
        ((-.242, -.093), (0., -.292), (.247, -.068)),
    )
    style = seed % len(styles)
    if seed == 0:
        box_x, box_y, box_yaw = 0., -.112, 0.
        source_slots = styles[0]
    else:
        box_x = float(rng.uniform(-.036, .036))
        box_y = float(rng.uniform(-.141, -.086))
        box_yaw = float(rng.uniform(-.24, .24))
        source_slots = [styles[style][i] for i in rng.permutation(len(TARGETS))]
    box = [box_x, box_y, TABLE_Z + .0005]
    output = {"Geometry": {}, "ProhibitedArea": [], "Rigid": {},
              "Articulation": {"toolbox": [record("toolbox", box, box_yaw, True)]}}
    occupied = []
    for index, (label, target) in enumerate(TARGETS.items()):
        radius = np.linalg.norm(np.asarray(target["size"][:2])) / 2
        for _ in range(100):
            x, y = source_slots[index]
            if seed:
                x += float(rng.uniform(-.040, .040))
                y += float(rng.uniform(-.032, .032))
            rel = np.array([x - box_x, y - box_y])
            c, sn = math.cos(box_yaw), math.sin(box_yaw)
            local = np.array([c * rel[0] + sn * rel[1], -sn * rel[0] + c * rel[1]])
            if abs(local[0]) < .126 + radius + .025 and abs(local[1]) < .072 + radius + .025:
                continue
            # At the open limit, the closing tabs protrude sideways and
            # behind the rim. Leave vertical pickup and finger clearance.
            open_angle = math.radians(-OPEN_DEG)
            tab_y = HINGE[1] - .080 * math.cos(open_angle) - .004 * math.sin(open_angle)
            if abs(abs(local[0]) - .148) < .0255 + radius + .018 and abs(local[1] - tab_y) < .011 + radius + .018:
                continue
            if any(np.linalg.norm(np.array([x, y]) - p) < radius + r + .025 for p, r in occupied):
                continue
            break
        else:
            raise ValueError(f"Layout {seed} has no clear {label} sample")
        occupied.append((np.array([x, y]), radius))
        pos = [x, y, TABLE_Z + target["size"][2] / 2 + .001]
        angle = float(rng.uniform(-math.pi, math.pi)) if seed else 0.
        output["Rigid"][label] = [record(label, pos, angle)]
    return output
