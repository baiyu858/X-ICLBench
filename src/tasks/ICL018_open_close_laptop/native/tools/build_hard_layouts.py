"""Pair each ICL018 Hard session with measurements from its real head video."""
from collections import Counter
import copy
import json
import math
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from export_clean import write_json
from layout_candidates import measure
from shared_runtime.hard_lighting import build_hard_lighting_schedule

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference/hard"
BATCH_SEED = 18075

# Corners reviewed on 256x144 contact-sheet tiles.
CORNERS = {
    12: [(110,69),(190,69),(194,125),(109,125)],
    44: [(123,69),(200,68),(206,125),(121,125)],
    51: [(144,57),(225,50),(233,104),(146,109)],
    52: [(154,58),(232,88),(218,136),(133,106)],
    60: [(101,70),(179,57),(189,111),(108,122)],
    61: [(154,58),(233,80),(221,131),(137,108)],
    66: [(132,36),(207,37),(210,87),(127,84)],
}

# Approximate observations and object identities cross-checked on the first-frame sheets.
# Each row describes the point where an observed object was resting on the desk.
ANCHORS = {
    0: [('green_long_pepper',43,42),('strawberry',32,69),('pumpkin',55,73),
        ('starfruit',36,109),('button_green',92,114),('xylophone',207,84),
        ('potato',166,22),('button_yellow',210,24),('mandarin',209,43),
        ('mango',228,49),('peach',249,46)],
    5: [('green_long_pepper',43,42),('strawberry',32,69),('pumpkin',84,42),
        ('starfruit',30,109),('button_green',130,41),('xylophone',207,84),
        ('potato',166,22),('button_yellow',210,24),('mandarin',209,43),
        ('mango',228,49),('peach',249,46)],
    8: [('green_long_pepper',43,42),('strawberry',32,69),('pumpkin',84,42),
        ('starfruit',30,109),('button_green',130,41),('xylophone',72,92),
        ('potato',166,22),('button_yellow',210,24),('mandarin',209,43),
        ('mango',228,49),('peach',249,46)],
    12: [('peach',162,13),('xylophone',188,32),('button_green',209,52),
         ('button_yellow',65,38),('strawberry',46,70),('potato',86,73),
         ('mandarin',18,95),('pumpkin',38,117),('green_long_pepper',68,115),
         ('mango',223,101),('starfruit',249,79)],
    16: [('peach',162,13),('xylophone',188,32),('button_green',209,52),
         ('button_yellow',65,38),('strawberry',46,70),('potato',184,81),
         ('mandarin',18,95),('pumpkin',38,117),('green_long_pepper',158,87),
         ('mango',223,101),('starfruit',249,79)],
    22: [('peach',162,13),('xylophone',188,32),('button_green',209,52),
         ('button_yellow',81,48),('strawberry',50,57),('potato',126,47),
         ('mandarin',18,95),('pumpkin',38,117),('green_long_pepper',59,62),
         ('mango',223,101),('starfruit',249,79)],
    24: [('peach',162,13),('xylophone',218,26),('button_green',209,52),
         ('button_yellow',81,48),('strawberry',50,57),('potato',126,47),
         ('mandarin',18,95),('pumpkin',38,117),('green_long_pepper',59,62),
         ('mango',88,96),('starfruit',249,79)],
    27: [('potato',79,22),('mango',159,7),('starfruit',114,33),
         ('green_long_pepper',54,55),('mandarin',70,45),('strawberry',39,77),
         ('xylophone',88,69),('button_yellow',66,115),('peach',94,108),
         ('button_green',247,86),('pumpkin',161,44)],
    33: [('potato',79,22),('mango',159,7),('starfruit',132,104),
         ('green_long_pepper',54,55),('mandarin',70,45),('strawberry',39,77),
         ('xylophone',203,109),('button_yellow',67,115),('peach',93,108),
         ('button_green',247,86)],
    36: [('potato',79,22),('mango',159,7),('starfruit',132,104),
         ('green_long_pepper',46,50),('mandarin',26,91),('strawberry',39,77),
         ('xylophone',203,109),('button_yellow',53,130),('peach',180,80),
         ('button_green',247,86)],
    39: [('starfruit',50,41),('xylophone',129,13),('mandarin',139,48),
         ('green_long_pepper',157,53),('mango',182,50),('pumpkin',170,85),
         ('strawberry',191,80),('button_green',235,45),('button_yellow',213,108),
         ('peach',15,88)],
    44: [('starfruit',50,41),('xylophone',129,13),('mandarin',105,42),
         ('green_long_pepper',142,37),('mango',74,105),('pumpkin',86,43),
         ('strawberry',81,66),('button_green',235,45),('button_yellow',188,38),
         ('peach',15,88)],
    49: [('starfruit',36,42),('xylophone',129,13),('mandarin',236,79),
         ('green_long_pepper',173,109),('mango',74,105),('pumpkin',36,67),
         ('strawberry',44,100),('button_green',235,45),('button_yellow',214,111),
         ('peach',15,88)],
    51: [('pumpkin',69,30),('green_long_pepper',129,28),('xylophone',226,22),
         ('mango',35,67),('strawberry',59,76),('peach',94,66),('mandarin',127,84),
         ('button_green',42,100),('button_yellow',105,113),('starfruit',246,101)],
    57: [('pumpkin',69,30),('green_long_pepper',108,33),('xylophone',226,22),
         ('mango',36,66),('strawberry',174,72),('peach',176,98),('mandarin',213,81),
         ('button_green',39,98),('button_yellow',187,51),('starfruit',246,101)],
    60: [('pumpkin',69,30),('green_long_pepper',108,33),('xylophone',226,22),
         ('mango',36,66),('strawberry',166,17),('peach',78,53),
         ('button_green',39,98),('button_yellow',187,51),('starfruit',246,101)],
    63: [('peach',113,25),('green_long_pepper',76,35),('xylophone',214,52),
         ('mango',39,80),('strawberry',54,58),('mandarin',57,94),
         ('pumpkin',78,96),('button_green',78,61),('button_yellow',219,111),
         ('starfruit',181,32)],
    69: [('peach',100,15),('green_long_pepper',67,29),('xylophone',230,69),
         ('mango',37,78),('strawberry',53,51),('mandarin',47,104),
         ('pumpkin',90,119),('button_green',171,45),('button_yellow',219,111),
         ('starfruit',196,96)],
}

# Weak or changing illumination is recorded as an observation, then matched to shared quotas.
RED = {0,1,2,3,20,21,22,27,28,29,48,49,50,67,68,69,70,71}
BLUE = {12,13,14,15,16,17,18,19,39,40,41,42,43,59,60,61,62,63,64,65}
GREEN = {4,5,6,7,8,9,10,11,35,36,37,38,55,56,57,58}


def table_style(index):
    return next(style for end, style in (
        (12,"sage_white_woven"), (27,"yellow_white_woven"), (39,"beige"),
        (51,"blue"), (63,"purple"), (75,"red_white_diamond")) if index < end)


def main():
    cv2.setNumThreads(1)
    sources = json.loads((REFERENCE / "observations.json").read_text())
    lighting = build_hard_lighting_schedule(BATCH_SEED)["assignments"]
    folder = ROOT / "layouts/hard"
    folder.mkdir(exist_ok=True)
    fixtures = json.loads((ROOT / "layouts/clean/session_000.json").read_text())
    observed = ["red" if i in RED else "blue" if i in BLUE else "green" if i in GREEN
                else "native" for i in range(75)]
    slots = {}
    for start, end in ((0, 50), (50, 75)):
        cost = [[(0 if observed[i] == lighting[j]["color_name"] else
                  20 if "native" in (observed[i], lighting[j]["color_name"]) else 40)
                 + abs(i-j)*.001 for j in range(start,end)] for i in range(start,end)]
        ii, jj = linear_sum_assignment(cost)
        slots.update({start+int(i):start+int(j) for i,j in zip(ii,jj)})
    for row in sources:
        i = int(row["session"][-3:])
        frame = cv2.imread(str(REFERENCE / "frames" / (row["session"] + ".png")))
        if i in CORNERS:
            points = np.asarray(CORNERS[i],np.float32) * 5.
            center, sides, angle = cv2.minAreaRect(points)
            long_side = max(sides)
            angle = angle if sides[0] >= sides[1] else angle - 90
        else:
            center, long_side, angle, points = measure(frame)
        u,v = center
        meters_per_pixel = .32 / long_side
        xy = [(u - 640) * meters_per_pixel, (360 - v) * meters_per_pixel]
        yaw = math.radians(-angle)
        quaternion = [math.cos(yaw/2),0.,0.,math.sin(yaw/2)]
        native = copy.deepcopy(fixtures)
        laptop = native["Articulation"]["laptop"][0]
        z = .765
        laptop.update(default_pos=[*xy,z],default_ori=quaternion,qpos=quaternion,
                      xlim=[xy[0]]*2,ylim=[xy[1]]*2,zlim=[z]*2)
        key = max(x for x in ANCHORS if x <= i)
        anchors = []
        for label,x,y in ANCHORS[key]:
            # Retain an observation only when its projected point is outside the laptop.
            if cv2.pointPolygonTest(np.asarray(points, np.float32), (5.*x,5.*y), True) >= -12.:
                continue
            anchors.append(dict(asset_id=label, center_px=[5*x,5*y],
                                xy_m=[(5*x-640)*meters_per_pixel,(360-5*y)*meters_per_pixel]))
        native["_icl018"] = dict(row, profile="hard", center_px=list(center),
            corners_px=points.tolist(), long_side_px=long_side, lid_axis_deg=angle,
            initial_hinge_deg=0., workflow="open_then_close", table_style=table_style(i),
            observed_lighting=observed[i], assigned_lighting=lighting[slots[i]]["color_name"],
            episode_index=slots[i], batch_seed=BATCH_SEED,
            clutter_observations=anchors, clutter_reference_frame_group=key,
            clutter_observation_method="reviewed_group_anchors_excluding_this_session_laptop")
        write_json(folder / (row["session"] + ".json"),native)
    write_json(ROOT / "reference/hard/lighting_pairing.json",
               dict(batch_seed=BATCH_SEED, slots=slots, observed=dict(Counter(observed))))
    print(f"Paired {len(sources)} layouts")


if __name__ == "__main__":
    main()
