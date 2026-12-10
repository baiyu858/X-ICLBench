#!/usr/bin/env python3
"""Sequential 1/2/3/5 fingertip-contact IK experiments from a recorded seed."""
import json
import os

import numpy as np
from scipy.optimize import minimize

from exact_geometry import ExactObjective, pack, unpack
from geometry import HandGeometry, object_shape

from output_paths import ROOT, RUN, CONTACT_SEED
SEED = json.loads(CONTACT_SEED.read_text())
META = json.loads((ROOT / "models/box.json").read_text())
HAND = HandGeometry(ROOT / "models/right")
# The fixed-hand exclusions are available for historical diagnostics.
# For moving fingers, retain only direct parent-child joint exclusions.
profile = os.environ.get("WUJI_CONTACT_PROFILE", "adjacent-only")
if profile == "adjacent-only":
    HAND.excluded = {frozenset((joint["parent"], joint["child"])) for joint in HAND.joints}
elif profile != "fixed-hand-diagnostic":
    raise ValueError(f"Unknown collision profile: {profile}")
OBJ = object_shape(META)
SETS = {"A_thumb": [1], "A_index": [2], "A_middle": [3], "B_thumb_index": [1, 2], "C_thumb_index_middle": [1, 2, 3], "D_all_five": [1, 2, 3, 4, 5]}
PALM = np.asarray(SEED["palm_pose_wxyz"], float)
Q = np.asarray(SEED.get("hand_q_rad", SEED.get("hand_grasp_q")), float)
X0 = pack(PALM, Q)
BOUNDS = [(X0[i] - .004, X0[i] + .004) for i in range(3)] + [(X0[i] - .08, X0[i] + .08) for i in range(3, 6)] + [tuple(x) for x in HAND.limits]
ROOT_OUT = RUN / "contact_ik"
ROOT_OUT.mkdir(parents=True, exist_ok=False)
rows = []
for name, active in SETS.items():
    objective = ExactObjective(HAND, OBJ, META["object_pose_wxyz"], target=.00005, active_fingers=active)
    history = []

    def fun(x):
        value, grad = objective(x)
        history.append(objective.history[-1])
        return value, grad

    result = minimize(fun, X0.copy(), jac=True, method="L-BFGS-B", bounds=BOUNDS,
                      options={"maxiter": 10, "maxls": 12, "ftol": 1e-11, "gtol": 1e-7})
    palm, q = unpack(result.x)
    geom = HAND.evaluate(palm, q, OBJ, np.asarray(META["object_pose_wxyz"], float))
    ts, queries, contacts = objective.queries(result.x, self_check=True)
    import trimesh
    objmesh = trimesh.load(ROOT / "models/box.obj", force="mesh")
    contact_rows = []
    for f in active:
        link = f"right_finger{f}_link4"
        m = HAND.source_meshes[link]
        tf = ts[link]
        row = next(row for row in contacts if row[2] == link)
        expected_obj, expected_hand, normal = row[4], row[5], row[6]
        _, d_obj_hand, _ = trimesh.proximity.closest_point_naive(objmesh, expected_hand[None])
        _, d_hand, _ = trimesh.proximity.closest_point_naive(m, ((expected_hand-tf[:3,3])@tf[:3,:3])[None])
        contact_rows.append({"finger": f, "link": link, "coal_signed_distance_m": float(row[3]),
                             "object_point_world_m": np.asarray(expected_obj).tolist(), "proxy_hand_point_world_m": np.asarray(expected_hand).tolist(),
                             "proxy_hand_point_to_exact_hand_triangle_m": float(d_hand[0]),
                             "contact_point_object_triangle_m": float(d_obj_hand[0]),
                             "object_outward_normal_world": np.asarray(normal).tolist()})
    passed = bool(result.success and all(c["contact_point_object_triangle_m"] <= .0001 and c["proxy_hand_point_to_exact_hand_triangle_m"] <= .0001 for c in contact_rows)
                  and geom["minimum_object_gap_m"] >= -.0005 and geom["minimum_self_gap_m"] >= 0 and geom["joint_limit_margin_rad"] >= 0)
    entry = {"experiment": name, "active_fingers": active, "optimizer": {"success": bool(result.success), "message": str(result.message), "iterations": int(result.nit), "evaluations": int(result.nfev), "objective": float(result.fun)},
             "palm_pose_wxyz": palm.tolist(), "hand_q_rad": q.tolist(), "joint_names": HAND.names,
             "geometry": geom, "contacts": contact_rows, "geometry_contact_pass_0p1mm": passed,
             "failure_reason": None if passed else "optimization status and/or independent contact geometry threshold failed"}
    (ROOT_OUT / f"{name}.json").write_text(json.dumps(entry, indent=2, allow_nan=False) + "\n")
    (ROOT_OUT / f"{name}_loss.json").write_text(json.dumps(history, indent=2, allow_nan=False) + "\n")
    np.savez_compressed(ROOT_OUT / f"{name}.npz", palm_pose_wxyz=palm, hand_q_rad=q, loss=np.asarray([h["loss"] for h in history]))
    rows.append({"experiment": name, "active_fingers": active, "optimizer_success": bool(result.success), "iterations": int(result.nit),
                 "geometry_contact_pass_0p1mm": passed, "max_contact_triangle_distance_m": max((c["contact_point_object_triangle_m"] for c in contact_rows), default=None),
                 "minimum_self_gap_m": geom["minimum_self_gap_m"], "minimum_object_gap_m": geom["minimum_object_gap_m"], "failure_reason": entry["failure_reason"]})
    print(json.dumps(rows[-1]), flush=True)
(ROOT_OUT / "feasibility_matrix.json").write_text(json.dumps({"collision_profile": profile, "matrix": rows, "original_triangle_threshold_m": .0001,
    "interpretation": "Optimization non-success or failed sampled/proxy-independent checks do not prove mathematical infeasibility."}, indent=2, allow_nan=False) + "\n")
