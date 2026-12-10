#!/usr/bin/env python3
"""Compare proxy-derived contact targets with independent source-mesh distances."""
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from geometry import HandGeometry, pose_matrix, object_shape
from exact_geometry import ExactObjective, pack

from output_paths import ROOT, RUN, CONTACT_SEED
CANDIDATE = json.loads(CONTACT_SEED.read_text())
HAND = HandGeometry(ROOT / "models/right")
OBJ_META = json.loads((ROOT / "models/box.json").read_text())
OBJ_POSE = pose_matrix(OBJ_META["object_pose_wxyz"])
HAND_POSE = np.asarray(CANDIDATE["palm_pose_wxyz"], float)
Q = np.asarray(CANDIDATE.get("hand_q_rad", CANDIDATE.get("hand_grasp_q")), float)
OBJECT = trimesh.load(ROOT / "models/box.obj", force="mesh")
SEED = 4104
RNG = np.random.default_rng(SEED)
OBJ_SAMPLES, OBJ_FACES = trimesh.sample.sample_surface(OBJECT, 4096, seed=RNG)
rows = []
transforms = HAND.fk(HAND_POSE, Q)
EXACT = ExactObjective(HAND, object_shape(OBJ_META), OBJ_META["object_pose_wxyz"])
_, _, exact_contacts = EXACT.queries(pack(HAND_POSE,Q), self_check=False)
for finger in range(1, 6):
    for segment in (3, 4):
        link = f"right_finger{finger}_link{segment}"
        mesh = HAND.source_meshes[link]
        tf = transforms[link]
        world = mesh.copy()
        world.apply_transform(tf)
        hs, hfaces = trimesh.sample.sample_surface(mesh, 1024, seed=np.random.default_rng(SEED + finger * 10 + segment))
        hs_world = hs @ tf[:3, :3].T + tf[:3, 3]
        os_world = OBJ_SAMPLES @ OBJ_POSE[:3, :3].T + OBJ_POSE[:3, 3]
        # Both directions are sampled independently. These are upper bounds on
        # the continuous triangle-mesh minimum, not a claim of exact CCD.
        tree_o = cKDTree(os_world)
        tree_h = cKDTree(hs_world)
        hdist, hidx = tree_o.query(hs_world, k=1)
        odist, oidx = tree_h.query(os_world, k=1)
        h_to_o = os_world[hidx]
        o_to_h = hs_world[oidx]
        best_h = int(np.argmin(hdist)); best_o = int(np.argmin(odist))
        hnormal_obj = OBJECT.face_normals[int(OBJ_FACES[hidx[best_h]])]
        hand_triangle_ids = np.minimum((oidx[best_o] * len(world.faces) / len(hs_world)).astype(int), len(world.faces)-1)
        hnormal_hand = world.face_normals[int(hand_triangle_ids)]
        if segment == 4:
            exact_contact = next(r for r in exact_contacts if r[2] == link)
            expected, proxy_hand_point = np.asarray(exact_contact[4]), np.asarray(exact_contact[5])
            q_expected = expected @ np.linalg.inv(OBJ_POSE)[:3, :3].T + np.linalg.inv(OBJ_POSE)[:3, 3]
            target_nearest, target_dist, target_face = trimesh.proximity.closest_point_naive(OBJECT, q_expected[None])
            proxy_local = (proxy_hand_point - tf[:3, 3]) @ tf[:3, :3]
            exact_nearest, exact_proxy_distance, exact_proxy_face = trimesh.proximity.closest_point_naive(mesh, proxy_local[None])
            exact_nearest_world = exact_nearest[0] @ tf[:3, :3].T + tf[:3, 3]
            object_target_world = target_nearest[0] @ OBJ_POSE[:3, :3].T + OBJ_POSE[:3, 3]
            normal = np.asarray(exact_contact[6])
        else:
            expected=proxy_hand_point=exact_nearest_world=object_target_world=None
            exact_proxy_distance=target_dist=np.array([np.nan]);target_face=-1;normal=np.zeros(3)
        # A one-point point-to-triangle query is exact up to floating point for
        # this mesh; unlike the 2.20mm scalar it asks directly about the point
        # produced by the convex-hull/box proximity solver.
        rows.append({
            "finger": finger,
            "segment": segment,
            "link": link,
            "vertex_count": int(len(mesh.vertices)),
            "face_count": int(len(mesh.faces)),
            "sample_count_each_direction": 1024,
            "hand_to_object_sampled_min_distance_m": float(hdist[best_h]),
            "hand_to_object_sample_point_world_m": hs_world[best_h].tolist(),
            "hand_to_object_nearest_object_point_world_m": h_to_o[best_h].tolist(),
            "hand_to_object_object_normal_world": (OBJ_POSE[:3, :3] @ hnormal_obj).tolist(),
            "object_to_hand_sampled_min_distance_m": float(odist[best_o]),
            "object_to_hand_sample_point_world_m": os_world[best_o].tolist(),
            "object_to_hand_nearest_hand_point_world_m": o_to_h[best_o].tolist(),
            "closest_pair_normal_dot_abs": float(abs(np.dot(OBJ_POSE[:3, :3] @ hnormal_obj, hnormal_hand))),
            "expected_contact_point_world_m": None if expected is None else expected.tolist(),
            "expected_contact_object_triangle_distance_m": None if expected is None else float(target_dist[0]),
            "expected_contact_nearest_object_triangle_world_m": None if expected is None else object_target_world.tolist(),
            "proxy_closest_hand_point_world_m": None if proxy_hand_point is None else proxy_hand_point.tolist(),
            "proxy_point_to_exact_hand_triangle_distance_m": None if expected is None else float(exact_proxy_distance[0]),
            "proxy_point_nearest_hand_triangle_world_m": None if expected is None else exact_nearest_world.tolist(),
            "object_normal_world": normal.tolist(),
            "normal_agreement_abs_dot": None if expected is None else float(abs(np.dot(normal, OBJ_POSE[:3, :3] @ OBJECT.face_normals[int(target_face[0])]))),
        })
OUT = RUN / "mesh_contact_audit_exact.json"
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps({
    "candidate": str(CONTACT_SEED),
    "object_mesh": str(ROOT / "models/box.obj"),
    "object_mesh_faces": int(len(OBJECT.faces)),
    "sampling_seed": SEED,
    "method": "per-link bidirectional 1024-point surface sampling with scipy cKDTree, plus exact one-point-to-triangle checks of the actual Coal convex-hull contact pair",
    "disclaimer": "Sampled point-to-point minima are upper bounds on continuous surface minima and include sampling discretization; this is a cross-check, not exact triangle-triangle distance or signed penetration certificate.",
    "links": rows,
}, indent=2, allow_nan=False) + "\n")
print(json.dumps({"output": str(OUT), "object_faces": len(OBJECT.faces),
                  "distances": {f"{r['link']}:H->O": r["hand_to_object_sampled_min_distance_m"] for r in rows if r["segment"] == 4}}, indent=2))
