#!/usr/bin/env python3
"""High-rate surface sample check for link/box overlap in slide-IK result."""
import json
from pathlib import Path
import numpy as np,trimesh
from geometry import HandGeometry
from output_paths import ROOT, RUN, CONTACT_SEED
d=json.loads((RUN / "slide_contact_ik.json").read_text());s=d["variables"]
H=HandGeometry(ROOT/"models/right");ts=H.fk(np.asarray(s["palm_pose_wxyz"]),np.asarray(s["hand_q_rad"]))
meta=json.loads((ROOT/"models/box.json").read_text());mesh=trimesh.load(ROOT/"models/box.obj",force="mesh")
half=np.asarray(meta["dimensions_m"])/2; rows=[]
for link,m in H.source_meshes.items():
 pts,_=trimesh.sample.sample_surface(m,8192,seed=np.random.default_rng(sum(map(ord,link))))
 tf=ts[link];w=pts@tf[:3,:3].T+tf[:3,3]
 inside=np.all(np.abs(w)<=half+1e-9,axis=1)
 # Box is convex and axis aligned; signed outside distance is exact for each
 # sampled point. Interior samples establish volumetric hand/box overlap.
 delta=np.maximum(np.abs(w)-half,0);dist=np.linalg.norm(delta,axis=1)
 rows.append({"link":link,"samples":len(w),"samples_inside_box":int(inside.sum()),"inside_fraction":float(inside.mean()),"minimum_sampled_point_to_box_surface_m":float(dist.min()),"closest_sample_world_m":w[int(np.argmin(dist))].tolist()})
out={"candidate":str(RUN / "slide_contact_ik.json"),"box_half_extents_m":half.tolist(),"samples_per_link":8192,"links":rows,
 "interpretation":"Any sampled hand surface points inside the box indicate overlap; zero sampled points does not prove no triangle crossing. Link4 contact points are intentionally on the surface.","unintended_inside_samples":sum(r["samples_inside_box"] for r in rows if not r["link"].endswith("link4"))}
(RUN / "slide_object_mesh_overlap.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
print(json.dumps({"unintended_inside_samples":out["unintended_inside_samples"],"overlapping_links":[(r["link"],r["samples_inside_box"]) for r in rows if r["samples_inside_box"]]},indent=2))
