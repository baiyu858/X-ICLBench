#!/usr/bin/env python3
"""Sampled source-triangle self-clearance cross-check for 20-DoF poses."""
import hashlib, itertools, json, sys
from pathlib import Path
import numpy as np, trimesh
from scipy.spatial import cKDTree
from geometry import HandGeometry
from exact_geometry import pose_matrix

from output_paths import ROOT, RUN, CONTACT_SEED
inputs=[Path(p) for p in sys.argv[1:]]
if not inputs: raise SystemExit("provide candidate JSON files")
H=HandGeometry(ROOT/"models/right")
OUT=RUN / "mesh_self_audit";OUT.mkdir(parents=True,exist_ok=False)
rows=[]
for file in inputs:
 d=json.loads(file.read_text()); state=d.get("variables",d); palm=np.asarray(state["palm_pose_wxyz"]);q=np.asarray(state.get("hand_q_rad",state.get("hand_grasp_q")))
 ts=H.fk(palm,q); samples={}
 for link,m in H.source_meshes.items():
  pts,_=trimesh.sample.sample_surface(m,768,seed=np.random.default_rng(int.from_bytes(hashlib.sha256(link.encode()).digest()[:4], "little")))
  tf=ts[link];samples[link]=pts@tf[:3,:3].T+tf[:3,3]
 pairs=[]
 excluded={frozenset((j["parent"],j["child"])) for j in H.joints}
 for a,b in itertools.combinations(H.links,2):
  if frozenset((a,b)) in excluded:continue
  ta=cKDTree(samples[a]);tb=cKDTree(samples[b]);da,ib=tb.query(samples[a]);db,ia=ta.query(samples[b]);
  if min(float(da.min()),float(db.min()))<.012:
   iax=int(np.argmin(da));ibx=int(np.argmin(db));best=iax if da[iax]<=db[ibx] else None
   pairs.append({"links":[a,b],"sampled_surface_min_distance_m":min(float(da.min()),float(db.min())),
       "closest_sample_a_world_m":samples[a][iax].tolist(),"nearest_sample_b_world_m":samples[b][ib[iax]].tolist(),
       "closest_sample_b_world_m":samples[b][ibx].tolist(),"nearest_sample_a_world_m":samples[a][ia[ibx]].tolist(),
       "note":"positive sampled distance cannot prove absence of a missed triangle intersection; refine near pairs before physical use"})
 row={"candidate":str(file.resolve()),"sample_count_per_link":768,"pair_count_below_12mm":len(pairs),"closest_pairs":sorted(pairs,key=lambda r:r["sampled_surface_min_distance_m"])}
 rows.append(row)
(OUT/"results.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
print(json.dumps([{"candidate":r["candidate"],"pair_count_below_12mm":r["pair_count_below_12mm"],"closest":r["closest_pairs"][:8]} for r in rows],indent=2))
