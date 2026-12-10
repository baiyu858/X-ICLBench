#!/usr/bin/env python3
"""Two opposing face contact IK with automatically optimized surface coordinates."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from exact_geometry import ExactObjective,pack,unpack
from geometry import HandGeometry,object_shape

from output_paths import ROOT, RUN, CONTACT_SEED
c=json.loads(CONTACT_SEED.read_text());meta=json.loads((ROOT/"models/box.json").read_text())
H=HandGeometry(ROOT/"models/right"); obj=object_shape(meta)
palm=np.asarray(c["palm_pose_wxyz"],float);q=np.asarray(c.get("hand_q_rad",c.get("hand_grasp_q")),float);x0=pack(palm,q)
exact=ExactObjective(H,obj,meta["object_pose_wxyz"])
_,_,cs=exact.queries(x0,self_check=False)
active=[1,2]; anchors=[]; initial_uv=[]; faces=[]
import trimesh
for f in active:
 link=f"right_finger{f}_link4"; row=next(r for r in cs if r[2]==link); tf=H.fk(palm,q)[link]
 local=(row[5]-tf[:3,3])@tf[:3,:3]
 nearest,_,_=trimesh.proximity.closest_point_naive(H.source_meshes[link],local[None]);anchors.append(nearest[0])
 faces.append(1 if f==1 else -1)
 # The surface coordinates start in a programmatically clamped interior patch.
 initial_uv.append(np.clip([row[4][1],row[4][2]],[-.017,-.022],[.017,.022]))
initial_uv=np.asarray(initial_uv)
# x: palm xyz, rotation vector, q20, per-contact (y,z) surface coordinates.
v0=np.r_[x0,initial_uv.ravel()]
lb=np.r_[x0[:3]-.035,x0[3:6]-.25,H.limits[:,0],np.tile([-.017,-.022],2)]
ub=np.r_[x0[:3]+.035,x0[3:6]+.25,H.limits[:,1],np.tile([.017,.022],2)]

def evaluate(v):
 p,q=unpack(v[:26]); ts=H.fk(p,q); points=[]
 for i,f in enumerate(active):
  link=f"right_finger{f}_link4"; local=anchors[i]; tf=ts[link]
  points.append(local@tf[:3,:3].T+tf[:3,3])
 return p,q,np.asarray(points)

def residual(v):
 p,q,pts=evaluate(v); uv=v[26:].reshape(2,2)
 target=np.column_stack([np.asarray(faces)*.0225,uv])
 # Contact residual dominates; low-weight priors keep the local solve near seed.
 contact=((pts-target)*1000).reshape(-1)
 pose_prior=np.r_[(palm[:3]-p[:3])/.025,Rotation.from_quat(palm[[4,5,6,3]]*1).as_rotvec()*0]
 # Rotation prior uses the difference between seed and current rotation matrices.
 R0=Rotation.from_quat(palm[[4,5,6,3]]);R=Rotation.from_rotvec(v[3:6]);rot=(R0.inv()*R).as_rotvec()/.25
 q_prior=(q-np.asarray(c.get("hand_q_rad",c.get("hand_grasp_q"))))/.7
 uv_prior=(uv-initial_uv).reshape(-1)/.04
 return np.r_[contact,pose_prior,rot,q_prior,uv_prior]

res=least_squares(residual,v0,bounds=(lb,ub),method="trf",jac="2-point",max_nfev=45,ftol=1e-10,xtol=1e-10,gtol=1e-8,verbose=0)
p,q,pts=evaluate(res.x);uv=res.x[26:].reshape(2,2)
ts=H.fk(p,q);contact_rows=[]
boxmesh=trimesh.load(ROOT/"models/box.obj",force="mesh")
for i,f in enumerate(active):
 link=f"right_finger{f}_link4";tf=ts[link]; local=anchors[i];wp=local@tf[:3,:3].T+tf[:3,3]
 target=np.r_[faces[i]*.0225,uv[i]]
 contact_rows.append({"finger":f,"link":link,"anchor_local_mesh_point_m":local.tolist(),"anchor_world_m":wp.tolist(),"target_face_point_object_m":target.tolist(),"anchor_to_target_m":float(np.linalg.norm(wp-target)),"surface_uv_m":uv[i].tolist()})
geom=H.evaluate(p,q,obj,np.asarray(meta["object_pose_wxyz"]))
out={"optimizer":{"success":bool(res.success),"status":int(res.status),"message":res.message,"nfev":int(res.nfev),"cost":float(res.cost),"optimality":float(res.optimality)},
 "variables":{"palm_pose_wxyz":p.tolist(),"hand_q_rad":q.tolist(),"joint_names":H.names,"contact_face_sign_x":faces,"contact_surface_coordinates_yz_m":uv.tolist()},
 "contacts":contact_rows,"geometry_proxy":geom,"geometry_note":"Source-mesh contact anchors are explicitly targeted; collision proxy results remain separate and conservative.",
 "threshold_contact_m":.0001,"all_anchor_residuals_pass":bool(max(x["anchor_to_target_m"] for x in contact_rows)<=.0001),
 "physical_execution_authorized":False}
outpath=RUN / "slide_contact_ik.json";outpath.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
np.savez_compressed(RUN / "slide_contact_ik.npz",palm_pose_wxyz=p,hand_q_rad=q,contact_points_world=pts,surface_uv_m=uv)
print(json.dumps({"output":str(outpath),"success":res.success,"nfev":res.nfev,"contact_errors_m":[x["anchor_to_target_m"] for x in contact_rows],"min_object_gap_m":geom["minimum_object_gap_m"],"min_self_gap_m":geom["minimum_self_gap_m"]},indent=2))
