#!/usr/bin/env python3
"""Directional finite-difference check of the local autograd contact objective."""
import json
from pathlib import Path
import numpy as np
from exact_geometry import ExactObjective,pack
from geometry import HandGeometry,object_shape
from output_paths import ROOT, RUN, CONTACT_SEED
c=json.loads(CONTACT_SEED.read_text());m=json.loads((ROOT/"models/box.json").read_text())
h=HandGeometry(ROOT/"models/right")
o=object_shape(m); x=pack(np.asarray(c["palm_pose_wxyz"]),np.asarray(c.get("hand_q_rad",c.get("hand_grasp_q"))))
obj=ExactObjective(h,o,m["object_pose_wxyz"],target=.00005,active_fingers=[1,2])
value,grad=obj(x); ids=[0,1,2,3,5,6,7,10,14,18,22,24]; rows=[]
for i in ids:
 eps=1e-6;xp=x.copy();xm=x.copy();xp[i]+=eps;xm[i]-=eps
 fp=obj(xp)[0];fm=obj(xm)[0];fd=(fp-fm)/(2*eps);ad=float(grad[i]);
 rows.append({"index":i,"autograd":ad,"central_difference":float(fd),"absolute_error":float(abs(ad-fd)),"relative_error":float(abs(ad-fd)/max(1.,abs(ad),abs(fd)))})
out={"candidate":"inputs/contact_seed.json","active_fingers":[1,2],"step":1e-6,"objective":float(value),"components":obj.history[-1],"checks":rows,
"note":"Contact-distance derivatives use the local closest-point normal linearization in ExactObjective; this test checks that local surrogate's autograd, not global nonsmooth mesh distance differentiability."}
(RUN / "ik_gradient_check.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")
print(json.dumps({"max_abs_error":max(r["absolute_error"] for r in rows),"max_relative_error":max(r["relative_error"] for r in rows),"checks":rows},indent=2))
