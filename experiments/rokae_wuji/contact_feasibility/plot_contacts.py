#!/usr/bin/env python3
"""Render mesh-contact distances for archived and IK candidates."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from output_paths import ROOT, RUN, CONTACT_SEED
paths=[CONTACT_SEED]+[RUN/f"contact_ik/{n}.json" for n in ("A_thumb","A_index","A_middle","B_thumb_index","C_thumb_index_middle","D_all_five")]
fig=plt.figure(figsize=(12,8)); ax=fig.add_subplot(111,projection="3d")
lims=np.array([[-.0225,.0225],[-.0225,.0225],[-.0275,.0275]])
colors=plt.cm.tab10(np.linspace(0,1,len(paths)))
for x in (lims[0,0],lims[0,1]):
 for y in (lims[1,0],lims[1,1]):
  ax.plot([x,x],[y,y],lims[2],color="black",linewidth=.8)
for x in lims[0]:
 for z in lims[2]: ax.plot([x,x],lims[1],[z,z],color="black",linewidth=.8)
for y in lims[1]:
 for z in lims[2]: ax.plot(lims[0],[y,y],[z,z],color="black",linewidth=.8)
for i,p in enumerate(paths):
 if not p.exists():continue
 d=json.loads(p.read_text());
 if not d.get("contacts"): continue
 pts=np.asarray([c["object_point_world_m"] for c in d["contacts"]]);
 ax.scatter(pts[:,0],pts[:,1],pts[:,2],s=35,label=p.stem,color=colors[i])
 for c,pt in zip(d["contacts"],pts):ax.text(*pt,str(c["finger"]),fontsize=7)
ax.set(xlabel="x (m)",ylabel="y (m)",zlabel="z (m)",title="Wuji link4 contact points on box surfaces")
ax.legend(loc="upper left",fontsize=7); ax.set_box_aspect((1,1,1))
out=RUN / "contact_points.png";fig.tight_layout();fig.savefig(out,dpi=180)
print(out)
