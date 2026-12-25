"""Conservative link3/link5 mesh-hull check for the measured right-arm path."""
import json,itertools,warnings
warnings.filterwarnings("ignore",message="Unrecognized options detected")
from pathlib import Path
from . import RESOURCE_ROOT
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import linprog

def check_path(kine, path, padding=.002):
    shapes=json.loads((RESOURCE_ROOT/'shutter_self_mesh_hulls.json').read_text())
    allowed={frozenset(v) for v in json.loads((RESOURCE_ROOT/'self_mesh_allowed_pairs.json').read_text())}
    shapes={name:{k:np.asarray(v,float) for k,v in data.items()} for name,data in shapes.items()}
    for index,q in enumerate(path):
        transform=np.asarray(kine.base,float).copy(); poses={}
        for i,(origin,axis,angle) in enumerate(zip(kine.origins,kine.axes,q[:6])):
            rotation=np.eye(4);rotation[:3,:3]=Rotation.from_rotvec(np.asarray(axis)*angle).as_matrix()
            transform=transform@origin@rotation
            poses['link'+str(i+1)]=transform.copy()
        boxes={};planes={}
        for name,data in shapes.items():
            pose=poses[name];r=pose[:3,:3];t=pose[:3,3]
            center=t+r@((data['lo']+data['hi'])/2);half=(data['hi']-data['lo'])/2
            boxes[name]=(center,r,half);a=data['planes'][:,:3]@r.T
            planes[name]=(a,-data['planes'][:,3]+a@t)
        for i,j in itertools.combinations(range(1,7),2):
            if j-i<2 or frozenset(('link'+str(i),'link'+str(j))) in allowed:continue
            na='link'+str(i);nb='link'+str(j);ca,ra,ha=boxes[na];cb,rb,hb=boxes[nb]
            axes=np.concatenate([ra.T,rb.T,np.cross(ra.T[:,None,:],rb.T[None,:,:]).reshape(-1,3)])
            lengths=np.linalg.norm(axes,axis=1);axes=axes[lengths>1e-8]/lengths[lengths>1e-8,None]
            gap=float(np.max(np.abs(axes@(cb-ca))-np.abs(axes@ra)@ha-np.abs(axes@rb)@hb))
            if gap>=padding:continue
            aa,ab=planes[na];ba,bb=planes[nb]
            fit=linprog(np.zeros(3),A_ub=np.vstack((aa,ba)),b_ub=np.r_[ab+padding,bb],bounds=[(None,None)]*3,method='highs',options={'threads':1})
            if fit.status!=2:
                return dict(passed=False,index=index,points=len(path),pair=[na,nb],padding_m=padding,solver_status=int(fit.status))
    return dict(passed=True,points=len(path),scope='all nonadjacent link1..6 convex mesh pairs',padding_m=padding)
