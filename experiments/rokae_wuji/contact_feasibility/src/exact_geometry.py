"""Exact convex/primitive union distance objective with closest-point derivatives.

This replaces an overinflated sphere-only refinement, not collision checking.
Every link retains its source convex hull AND Stage3.5 primitive union.
Broad-phase AABB bounds only skip pairs whose exact distance cannot activate.
"""
from pathlib import Path
import itertools
import numpy as np,torch
from scipy.spatial.transform import Rotation
from geometry import HandGeometry,distance,pose_matrix,matrix_pose

def unpack(x):
    q=Rotation.from_rotvec(x[3:6]).as_quat();return np.r_[x[:3],q[[3,0,1,2]]],x[6:]
def pack(palm,q):return np.r_[palm[:3],Rotation.from_quat(np.asarray(palm)[[4,5,6,3]]).as_rotvec(),q]
def skew(v):
    z=v[0]*0
    return torch.stack([z,-v[2],v[1],v[2],z,-v[0],-v[1],v[0],z]).reshape(3,3)
def rotvec(v):
    # matrix_exp remains differentiable at exactly zero, unlike naive sin(theta)/theta.
    return torch.matrix_exp(skew(v))

class ExactObjective:
    def __init__(self,hand,obj,obj_pose,target=.00035,active_fingers=None):
        self.hand=hand;self.obj=obj;self.ot=pose_matrix(obj_pose);self.target=target
        self.active_fingers=set(range(1,6)) if active_fingers is None else set(active_fingers)
        self.links=hand.links;self.li={n:i for i,n in enumerate(self.links)}
        self.gs={k:v+[(hand.source_geoms[k],np.eye(4))] for k,v in hand.geoms.items()}
        self.vertices={}
        import trimesh
        for link,gs in self.gs.items():
            m=hand.source_meshes[link];vs=[m.convex_hull.vertices]
            # Bounding volumes enclose both representations. Primitive hulls
            # are read from the generated baseline contact mesh.
            mesh=trimesh.load(hand.model_dir / hand.data['geometry'][self.li[link]]['contact_mesh'],force='mesh')
            vs.append(mesh.vertices);self.vertices[link]=np.vstack(vs)
        self.pairs=[(a,b) for a,b in itertools.combinations(self.links,2) if frozenset([a,b]) not in hand.excluded]
        self.history=[];self.last=None;self.force_oracle=None
    def tf_torch(self,x):
        root=torch.eye(4,dtype=x.dtype);root=root.clone();root[:3,:3]=rotvec(x[3:6]);root[:3,3]=x[:3]
        ts={self.hand.data['palm']:root}
        for j in self.hand.joints:
            r=torch.eye(4,dtype=x.dtype);r=r.clone();r[:3,:3]=rotvec(torch.tensor(j['axis'],dtype=x.dtype)*x[6+self.hand.names.index(j['name'])])
            ts[j['child']]=ts[j['parent']]@torch.tensor(j['origin_matrix'],dtype=x.dtype)@r
        return ts
    def queries(self,x,self_check=True):
        palm,q=unpack(x);ts=self.hand.fk(palm,q);queries=[];contacts=[]
        for link in self.links:
            vals=[distance(self.obj,self.ot,g,ts[link]@l) for g,l in self.gs[link]]
            d,p1,p2,n=min(vals,key=lambda v:v[0]);queries.append(('object',None,link,d,p1,p2,n))
            if link.endswith('link4') and int(link.split('finger')[1].split('_')[0]) in self.active_fingers:
                d,p1,p2,n=distance(self.obj,self.ot,self.hand.source_geoms[link],ts[link]);contacts.append(('contact',None,link,d,p1,p2,n))
        if self_check:
            bounds={}
            for link in self.links:
                p=self.vertices[link]@ts[link][:3,:3].T+ts[link][:3,3];bounds[link]=(p.min(0),p.max(0))
            for a,b in self.pairs:
                lo1,hi1=bounds[a];lo2,hi2=bounds[b]
                lower=np.maximum(0,np.maximum(lo1-hi2,lo2-hi1));lb=np.linalg.norm(lower)
                if lb>.0015:continue
                vals=[distance(ga,ts[a]@la,gb,ts[b]@lb) for ga,la in self.gs[a] for gb,lb in self.gs[b]]
                d,p1,p2,n=min(vals,key=lambda v:v[0]);queries.append(('self',a,b,d,p1,p2,n))
        return ts,queries,contacts
    def __call__(self,x):
        ts,queries,contacts=self.queries(x)
        xt=torch.tensor(x,dtype=torch.float64,requires_grad=True);tt=self.tf_torch(xt)
        def diff(row):
            typ,a,b,d,p1,p2,n=row
            local2=ts[b][:3,:3].T@(p2-ts[b][:3,3]);v2=tt[b][:3,:3]@torch.tensor(local2)+tt[b][:3,3]
            delta=v2-torch.tensor(p2)
            if a:
                local1=ts[a][:3,:3].T@(p1-ts[a][:3,3]);v1=tt[a][:3,:3]@torch.tensor(local1)+tt[a][:3,3];delta-=v1-torch.tensor(p1)
            return torch.tensor(d)+torch.tensor(n)@delta
        cd=torch.stack([diff(c) for c in contacts]);contact=((cd-self.target)/.01).square().sum()
        collision=xt.sum()*0;self_loss=xt.sum()*0;palm_loss=xt.sum()*0
        for r in queries:
            d=diff(r)
            if r[0]=='self':self_loss+=torch.clamp((.0006-d)/.01,min=0).square()*20
            else:
                if r[2].endswith('link4') and int(r[2].split('finger')[1].split('_')[0]) in self.active_fingers:
                    continue
                collision+=torch.clamp((.0003-d)/.01,min=0).square()*30
                if r[2]==self.hand.data['palm']:palm_loss+=torch.clamp((.003-d)/.01,min=0).square()*30
        loss=contact+collision+self_loss+palm_loss
        force_value=0.
        if self.force_oracle is not None:
            force_value,force_grad=self.force_oracle(x,ts,contacts)
        loss.backward();grad=xt.grad.numpy()
        if self.force_oracle is not None:
            grad+=force_grad;loss=loss+force_value
        row={'evaluation':len(self.history),'loss':float(loss),'contact':float(contact),'penetration':float(collision),'self':float(self_loss),'palm':float(palm_loss),'force':force_value,
            'contact_distances_m':[float(r[3]) for r in contacts],'min_object_m':min(r[3] for r in queries if r[0]=='object'),
            'min_active_self_m':min([r[3] for r in queries if r[0]=='self']+[1.]),'gradient_max_abs':float(np.abs(grad).max())}
        if not np.isfinite(loss.item()) or not np.isfinite(grad).all():raise FloatingPointError(row)
        self.history.append(row);self.last=(x.copy(),row)
        return float(loss),grad
