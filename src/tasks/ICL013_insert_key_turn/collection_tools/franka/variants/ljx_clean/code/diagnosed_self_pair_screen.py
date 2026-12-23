"""Planning-only screens for explicitly diagnosed nonadjacent self contacts."""
import numpy as np
from interarm_geometry import _distal_collision_boxes,obb_separating_gap

def screen(control,side,path,pairs,minimum_gap=.003):
 allowed={frozenset(pair) for pair in [('panda_link1','panda_link5'),('panda_link1','panda_hand'),('panda_link5','panda_link7')]}
 assert pairs and all(len(pair)==2 and frozenset(pair) in allowed for pair in pairs)
 assert .001<=minimum_gap<=.003
 assert path['status']=='Success'
 if not hasattr(control,'interarm_geometry_model'):
  from interarm_geometry import sweep
  sweep(control,side,path)
 model=control.interarm_geometry_model
 links=list(dict.fromkeys(link for pair in pairs for link in pair));boxes=_distal_collision_boxes(control,side,links)
 points=np.asarray(path['position']);dense=[points[0]]
 for start,end in zip(points[:-1],points[1:]):
  count=max(1,int(np.ceil(np.max(np.abs(end-start))/.02)))
  dense.extend(start+(end-start)*fraction for fraction in np.linspace(0.,1.,count+1)[1:])
 minimum=1.;closest=None;at=None
 for offset in range(0,len(dense),128):
  _,_,transforms=model.fk(side,np.asarray(dense[offset:offset+128]))
  for left,right in pairs:
   for a in [box for box in boxes if box['link']==left]:
    ta=transforms[left];ca=np.einsum('nij,j->ni',ta[:,:3,:3],a['center'])+ta[:,:3,3]
    for b in [box for box in boxes if box['link']==right]:
     tb=transforms[right];cb=np.einsum('nij,j->ni',tb[:,:3,:3],b['center'])+tb[:,:3,3]
     inverse=np.swapaxes(tb[:,:3,:3],1,2)
     relative_center=np.einsum('nij,nj->ni',inverse,ca-cb);relative_rotation=inverse@ta[:,:3,:3]
     gaps=obb_separating_gap(relative_center,relative_rotation,a['half_sizes'],np.zeros(3),np.eye(3),b['half_sizes'])
     index=int(gaps.argmin())
     if float(gaps[index])<minimum:minimum,closest,at=float(gaps[index]),[left,right],offset+index
 return dict(passed=minimum>=minimum_gap,minimum_self_collider_box_axis_gap_m=minimum,required_gap_m=minimum_gap,closest_link_pair=closest,minimum_index=at,samples=len(dense),scope='Explicit diagnosed nonadjacent actual collider OBB pairs; candidate screening only, actual physical contacts remain authoritative')
