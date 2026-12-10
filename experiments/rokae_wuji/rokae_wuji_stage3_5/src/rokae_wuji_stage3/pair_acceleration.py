"""Process-local equivalent pair enumeration, no installed source edits.

Installed Python loops inspect N(N-1)/2 scalar tensors. Select the exact same
finite upper-triangle entries with NumPy. Padding and CUDA check kernels remain
unchanged. Validated against original on a small deterministic symmetric mask.
"""
def enable():
 import numpy as np,torch
 from curobo._src.robot.types.self_collision_params import SelfCollisionKinematicsCfg as C
 original=C.create_from_sphere_pair_distances
 def fast(dist,padding):
  n=padding.shape[0]
  if padding.ndim!=1 or tuple(dist.shape)!=(n,n):raise ValueError('pair enumeration shape')
  d=dist.detach().cpu().numpy();i,j=np.nonzero(np.triu(d != -np.inf,k=1));pairs=np.stack((i,j),1).astype(np.int16)
  return C(num_spheres=n,sphere_padding=padding,collision_pairs=torch.from_numpy(pairs).contiguous().to(dist.device))
 test=torch.tensor([[-torch.inf,.2,-torch.inf,.5],[.2,-torch.inf,.3,-torch.inf],[-torch.inf,.3,-torch.inf,.1],[.5,-torch.inf,.1,-torch.inf]])
 pad=torch.zeros(4);a=original(test,pad);b=fast(test,pad)
 assert torch.equal(a.collision_pairs,b.collision_pairs) and torch.equal(a.sphere_padding,b.sphere_padding)
 C.create_from_sphere_pair_distances=staticmethod(fast)
