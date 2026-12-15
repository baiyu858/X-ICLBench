"""World-coordinate bowl-side policy requested by the user."""
import numpy as np

def choose_arm_and_rim(center,arms):
    center=np.asarray(center,dtype=float)
    if center.shape!=(3,) or not np.isfinite(center).all():raise ValueError('Invalid bowl center')
    side=min(('left','right'),key=lambda name:np.linalg.norm(center-np.asarray(arms[name]['base_pos'],float)))
    radial=np.array([-1. if side=='left' else 1.,0.,0.])
    return side,radial
