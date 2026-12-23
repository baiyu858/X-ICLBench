"""Measured physical grasp helpers and a smooth supported release orientation."""
import numpy as np
from scipy.spatial.transform import Rotation
from icl002_gripalign_v1 import external_grasp, retime


def contact_rotation(start, finish, distance, length, lead_m=.04):
    """Keep clearance initially; rotate the held cup to equilibrium before release.

    The hole centre still follows the original Cartesian curve. Rotation is about
    that feature, not the cup centre or a rigid-body pose write. Quintic progress
    has zero endpoint velocity/acceleration and follows the shortest SO(3) arc.
    """
    if not np.isfinite([distance,length,lead_m]).all() or length<=0:
        raise ValueError('Invalid contact arc')
    lead=min(max(0.,float(lead_m)),.5*float(length))
    u=float(np.clip((distance-lead)/(length-lead),0.,1.))
    blend=10*u**3-15*u**4+6*u**5
    initial=Rotation.from_matrix(start)
    delta=(Rotation.from_matrix(finish)*initial.inv()).as_rotvec()
    return (Rotation.from_rotvec(delta*blend)*initial).as_matrix()
