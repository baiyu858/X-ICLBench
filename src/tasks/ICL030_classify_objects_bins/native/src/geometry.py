"""Measured-pose transforms of asset support vertices, with box fallback."""
import numpy as np
from scipy.spatial.transform import Rotation

def world_vertices(position,quaternion,model):
    vertices=model.get('support_vertices_m')
    if vertices is None:
        signs=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
        local=signs*np.asarray(model['extents_m'])/2
    else:local=np.asarray(vertices,dtype=float)
    return local@Rotation.from_quat(np.roll(quaternion,-1)).as_matrix().T+np.asarray(position)
