"""Local implementation of the documented shared uint16 millimetre encoding.

The upstream lerobot_storage.py is unreadable to this account. This small adapter
does not claim to be a copy of that file. The shared SynchronizedParquet writer
is otherwise retained and its import is redirected to this module locally.
"""
import numpy as np
DEPTH_DTYPE='uint16_le'
DEPTH_SCALE_M=.001

def encode_depth_uint16_mm(depth):
    a=np.asarray(depth)
    if a.ndim==3 and a.shape[-1]==1:a=a[...,0]
    if a.ndim!=2:raise ValueError('Depth must be HxW')
    valid=np.isfinite(a)&(a>0)&(a<=65.535)
    out=np.zeros(a.shape,dtype='<u2')
    out[valid]=np.maximum(1,np.rint(a[valid]*1000)).astype('<u2')
    return out
