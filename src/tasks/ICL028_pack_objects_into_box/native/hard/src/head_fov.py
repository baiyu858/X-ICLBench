"""Fixed native head camera projection; optical forward is USD camera -Z."""
import numpy as np
from scipy.spatial.transform import Rotation
from shared_runtime.camera_profile import OFFICIAL_CAMERA_POSITION,OFFICIAL_CAMERA_QUATERNION,OFFICIAL_RESOLUTION,OFFICIAL_FOCAL_LENGTH,OFFICIAL_HORIZONTAL_APERTURE,OFFICIAL_VERTICAL_APERTURE

def pixels(points):
 rotation=Rotation.from_quat(np.roll(OFFICIAL_CAMERA_QUATERNION,-1)).as_matrix();p=(np.asarray(points)-np.asarray(OFFICIAL_CAMERA_POSITION))@rotation;depth=-p[:,2]
 w,h=OFFICIAL_RESOLUTION;fx=w*OFFICIAL_FOCAL_LENGTH/OFFICIAL_HORIZONTAL_APERTURE;fy=h*OFFICIAL_FOCAL_LENGTH/OFFICIAL_VERTICAL_APERTURE
 return np.column_stack([w/2+fx*p[:,0]/depth,h/2-fy*p[:,1]/depth]),depth

def visible(points,margin=12):
 uv,d=pixels(points);w,h=OFFICIAL_RESOLUTION
 return bool(np.isfinite(uv).all() and (d>0).all() and (uv[:,0]>=margin).all() and (uv[:,0]<=w-margin).all() and (uv[:,1]>=margin).all() and (uv[:,1]<=h-margin).all())
