"""Finite tabletop collision geometry in the native planner's base frame."""
import copy
import numpy as np


def tabletop_layout(layout, common):
    """Use the common tabletop; preserve supported objects' height above it."""
    result=copy.deepcopy(layout)
    # The head/wrist/front cameras are configured independently of this legacy prop.
    result.get('Geometry', {}).pop('camera_stand', None)
    # User's current instruction: table dimensions and position follow each X5 source.
    return result


def planner_table(layout, base_pose):
    table=layout['Table'];w,x,y,z=np.asarray(base_pose[3:],float)/np.linalg.norm(base_pose[3:])
    rotation=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                       [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                       [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    pos=rotation.T@(np.asarray(table['default_pos'])-np.asarray(base_pose[:3]))
    tw,tx,ty,tz=table.get('default_ori',[1,0,0,0])
    # Inverse base rotation multiplied by table rotation (both wxyz).
    aw,ax,ay,az=w,-x,-y,-z
    quat=[aw*tw-ax*tx-ay*ty-az*tz,aw*tx+ax*tw+ay*tz-az*ty,
          aw*ty-ax*tz+ay*tw+az*tx,aw*tz+ax*ty-ay*tx+az*tw]
    return {'cuboid':{'table':{'dims':list(table['scale']),'pose':pos.tolist()+[float(value) for value in quat]}}}


def validate_token_support(layout, bounds):
    """Reject any rigid token whose bounding box no longer fits the tabletop."""
    table=layout['Table'];center=np.asarray(table['default_pos']);half=np.asarray(table['scale'])/2
    for label,(low,high) in bounds.items():
        if np.any(np.asarray(low)[:2] < center[:2]-half[:2]) or np.any(np.asarray(high)[:2] > center[:2]+half[:2]):
            raise ValueError(f'Token {label} would overhang the ICL001 tabletop')
