"""Task object visibility and clearance policy; robot/camera state stays shared."""
import copy,json
from functools import lru_cache
from pathlib import Path
import numpy as np
from icl001_grasp import world_bbox

POLICY_VERSION='central_objects_v1'
# Whole footprints, in world metres. Keep front corners clear of both grippers.
CENTRAL_XY=(-.285,-.25,.285,.45)
FRONT_SAFE_X=(-.125,.125)
FRONT_Y=-.09
MIN_GAP=.018

@lru_cache(maxsize=None)
def vertices(category,index):
    from shared_runtime.asset_paths import official_object_paths
    asset=official_object_paths(Path('/autodl-fs/data/ouziyi/workspace/RoboDojo'),category,index)
    return json.loads(asset['metadata'].read_text())['geometry']['aligned_bbox']['vertices']

def all_objects(layout):
    return {obj['label']:obj for group in layout.get('Rigid',{}).values() for obj in group}

@lru_cache(maxsize=4096)
def relative_bounds(category,index,scale,quat,custom):
    points=np.asarray(custom).reshape(-1,3) if custom else vertices(category,index)
    return world_bbox(points,scale,[0,0,0],quat)

def object_bounds(obj):
    custom=tuple(np.asarray(obj.get('_bbox_vertices',[])).ravel())
    low,high=relative_bounds(obj['category'],obj['category_idx'],tuple(obj.get('scale',[1]*3)),tuple(obj['default_ori']),custom)
    pos=np.asarray(obj['default_pos'])
    return low+pos,high+pos

def set_position(obj,xy,top=None):
    obj['default_pos'][:2]=[round(float(x),6) for x in xy]
    if top is not None:
        low,_=world_bbox(obj.get('_bbox_vertices') or vertices(obj['category'],obj['category_idx']),obj.get('scale',[1]*3),[0,0,0],obj['default_ori'])
        obj['default_pos'][2]=round(float(top-low[2]+.002),6)
    for axis,key in enumerate(('xlim','ylim','zlim')):
        obj[key]=[obj['default_pos'][axis]]*2

def validate_layout(layout,common,*,check_gap=True):
    if layout.get('icl001_layout',{}).get('strict_reference'):
        from icl001_exact_reference import validate_strict
        return validate_strict(layout,common,check_gap)
    objects=all_objects(layout)
    if layout.get('icl001_layout',{}).get('shared_clutter'):
        from icl001_shared_clutter import virtual_objects
        objects.update(virtual_objects(layout))
    boxes={label:object_bounds(obj) for label,obj in objects.items()}
    table=common['table'];lo=np.asarray(table['center_m'])[:2]-np.asarray(table['size_m'])[:2]/2
    hi=np.asarray(table['center_m'])[:2]+np.asarray(table['size_m'])[:2]/2
    gaps=[]
    for label,(low,high) in boxes.items():
        if np.any(low[:2]<lo) or np.any(high[:2]>hi):raise ValueError(f'{label}: outside common tabletop')
        if low[0]<CENTRAL_XY[0] or low[1]<CENTRAL_XY[1] or high[0]>CENTRAL_XY[2] or high[1]>CENTRAL_XY[3]:
            raise ValueError(f'{label}: full footprint outside central object region')
        if low[1]<FRONT_Y and (low[0]<FRONT_SAFE_X[0] or high[0]>FRONT_SAFE_X[1]):
            raise ValueError(f'{label}: footprint enters lateral foreground gripper zone')
        # Check the complete 3D box against the actual head camera's image border.
        from scipy.spatial.transform import Rotation
        head=common['cameras']['head'];rotation=Rotation.from_quat(np.asarray(head['quat_wxyz'])[[1,2,3,0]]).as_matrix()
        corners=np.array([[x,y,z] for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])])
        camera=(corners-np.asarray(head['pos']))@rotation
        depth=-camera[:,2]
        if np.any(depth<=head['clipping_range_m'][0]):raise ValueError(f'{label}: behind head camera')
        u=.5+camera[:,0]/depth*head['focal_length_mm']/head['horizontal_aperture_mm']
        v=.5-camera[:,1]/depth*head['focal_length_mm']/head['vertical_aperture_mm']
        if min(u.min(),v.min())<.035 or max(u.max(),v.max())>.965:raise ValueError(f'{label}: clipped head-camera footprint')
    for i,label in enumerate(boxes):
        for other in list(boxes)[i+1:]:
            a,b=boxes[label];c,d=boxes[other]
            gap=float(np.linalg.norm(np.maximum(np.maximum(a[:2]-d[:2],c[:2]-b[:2]),0)))
            gaps.append(gap)
            if check_gap and gap<MIN_GAP:raise ValueError(f'{label}/{other}: only {gap:.4f}m footprint clearance')
    return {'policy':POLICY_VERSION,'passed':True,'central_xy_m':list(CENTRAL_XY),
            'foreground_lateral_exclusion':{'y_below_m':FRONT_Y,'permitted_x_m':list(FRONT_SAFE_X)},
            'minimum_pair_footprint_gap_m':min(gaps,default=1.),'head_frustum_checked':True,
            'occlusion_check':'central-footprint exclusion plus rendered pilot visual review; not a per-pixel visibility guarantee',
            'object_bounds':{k:[a.tolist(),b.tolist()] for k,(a,b) in boxes.items()}}

def effective_layout(source,common):
    from icl001_scene import tabletop_layout
    layout=tabletop_layout(source,common)
    if source.get('icl001_layout',{}).get('coordinate_frame')!='world':
        if common['robot']['single_arm']=='left':
            for obj in all_objects(layout).values():obj['default_pos'][0]*=-1
        # Legacy reference: pull the formerly obscured grapes inside the task region.
        for obj in all_objects(layout).values():
            if obj['category']=='ego2sim_fruit_grapes':set_position(obj,[.14 if common['robot']['single_arm']=='left' else -.14,.015])
            elif obj['label'].startswith('distractor_'):
                low,high=object_bounds(obj);x=obj['default_pos'][0]
                x+=max(0.,CENTRAL_XY[0]+.006-low[0])-max(0.,high[0]-CENTRAL_XY[2]+.006)
                set_position(obj,[x,max(obj['default_pos'][1],.10)])
    layout['Geometry']={}
    layout['icl001_layout']={**source.get('icl001_layout',{}),'coordinate_frame':'world','policy':POLICY_VERSION}
    if source.get('icl001_layout',{}).get('strict_reference'):
        from icl001_exact_reference import verify_input
        verify_input(layout)
    return layout
