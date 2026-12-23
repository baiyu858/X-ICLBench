"""Task object visibility and clearance policy; robot/camera state stays shared."""
import copy,json
from functools import lru_cache
from pathlib import Path
import numpy as np
from icl062_grasp import world_bbox

POLICY_VERSION='central_objects_v1'
# Whole footprints, in world metres. Keep front corners clear of both grippers.
CENTRAL_XY=(-.285,-.25,.285,.45)
FRONT_SAFE_X=(-.125,.125)
FRONT_Y=-.09
MIN_GAP=.018

@lru_cache(maxsize=None)
def vertices(category,index):
    if category=='bowl':
        return [[x,y,z] for x in (-.075,.075) for y in (-.075,.075) for z in (-.030,.030)]
    from shared_runtime.asset_paths import official_object_paths
    asset=official_object_paths(Path('/data0/ouziyi/workspace/RoboDojo'),category,index)
    return json.loads(asset['metadata'].read_text())['geometry']['aligned_bbox']['vertices']

def all_objects(layout):
    from icl062_shared_clutter import virtual_objects
    return {**{obj['label']:obj for group in layout.get('Rigid',{}).values() for obj in group},**virtual_objects(layout)}

def object_bounds(obj):
    points=obj['_bbox_vertices'] if '_bbox_vertices' in obj else vertices(obj['category'],obj['category_idx'])
    return world_bbox(points,obj.get('scale',[1]*3),
                      obj['default_pos'],obj['default_ori'])

def set_position(obj,xy,top=None):
    obj['default_pos'][:2]=[round(float(x),6) for x in xy]
    if top is not None:
        low,_=world_bbox(vertices(obj['category'],obj['category_idx']),obj.get('scale',[1]*3),[0,0,0],obj['default_ori'])
        obj['default_pos'][2]=round(float(top-low[2]+.002),6)
    for axis,key in enumerate(('xlim','ylim','zlim')):
        obj[key]=[obj['default_pos'][axis]]*2

def _validate_layout(layout,common,*,check_gap=True):
    objects=all_objects(layout);boxes={label:object_bounds(obj) for label,obj in objects.items()}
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
            'minimum_pair_footprint_gap_m':min(gaps,default=None),'head_frustum_checked':True,
            'occlusion_check':'central-footprint exclusion plus rendered pilot visual review; not a per-pixel visibility guarantee',
            'object_bounds':{k:[a.tolist(),b.tolist()] for k,(a,b) in boxes.items()}}

def effective_layout(source,common):
    from icl062_scene import tabletop_layout
    layout=tabletop_layout(source,common)
    # ICL010 appearance is spawned once after native reset, outside task object loading.
    layout['Geometry']={}
    layout['icl062_layout']={**source.get('icl062_layout',{}),'coordinate_frame':'world','policy':POLICY_VERSION}
    return layout


def validate_layout(layout,common,*,check_gap=True,check_provenance=True):
    correspondence=layout.get('icl062_layout',{}).get('source_correspondence')
    if correspondence in ('nas_hard_exact_v1','nas_hard_bounded_xy_yaw_v1'):
        from icl062_hard_replay import verify
        evidence=verify(layout) if check_provenance else {'passed':True}
        for label,obj in all_objects(layout).items():
            low,high=object_bounds(obj);table=common['table']
            if np.any(low[:2]<np.asarray(table['center_m'])[:2]-np.asarray(table['size_m'])[:2]/2) or np.any(high[:2]>np.asarray(table['center_m'])[:2]+np.asarray(table['size_m'])[:2]/2):
                raise ValueError(label+': outside canonical table')
        return dict(evidence,policy=correspondence,table_support_checked=True)
    randomized=correspondence=='x5_clean_bounded_random_xy_v7'
    # Verify the frozen input before simulation, not the natural settled poses.
    if randomized and check_provenance:
        from icl062_random_layout_v7 import verify_variant
        verify_variant(layout)
    accepted_source=correspondence in ('x5_clean_exact','x5_clean_near_success_adjusted') or randomized
    if not accepted_source:return _validate_layout(layout,common,check_gap=check_gap)
    objects=all_objects(layout);table=common['table']
    lo=np.asarray(table['center_m'])[:2]-np.asarray(table['size_m'])[:2]/2
    hi=np.asarray(table['center_m'])[:2]+np.asarray(table['size_m'])[:2]/2
    for label,obj in objects.items():
        low,high=object_bounds(obj)
        if np.any(low[:2]<lo) or np.any(high[:2]>hi):raise ValueError(label+': outside common tabletop')
    try:legacy=_validate_layout(layout,common,check_gap=check_gap)
    except ValueError as exc:legacy={'passed':False,'warning':str(exc)}
    adjusted=correspondence=='x5_clean_near_success_adjusted'
    return {'passed':True,'policy':correspondence if randomized or adjusted else 'x5_clean_exact_no_reposition',
            'table_support_checked':True,'legacy_composition_check':legacy,
            'original_x5_exact':not (adjusted or randomized),
            'reason':'User-approved XY-only random adjustment within 20mm of each original bowl position' if randomized else
                     'User-approved XY adjustment toward a nearby successful X5 layout' if adjusted else
                     'User explicitly requested complete reuse of the X5 clean layouts'}
