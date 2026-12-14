"""Task object visibility and clearance policy; robot/camera state stays shared."""
import copy,json,os
from functools import lru_cache
from pathlib import Path
import numpy as np
from icl005_grasp import world_bbox

POLICY_VERSION='central_objects_and_clutter_v2'
# Whole footprints, in world metres. Keep front corners clear of both grippers.
CENTRAL_XY=(-.285,-.25,.285,.45)
FRONT_SAFE_X=(-.125,.125)
FRONT_Y=-.09
MIN_GAP=.018

@lru_cache(maxsize=None)
def vertices(category,index):
    from shared_runtime.asset_paths import official_object_paths
    asset=official_object_paths(Path(os.environ['ROBODOJO_ROOT']).expanduser(),category,index)
    return json.loads(asset['metadata'].read_text())['geometry']['aligned_bbox']['vertices']

def all_objects(layout):
    return {obj['label']:obj for group in layout.get('Rigid',{}).values() for obj in group}

@lru_cache(maxsize=8192)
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
        low,_=world_bbox(vertices(obj['category'],obj['category_idx']),obj.get('scale',[1]*3),[0,0,0],obj['default_ori'])
        obj['default_pos'][2]=round(float(top-low[2]+.002),6)
    for axis,key in enumerate(('xlim','ylim','zlim')):
        obj[key]=[obj['default_pos'][axis]]*2

def validate_layout(layout,common,*,check_gap=True):
    objects=all_objects(layout)
    table=layout['Table'];lo=np.asarray(table['default_pos'])[:2]-np.asarray(table['scale'])[:2]/2;hi=np.asarray(table['default_pos'])[:2]+np.asarray(table['scale'])[:2]/2
    boxes={label:object_bounds(obj) for label,obj in objects.items()}
    for label,(a,b) in boxes.items():
        if not np.isfinite(np.r_[a,b]).all() or np.any(a[:2]<lo-.002) or np.any(b[:2]>hi+.002):raise ValueError('Source object outside its tabletop: '+label)
    return {'passed':True,'policy':'source_authored_tabletop_and_objects_v1','source_layout_preserved':True,'object_bounds':{k:[a.tolist(),b.tolist()] for k,(a,b) in boxes.items()}}


def effective_layout(source,common):
    from icl005_scene import tabletop_layout
    layout=tabletop_layout(source,common)
    if source.get('icl005_layout',{}).get('coordinate_frame')!='world':
        if common['robot']['single_arm']=='left':
            for obj in all_objects(layout).values():obj['default_pos'][0]*=-1
        # Legacy reference: pull the formerly obscured grapes inside the task region.
        for obj in all_objects(layout).values():
            if obj['category']=='ego2sim_fruit_grapes':set_position(obj,[.18 if common['robot']['single_arm']=='left' else -.18,.025])
            elif obj['label'].startswith('distractor_'):
                low,high=object_bounds(obj);x=obj['default_pos'][0]
                x+=max(0.,CENTRAL_XY[0]+.006-low[0])-max(0.,high[0]-CENTRAL_XY[2]+.006)
                set_position(obj,[x,max(obj['default_pos'][1],.10)])
    layout.setdefault('Geometry',{}).pop('camera_stand',None)
    layout['icl005_layout']={**source.get('icl005_layout',{}),'coordinate_frame':'world','policy':POLICY_VERSION}
    return layout
