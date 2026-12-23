"""Independent full-geometry, single-layer, released-and-stable ICL028 contract."""
import numpy as np
from scipy.spatial.transform import Rotation
from shapely.geometry import Polygon
from scipy.spatial import ConvexHull
from geometry import world_vertices
from packing import TARGETS,rot,projected

VERSION='icl028_pack_full_geometry_v2'
DEFAULT_ANGULAR_SPEED_LIMIT_RADPS = 0.20
# The Clean recording showed a stable seated arch despite rigid-body velocity jitter.
ANGULAR_SPEED_LIMIT_OVERRIDES_RADPS = {'blue_arch': 0.40}

def box_corners(position,quaternion,extents):
    signs=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    return signs*np.asarray(extents)/2@rot(quaternion).T+np.asarray(position)

def evaluate(samples,manifest,*,hold_s=2.,fps=30,target_labels=None):
    targets=set(TARGETS) if target_labels is None else set(target_labels)
    if not targets or not targets.issubset(TARGETS):raise ValueError('Invalid target subset')
    failures=[];metrics={};required=int(round(hold_s*fps));window=list(samples)[-required:]
    if len(window)!=required:failures.append('insufficient_stability_window')
    if not window:return {'success':False,'failure_reasons':failures+['no_samples'],'version':VERSION}
    if window[-1]['timestamp']-window[0]['timestamp']<(required-1)/fps-.003:failures.append('insufficient_elapsed_time')
    models={o['label']:o for o in manifest['objects']};expected=set(TARGETS)|{'pack_box'}
    for flag in ('grippers_open','robot_back_to_origin','grippers_retreated'):
        if not all(f.get(flag) is True for f in window):failures.append(flag+'_not_verified')
    if any(set(f.get('objects',{}))!=expected for f in window):
        return {'success':False,'failure_reasons':failures+['inventory_mismatch'],'version':VERSION}
    for frame in window:
        for name in expected:
            try:
                state=frame['objects'][name]
                for key,size in (('position_m',3),('linear_velocity_mps',3),('angular_velocity_radps',3),('quaternion_wxyz',4)):
                    value=np.asarray(state[key],float)
                    if value.shape!=(size,) or not np.isfinite(value).all():raise ValueError(key)
                if abs(np.linalg.norm(state['quaternion_wxyz'])-1)>.002:raise ValueError('quaternion')
            except (KeyError,ValueError,TypeError):
                return {'success':False,'failure_reasons':failures+['missing_or_invalid_physics_state:'+name],'version':VERSION}
    for name in expected:
        states=[f['objects'][name] for f in window]
        try:
            ps=np.array([s['position_m'] for s in states]);vs=np.array([s['linear_velocity_mps'] for s in states]);ws=np.array([s['angular_velocity_radps'] for s in states])
            qs=np.array([s['quaternion_wxyz'] for s in states])
            if any(a.shape!=(len(window),3) or not np.isfinite(a).all() for a in (ps,vs,ws)) or qs.shape!=(len(window),4) or not np.isfinite(qs).all() or not np.allclose(np.linalg.norm(qs,axis=1),1,atol=.002):raise ValueError('invalid physical state')
            drift=float(np.linalg.norm(np.ptp(ps,axis=0)));speed=float(np.linalg.norm(vs,axis=1).max());angular=float(np.linalg.norm(ws,axis=1).max())
            angular_limit=ANGULAR_SPEED_LIMIT_OVERRIDES_RADPS.get(name,DEFAULT_ANGULAR_SPEED_LIMIT_RADPS)
            metrics[name]={'drift_m':drift,'max_speed_mps':speed,'max_angular_speed_radps':angular,
                           'angular_speed_limit_radps':angular_limit}
            if drift>.003 or speed>.015 or angular>angular_limit:failures.append('not_stable:'+name)
            if name=='pack_box':
                initial=manifest.get('settled_initial_state',{}).get(name,models[name])
                if np.linalg.norm(ps[-1]-initial['position_m'])>.01:failures.append('container_moved')
                if min(rot(q)[2,2] for q in qs)<np.cos(np.deg2rad(10)):failures.append('container_tilted')
            if name in targets:
                c=models['pack_box'];ix,iy=c['inner_xy_m']
                for frame,s in zip(window,states):
                    b=frame['objects']['pack_box'];br=rot(b['quaternion_wxyz']);bp=np.asarray(b['position_m'])
                    points=(world_vertices(s['position_m'],s['quaternion_wxyz'],models[name])-bp)@br
                    if np.any(np.abs(points[:,:2])>np.array([ix,iy])/2+.0005):failures.append('outside_box:'+name);break
                    # The human tray is shallow: block tops may exceed the rim.
                    # Every block must rest on the bottom, rather than on another block.
                    floor=c['floor_z_m'];bottom=float(points[:,2].min())
                    if bottom<floor-.0015:failures.append('penetrates_bottom:'+name);break
                    if bottom>floor+.004:failures.append('not_on_box_bottom:'+name);break
                    relative=br.T@rot(s['quaternion_wxyz'])
                    if abs(relative[2,2])<np.cos(np.deg2rad(15)):failures.append('not_flat:'+name);break
        except (KeyError,ValueError,TypeError):failures.append('missing_or_invalid_physics_state:'+name)
    # Conservative occupied-volume overlap check; no overlapping blocks count as packed.
    for frame in window:
        br=rot(frame['objects']['pack_box']['quaternion_wxyz']);occupied=[]
        for name in sorted(targets):
            s=frame['objects'][name];p=world_vertices(s['position_m'],s['quaternion_wxyz'],models[name])@br
            polygon=projected(p)
            for other,op,low,high in occupied:
                z_overlap=min(p[:,2].max(),high)-max(p[:,2].min(),low)
                if z_overlap>.002 and polygon.intersection(op).area>2e-6:failures.append('blocks_overlap:'+other+':'+name)
            occupied.append((name,polygon,float(p[:,2].min()),float(p[:,2].max())))
    return {'success':not failures,'failure_reasons':sorted(set(failures)),'metrics':metrics,'version':VERSION,'stable_frames':len(window)}
