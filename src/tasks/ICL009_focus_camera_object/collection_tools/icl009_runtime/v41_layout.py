"""Repack the same metric assets around sampled measured full-arm motion."""
import hashlib,json
from pathlib import Path
from . import RESOURCE_ROOT
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

def robot_boxes(data,configs,positions):
    centers=[];rotations=[];halves=[]
    for config,q in zip(configs,positions):
        base=np.eye(4);base[:3,:3]=Rotation.from_quat(np.roll(config['default_root_rot'],-1)).as_matrix();base[:3,3]=config['default_root_pos']
        values=dict(zip(['joint'+str(i) for i in range(1,9)],q));frames={'base_link':base};pending=list(data['joints'])
        while pending:
            ready=[j for j in pending if j['parent'] in frames]
            if not ready:raise ValueError('Unresolved robot geometry')
            for j in ready:
                motion=np.eye(4);axis=np.asarray(j['axis'])
                if j['kind']=='revolute':motion[:3,:3]=Rotation.from_rotvec(axis*values[j['name']]).as_matrix()
                elif j['kind']=='prismatic':motion[:3,3]=axis*values[j['name']]
                frames[j['child']]=frames[j['parent']]@np.asarray(j['origin'])@motion;pending.remove(j)
        for name,(low,high) in data['bounds'].items():
            lo=np.asarray(low);hi=np.asarray(high);f=frames[name]
            centers.append(f[:3,3]+f[:3,:3]@((lo+hi)/2));rotations.append(f[:3,:3]);halves.append((hi-lo)/2)
    return np.asarray(centers),np.asarray(rotations),np.asarray(halves)

def repack(plan,envelope_path, *, initial_boxes=None):
    path=Path(envelope_path);env=np.load(path);low=env['low'];high=env['high']
    if initial_boxes is not None:
        c,r,h=initial_boxes;e=np.einsum('nij,nj->ni',np.abs(r),h)
        low=np.r_[low,c-e-.01];high=np.r_[high,c+e+.01]
    placement=plan['placement'];bounds=np.asarray(placement['table_bounds_xy']);z=placement['tabletop_z'];step=.005
    xs=np.arange(bounds[0],bounds[2]+step/2,step);ys=np.arange(bounds[1],bounds[3]+step/2,step)
    xx,yy=np.meshgrid(xs,ys);grid=np.c_[xx.ravel(),yy.ravel()]
    candidates=[]
    for item in plan['distractors']:
        radius=item['footprint_radius_m'];height=item['size_m'][2]
        mask=(low[:,2]<z+height+.002)&(high[:,2]>z-.002)
        rectangles=list(zip(low[mask,:2]-.005,high[mask,:2]+.005))
        rectangles += [(np.asarray(b[:2])-.04,np.asarray(b[2:])+.04) for b in placement['protected_regions']]
        occupied=np.zeros((len(ys),len(xs)),bool)
        for lo,hi in rectangles:
            a=np.maximum(0,np.floor((lo-bounds[:2])/step).astype(int));b=np.minimum([len(xs)-1,len(ys)-1],np.ceil((hi-bounds[:2])/step).astype(int))
            if np.all(a<=b):occupied[a[1]:b[1]+1,a[0]:b[0]+1]=True
        distance=distance_transform_edt(~occupied,sampling=step).ravel()
        boundary=np.min(np.c_[grid-bounds[:2],bounds[2:]-grid],axis=1)
        available=grid[(distance>=radius+step*np.sqrt(2))&(boundary>=radius+.04)]
        if not len(available):raise ValueError('No metric placement around full-arm envelope: '+item['asset']['id'])
        candidates.append(available)
    rng=np.random.default_rng(plan['seed']+41000);chosen=None
    for restart in range(200):
        points=[]
        for item,available in zip(plan['distractors'],candidates):
            good=np.ones(len(available),bool)
            for j,point in enumerate(points):
                good&=np.linalg.norm(available-point,axis=1)>item['footprint_radius_m']+plan['distractors'][j]['footprint_radius_m']+.04
            options=available[good]
            if not len(options):break
            points.append(options[int(rng.integers(len(options)))])
        if len(points)==len(candidates):chosen=points;break
    if chosen is None:raise ValueError('Same ten metric assets cannot be packed; no asset/size/count fallback')
    for item,point in zip(plan['distractors'],chosen):item['position_xyz_m']=[*point.tolist(),z]
    plan['motion_avoidance']=dict(policy='icl009_v41_reference_full_arm_height_aware_repack',envelope_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),sampled_motion_reference=True,continuous_motion_proven=False,actual_runtime_guard_required=True,same_selected_asset_ids=[x['asset']['id'] for x in plan['distractors']],grid_step_m=step,reference_geometry_padding_m=.01,restart=restart,live_initial_geometry_included=initial_boxes is not None)
    plan['plan_sha256']=hashlib.sha256(json.dumps({k:v for k,v in plan.items() if k!='plan_sha256'},sort_keys=True).encode()).hexdigest()
    return plan

def sample_with_motion(seed,**kwargs):
    from core.common.hard_scene import sample_hard_scene
    plan=sample_hard_scene(seed,**kwargs)
    return repack(plan,RESOURCE_ROOT/'motion_avoidance.npz')
