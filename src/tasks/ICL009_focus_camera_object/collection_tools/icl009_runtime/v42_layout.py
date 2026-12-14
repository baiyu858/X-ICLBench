"""Repack the same metric assets around sampled measured full-arm motion."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt, binary_erosion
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


def _raster(rectangles,bounds,shape,step):
    ny,nx=shape;lo,hi=rectangles
    a=np.maximum(0,np.floor((lo-bounds[:2])/step).astype(int));b=np.minimum([nx-1,ny-1],np.ceil((hi-bounds[:2])/step).astype(int));good=np.all(a<=b,axis=1);a=a[good];b=b[good]
    diff=np.zeros((ny+1,nx+1),np.int32)
    for y,x,value in [(a[:,1],a[:,0],1),(b[:,1]+1,a[:,0],-1),(a[:,1],b[:,0]+1,-1),(b[:,1]+1,b[:,0]+1,1)]:np.add.at(diff,(y,x),value)
    return diff.cumsum(0).cumsum(1)[:ny,:nx]>0

def build_options(placement,envelope_path,initial_boxes,assets):
    from scipy.ndimage import minimum_filter
    env=np.load(envelope_path);low=env['low'];high=env['high']
    if initial_boxes is not None:
        c,r,h=[np.asarray(v) for v in initial_boxes];e=np.einsum('nij,nj->ni',abs(r),h);low=np.r_[low,c-e-.01];high=np.r_[high,c+e+.01]
    bounds=np.asarray(placement['table_bounds_xy']);z=placement['tabletop_z'];step=.005;xs=np.arange(bounds[0],bounds[2]+step/2,step);ys=np.arange(bounds[1],bounds[3]+step/2,step);xx,yy=np.meshgrid(xs,ys);grid=np.c_[xx.ravel(),yy.ravel()]
    camera_R=Rotation.from_quat([.2164396139,0.,0.,.9762960071]).as_matrix();camera_position=np.array([0.,-.34,1.515]);protected=np.asarray(placement['protected_regions']);result=[]
    from PIL import Image,ImageDraw
    from scipy.spatial import ConvexHull
    robot_image=Image.new('L',(640,480),0);draw=ImageDraw.Draw(robot_image)
    robot_screen=[]
    if initial_boxes is not None:
        signs=np.array([[a,b,c] for a in [-1,1] for b in [-1,1] for c in [-1,1]])
        for center,rot,half in zip(*[np.asarray(v) for v in initial_boxes]):
            corners=center+(signs*half)@rot.T;local=(corners-camera_position)@camera_R;depth=-local[:,2]
            if np.any(depth<=0):continue
            u=320+(640*16/20.955)*local[:,0]/depth;v=240-(480*16/15.71625)*local[:,1]/depth
            box=np.array([max(0,u.min()-2),max(0,v.min()-2),min(640,u.max()+2),min(480,v.max()+2)])
            if np.all(box[2:]>box[:2]):
                uv=np.c_[u,v];hull=ConvexHull(uv);draw.polygon([tuple(p) for p in uv[hull.vertices]],fill=1)

    from scipy.ndimage import binary_dilation
    robot_mask=binary_dilation(np.asarray(robot_image)>0,iterations=2);integral=np.pad(robot_mask.astype(np.int32),((1,0),(1,0))).cumsum(0).cumsum(1)
    for asset in assets:
        size=np.asarray(asset['size_m']);mask=(low[:,2]<z+size[2]+.002)&(high[:,2]>z-.002)
        lo=np.r_[low[mask,:2]-.005,protected[:,:2]-.04];hi=np.r_[high[mask,:2]+.005,protected[:,2:]+.04];occupied=_raster((lo,hi),bounds,(len(ys),len(xs)),step);choices=[]
        offsets=np.array([[a*size[0]/2,b*size[1]/2,c*size[2]] for a in [-1,1] for b in [-1,1] for c in [0,1]])
        for yaw in [0.,90.]:
            rotated=offsets@Rotation.from_euler('z',yaw,degrees=True).as_matrix().T;half=np.max(abs(rotated[:,:2]),axis=0);cells=np.ceil(half/step).astype(int)+1
            free=minimum_filter((~occupied).astype(np.uint8),size=(2*cells[1]+1,2*cells[0]+1),mode='constant',cval=0).ravel()>0
            free&=np.all((grid-bounds[:2]>=half+.04)&(bounds[2:]-grid>=half+.04),axis=1)
            points=grid[free]
            if not len(points):continue
            world=np.c_[points,np.full(len(points),z)][:,None,:]+rotated[None,:,:];local=(world-camera_position)@camera_R;depth=-local[:,:,2];u=320+(640*16/20.955)*local[:,:,0]/depth;v=240-(480*16/15.71625)*local[:,:,1]/depth
            visible=np.all((depth>0)&(u>=8)&(u<=632)&(v>=8)&(v<=472),axis=1);boxes=np.c_[u.min(1),v.min(1),u.max(1),v.max(1)];area=(boxes[:,2]-boxes[:,0])*(boxes[:,3]-boxes[:,1]);visible&=(area>=800)&((boxes[:,2:]-boxes[:,:2]).min(axis=1)>=12)
            bb=np.c_[np.floor(boxes[:,:2]),np.ceil(boxes[:,2:])].astype(int);bb[:,[0,2]]=np.clip(bb[:,[0,2]],0,640);bb[:,[1,3]]=np.clip(bb[:,[1,3]],0,480)
            occluded=integral[bb[:,3],bb[:,2]]-integral[bb[:,1],bb[:,2]]-integral[bb[:,3],bb[:,0]]+integral[bb[:,1],bb[:,0]]
            visible&=occluded<=.05*area
            points=points[visible];boxes=boxes[visible];area=area[visible]
            if len(points):choices.append(np.c_[points,np.full(len(points),yaw),np.tile(half,(len(points),1)),boxes,area])
        if choices:
            combined=np.concatenate(choices);rng=np.random.default_rng(int(hashlib.sha256(asset['id'].encode()).hexdigest()[:8],16))
            if len(combined)>1800:combined=combined[rng.choice(len(combined),1800,replace=False)]
            result.append((asset,combined))
    return result

def _select_layout_primary(options,count,seed,restarts=12):
    rng=np.random.default_rng(seed+184000);best=None;best_score=-float('inf');gap_min=.04+.005*np.sqrt(2)
    for restart in range(restarts):
        chosen=[];used=set();bins=set();total=0.
        for index in range(count):
            candidates=[]
            for asset,all_points in options:
                if asset['id'] in used:continue
                good=np.ones(len(all_points),bool);overlap=np.zeros(len(all_points))
                for _,other in chosen:
                    gap=np.maximum(abs(all_points[:,:2]-other[:2])-all_points[:,3:5]-other[3:5],0);good&=np.linalg.norm(gap,axis=1)>=gap_min
                    intersection=np.maximum(np.minimum(all_points[:,7:9],other[7:9])-np.maximum(all_points[:,5:7],other[5:7]),0).prod(1);overlap+=intersection
                    good&=intersection<=.35*np.minimum(all_points[:,9],other[9])
                good&=overlap<=.45*all_points[:,9]
                ids=np.flatnonzero(good)
                if not len(ids):continue
                p=all_points[ids];centers=(p[:,5:7]+p[:,7:9])/2;cells=np.c_[np.minimum(3,(centers[:,0]/160).astype(int)),np.minimum(2,(centers[:,1]/160).astype(int))]
                new_bin=np.array([(int(x),int(y)) not in bins for x,y in cells]);efficiency=(p[:,9]-overlap[ids])/(.015+p[:,3]*p[:,4]*4)**.45
                score=efficiency*(1+.45*new_bin)*rng.uniform(.88,1.12,len(ids));top=np.argpartition(score,-min(4,len(score)))[-min(4,len(score)):];j=top[rng.integers(len(top))] if restart else top[np.argmax(score[top])];candidates.append((float(score[j]),asset,p[j]))
            if not candidates:break
            candidates.sort(key=lambda x:-x[0]);pool=candidates[:min(5,len(candidates))];winner=pool[0] if restart==0 else pool[int(rng.integers(len(pool)))];_,asset,point=winner;chosen.append((asset,point));used.add(asset['id']);center=(point[5:7]+point[7:9])/2;bins.add((min(3,int(center[0]/160)),min(2,int(center[1]/160))));total+=point[9]
        if len(chosen)==count:
            score=total+2000*len(bins)
            if score>best_score:best=(chosen,total,len(bins),restart);best_score=score
    if best is None:raise ValueError(f'HARD_LAYOUT_INFEASIBLE: no {count}-item joint selection fits exact metric geometry; bounded {restarts} searches')
    return best

def _select_layout_density(options,count,seed,restarts=12):
    rng=np.random.default_rng(seed+184000);best=None;best_score=-float('inf');gap_min=.04+.005*np.sqrt(2)
    for restart in range(restarts):
        chosen=[];used=set();bins=set();total=0.
        for index in range(count):
            candidates=[]
            for asset,all_points in options:
                if asset['id'] in used:continue
                good=np.ones(len(all_points),bool);overlap=np.zeros(len(all_points))
                for _,other in chosen:
                    gap=np.maximum(abs(all_points[:,:2]-other[:2])-all_points[:,3:5]-other[3:5],0);good&=np.linalg.norm(gap,axis=1)>=gap_min
                    intersection=np.maximum(np.minimum(all_points[:,7:9],other[7:9])-np.maximum(all_points[:,5:7],other[5:7]),0).prod(1);overlap+=intersection
                    good&=intersection<=.35*np.minimum(all_points[:,9],other[9])
                good&=overlap<=.45*all_points[:,9]
                ids=np.flatnonzero(good)
                if not len(ids):continue
                p=all_points[ids];centers=(p[:,5:7]+p[:,7:9])/2;cells=np.c_[np.minimum(3,(centers[:,0]/160).astype(int)),np.minimum(2,(centers[:,1]/160).astype(int))]
                new_bin=np.array([(int(x),int(y)) not in bins for x,y in cells]);efficiency=np.minimum(np.maximum(p[:,9]-overlap[ids],0),12000)/(.0015+p[:,3]*p[:,4]*4)
                score=efficiency*(1+.45*new_bin)*rng.uniform(.88,1.12,len(ids));top=np.argpartition(score,-min(4,len(score)))[-min(4,len(score)):];j=top[rng.integers(len(top))] if restart else top[np.argmax(score[top])];candidates.append((float(score[j]),asset,p[j]))
            if not candidates:break
            candidates.sort(key=lambda x:-x[0]);pool=candidates[:min(5,len(candidates))];winner=pool[0] if restart==0 else pool[int(rng.integers(len(pool)))];_,asset,point=winner;chosen.append((asset,point));used.add(asset['id']);center=(point[5:7]+point[7:9])/2;bins.add((min(3,int(center[0]/160)),min(2,int(center[1]/160))));total+=point[9]
        if len(chosen)==count:
            score=total+2000*len(bins)
            if score>best_score:best=(chosen,total,len(bins),restart);best_score=score
    if best is None:raise ValueError(f'HARD_LAYOUT_INFEASIBLE: no {count}-item joint selection fits exact metric geometry; bounded {restarts} searches')
    return best

def select_layout(options,count,seed,restarts=12):
    try:return _select_layout_primary(options,count,seed,restarts)
    except ValueError as error:
        if 'HARD_LAYOUT_INFEASIBLE' not in str(error):raise
    chosen,total,bins,restart=_select_layout_density(options,count,seed,restarts)
    return chosen,total,bins,restart+restarts

def repack(plan,envelope_path,*,initial_boxes=None,catalog_path=None,eligible_ids=None):
    import time
    started=time.monotonic()
    if catalog_path is None or eligible_ids is None:raise ValueError('Joint planner requires full split-qualified catalog pool')
    from core.common.distractor_assets import load_distractor_catalog
    catalog=load_distractor_catalog(catalog_path);assets=[x for x in catalog['assets'] if x['id'] in set(eligible_ids)];count=len(plan['distractors']);original=[x['asset']['id'] for x in plan['distractors']]
    options=build_options(plan['placement'],envelope_path,initial_boxes,assets);chosen,total,bins,restart=select_layout(options,count,plan['seed']);z=plan['placement']['tabletop_z']
    plan['distractors']=[dict(asset=asset,scale=1.,size_m=asset['size_m'],position_xyz_m=[float(p[0]),float(p[1]),z],yaw_deg=float(p[2]),footprint_radius_m=float(np.linalg.norm(asset['size_m'][:2])/2)) for asset,p in chosen]
    plan['motion_avoidance']=dict(policy='v188_joint_metric_selection_robot_visibility_screen_spread',envelope_sha256=hashlib.sha256(Path(envelope_path).read_bytes()).hexdigest(),sampled_motion_reference=True,continuous_motion_proven=False,actual_runtime_guard_required=True,grid_step_m=.005,reference_geometry_padding_m=.01,live_initial_geometry_included=initial_boxes is not None,restart=restart,full_eligible_ids=list(eligible_ids),geometrically_placeable_ids=[x[0]['id'] for x in options],original_draft_ids=original,selection_before_scene_application=True,metric_scale_unchanged=True,screen_bbox_area_estimate_pixels=total,screen_grid_estimate=bins,actual_semantic_render_required=True,planner_seconds=time.monotonic()-started)
    plan['plan_sha256']=hashlib.sha256(json.dumps({k:v for k,v in plan.items() if k!='plan_sha256'},sort_keys=True).encode()).hexdigest();return plan
