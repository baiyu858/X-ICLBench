"""Interleave shared visual clutter with targets; retain local grasp/box clearances."""
import hashlib,json,math
from pathlib import Path
from scipy.spatial.transform import Rotation
import numpy as np
from geometry import world_vertices
VERSION='icl028_between_clutter'
NEAR_M=.20

def hull(points):
 pts=sorted(set(map(tuple,np.asarray(points).tolist())))
 def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
 parts=[]
 for seq in [pts,pts[::-1]]:
  out=[]
  for p in seq:
   while len(out)>=2 and cross(out[-2],out[-1],p)<=0:out.pop()
   out.append(p)
  parts.append(out[:-1])
 return np.asarray(parts[0]+parts[1],float)

def inside(points,polygon,padding=.005):
 points=np.asarray(points);a=polygon;b=np.roll(a,-1,axis=0);edges=b-a
 rel=points[:,None,:]-a[None,:,:]
 signed=(edges[None,:,0]*rel[:,:,1]-edges[None,:,1]*rel[:,:,0])/np.linalg.norm(edges,axis=1)[None,:]
 return (signed>=-padding).all(axis=1)

def placement_for_manifest(manifest):
 root=Path(__file__).resolve().parents[3];envelope=json.loads((root/'configs/gripper_open_envelope.json').read_text());finger=np.asarray(envelope['vertices_m'][0]);tcp=np.array([.151,0,-.000244]);spec={o['label']:o for o in json.loads((root/'configs/task_spec.json').read_text())['objects']};grasp_keepouts=[]
 regions=[[-.70,-.60,.70,-.36],[-.70,-.60,-.38,-.20],[.38,-.60,.70,-.20]];targets=[];allpoints=[]
 for item in manifest['objects']:
  v=world_vertices(item['position_m'],item['quaternion_wxyz'],item);lo,hi=v[:,:2].min(0),v[:,:2].max(0)
  pad=.016 if item['label']=='pack_box' else .012
  regions.append([*(lo-pad),*(hi+pad)])
  allpoints.extend([[lo[0],lo[1]],[lo[0],hi[1]],[hi[0],lo[1]],[hi[0],hi[1]]])
  if item['label']!='pack_box':
   targets.append(item['position_m'][:2])
   ext=np.asarray(item['extents_m']);offset=0. if ext[1]<=ext[0] else 90.
   parts=[]
   for pitch in [60.,75.]:
    rr=(Rotation.from_euler('z',offset,degrees=True)*Rotation.from_euler('y',pitch,degrees=True)).as_matrix();parts.append((finger-tcp)@rr.T)
   points=np.vstack(parts)+np.asarray(spec[item['label']].get('grasp_local_m',[0,0,0]))
   local_lo,local_hi=points[:,:2].min(0),points[:,:2].max(0);rotation=Rotation.from_quat(np.roll(item['quaternion_wxyz'],-1)).as_matrix();center=np.asarray(item['position_m'])+rotation@np.r_[(local_lo+local_hi)/2,0]
   grasp_keepouts.append({'center_world_xy':center[:2].tolist(),'rotation_xy':rotation[:2,:2].tolist(),'half_xy':((local_hi-local_lo)/2).tolist(),'clearance_m':.008})
 context={'box_xy':manifest['objects'][0]['position_m'][:2],'grasp_keepouts':grasp_keepouts,'hull_definition':'convex hull of task footprint AABBs','targets_xy':targets,'target_labels':[i['label'] for i in manifest['objects'] if i['label']!='pack_box'],'hull_xy':hull(allpoints).tolist()}
 return {'table_bounds_xy':[-.69,-.59,.69,.49],'tabletop_z':.765,'protected_regions':regions},context


def between_pairs(points,context):
 points=np.asarray(points);box=np.asarray(context['box_xy']);v=np.asarray(context['targets_xy'])-box;den=(v*v).sum(1)
 t=((points[:,None,:]-box)*v[None,:,:]).sum(2)/den[None,:]
 projection=box+t[:,:,None]*v[None,:,:];side=np.linalg.norm(points[:,None,:]-projection,axis=2)
 return (t>=.20)&(t<=.80)&(side<=.060)

def max_matching(edges):
 matches={}
 def visit(i,seen):
  for t in np.flatnonzero(edges[i]):
   t=int(t)
   if t in seen:continue
   seen.add(t)
   if t not in matches or visit(matches[t],seen):matches[t]=i;return True
  return False
 for i in range(len(edges)):visit(i,set())
 return len(matches)

def distribution(plan,context):
 p=np.asarray([i['position_xyz_m'][:2] for i in plan['distractors']]);targets=np.asarray(context['targets_xy']);dist=np.linalg.norm(p[:,None,:]-targets[None,:,:],axis=2)
 near=dist.min(1)<=NEAR_M;interior=inside(p,np.asarray(context['hull_xy']));coverage=set(dist[near].argmin(1).tolist())
 required=max(5,math.ceil(.6*len(p)));span=np.ptp(p,axis=0);between=between_pairs(p,context);matched=max_matching(between)
 return {'policy_version':VERSION,'between_clutter_count':int(between.any(1).sum()),'between_distinct_targets':matched,'count':len(p),'near_count':int(near.sum()),'required_near_count':required,'inside_task_hull_count':int(interior.sum()),'covered_target_count':len(coverage),'near_distance_m':NEAR_M,'span_xy_m':span.tolist(),'passed':bool(between.any(1).sum()>=3 and matched>=3 and near.sum()>=required and interior.sum()>=3 and len(coverage)>=3 and span[0]>=.28 and span[1]>=.22)}

def mixed_sampler(context):
 def sample(seed,**kwargs):
  from shared_runtime.hard_scene import sample_hard_scene
  plan=sample_hard_scene(seed,**kwargs);items=plan['distractors'];bounds=np.asarray(kwargs['table_bounds_xy']);regions=np.asarray(kwargs['protected_regions']);clearance=kwargs['config'].clearance_m
  rng=np.random.default_rng(int(hashlib.sha256(f'{VERSION}:{seed}'.encode()).hexdigest()[:32],16));radii=np.array([i['footprint_radius_m'] for i in items]);targets=np.asarray(context['targets_xy']);poly=np.asarray(context['hull_xy']);required=max(5,math.ceil(.6*len(items)))
  for restart in range(100):
   heights=np.asarray([x['size_m'][2] for x in items]);ranking=np.argsort((radii+2*np.maximum(heights-.10,0))*rng.uniform(.8,1.2,len(items)));interior=set(ranking[:3]);chosen_targets=rng.permutation(len(targets))[:3];forced={int(i):int(t) for i,t in zip(ranking[:3],chosen_targets)};near=set(ranking[:required]);order=sorted(interior,key=lambda i:-radii[i])+sorted(near-interior,key=lambda i:-radii[i])+sorted(set(range(len(items)))-near,key=lambda i:-radii[i]);placed=[];positions={}
   for index in order:
    radius=radii[index];margin=radius+clearance;low=bounds[:2]+margin;high=bounds[2:]-margin
    if index in near:
     low=np.maximum(low,targets.min(0)-.13);high=np.minimum(high,targets.max(0)+.13)
     low=np.maximum(low,[-.40,-.31]);high=np.minimum(high,[.40,.25])
    if np.any(low>=high):break
    candidates=rng.uniform(low,high,(2200,2));nearest=np.clip(candidates[:,None,:],regions[None,:,:2],regions[None,:,2:]);valid=(np.linalg.norm(candidates[:,None,:]-nearest,axis=2)>margin).all(1)
    if index in near:valid&=np.linalg.norm(candidates[:,None,:]-targets[None,:,:],axis=2).min(1)<=NEAR_M
    if index in interior:valid&=inside(candidates,poly)&between_pairs(candidates,context)[:,forced[index]]
    for guard in context['grasp_keepouts']:
     local=(candidates-np.asarray(guard['center_world_xy']))@np.asarray(guard['rotation_xy']);half=np.asarray(guard['half_xy']);valid&=np.linalg.norm(local-np.clip(local,-half,half),axis=1)>radius+guard['clearance_m']
    for center,other_radius in placed:valid&=np.linalg.norm(candidates-center,axis=1)>radius+other_radius+clearance
    choices=np.flatnonzero(valid)
    if not len(choices):break
    center=candidates[choices[0]];positions[index]=center;placed.append((center,radius))
   else:
    for i,item in enumerate(items):item['position_xyz_m']=[*positions[i].tolist(),float(kwargs['tabletop_z'])]
    result=distribution(plan,context)
    if not result['passed']:continue
    plan['placement'].update(policy_version=VERSION,distribution=result,task_context=context,allocation_restart=restart)
    plan['plan_sha256']=hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest();return plan
  raise ValueError('Cannot interleave required9..11 clutter with target-local grasp/box clearances; reject seed')
 return sample
