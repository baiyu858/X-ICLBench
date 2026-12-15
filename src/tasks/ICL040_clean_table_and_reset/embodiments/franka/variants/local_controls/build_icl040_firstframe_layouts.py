"""Create review candidates from manually inspected real first frames, not fake reference scenes."""
from pathlib import Path
import collections,copy,hashlib,itertools,json,math,sys,time
import numpy as np
from scipy.optimize import minimize
from icl040_firstframe_points import ROWS,NAMES
from icl040_goal_workspace_policy import apply as apply_goal_workspace_policy
BASE=Path('/autodl-fs/data/kangning')
OLD=BASE/'icl040_clean75_fast_v2_20261114'
OUT=BASE/'icl040_firstframe47_random28_safe_v2_20261116'
def read(p):return json.loads(Path(p).read_text())
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
RADII=np.array([.058,.062,.102,.102,.046,.046,.026,.026,.037,.040,.104])
PAIRS=np.array(list(itertools.combinations(range(11),2)))
PAIR_CLEARANCE=np.array([.06 if 2 in (a,b) or 3 in (a,b) else .05 for a,b in PAIRS])
def main():
 if (OUT/'plan/candidate_manifest.json').exists():raise RuntimeError('Existing plan will not be overwritten')
 for folder in ('plan/layouts','plan/annotations','control','review','attempts','jobs','logs','leases'):(OUT/folder).mkdir(parents=True,exist_ok=True)
 template=read(OLD/'plan/layouts/clean_000.json')
 objects={x['name']:x for x in template['objects']}
 geometry=read(OLD/'plan/geometry_inputs.json')
 frames=read(Path(__file__).with_name('icl040_real_firstframes_manifest.json'))['entries']
 assert len(frames)==47
 # Preserve the existing per-object arm and destinations. Use the actual
 # shared bases for conservative geometric screening; IK remains a pilot gate.
 import yaml
 shared=yaml.safe_load((BASE/'franka_config/franka.yml').read_text())
 bases=np.array([shared['robot']['arms'][objects[n]['arm']]['base_xyz'][:2] for n in NAMES]) if 'base_xyz' in shared['robot']['arms']['left'] else None
 if bases is None:
  # Canonical shared config uses base_pose.position_m in some releases.
  def xy(side):
   cfg=shared['robot']['arms'][side]
   for k in ('base_pos','base_position_m','position_m','base_xyz_m'):
    if k in cfg:return cfg[k][:2]
   if 'base_pose' in cfg:return cfg['base_pose']['position_m'][:2]
   raise RuntimeError('Unknown canonical base schema: '+str(cfg.keys()))
  bases=np.array([xy(objects[n]['arm']) for n in NAMES])
 corners={}
 for idx,n in enumerate(NAMES):
  if n=='sponge':continue
  g=geometry['objects'][n]
  corners[idx]=np.array(list(itertools.product(*zip(g['lower_offset'],g['upper_offset']))))
 cameras=list(geometry['cameras'].values())
 def margins(p):
  results=[]
  for i,cs in corners.items():
   pts=cs.copy();pts[:,:2]+=p[i]
   for c in cameras:
    v=(pts-np.array(c['pos']))@np.array(c['rotation_matrix']);z=-v[:,2]
    w,h=c['resolution'];u=w/2+v[:,0]/z*c['focal_length_mm']/c['horizontal_aperture_mm']*w
    vv=h/2-v[:,1]/z*c['focal_length_mm']/c['vertical_aperture_mm']*h
    results.extend((u.min()-4,vv.min()-4,w-5-u.max(),h-5-vv.max()))
  return np.array(results)/100.
 def constraints(flat):
  p=flat.reshape(11,2);a,b=PAIRS.T
  gaps=np.linalg.norm(p[a]-p[b],axis=1)-RADII[a]-RADII[b]-PAIR_CLEARANCE
  reach=.80-np.linalg.norm(p-bases,axis=1)
  return np.r_[gaps,reach,margins(p)]
 bounds=[(-.48,.48),(-.28,.25)]*11
 entries=[]
 for i in range(75):
  rng=np.random.default_rng(404700+i)
  scene=copy.deepcopy(template)
  if i<47:
   pix=np.array(ROWS[i],dtype=float)
   # Monotone image-to-table initialization: image right -> world +X,
   # image up -> far table +Y. This is a directional approximation,
   # NOT a calibrated camera homography or recovered metric layout.
   anchor=np.c_[(pix[:,0]-250)*.0032,(145-pix[:,1])*.0032]
   anchor[-1]=[.43,-.19]
   delta=pix[PAIRS[:,0]]-pix[PAIRS[:,1]]
   directions=np.c_[delta[:,0],-delta[:,1]]
   lengths=np.linalg.norm(directions,axis=1)
   unit=directions/lengths[:,None]
   def objective(flat):
    p=flat.reshape(11,2);a,b=PAIRS.T
    d=p[a]-p[b]
    # Strongly penalize reversals of visually separated objects, and
    # preserve pairwise directions while allowing collision-safe spacing.
    norm=np.linalg.norm(d,axis=1)+1e-6
    cosine=np.sum(d*unit,axis=1)/norm
    return np.sum((p-anchor)**2)+.014*np.sum((1-cosine)**2)+.15*np.sum(np.maximum(-np.sum(d*unit,axis=1),0)**2)
  else:
   # Independent broad random placements across the usable tabletop.
   anchor=np.c_[rng.uniform(-.43,.43,11),rng.uniform(-.24,.21,11)]
   anchor[-1]=[rng.uniform(.30,.46),rng.uniform(-.23,-.08)]
   def objective(flat):return np.sum((flat.reshape(11,2)-anchor)**2)
  best=None
  for attempt in range(16):
   start=anchor.copy() if attempt==0 else anchor+rng.normal(0,.04,(11,2))
   result=minimize(objective,start.ravel(),method='SLSQP',bounds=bounds,
                   constraints=[dict(type='ineq',fun=constraints)],options=dict(maxiter=400,ftol=1e-9))
   if constraints(result.x).min()>=-1e-5:
    if best is None or result.fun<best.fun:best=result
    if result.success:break
  if best is None:raise RuntimeError('No feasible CPU geometry for slot '+str(i))
  p=best.x.reshape(11,2)
  for j,n in enumerate(NAMES):
   obj=next(x for x in scene['objects'] if x['name']==n);obj['initial'][:2]=p[j].tolist()
   if n=='sponge':obj['goal_xy']=p[j].tolist()
  scene.update(seed=64000+i,episode_id=i,split='clean',layout_revision='real_firstframe47_random28_grasp_clearance_v2',hard_randomization={'table_style':'clean'})
  scene['initial_layout_safety']=dict(initial_stacking_allowed=False,minimum_conservative_footprint_gap_m=.05,
      dish_neighbor_gap_m=.06,priority='grasp approach and lift clearance over exact visual matching',
      physical_validation_required=True,gripper_swept_volume_verified=False)
  # Real layouts mix categories across the centre. Serialize the unchanged
  # pick/place controllers until cross-arm trajectories have been validated.
  scene['motion']['parallel_sorting']=False
  scene['preflight_all_approaches']=True
  provenance=dict(mode='real_firstframe_directional_match' if i<47 else 'independent_broad_random',
                  geometry_check='CPU footprint/reach-radius/camera-frustum only; IK/physics/render review pending',
                  table='current_shared_clean_beige',old_successes_counted=0)
  if i<47:
   reference=frames[i]
   scene['human_reference']={**reference,'layout_source':'manually visually annotated first frame; approximate directional metric adaptation',
      'annotation_uncertainty_px_at_480x270':15,'occlusion_note':'Two red blocks share appearance; some small objects partly occluded; verify individual frame before final freeze',
      'table_color_status':'current public clean beige override'}
   signs=[]
   for axis in range(2):
    relevant=np.abs(directions[:,axis])>=18
    signs.extend((np.sign((p[PAIRS[:,0]]-p[PAIRS[:,1]])[:,axis][relevant])==np.sign(directions[:,axis][relevant])).tolist())
   provenance.update(reference_session=reference['session'],directional_order_agreement=sum(signs)/len(signs),
      maximum_adaptation_m=float(np.max(np.linalg.norm(p-anchor,axis=1))))
   annotation=dict(session=reference['session'],frame_sha256=reference['frame_sha256'],
      image_size_used=[480,270],objects={n:dict(pixel_xy=ROWS[i][j],candidate_xy_m=p[j].tolist(),adaptation_from_initial_map_m=float(np.linalg.norm(p[j]-anchor[j]))) for j,n in enumerate(NAMES)},
      confidence='manual approximate; not detector-ground-truth or calibrated 3D')
   write(OUT/'plan/annotations'/f'{i:03d}_{reference["session"]}.json',annotation)
  else:scene['human_reference']={'layout_source':'independent broad random placement; no matching human session'}
  apply_goal_workspace_policy(scene)
  path=OUT/'plan/layouts'/f'clean_{i:03d}.json';write(path,scene)
  entries.append(dict(episode_id=i,scene=str(path),scene_sha256=sha(path),seed=scene['seed'],
                      source=provenance,minimum_constraint_margin=float(constraints(best.x).min())))
  print(json.dumps(dict(episode=i,mode=provenance['mode'],directional_order_agreement=provenance.get('directional_order_agreement'))),flush=True)
 manifest=dict(state='candidate_layouts_pending_render_and_physical_validation',quota=75,split='clean',
      reference_matched_count=47,independent_random_count=28,clean_table='current_shared_clean_beige',
      task_controller_unchanged=True,parallel_sorting=False,reason='mixed spatial categories require cross-arm path verification',
      created=time.time(),entries=entries,formal_collection_enabled=False,old_55_not_carried_forward=True,
      initial_stacking_allowed=False,minimum_conservative_footprint_gap_m=.05,dish_neighbor_gap_m=.06,
      inputs={str(OLD/'plan/layouts/clean_000.json'):sha(OLD/'plan/layouts/clean_000.json'),str(Path(__file__).with_name('icl040_firstframe_points.py')):sha(Path(__file__).with_name('icl040_firstframe_points.py'))})
 write(OUT/'plan/candidate_manifest.json',manifest)
 print(json.dumps(dict(output=str(OUT),entries=75,status=manifest['state'])))
if __name__=='__main__':main()
