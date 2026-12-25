"""Apply shared Hard scene variations using the matching ICL022 source."""
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from build_scene import ROOT, TABLE_Z

BATCH_SEED = 22022
LAYOUTS = ROOT / 'layouts/hard'
POOL_PATH = ROOT / 'inputs/hard/clutter_pool.json'
ANCHOR_REVIEW = POOL_PATH.with_name('clutter_anchor_review.json')
COMMON = ('starfruit','mandarin','peach','mango','pumpkin','green_long_pepper',
          'button_green','button_yellow','xylophone','strawberry')
TRAIN = (*COMMON,'lemon','green_pepper','potato','carrot','coaster')
EVAL = (*COMMON,'toy_car','mouse','scissors','gamepad','stapler')
COLORS = dict(starfruit=(.88,.70,.21),mandarin=(.89,.42,.21),peach=(.88,.48,.59),
              mango=(.91,.54,.22),pumpkin=(.91,.34,.12),green_long_pepper=(.26,.48,.25),
              button_green=(.25,.52,.30),button_yellow=(.76,.55,.20),
              strawberry=(.68,.17,.18),lemon=(.84,.66,.19),green_pepper=(.29,.47,.25),
              xylophone=(.58,.49,.47),potato=(.72,.54,.34),carrot=(.90,.39,.19))
TABLE_STYLES = {
    'red_diamond': 'red_white_diamond',
    'sage_woven': 'sage_white_woven',
    'yellow_woven': 'yellow_white_woven',
    'warm_solid': 'beige',
    'purple_solid': 'purple',
    'blue_solid': 'blue',
}
def digest(value):
    return sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def freeze_pool():
    from shared_runtime.clutter_selection import build_task_clutter_pool
    return build_task_clutter_pool('ICL022',train_ids=TRAIN,eval_ids=EVAL,seed=BATCH_SEED)


def protected_regions(layout):
    points={item['label']:np.asarray(item['default_pos'][:2])
            for items in layout['Rigid'].values() for item in items}
    regions=[np.r_[xy-r,xy+r] for label,xy in points.items()
             for r in [.113 if label=='broom' else .132 if label=='broom_shovel' else .074]]
    # Keep the central near-table sweep paths and both arm entries clear.
    regions.append(np.array([-.175,-.315,.175,.025]))
    for x in (-.30,.30):
        regions.append(np.array([x-.07,-.56,x+.07,-.285]))
    return [rect.tolist() for rect in regions]


def visible(points,radius,height,camera):
    inverse=Rotation.from_quat(np.roll(camera.quaternion_wxyz,-1)).as_matrix()
    corners=np.array(list(product((-radius,radius),(-radius,radius),(TABLE_Z,TABLE_Z+height))))
    rays=(np.column_stack((points,np.zeros(len(points))))[:,None]+corners-camera.position)@inverse
    depth=-rays[...,2]
    safe=np.maximum(depth,1e-5)
    u=.5+rays[...,0]/safe*camera.focal_length_mm/camera.horizontal_aperture_mm
    v=.5-rays[...,1]/safe*camera.focal_length_mm/camera.vertical_aperture_mm
    return np.all((depth>.035)&(u>.018)&(u<.982)&(v>.018)&(v<.982),axis=1)


def assign_anchors(assets,source):
    observations=[row for row in source['observed_clutter'] if row['area_px']>=1000]
    if not observations:
        return {}
    review=load(ANCHOR_REVIEW)
    index=source['index']
    atlas=next(row['anchors'] for row in review['groups'] if row['range'][0]<=index<=row['range'][1])
    atlas={**atlas,**review['episode_overrides'].get(f'{index:03}',{})}
    slots=np.asarray([row['xy_m'] for row in observations])+source['simulation_alignment']['translation_m']
    pixels=np.asarray([row['pixel'] for row in observations])*review['reference_width_px']/1280
    colors=np.asarray([row['rgb'] for row in observations])/255
    expected=np.asarray([COLORS.get(a['id'],(.52,.49,.45)) for a in assets])
    cost=np.linalg.norm(expected[:,None]-colors[None,:],axis=2)
    # Nearby, color-matched RGB-D objects take precedence over cloth-edge fragments.
    areas=np.asarray([row['area_px'] for row in observations])
    cost+=.24*np.maximum(0,np.log(2300/areas))[None,:]
    for i,asset in enumerate(assets):
        marker=atlas.get(asset['id'])
        if marker:
            distance=np.linalg.norm(pixels-np.asarray(marker),axis=1)
            if distance.min()<34:
                cost[i]+=np.minimum(distance/27,2.75)
    row,col=linear_sum_assignment(cost)
    return {int(i):(slots[j],source['observed_clutter'].index(observations[j])) for i,j in zip(row,col)}


def measured_clearance(replay):
    """Sweep the actual tool and wrist footprints through the measured PhysX trace."""
    path = replay/'object_state_30hz.jsonl' if replay else None
    if not path or not path.is_file():
        return []
    with path.open() as stream:
        rows=[json.loads(line) for i,line in enumerate(stream) if i%3==0]
    if not rows or 'wrists' not in rows[0]:
        return []
    groups=[]
    for name,radius,locations in (
        ('broom_shovel',.068,(-.092,-.041,.020)),
        ('broom',.045,(-.059,.004,.053)),
        ('cube_red',.022,(0.,)),('cube_yellow',.022,(0.,)),('cube_teal',.022,(0.,)),
    ):
        poses=[row['objects'][name] for row in rows]
        positions=np.asarray([pose['position'] for pose in poses])
        quaternions=np.roll(np.asarray([pose['quaternion_wxyz'] for pose in poses]),-1,axis=1)
        axis=Rotation.from_quat(quaternions).as_matrix()[:,:,0]
        samples=np.concatenate([positions+axis*offset for offset in locations])
        groups.append((samples,radius))
    wrists=np.asarray([row['wrists'] for row in rows]).reshape(-1,3)
    groups.append((wrists,.057))
    return groups


def exclude_measured_motion(points, radius, height, traces):
    for xyz,clearance in traces:
        low=xyz[xyz[:,2]<TABLE_Z+height+.029,:2]
        if len(low):
            nearest=cKDTree(low).query(points,k=1)[0]
            points=points[nearest>clearance+radius+.008]
    return points


def pack(seed, assets, source, bounds, protected, camera, traces=()):
    rng=np.random.default_rng(np.random.SeedSequence([seed,BATCH_SEED,2]))
    anchors=assign_anchors(assets,source)
    bounds=np.asarray(bounds)
    guard=np.asarray(protected)
    uniform=rng.uniform(bounds[:2],bounds[2:],size=(2800,2))
    candidates=[]
    for num,asset in enumerate(assets):
        original,index=anchors.get(num,(None,None))
        points=(uniform if original is None else
                np.vstack((original,original+rng.normal(0,.043,(220,2)),uniform)))
        dims=np.asarray(asset['size_m'])
        scale=float(np.clip(.145/max(dims[:2]),.48,.92)*rng.uniform(.83,1.))
        dims*=scale
        radius=float(np.linalg.norm(dims[:2])/2)
        margin=radius+.013
        points=points[np.all((points>=bounds[:2]+margin)&(points<=bounds[2:]-margin),axis=1)]
        delta=points[:,None]-np.clip(points[:,None],guard[None,:,:2],guard[None,:,2:])
        points=points[np.all(np.linalg.norm(delta,axis=2)>margin,axis=1)]
        points=points[visible(points,radius,dims[2],camera)]
        points=exclude_measured_motion(points,radius,dims[2],traces)
        if not len(points):
            raise ValueError(f"No visible peripheral placement for {asset['id']}")
        cost=(np.linalg.norm(points-original,axis=1) if original is not None
              else .21-np.minimum(abs(points[:,0]),.46)*.20)
        candidates.append((asset,points,cost,scale,dims,radius,index,original))
    candidates.sort(key=lambda row:len(row[1])/(.01+row[5]))
    for retry in range(45):
        placed=[]
        for asset,points,cost,scale,dims,radius,index,anchor in candidates:
            valid=np.ones(len(points),bool)
            for item in placed:
                valid &= np.linalg.norm(points-np.asarray(item['position_xyz_m'][:2]),axis=1) > (
                    item['footprint_radius_m']+radius+.012)
            choices=np.flatnonzero(valid)
            if not len(choices):
                break
            best=choices[np.argmin(cost[choices]+rng.random(len(choices))*(.007+.004*retry))]
            xy=points[best]
            placed.append(dict(asset=asset,position_xyz_m=[*xy.tolist(),TABLE_Z],scale=scale,
                yaw_deg=float(rng.uniform(-180,180)),size_m=dims.tolist(),footprint_radius_m=radius,
                source_anchor_index=index,source_anchor_xy_m=None if anchor is None else anchor.tolist(),
                source_anchor_displacement_m=None if anchor is None else float(np.linalg.norm(xy-anchor))))
        if len(placed)==len(assets):
            return placed
    raise ValueError('Cannot fit the sampled peripheral clutter outside protected areas')


def observed_green_label(index):
    if index<11:
        return 'cube_red'
    if index>=52:
        return 'cube_teal'
    return None


def apply_scene(episode,layout):
    from pxr import Gf, Usd, UsdGeom, UsdLux, Vt
    from shared_runtime.clutter_selection import clutter_config_for_episode
    from shared_runtime.distractor_assets import load_distractor_catalog
    from shared_runtime.hard_scene import apply_hard_scene, sample_hard_scene
    from shared_runtime.hard_scene_usd import world_bounds
    from shared_runtime.table_appearance import sample_table_appearance

    args=episode.args
    env=episode.native_env
    source=load(LAYOUTS/'source'/f'{args.layout_id:03}.json')
    previous_path=args.replay/'hard_scene.json'
    previous_scene=load(previous_path) if previous_path.is_file() else None
    if previous_scene and previous_scene.get('source_id')!=source['source_id']:
        raise ValueError('Replay clutter source does not match the human layout')
    lighting=load(POOL_PATH.with_name('lighting_reference.json'))
    source_appearance=lighting['episodes'][args.layout_id]
    table_style=TABLE_STYLES[source_appearance['tabletop_family']]
    config=clutter_config_for_episode(load(POOL_PATH),args.layout_id,clearance_m=.012)
    catalog=load_distractor_catalog(config.catalog_path)
    available={a['id']:a for a in catalog['assets']}
    lower,upper=world_bounds(env.scene_manager.stage,env.scene_manager._tables[0].prim_path)
    bounds=np.r_[lower[:2],upper[:2]].tolist()
    protected=protected_regions(layout)
    measured=measured_clearance(args.replay)
    def scene_sampler(seed,**kwargs):
        kwargs.pop('config')
        plan=sample_hard_scene(seed,config=replace(config,distractor_count=(0,0)),**kwargs)
        if previous_scene:
            plan['config']=previous_scene['config']
            plan['catalog']=previous_scene['catalog']
            plan['distractors']=previous_scene['distractors']
            plan['placement']=previous_scene['placement']
            plan['perturbations']=previous_scene.get('perturbations',[])
            plan['distractor_physics']=previous_scene.get('distractor_physics',{})
            plan['placement_policy']='reused_existing_hard_clutter_layout_v1'
        else:
            rng=np.random.default_rng(np.random.SeedSequence([seed,BATCH_SEED,1]))
            selected=rng.choice(config.distractor_asset_ids,int(rng.integers(9,12)),replace=False)
            plan['config']=asdict(config)
            plan['catalog']={key:catalog[key] for key in ('path','sha256','schema_version')}
            plan['distractors']=pack(seed,[available[key] for key in selected],source,bounds,
                                     protected,env._official_scene_profile.camera,measured)
            plan['placement_policy']='source_rgbd_anchors_with_peripheral_geometric_guards'
        plan['source_id']=source['source_id']
        plan['table']=sample_table_appearance(plan['table']['seed'],
            config={'styles':[table_style]})
        if plan['table']['kind'] == 'pattern':
            plan['table']['texture_file'] = 'tablecloth.png'
        plan['table']['appearance_source_family']=source_appearance['tabletop_family']
        plan['source_lighting_reference']=source_appearance
        plan['source_clutter_count']=previous_scene.get('source_clutter_count',
            len(source['observed_clutter']))
        plan['measured_motion_protection']=previous_scene.get('measured_motion_protection',False)
        plan['plan_sha256']=digest({k:v for k,v in plan.items() if k!='plan_sha256'})
        return plan

    plan=apply_hard_scene(env,args.output_dir,args.seed,episode_index=args.layout_id,batch_seed=lighting['batch_seed'],
        table_bounds_xy=bounds,tabletop_z=TABLE_Z,protected_regions=protected,config=config,
        scene_sampler=scene_sampler,preserve_failed_layer=True)
    stage,layer=env._shared_hard_layer
    green=observed_green_label(args.layout_id)
    if green:
        with Usd.EditContext(stage,layer):
            root=stage.GetPrimAtPath(episode.native_objects[green].prim_path)
            for prim in Usd.PrimRange(root):
                if prim.IsA(UsdGeom.Gprim):
                    colors=Vt.Vec3fArray([Gf.Vec3f(.13,.39,.025)])
                    UsdGeom.Gprim(prim).CreateDisplayColorAttr(colors).Set(colors)
        path=args.output_dir/plan['overrides_file']
        if not layer.Export(str(path)):
            raise RuntimeError('Could not export the human green block color override')
        plan['overrides_sha256']=sha256(path.read_bytes()).hexdigest()
        plan['recolored_green_block']=green
    path=args.output_dir/plan['overrides_file']
    if not layer.Export(str(path)):
        raise RuntimeError('Could not export the final Hard appearance override')
    plan['overrides_sha256']=sha256(path.read_bytes()).hexdigest()
    plan['plan_sha256']=digest({k:v for k,v in plan.items() if k!='plan_sha256'})
    (args.output_dir/'hard_scene.json').write_text(json.dumps(plan,indent=2)+'\n')
    return dict(plan_sha256=plan['plan_sha256'],source_id=plan['source_id'],
                clutter_count=len(plan['distractors']),green_block=green)


if __name__=='__main__':
    with POOL_PATH.open('x') as stream:
        json.dump(freeze_pool(),stream,indent=2)
        stream.write('\n')
