"""Use the unified ICL005 task pool and its visual-only USD spawning API."""
import copy,hashlib,json,math,random
from pathlib import Path
import numpy as np
from icl005_layout_policy import all_objects,object_bounds,validate_layout

def virtual_objects(layout):
    result={}
    for i,item in enumerate(layout.get('icl005_layout',{}).get('shared_clutter',[])):
        sx,sy,sz=item['asset']['size_m'];yaw=math.radians(item['yaw_deg'])
        result[f'shared_{i:02d}']={'label':f'shared_{i:02d}','category':item['asset']['id'],'category_idx':0,
            'default_pos':item['position_xyz_m'],'default_ori':[math.cos(yaw/2),0,0,math.sin(yaw/2)],
            'scale':[item['scale']]*3,'_bbox_vertices':[[x,y,z] for x in (-sx/2,sx/2) for y in (-sy/2,sy/2) for z in (0,sz)]}
    return result

def sample(layout,common,index,assets,ids,*,catalog_path,pool_path):
    seed=layout['icl005_layout']['seed'];rng=random.Random(seed+45000);count=9+index%3
    base=copy.deepcopy(layout)
    base['Rigid']={key:[o for o in group if o['label'] in ('hammer','block')] for key,group in base['Rigid'].items()}
    base['Rigid']={key:group for key,group in base['Rigid'].items() if group}
    base['icl005_layout'].pop('shared_clutter',None)
    top=common['table']['center_m'][2]+common['table']['size_m'][2]/2
    from scipy.spatial.transform import Rotation
    head=common['cameras']['head'];camera_rotation=Rotation.from_quat(np.roll(head['quat_wxyz'],-1)).as_matrix()
    def projection(low,high):
        corners=np.array([[x,y,z] for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])])
        camera=(corners-np.asarray(head['pos']))@camera_rotation;depth=-camera[:,2]
        uv=np.column_stack((.5+camera[:,0]/depth*head['focal_length_mm']/head['horizontal_aperture_mm'],
                            .5-camera[:,1]/depth*head['focal_length_mm']/head['vertical_aperture_mm']))
        return uv.min(0),uv.max(0)
    hero_rects=[projection(*object_bounds(o)) for o in all_objects(base).values()]
    block=all_objects(base)['block']['default_pos']
    corridor=(np.array([block[0]-.045,block[1]-.32]),np.array([block[0]+.045,block[1]+.065]))
    for attempt in range(180):
        chosen=rng.sample(ids,count);records=[];occupied=list(all_objects(base).values());failed=False
        chosen.sort(key=lambda name:math.prod(assets[name]['size_m']),reverse=True)
        for name in chosen:
            asset=assets[name];scale=1.0  # Preserve the shared catalog model size.
            # Upright slender props can obstruct their neighbors; keep taller ones behind.
            yaw=rng.choice([0.,90.,180.,270.])+rng.uniform(-8.,8.)
            for trial in range(160):
                item={'asset':asset,'position_xyz_m':[rng.uniform(-.245,.245),rng.uniform(-.04,.405),top+.002],
                      'yaw_deg':yaw,'scale':scale,'size_m':[v*scale for v in asset['size_m']],
                      'footprint_radius_m':math.hypot(*asset['size_m'][:2])*scale/2,'physics':'visual_only'}
                temp={'icl005_layout':{'shared_clutter':[item]}};obj=next(iter(virtual_objects(temp).values()))
                try:
                    validate_layout({'Rigid':{'candidate':[obj]}},common,check_gap=False)
                    low,high=object_bounds(obj)
                    uv0,uv1=projection(low,high)
                    if any(float(np.linalg.norm(np.maximum(np.maximum(uv0-b,a-uv1),0)))<.007 for a,b in hero_rects):continue
                    if low[1]<-.075:continue
                    if high[2]-low[2]>.14 and item['position_xyz_m'][1]<.27:continue
                    gap_to_strike=float(np.linalg.norm(np.maximum(np.maximum(low[:2]-corridor[1],corridor[0]-high[:2]),0)))
                    if gap_to_strike<.020:continue
                    for other in occupied:
                        a,b=object_bounds(other)
                        gap=float(np.linalg.norm(np.maximum(np.maximum(low[:2]-b[:2],a[:2]-high[:2]),0)))
                        if gap<(.035 if other['label']=='hammer' else .055 if other['label']=='block' else .020):raise ValueError('clearance')
                    break
                except ValueError:continue
            else:failed=True;break
            occupied.append(obj);records.append(item)
        if failed:continue
        base['icl005_layout']['shared_clutter']=records
        try:checks=validate_layout(base,common)
        except ValueError:continue
        base['icl005_layout']['shared_clutter_catalog']={'path':str(catalog_path),'sha256':hashlib.sha256(Path(catalog_path).read_bytes()).hexdigest(),
            'pool_path':str(pool_path),'pool_sha256':hashlib.sha256(Path(pool_path).read_bytes()).hexdigest(),'split':'train','physics':'visual_only'}
        return base,checks
    raise RuntimeError(f'Cannot fit {count} shared assets in central view for hard:{index:03d}')

def apply(stage,layout,out):
    meta=layout.get('icl005_layout',{})
    if str(meta.get('source_episode','')).startswith('hard/'):
        from shared_runtime.hard_scene_usd import spawn_distractor
        records=copy.deepcopy(meta['shared_clutter'])
        for index,item in enumerate(records):
            path=Path(item['asset']['resolved_path'])
            if hashlib.sha256(path.read_bytes()).hexdigest()!=item['asset']['sha256']:
                raise ValueError('Frozen Hard distractor model changed')
            item['prim_path']=f'/World/SharedHardDistractors/item_{index:03d}'
            spawn_distractor(stage,item)
        report=dict(policy='frozen_source_hard_layout',status='applied',count=len(records),
                    distractors=records,physics='visual_only_no_collision',
                    source_catalog_sha256=meta.get('source_catalog_sha256'))
        (out/'shared_clutter.json').write_text(json.dumps(report,indent=2)+'\n')
        return report
    from shared_runtime.distractor_assets import load_distractor_catalog
    from shared_runtime.hard_scene_usd import spawn_distractor
    meta=layout['icl005_layout'];catalog_path=Path(meta['shared_clutter_catalog']['path']);pool_path=Path(meta['shared_clutter_catalog']['pool_path']);catalog=load_distractor_catalog(catalog_path)
    if catalog['sha256']!=meta['shared_clutter_catalog']['sha256']:raise ValueError('Shared catalog changed')
    if hashlib.sha256(pool_path.read_bytes()).hexdigest()!=meta['shared_clutter_catalog']['pool_sha256']:raise ValueError('Shared pool changed')
    known={item['id']:item for item in catalog['assets']};records=copy.deepcopy(meta['shared_clutter'])
    for i,item in enumerate(records):
        if known[item['asset']['id']]!=item['asset']:raise ValueError('Frozen asset differs from catalog')
        item['prim_path']=f'/World/SharedHardDistractors/item_{i:03d}'
        spawn_distractor(stage,item)
    (out/'distractor_catalog.json').write_bytes(catalog_path.read_bytes())
    (out/'distractor_pool.json').write_bytes(pool_path.read_bytes())
    report={'policy':'unified_icl005_pool_central_original_size_v4','status':'applied','count':len(records),
            'catalog':meta['shared_clutter_catalog'],'distractors':records,'physics':'visual_only_no_collision'}
    (out/'shared_clutter.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
