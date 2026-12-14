"""Use the unified T01 task pool and its visual-only USD spawning API."""
import copy,hashlib,json,math,random
from pathlib import Path
import numpy as np
from icl001_layout_policy import all_objects,object_bounds,validate_layout
ROOT=Path('/data0/ouziyi/workspace/Ego2SimSkill/baselines/WLA/robodojo/shared_runtime/assets/distractors')
CATALOG=ROOT/'curated_catalog.json'
POOL=ROOT/'task_pools/T01_pick_place_block.json'

def virtual_objects(layout):
    result={}
    for i,item in enumerate(layout.get('icl001_layout',{}).get('shared_clutter',[])):
        sx,sy,sz=item['asset']['size_m'];yaw=math.radians(item['yaw_deg'])
        result[f'shared_{i:02d}']={'label':f'shared_{i:02d}','category':item['asset']['id'],'category_idx':0,
            'default_pos':item['position_xyz_m'],'default_ori':[math.cos(yaw/2),0,0,math.sin(yaw/2)],
            'scale':[item['scale']]*3,'_bbox_vertices':[[x,y,z] for x in (-sx/2,sx/2) for y in (-sy/2,sy/2) for z in (0,sz)]}
    return result

def sample(layout,common,index,assets,ids):
    seed=layout['icl001_layout']['seed'];rng=random.Random(seed+45000);count=9+index%3
    base=copy.deepcopy(layout)
    base['Rigid']={key:[o for o in group if o['label'] in ('target','green_plate')] for key,group in base['Rigid'].items()}
    base['Rigid']={key:group for key,group in base['Rigid'].items() if group}
    base['icl001_layout'].pop('shared_clutter',None)
    top=common['table']['center_m'][2]+common['table']['size_m'][2]/2
    for attempt in range(1200):
        chosen=rng.sample(ids,count);records=[];occupied=list(all_objects(base).values());failed=False
        chosen.sort(key=lambda name:math.prod(assets[name]['size_m']),reverse=True)
        for name in chosen:
            asset=assets[name];scale=rng.uniform(.80,1.0)
            # Upright slender props can obstruct their neighbors; keep taller ones behind.
            yaw=rng.choice([0.,90.,180.,270.])+rng.uniform(-8.,8.)
            for trial in range(300):
                item={'asset':asset,'position_xyz_m':[rng.uniform(-.24,.24),rng.uniform(.07,.38),top+.002],
                      'yaw_deg':yaw,'scale':scale,'size_m':[v*scale for v in asset['size_m']],
                      'footprint_radius_m':math.hypot(*asset['size_m'][:2])*scale/2,'physics':'visual_only'}
                temp={'icl001_layout':{'shared_clutter':[item]}};obj=next(iter(virtual_objects(temp).values()))
                try:
                    validate_layout({'Rigid':{'candidate':[obj]}},common,check_gap=False)
                    low,high=object_bounds(obj)
                    if low[1]<.06:continue
                    if high[2]-low[2]>.14 and item['position_xyz_m'][1]<.23:continue
                    for other in occupied:
                        a,b=object_bounds(other)
                        gap=float(np.linalg.norm(np.maximum(np.maximum(low[:2]-b[:2],a[:2]-high[:2]),0)))
                        if gap<(.07 if other['label']=='target' else .021):raise ValueError('clearance')
                    break
                except ValueError:continue
            else:failed=True;break
            occupied.append(obj);records.append(item)
        if failed:continue
        base['icl001_layout']['shared_clutter']=records
        try:checks=validate_layout(base,common)
        except ValueError:continue
        base['icl001_layout']['shared_clutter_catalog']={'path':str(CATALOG),'sha256':hashlib.sha256(CATALOG.read_bytes()).hexdigest(),
            'pool_path':str(POOL),'pool_sha256':hashlib.sha256(POOL.read_bytes()).hexdigest(),'split':'train','physics':'visual_only'}
        return base,checks
    raise RuntimeError(f'Cannot fit {count} shared assets in central view for hard:{index:03d}')

def apply(stage,layout,out):
    from shared_runtime.distractor_assets import load_distractor_catalog
    from shared_runtime.hard_scene_usd import spawn_distractor
    meta=layout['icl001_layout'];catalog_path=Path(meta['shared_clutter_catalog']['path']);pool_path=Path(meta['shared_clutter_catalog']['pool_path']);catalog=load_distractor_catalog(catalog_path)
    if catalog['sha256']!=meta['shared_clutter_catalog']['sha256']:raise ValueError('Shared catalog changed')
    if hashlib.sha256(pool_path.read_bytes()).hexdigest()!=meta['shared_clutter_catalog']['pool_sha256']:raise ValueError('Shared pool changed')
    known={item['id']:item for item in catalog['assets']};records=copy.deepcopy(meta['shared_clutter'])
    for i,item in enumerate(records):
        if known[item['asset']['id']]!=item['asset']:raise ValueError('Frozen asset differs from catalog')
        item['prim_path']=f'/World/SharedHardDistractors/item_{i:03d}'
        spawn_distractor(stage,item)
    (out/'distractor_catalog.json').write_bytes(catalog_path.read_bytes())
    (out/'distractor_pool.json').write_bytes(pool_path.read_bytes())
    report={'policy':'unified_t01_pool_central_visual_v1','status':'applied','count':len(records),
            'catalog':meta['shared_clutter_catalog'],'distractors':records,'physics':'visual_only_no_collision'}
    (out/'shared_clutter.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
