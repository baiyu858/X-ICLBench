"""Frozen task-specific visual distractors; separate from physical stacking targets."""
import copy,hashlib,json,math
from pathlib import Path

def virtual_objects(layout):
    result={}
    for i,item in enumerate(layout.get('icl003_layout',{}).get('shared_clutter',[])):
        sx,sy,sz=item['asset']['size_m'];yaw=math.radians(item['yaw_deg'])
        label=f'shared_{i:02d}'
        result[label]={'label':label,'category':item['asset']['id'],'category_idx':0,
          'default_pos':item['position_xyz_m'],'default_ori':[math.cos(yaw/2),0,0,math.sin(yaw/2)],
          'scale':[item['scale']]*3,'_bbox_vertices':[[x,y,z] for x in (-sx/2,sx/2) for y in (-sy/2,sy/2) for z in (0,sz)]}
    return result

def apply(stage,layout,out):
    from shared_runtime.distractor_assets import load_distractor_catalog
    from shared_runtime.hard_scene_usd import spawn_distractor
    meta=layout['icl003_layout'];frozen=meta['shared_clutter_catalog']
    catalog_path=Path(frozen['path']);pool_path=Path(frozen['pool_path'])
    catalog=load_distractor_catalog(catalog_path)
    if catalog['sha256']!=frozen['sha256']:raise ValueError('Frozen catalog changed')
    if hashlib.sha256(pool_path.read_bytes()).hexdigest()!=frozen['pool_sha256']:raise ValueError('Frozen task pool changed')
    known={a['id']:a for a in catalog['assets']};records=copy.deepcopy(meta['shared_clutter'])
    for i,item in enumerate(records):
        if known[item['asset']['id']]!=item['asset']:raise ValueError('Frozen asset changed')
        item['prim_path']=f'/World/SharedHardDistractors/item_{i:03d}'
        spawn_distractor(stage,item)
    (out/'distractor_catalog.json').write_bytes(catalog_path.read_bytes())
    (out/'distractor_pool.json').write_bytes(pool_path.read_bytes())
    report={'count':len(records),'catalog':frozen,'distractors':records,'physics':'visual_only_no_collision'}
    (out/'shared_clutter.json').write_text(json.dumps(report,indent=2)+'\n')
    return report
