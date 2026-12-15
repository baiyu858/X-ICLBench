"""Freeze 25 clean + 25 hard ICL010 shoebox layouts, numbered 000..024 per split."""
import argparse, copy, csv, hashlib, json, math, random, sys
from collections import Counter
from pathlib import Path
import yaml

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path[:0]=[str(ROOT),'/root/autodl-fs/ouziyi/workspace/robodojo']
from franka_config import load_task_bundle,table_top_z
from shared_runtime.distractor_assets import load_distractor_catalog
from shared_runtime.clutter_selection import build_task_clutter_pool
POOL_IDS=('mandarin','peach','pear','mango','pumpkin','onion','potato','green_pepper',
          'starfruit','coaster','earbud_case','padlock','tape_roll','remote_control','building_block_blue')
STYLES=('red_white_diamond','sage_white_woven','yellow_white_woven','beige','purple','blue')
LIGHTS={'red':[1.,.45,.45],'green':[.45,1.,.45],'blue':[.45,.45,1.]}
SOURCE_X_RANGES_M={'left':(.325,.355),'right':(.312,.340)}
SOURCE_Y_RANGES_M={'left':(-.14,-.09),'right':(.035,.085)}
SOURCE_YAW_RANGES_DEG={'left':(85,105),'right':(80,100)}
MIN_SHOE_BOX_GAP_M=.08
MAX_SHOE_BOX_GAP_M=.15
MIN_SHOE_CLUTTER_GAP_M=.08

def shoe_xy_half_extents(yaw_deg):
    yaw=math.radians(yaw_deg)
    return (.13*abs(math.cos(yaw))+.050537*abs(math.sin(yaw)),
            .13*abs(math.sin(yaw))+.050537*abs(math.cos(yaw)))

def rectangle_gap(a_center,a_half,b_center,b_half):
    dx=max(abs(a_center[0]-b_center[0])-a_half[0]-b_half[0],0.)
    dy=max(abs(a_center[1]-b_center[1])-a_half[1]-b_half[1],0.)
    return math.hypot(dx,dy)

def validate_pickup_clearance(scene):
    box=scene['shoebox']
    box_half=(box['inner_size_xy_m'][0]/2+box['wall_thickness_m'],
              box['inner_size_xy_m'][1]/2+box['wall_thickness_m'])
    shoes=scene['objects']
    for side,obj in shoes.items():
        xy=obj['pos'][:2];yaw=obj['yaw_deg']
        gap=rectangle_gap(xy,shoe_xy_half_extents(yaw),box['center_xy_m'],box_half)
        if not MIN_SHOE_BOX_GAP_M<=gap<=MAX_SHOE_BOX_GAP_M:
            raise ValueError(f'{side} shoe-box pickup gap {gap:.4f} m outside '
                             f'[{MIN_SHOE_BOX_GAP_M:.3f}, {MAX_SHOE_BOX_GAP_M:.3f}] m')
    for spec in scene.get('distractors',[]):
        for side,obj in shoes.items():
            gap=math.hypot(spec['pos_xy_m'][0]-obj['pos'][0],spec['pos_xy_m'][1]-obj['pos'][1])-.14-spec['radius_xy_m']
            if gap<MIN_SHOE_CLUTTER_GAP_M:
                raise ValueError(f'{side} shoe-{spec["name"]} pickup gap {gap:.4f} m < {MIN_SHOE_CLUTTER_GAP_M:.3f} m')

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def make_layout(scene,split,index,seed):
    rng=random.Random(seed);sc=copy.deepcopy(scene)
    swap=False
    # The left shoe belongs in the far row (+Y), the right shoe in the near row (-Y).
    # Robot bases are at Y=-0.45 m; keep the anatomical asset assignment unchanged.
    # Leave room for tracking error while the second shoe descends beside the first.
    # Both final shoe footprints still retain about 1 cm clearance to the inner walls.
    target_rows={'left':float(scene['objects']['right']['target_position'][1])+.026,
                 'right':float(scene['objects']['left']['target_position'][1])-.013}
    for side in ('left','right'):
        obj=sc['objects'][side]
        asset_id=side
        obj['usd']=str((HERE/'assets'/f'{asset_id}.usda').resolve())
        obj['asset_id']=asset_id;obj['workspace_side']=side
        offset=0 if side=='left' else 9
        x_range=SOURCE_X_RANGES_M[side];y_range=SOURCE_Y_RANGES_M[side]
        x=x_range[0]+(x_range[1]-x_range[0])*((index*7+offset)%25+rng.random())/25
        y=y_range[0]+(y_range[1]-y_range[0])*((index*11+offset)%25+rng.random())/25
        yaw_low,yaw_high=SOURCE_YAW_RANGES_DEG[side]
        yaw=yaw_low+(yaw_high-yaw_low)*((index*13+offset)%25+rng.random())/25
        obj['pos'][0]=round(-x if side=='left' else x,4)
        obj['pos'][1]=round(y,4)
        obj['yaw_deg']=round(yaw,2)
        # The box is only 30 cm long; final targets retain the proven left-pointing pose.
        dx=rng.uniform(-.003,.003) if index else 0.
        dy=rng.uniform(-.002,.002) if index else 0.
        obj['target_position'][0]=round(obj['target_position'][0]+dx,4)
        obj['target_position'][1]=round(target_rows[side]+dy,4)
        obj['target_yaw_deg']=180.
    sc['collection_plan']={'split':split,'episode_id':index,'seed':seed,
        'shoe_assets_swapped':swap,'layout_policy':'stratified positions beside shoebox with 8-15 cm footprint gap and shoe-clutter clearance; fixed shoe box; toe left',
        'target_row_assignment':{'left':'far_positive_y','right':'near_negative_y'},
        'source_x_ranges_m':{side:list(bounds) for side,bounds in SOURCE_X_RANGES_M.items()},
        'source_y_ranges_m':{side:list(bounds) for side,bounds in SOURCE_Y_RANGES_M.items()},
        'source_yaw_ranges_deg':{side:list(bounds) for side,bounds in SOURCE_YAW_RANGES_DEG.items()},
        'minimum_pickup_gap_m':MIN_SHOE_BOX_GAP_M,
        'maximum_pickup_gap_m':MAX_SHOE_BOX_GAP_M,
        'final_target_jitter_m':{'x':.003,'y':.002}}
    return sc

def clutter_specs(rng,inventory,catalog_sha256,top,shoes,box_far_edge_y):
    chosen=rng.sample(list(POOL_IDS),10)
    chosen.sort(key=lambda n:math.hypot(*inventory[n]['size_m'][:2]),reverse=True)
    specs=[]
    for name in chosen:
        asset=inventory[name];size=[float(v) for v in asset['size_m']]
        radius=math.hypot(size[0],size[1])/2
        for _ in range(2000):
            # Keep clutter on the far side of the box, away from both shoe
            # pickup areas on its left and right.
            x,y=rng.uniform(-.51,.51),rng.uniform(.27,.47)
            if abs(x)+radius>.66 or y+radius>.51:continue
            if y-radius<box_far_edge_y+.015:continue
            # Keep the box and both shoe pickup footprints clear.
            dx=max(abs(x)-.158,0.);dy=max(abs(y-.02)-.143,0.)
            if math.hypot(dx,dy)<radius+.035:continue
            if any(math.hypot(x-o['pos'][0],y-o['pos'][1])<radius+.14+MIN_SHOE_CLUTTER_GAP_M for o in shoes.values()):continue
            if any(math.hypot(x-o['pos_xy_m'][0],y-o['pos_xy_m'][1])<radius+o['radius_xy_m']+.018 for o in specs):continue
            break
        else:raise ValueError('No safe visible clutter location for '+name)
        x,y=round(x,4),round(y,4)
        yaw=round(rng.uniform(-180,180),2)
        # No size multiplier: use the physical dimensions in the shared catalog.
        spec={'name':name,'role':'distractor','category':'icl010_clutter_'+name,
              'usd':asset['resolved_path'],'asset_sha256':asset['sha256'],'pos_xy_m':[x,y],
              'yaw_deg':yaw,'initial_z_m':top,'extents_m':size,'scale':[1.,1.,1.],
              'physics':'visual_only_no_collision','radius_xy_m':radius,'asset_catalog_sha256':catalog_sha256,
              'catalog_size_m':size,'planner_box':{'center_m':[x,y,top+size[2]/2+.003],
              'dims_m':[2*radius+.015,2*radius+.015,size[2]+.015]}}
        if not Path(spec['usd']).is_file():raise FileNotFoundError(spec['usd'])
        specs.append(spec)
    return specs

def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--out',type=Path,default=ROOT/'native_tasks/out/icl010_collection_plan_v1')
    ap.add_argument('--seed',type=int,default=10101106)
    args=ap.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    (out/'configs/clean').mkdir(parents=True);(out/'configs/hard').mkdir(parents=True)
    base=yaml.safe_load((HERE/'scene_icl010.yml').read_text())
    for key in ('robots','cameras','table','camera_stand','initial_pose_override'):
        base.pop(key,None)
    bundle=load_task_bundle()
    assert float(bundle['collection_profile']['physics_dt_s'])==float(bundle['common']['physics']['dt_s'])
    assert int(bundle['collection_profile']['fps'])==int(bundle['common']['cameras']['fps'])
    LIGHTS={name:bundle['collection_profile']['lighting']['colors'][name] for name in ('white','red','green','blue')}
    assert bundle['collection_profile']['collection']['episodes_per_split']=={'clean':75,'hard':75}
    profile_frozen=out/'collection_profile_frozen.yml';profile_frozen.write_text(bundle['collection_profile_input'])
    frozen=out/'franka_frozen.yml';frozen.write_bytes(Path(bundle['common']['_source']).read_bytes())
    resources=out/'shared_resources_frozen.json';resources.write_bytes(Path(bundle['resources_source']).read_bytes())
    catalog_path=Path(bundle['resources']['hard_distractors']['catalog'])
    catalog=load_distractor_catalog(catalog_path)
    if catalog['sha256']!=bundle['resources']['hard_distractors']['catalog_sha256']:raise ValueError('Shared resource catalog hash mismatch')
    inventory={a['id']:a for a in catalog['assets']}
    if set(POOL_IDS)-set(inventory):raise ValueError('Missing shared physical assets')
    pool=build_task_clutter_pool('ICL010_place_dual_shoes',train_ids=POOL_IDS,eval_ids=POOL_IDS,
                                 pool_size=15,seed=args.seed,catalog_path=catalog_path)
    (out/'clutter_pool.json').write_text(json.dumps(pool,indent=2)+'\n')
    top=table_top_z(bundle['common']);entries=[]
    styles=list(STYLES)*4+[STYLES[3]]
    rng=random.Random(args.seed);rng.shuffle(styles)
    # User-requested 25+25 slots: scale the public 75+75 lighting quotas while
    # retaining white:RGB = 1:1 overall and balanced colors per table style.
    clean_lights=['white']*13+['red']*4+['green']*4+['blue']*4
    rng.shuffle(clean_lights)
    if clean_lights[0]!='white':
        i=clean_lights.index('white');clean_lights[0],clean_lights[i]=clean_lights[i],clean_lights[0]
    i=styles.index('beige');styles[0],styles[i]=styles[i],styles[0]
    hard_lights=[None]*25
    missing_colors=iter(['red','red','green','green','blue'])
    for style in STYLES:
        indices=[i for i,value in enumerate(styles) if value==style]
        rng.shuffle(indices)
        colors=['red','green','blue']
        if len(indices)==4:colors.remove(next(missing_colors))
        assert len(indices)==len(colors)+2
        for index in indices[:2]:hard_lights[index]='white'
        rng.shuffle(colors)
        for index,color in zip(indices[2:],colors):hard_lights[index]=color
    assert Counter(hard_lights)=={'white':12,'red':4,'green':4,'blue':5}
    if hard_lights[0]!='white':
        j=next(i for i,x in enumerate(styles) if x==styles[0] and hard_lights[i]=='white')
        hard_lights[0],hard_lights[j]=hard_lights[j],hard_lights[0]
    for split in ('clean','hard'):
        for index in range(25):
            seed=args.seed+(0 if split=='clean' else 100000)+index*1009
            sc=make_layout(base,split,index,seed)
            style='clean' if split=='clean' else styles[index]
            light=(clean_lights if split=='clean' else hard_lights)[index]
            names=[]
            sc['lights']={'active':0,'presets':[{'name':'icl010_public_'+light,'type':'dome',
                'texture':'Background/brown_photostudio_02_4k.hdr','intensity':1000.,
                'color_rgb':LIGHTS[light],'color_name':light}]}
            sc['collection_plan']['light_color']=light
            if split=='hard':
                box_far_edge_y=sc['shoebox']['center_xy_m'][1]+sc['shoebox']['inner_size_xy_m'][1]/2+sc['shoebox']['wall_thickness_m']
                sc['distractors']=clutter_specs(random.Random(seed+777),inventory,catalog['sha256'],top,sc['objects'],box_far_edge_y)
                names=[o['name'] for o in sc['distractors']]
                sc['hard_randomization']={'table_style':style,'light_color':light,
                    'clutter_names':names,'shared_asset_catalog':str(catalog_path),
                    'shared_asset_catalog_sha256':catalog['sha256'],'clutter_pool_sha256':pool['pool_sha256'],
                    'clutter_scale_policy':'catalog dimensions, unit scale, ten visual-only objects',
                    'clutter_region':'far side of shoebox, never in either shoe pickup side band',
                    'clutter_clearance_policy':'initial shoe-clutter clearance only; no carry-path clearance gate'}
            validate_pickup_clearance(sc)
            cfg=out/'configs'/split/f'episode_{index:03d}.yml';cfg.write_text(yaml.safe_dump(sc,sort_keys=False))
            entries.append({'split':split,'episode_id':index,'seed':seed,'config':str(cfg),
                'config_sha256':sha(cfg),'table_style':style,'light_color':light,
                'shoe_assets_swapped':sc['collection_plan']['shoe_assets_swapped'],
                'clutter_names':names,'left_source':sc['objects']['left']['pos'],
                'right_source':sc['objects']['right']['pos'],
                'left_yaw_deg':sc['objects']['left']['yaw_deg'],
                'right_yaw_deg':sc['objects']['right']['yaw_deg']})
    plan={'task':'ICL010','variant':'robotwin_place_dual_shoes_shoebox','version':1,
          'numbering':'clean0..24;hard0..24','seed':args.seed,'runner':str(HERE/'run_icl010_public.py'),
          'franka_config':str(Path(bundle['common']['_source'])),'franka_config_sha256':sha(bundle['common']['_source']),
          'shared_resources':str(resources),'shared_resources_sha256':sha(resources),
          'collection_profile':str(profile_frozen),'collection_profile_sha256':sha(profile_frozen),
          'distractor_catalog':str(catalog_path),'distractor_catalog_sha256':catalog['sha256'],
          'clutter_pool_sha256':pool['pool_sha256'],
          'fps':30,'episode_count':50,'table_style_counts':dict(Counter(e['table_style'] for e in entries if e['split']=='hard')),
          'light_counts':dict(Counter(e['light_color'] for e in entries if e['split']=='hard')),
          'light_counts_by_split':{split:dict(Counter(e['light_color'] for e in entries if e['split']==split)) for split in ('clean','hard')},
          'public_profile_episode_count_override':{'clean':25,'hard':25},
          'clutter_pool':list(POOL_IDS),'clutter_count_per_hard':10,'entries':entries}
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    with (out/'layout50.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(entries[0]));writer.writeheader();writer.writerows(entries)
    print(json.dumps({'plan':str(out/'plan.json'),'clean':25,'hard':25,
       'table_style_counts':plan['table_style_counts'],'light_counts':plan['light_counts']},indent=2))

if __name__=='__main__':main()
