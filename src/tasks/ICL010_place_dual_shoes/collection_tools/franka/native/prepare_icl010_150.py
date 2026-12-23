"""Freeze 75 clean + 75 hard ICL010 shoebox layouts, numbered 000..074 per split."""
import argparse, copy, csv, hashlib, json, math, random, sys
from collections import Counter
from pathlib import Path
from icl010_layout_geometry import shoe_box_outline_gap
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
COUNT=75
MIN_SHOE_BOX_GAP_M=.08
MAX_SHOE_BOX_GAP_M=.10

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
        gap=shoe_box_outline_gap(obj,box)
        if not MIN_SHOE_BOX_GAP_M<=gap<=MAX_SHOE_BOX_GAP_M:
            raise ValueError(f'{side} shoe-box pickup gap {gap:.4f} m outside '
                             f'[{MIN_SHOE_BOX_GAP_M:.3f}, {MAX_SHOE_BOX_GAP_M:.3f}] m')
        if xy[1]>box['center_xy_m'][1]+box_half[1]+1e-9:
            raise ValueError('Initial shoe center Y exceeds the box maximum outer Y')
    for clutter in scene.get('distractors',[]):
        if clutter['pos_xy_m'][1]-clutter['radius_xy_m'] < box['center_xy_m'][1]+box_half[1]+.015-1e-9:
            raise ValueError('Clutter must remain on opposite +Y side beyond box outer edge')


def shoes_overlap(a,b):
    def frame(o):
        t=math.radians(o['yaw_deg']);return ((math.cos(t),math.sin(t)),(-math.sin(t),math.cos(t)))
    af,bf=frame(a),frame(b);delta=[a['pos'][i]-b['pos'][i] for i in (0,1)]
    dot=lambda x,y:sum(u*v for u,v in zip(x,y))
    for axis in (*af,*bf):
        radius=sum(h*abs(dot(axis,u)) for h,u in zip((.13,.050537),af))
        radius+=sum(h*abs(dot(axis,u)) for h,u in zip((.13,.050537),bf))
        if abs(dot(delta,axis))>=radius:return False
    return True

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
        box=sc['shoebox'];cx,cy=box['center_xy_m']
        bh=[size/2+box['wall_thickness_m'] for size in box['inner_size_xy_m']]
        # Proposal bounds derive only from the box-distance limit and shoe dimensions.
        # No anatomical-side, old source-strip, yaw-sector or minimum clutter gap.
        reach=.14+MAX_SHOE_BOX_GAP_M
        for _ in range(100000):
            yaw=round(rng.uniform(-180,180),2)
            xy=[round(rng.uniform(cx-bh[0]-reach,cx+bh[0]+reach),4),
                round(rng.uniform(cy-bh[1]-reach,cy+bh[1]),4)]
            gap=shoe_box_outline_gap({'pos':xy,'yaw_deg':yaw},box)
            if not MIN_SHOE_BOX_GAP_M<=gap<=MAX_SHOE_BOX_GAP_M:continue
            obj['pos']=[*xy,obj['pos'][2]];obj['yaw_deg']=yaw
            if side=='right' and shoes_overlap(sc['objects']['left'],obj):continue
            obj['initial_shoebox_gap_m']=round(gap,10)
            break
        else:raise RuntimeError('No physically non-overlapping shoe sample')
        # The box is only 30 cm long; final targets retain the proven left-pointing pose.
        dx=rng.uniform(-.003,.003) if index else 0.
        dy=rng.uniform(-.002,.002) if index else 0.
        obj['target_position'][0]=round(obj['target_position'][0]+dx,4)
        obj['target_position'][1]=round(target_rows[side]+dy,4)
        obj['target_yaw_deg']=180.
    sc['collection_plan']={'split':split,'episode_id':index,'seed':seed,
        'shoe_assets_swapped':swap,'layout_policy':'independent uniform XY/yaw rejection sampling; oriented outer-rectangle gap 8-10cm; initial center Y <= maximum box outer Y; full-turn yaw; no side strips',
        'target_row_assignment':{'left':'far_positive_y','right':'near_negative_y'},
        'source_y_max_m':cy+bh[1],
        'source_y_bound_reference':'initial shoe center; box max-Y outer contour',
        'gap_metric':'minimum edge distance: yaw-rotated 0.260x0.101074m shoe outer rectangle to shoebox outer rectangle',
        'clutter_y_policy':'opposite +Y side; entire clutter footprint beyond box maximum outer Y; shoe center Y upper bound does not apply to clutter',
        'source_yaw_ranges_deg':{side:[-180,180] for side in ('left','right')},
        'physical_initialization':'shoe oriented footprints must not interpenetrate',
        'clean_hard_pose_pairing':False,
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
            # Leave a rounding margin before recording four-decimal positions.
            if any(rectangle_gap([x,y],[radius,radius],o['pos'][:2],shoe_xy_half_extents(o['yaw_deg']))<=0 for o in shoes.values()):continue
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
    rng=random.Random(args.seed)
    styles=list(STYLES)*12+list(STYLES)[:3]
    rng.shuffle(styles)
    i=styles.index('beige');styles[0],styles[i]=styles[i],styles[0]
    clean_lights=['white']*COUNT
    hard_lights=[None]*COUNT
    thirteen_styles=[style for style in STYLES if styles.count(style)==13]
    rng.shuffle(thirteen_styles)
    white_seven_style=thirteen_styles[0]
    seven_color_styles=thirteen_styles[1:]
    rng.shuffle(seven_color_styles)
    extra_color={seven_color_styles[0]:'green',seven_color_styles[1]:'blue'}
    for style in STYLES:
        indices=[i for i,value in enumerate(styles) if value==style]
        rng.shuffle(indices)
        white_count=7 if style==white_seven_style else 6
        for index in indices[:white_count]:hard_lights[index]='white'
        colors=['red','green','blue']*2
        if style in extra_color:colors.append(extra_color[style])
        rng.shuffle(colors)
        assert len(colors)==len(indices)-white_count
        for index,color in zip(indices[white_count:],colors):hard_lights[index]=color
    assert Counter(hard_lights)=={'white':37,'red':12,'green':13,'blue':13}
    assert Counter(styles)==dict(Counter(styles))
    if hard_lights[0]!='white':
        j=next(i for i,x in enumerate(styles) if x==styles[0] and hard_lights[i]=='white')
        hard_lights[0],hard_lights[j]=hard_lights[j],hard_lights[0]
    for split in ('clean','hard'):
        for index in range(COUNT):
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
                    'clutter_region':'opposite +Y side of shoebox; footprint beyond box max-Y; no shoe Y upper bound on clutter',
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
    plan={'task':'ICL010','variant':'robotwin_place_dual_shoes_shoebox','version':3,
          'gap_limits_m':[MIN_SHOE_BOX_GAP_M,MAX_SHOE_BOX_GAP_M],
          'gap_metric':'yaw_rotated_shoe_outer_rectangle_to_box_outer_rectangle',
          'clutter_y_policy':'opposite_positive_y_beyond_box_outer_edge',
          'numbering':'clean0..74;hard0..74','seed':args.seed,'runner':str(HERE/'run_icl010_public.py'),
          'franka_config':str(Path(bundle['common']['_source'])),'franka_config_sha256':sha(bundle['common']['_source']),
          'shared_resources':str(resources),'shared_resources_sha256':sha(resources),
          'collection_profile':str(profile_frozen),'collection_profile_sha256':sha(profile_frozen),
          'distractor_catalog':str(catalog_path),'distractor_catalog_sha256':catalog['sha256'],
          'clutter_pool_sha256':pool['pool_sha256'],
          'fps':30,'episode_count':150,'table_style_counts':dict(Counter(e['table_style'] for e in entries if e['split']=='hard')),
          'light_counts':dict(Counter(e['light_color'] for e in entries if e['split']=='hard')),
          'light_counts_by_split':{split:dict(Counter(e['light_color'] for e in entries if e['split']==split)) for split in ('clean','hard')},
          'public_profile_episode_count_override':{'clean':75,'hard':75},
          'clutter_pool':list(POOL_IDS),'clutter_count_per_hard':10,'entries':entries}
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    with (out/'layout150.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(entries[0]));writer.writeheader();writer.writerows(entries)
    print(json.dumps({'plan':str(out/'plan.json'),'clean':75,'hard':75,
       'table_style_counts':plan['table_style_counts'],'light_counts':plan['light_counts']},indent=2))

if __name__=='__main__':main()
