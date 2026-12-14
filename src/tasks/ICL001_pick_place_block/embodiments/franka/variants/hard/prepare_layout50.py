"""Freeze 25 clean and 25 hard central, visible ICL001 layouts; no collection."""
import argparse,copy,csv,hashlib,json,math,random,sys
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),str(HERE),'/autodl-fs/data/ouziyi/workspace/robodojo','/autodl-fs/data/ouziyi/workspace/RoboDojo']
from franka_config import load_config,save_snapshot,table_top_z
from icl001_layout_policy import all_objects,effective_layout,object_bounds,set_position,validate_layout,POLICY_VERSION
STYLES=('red_white_diamond','sage_white_woven','yellow_white_woven','beige','purple','blue')
LIGHTS={'red':[1.,.45,.45],'green':[.45,1.,.45],'blue':[.45,.45,1.],'white':[1.,1.,1.]}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def yaw_quat(q,theta):
    w,x,y,z=q;c=math.cos(theta/2);s=math.sin(theta/2)
    return [c*w-s*z,c*x-s*y,c*y+s*x,c*z+s*w]

def make_case(base,common,index,split,seed,style,light):
    rng=random.Random(seed);top=table_top_z(common)
    for attempt in range(3000):
        layout=copy.deepcopy(base);objects=all_objects(layout)
        # 5x5 stratification gives every clean source cell exactly one episode.
        x=[-.242,-.218,-.194,-.170,-.146][index%5]+rng.uniform(-.003,.003)
        if common['robot']['single_arm']=='right':x=-x
        y=[-.040,-.010,.020,.050,.080][index//5]+rng.uniform(-.003,.003)
        set_position(objects['target'],[x,y],top)
        plate_x=[-.022,-.011,0.,.011,.022][(index*3)%5]
        plate_y=[-.155,-.145,-.135,-.125,-.115][(index*2+index//5)%5]
        set_position(objects['green_plate'],[plate_x,plate_y],top)
        # Scatter distractors through different central configurations; never use side lanes.
        extras=[]
        if split=='hard':
            inventory=json.loads((HERE.parent/'native_tasks/assets/icl053_hard_clutter/inventory.json').read_text())
            sizes={'can':.066,'bottle':.050,'bread':.100,'cup':.075,'donut':.085,'chocolate_bar':.105}
            for j,asset in enumerate(inventory):
                name=asset['name'];source=asset['source_extents_m'];measure=max(source[:2]) if name in ('can','bottle') else max(source)
                factors=[sizes[name]/measure]*3
                if name=='can':factors[2]=.1152/source[2]
                low=asset['source_bbox_min_m'];high=[lo+span for lo,span in zip(low,source)]
                obj=copy.deepcopy(objects['target']);obj.update(label=f'distractor_{5+j}',category=name,category_idx=int(asset['variant']),
                    usd_path=asset['usd'],scale=factors,visual={},default_ori=yaw_quat([1,0,0,0],math.radians(rng.uniform(-70,70))),
                    physics={'type':'rigid','mass':max(.01,asset['source_mass_kg']*math.prod(factors)),'static_friction':.6,'dynamic_friction':.5,'restitution':.05},
                    _bbox_vertices=[[x,y,z] for x in (low[0],high[0]) for y in (low[1],high[1]) for z in (low[2],high[2])])
                obj['default_ori']=yaw_quat([1,0,0,0],math.radians(rng.choice([0,90]) if name in ('bread','chocolate_bar') else 0))
                obj['qpos']=obj['default_ori'].copy()
                for key in ('prim_path','inst_name'):obj.pop(key,None)
                layout['Rigid'].setdefault(name,[]).append(obj);extras.append(obj['label'])
        occupied=[objects['target'],objects['green_plate']]
        distractors=[o for label,o in all_objects(layout).items() if label.startswith('distractor_')]
        # Tall/larger assets get first choice; remaining positions use rejection sampling.
        rng.shuffle(distractors)
        distractors.sort(key=lambda o: math.prod(object_bounds({**o,'default_pos':[0,0,0]})[1]-object_bounds({**o,'default_pos':[0,0,0]})[0]),reverse=True)
        failed=False
        import numpy as np
        for obj in distractors:
            if split=='hard' and obj['category'].startswith('ego2sim_fruit_'):
                obj['default_ori']=yaw_quat(obj['default_ori'],math.radians(rng.uniform(-15,15)));obj['qpos']=obj['default_ori'].copy()
            for trial in range(600):
                if obj['category']=='ego2sim_fruit_grapes':
                    x=rng.uniform(.115,.205)*(1 if common['robot']['single_arm']=='left' else -1);y=rng.uniform(.005,.105)
                else:x=rng.uniform(-.245,.245);y=rng.uniform(.10,.395)
                set_position(obj,[x,y],top)
                low,high=object_bounds(obj)
                if low[0]<-.279 or high[0]>.279 or high[1]>.44:continue
                if obj['category'] in ('bottle','can') and y<.245:continue
                clear=True
                for other in occupied:
                    a,b=object_bounds(other)
                    gap=float(np.linalg.norm(np.maximum(np.maximum(low[:2]-b[:2],a[:2]-high[:2]),0)))
                    if gap < (.065 if other['label']=='target' else .022):clear=False;break
                if clear:
                    try:validate_layout({'Rigid':{'candidate':[obj]}},common,check_gap=False)
                    except ValueError:continue
                    occupied.append(obj);break
            else:failed=True;break
        if failed:continue
        appearance={'table_style':style,'light_color':light,'light_color_rgb':LIGHTS.get(light,[1.,1.,1.]),'intensity':1000.,'seed':seed}
        layout['icl001_layout']={'coordinate_frame':'world','policy':POLICY_VERSION,'split':split,'episode_id':index,'seed':seed,
            'source_cell':[index%5,index//5],'extra_distractors':extras,'appearance':appearance}
        try:
            checks=validate_layout(layout,common)
            # Keep finger/palm approach room around the target.
            a,b=object_bounds(objects['target'])
            for label,obj in all_objects(layout).items():
                if not label.startswith('distractor_'):continue
                c,d=object_bounds(obj)
                import numpy as np
                gap=float(np.linalg.norm(np.maximum(np.maximum(a[:2]-d[:2],c[:2]-b[:2]),0)))
                if gap<.05:raise ValueError('Insufficient grasp clearance')
            return layout,checks,attempt+1
        except ValueError:
            continue
    raise RuntimeError(f'Cannot sample {split}:{index:03d}')

def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--out',type=Path,default=HERE/'collection_plan_v2');parser.add_argument('--seed',type=int,default=10011106);parser.add_argument('--franka-config',type=Path);parser.add_argument('--resume',action='store_true')
    args=parser.parse_args();common=load_config(args.franka_config);out=args.out.resolve();out.mkdir(parents=True,exist_ok=args.resume)
    save_snapshot(out,common)
    base=effective_layout(json.loads((HERE/'configs/reference_layout.json').read_text()),common)
    styles=list(STYLES)*4+['beige'];lights=['red']*6+['green']*6+['blue']*6+['white']*7
    rng=random.Random(args.seed);rng.shuffle(styles);rng.shuffle(lights)
    # Pattern + red lighting pilot tests both new appearance branches.
    i=styles.index('red_white_diamond');styles[0],styles[i]=styles[i],styles[0]
    i=lights.index('red');lights[0],lights[i]=lights[i],lights[0]
    # Cover every cloth x RGB/white combination once, plus one beige/white case.
    for style in STYLES:
        indices=[i for i,value in enumerate(styles) if value==style]
        colors=['red','green','blue','white']+(['white'] if len(indices)==5 else [])
        rng.shuffle(colors)
        if 0 in indices:
            j=colors.index('red');colors[0],colors[j]=colors[j],colors[0]
        for i,color in zip(indices,colors):lights[i]=color
    entries=[]
    for split in ('clean','hard'):
        (out/'layouts'/split).mkdir(parents=True,exist_ok=args.resume)
        for index in range(25):
            seed=args.seed+(100000 if split=='hard' else 0)+1009*index
            style,light=('clean','native') if split=='clean' else (styles[index],lights[index])
            existing=out/'layouts'/split/f'episode_{index:03d}.json'
            if args.resume and existing.exists():
                layout=json.loads(existing.read_text());checks=validate_layout(layout,common);attempts=0
                layout['icl001_layout']['appearance'].update(table_style=style,light_color=light,light_color_rgb=LIGHTS.get(light,[1.,1.,1.]))
            else:
                layout,checks,attempts=make_case(base,common,index,split,seed,style,light)
            path=out/'layouts'/split/f'episode_{index:03d}.json'
            encoded=json.dumps(layout,indent=2)+'\n'
            if not path.exists() or path.read_text()!=encoded:path.write_text(encoded)
            checks_path=path.with_suffix('.checks.json');checks_path.write_text(json.dumps(checks,indent=2)+'\n')
            objects=all_objects(layout)
            entries.append({'split':split,'episode_id':index,'seed':seed,'layout':str(path),'layout_sha256':sha(path),
                'target_xyz_m':objects['target']['default_pos'],'plate_xyz_m':objects['green_plate']['default_pos'],
                'grapes_xyz_m':objects['distractor_0']['default_pos'],'distractor_count':len(objects)-2,
                'table_style':style,'light_color':light,'minimum_pair_gap_m':checks['minimum_pair_footprint_gap_m'],
                'sampling_attempts':attempts,'static_geometry_passed':True,'gpu_validated':False})
    plan={'task':'ICL001_pick_place_block','version':2,'status':'designed_static_checked','numbering':'clean/000..024; hard/000..024',
        'seed':args.seed,'episode_count':50,'counts':{'clean':25,'hard':25},'active_arm':common['robot']['single_arm'],
        'franka_config_source':common['_source'],'franka_config_sha256':common['_sha256'],
        'franka_snapshot':'franka_config_input.yml','runner':str(HERE/'run_icl001.py'),
        'visibility_policy':POLICY_VERSION,'clean_variations':['target and plate XY','fruit XY and rear-slot permutation'],
        'hard_variations':['layout','six shared table styles','red/green/blue/white lights','fruit yaw','six ICL053 realistic clutter objects; eleven distractors total'],
        'hard_table_style_counts':dict(Counter(styles)),'hard_light_counts':dict(Counter(lights)),
        'cloth_light_coverage':{style:dict(Counter(lights[i] for i,value in enumerate(styles) if value==style)) for style in STYLES},
        'clutter_inventory':str(HERE.parent/'native_tasks/assets/icl053_hard_clutter/inventory.json'),
        'acceptance':'existing physical lift/place/release/stability/home and synchronized output checks retained; central-footprint policy added',
        'entries':entries}
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    with (out/'layout50.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(entries[0]));writer.writeheader();writer.writerows(entries)
    # The default demo uses the corrected clean layout; the raw reference is retained.
    (HERE/'configs/demo_centered.json').write_text(Path(entries[0]['layout']).read_text())
    print(json.dumps({key:plan[key] for key in ('counts','active_arm','hard_table_style_counts','hard_light_counts')},indent=2))
    print(out/'plan.json')

if __name__=='__main__':main()
