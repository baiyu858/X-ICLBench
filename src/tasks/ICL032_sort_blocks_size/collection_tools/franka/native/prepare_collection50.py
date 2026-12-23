"""Freeze 25 clean + 25 hard ICL032 cases without starting a GPU."""
from pathlib import Path
import sys,json,random,itertools,copy,csv
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent),'/autodl-fs/data/ouziyi/workspace/robodojo','/autodl-fs/data/ouziyi/workspace/RoboDojo']
from franka_config import load_task_bundle,save_task_bundle
from icl032_collection import sha,write_json
from icl032_layout_policy import effective_layout,validate_layout,set_position

def prepare(out,seed):
    bundle=load_task_bundle();common=bundle['common'];profile=bundle['collection_profile']
    out.mkdir(parents=True,exist_ok=False);save_task_bundle(out,bundle)
    source=json.loads((HERE/'configs/reference_layout.json').read_text())
    styles=['red_white_diamond','sage_white_woven','yellow_white_woven','beige','purple','blue']
    colors=list(profile['lighting']['colors']);entries=[];physical=set()
    for si,split in enumerate(['clean','hard']):
        rng=random.Random(seed+si*100000);perms=list(itertools.permutations(range(5)));rng.shuffle(perms)
        for index in range(25):
            case_seed=seed+si*100000+index;case_rng=random.Random(case_seed)
            layout=copy.deepcopy(source)
            for j,obj in enumerate(layout['Rigid']['block']):
                x=[-.20,-.10,0.,.10,.20][perms[index][j]]+case_rng.uniform(-.006,.006)
                y=case_rng.uniform(-.048,-.025)
                set_position(obj,[x,y])
            dx=case_rng.uniform(-.003,.003);dy=case_rng.uniform(-.003,.003)
            for xy in layout['sort_goal']['target_xy'].values():xy[0]+=dx;xy[1]+=dy
            color='white' if split=='clean' else colors[index%len(colors)]
            style='clean' if split=='clean' else styles[index%len(styles)]
            layout['icl032_layout']={'coordinate_frame':'world','seed':case_seed,'split':split,'episode_id':index,'appearance':{'table_style':style,'light_color':color,'seed':case_seed}}
            actual=effective_layout(layout,common);visibility=validate_layout(actual,common)
            target=copy.deepcopy(actual)
            for obj in target['Rigid']['block']:set_position(obj,actual['sort_goal']['target_xy'][obj['label']])
            validate_layout(target,common)
            key=tuple(tuple(o['default_pos'][:2]) for o in layout['Rigid']['block']);assert key not in physical;physical.add(key)
            path=out/'layouts'/split/f'episode_{index:03d}.json';write_json(path,layout)
            entries.append({'split':split,'episode_id':index,'seed':case_seed,'layout':str(path),'layout_sha256':sha(path),'table_style':style,'light_color':color,'visibility':visibility})
    from shared_runtime.asset_paths import official_object_paths
    files=[*HERE.glob('*.py'),HERE/'run_demo.sh',*HERE.glob('configs/*'),Path(bundle['collection_profile_source']),Path(common['_source']),Path(bundle['resources_source'])]
    files+=list((HERE.parent/'franka_config').glob('*.py'))
    files+=[Path('/autodl-fs/data/ouziyi/workspace/robodojo/shared_runtime/table_appearance.py')]
    for obj in source['Rigid']['block']:files+=list(official_object_paths(Path('/autodl-fs/data/ouziyi/workspace/RoboDojo'),obj['category'],obj['category_idx']).values())
    requirements=['25 clean: layout only; 25 hard: layout, six tablecloth styles and four shared light presets','Each split numbered 000-024; frozen layout and seed retained on retry','Shared hardware, robot USD with wrist cameras, ICL010-style head stand','Shared collection profile: 250Hz/30FPS, nearest actual physics tick, absolute and recording steps','Five synchronized RGB/depth/pose streams, Franka 7+2 joints and 9D targets, float32 state','Measured panda_hand TCP and wrist transform reconstruction checked per frame','Central whole-footprint/head-frustum visibility; rendered clean/hard pilots before expansion','Real grasp/lift/place, descending order, release/home/stability and output/storage validation','Source/config/asset hashes and snapshots; no accepted historical pilot reused','Resource guarded launch, RSS stop85GiB, host admission48GiB/runtime32GiB; pause on refusal']
    plan={'version':1,'task':'ICL032_sort_blocks_size','seed':seed,'franka_config_sha256':common['_sha256'],'resources_sha256':bundle['resources_sha256'],'collection_profile_sha256':bundle['collection_profile_sha256'],'file_sha256':{str(f):sha(f) for f in sorted(set(files)) if f.is_file()},'entries':entries,'requirements':requirements,'pilots':['clean:000','hard:000'],'hard_scope':'layout + tablecloth + shared lighting','extra_clutter':False}
    write_json(out/'plan.json',plan);write_json(out/'requirements.json',requirements)
    with (out/'cases.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['split','episode_id','seed','table_style','light_color','layout','layout_sha256']);w.writeheader();w.writerows({k:r[k] for k in w.fieldnames} for r in entries)
    print(json.dumps({'plan':str(out/'plan.json'),'cases':len(entries),'clean':25,'hard':25,'full_footprints_passed':True},indent=2))
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser(__doc__);a.add_argument('--out',type=Path,default=HERE/'collection_plan50_v1');a.add_argument('--seed',type=int,default=32081108);args=a.parse_args();prepare(args.out.resolve(),args.seed)
