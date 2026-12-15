from pathlib import Path
import sys,json,random,copy,math,csv,hashlib
import numpy as np
from collections import Counter
r=Path('/data0/kangning/icl036_pilot196_20261115/runtime/workspace/franka_validation_kn');sys.path[:0]=[str(r),str(r/'native_tasks/icl010')]
from franka_config import load_config,camera_scene_config,sorting_table_config
from prepare_icl010_layout50 import visible_box,STYLES
c=load_config();base=json.loads((r/'ICL036_organize_table/configs/tableware_sorting_physical_demo.json').read_text());table=sorting_table_config(c);top=table['surface_z_m']
src=r/'native_tasks/out/ICL053_coffee_near_cabinet_plan/plan.json';rows=json.loads(src.read_text());pool={};lights={}
for e in rows:
 l=e['lighting']
 if l.get('color_name') in ('red','green','blue'):lights[l['color_name']]=l
 for o in e['objects']:
  if o.get('category','').startswith('icl053_clutter_') and o['name']!='cup':pool[o['name']]=o
out=r/'ICL036_organize_table/out/layout50_proposal_20261101';out.mkdir(exist_ok=True);(out/'configs').mkdir(exist_ok=True);(out/'franka_frozen.yml').write_text(c['_input_yaml'])
rng=random.Random(361101);styles=STYLES*4+[STYLES[0]];colors=['red']*9+['green']*8+['blue']*8;rng.shuffle(styles);rng.shuffle(colors)
entries=[]
for idx in range(1,51):
 seed=361101+1009*idx;rr=random.Random(seed);sc=copy.deepcopy(base);sc['seed']=seed;sc['table']=table;hard=idx>25
 for obj in sc['objects']:
  obj['initial'][0]+=round(rr.uniform(-.015,.015),4);obj['initial'][1]+=round(rr.uniform(-.015,.015),4)
 clutter=[]
 for z in sc['target_regions'].values():z['center_xy'][1]=.02;z['half_extent_xy'][1]=.10
 if hard:
  for name in rr.sample(sorted(pool),3):
   o=copy.deepcopy(pool[name]);rad=o['radius_xy_m'];h=o['extents_m'][2];assert Path(o['usd']).is_file()
   for attempt in range(3000):
    x=rr.uniform(-.62+rad,.62-rad);y=rr.uniform(.15+rad,.30-rad)
    if y+rad>table['center_m'][1]+table['depth_m']/2-.02:continue
    if not visible_box({'cameras':camera_scene_config(c)},[x,y,top+h/2+.004],[2*rad,2*rad,h+.008]):continue
    if any(np.linalg.norm(np.array([x,y])-d['pos_xy_m'])<rad+d['radius_xy_m']+.05 for d in clutter):continue
    break
   else:raise RuntimeError('No visible separated clutter placement: '+name+' episode '+str(idx))
   o.update(pos_xy_m=[round(x,4),round(y,4)],yaw_deg=round(rr.uniform(-180,180),2),initial_z_m=o['initial_z_m']+top-.765,planner_box={'dims_m':[2*rad+.02,2*rad+.02,h+.03],'center_m':[x,y,top+h/2]})
   clutter.append(o)
 sc['distractors']=clutter
 sc['hard_randomization']={'table_style':styles[idx-26] if hard else 'clean','lighting':copy.deepcopy(lights[colors[idx-26]]) if hard else None}
 sc['collection_plan']={'episode_id':idx,'split':'hard' if hard else 'clean','seed':seed,'proposal_only':True,'runtime_integration_verified':False,'common_sha256':c['_sha256']}
 p=out/'configs'/f'episode_{idx:03d}.json';p.write_text(json.dumps(sc,ensure_ascii=False,indent=2)+'\n')
 entries.append({'episode_id':idx,'split':'hard' if hard else 'clean','seed':seed,'table_style':sc['hard_randomization']['table_style'],'light':colors[idx-26] if hard else 'white','clutter':'|'.join(d['name'] for d in clutter),'bowl_xy':sc['objects'][0]['initial'][:2],'cup_xy':sc['objects'][1]['initial'][:2],'apple_xy':sc['objects'][2]['initial'][:2],'config':str(p)})
with (out/'layout50.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(entries[0]));w.writeheader();w.writerows(entries)
result={'task':'ICL036','status':'proposal_pending_review_not_collection_ready','episodes':entries,'common_source':c['_source'],'common_sha256':c['_sha256'],'clutter_source':str(src),'clutter_source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'clutter_pool':sorted(pool),'balance':{'table_styles':dict(Counter(e['table_style'] for e in entries[25:])),'lights':dict(Counter(e['light'] for e in entries[25:]))},'checks':['50 distinct object layouts','25 clean /25 hard','3 distinct clutter objects per hard','clutter footprint above y=0.15; target regions end at y=0.12','clutter boxes visible in head','clutter pair gap >=0.05m'],'pending':['renderer material/light/clutter integration','planner clutter obstacles','runtime arm/carried-object clearance and clutter displacement checks','native reachability and physical pilots','user table review']}
assert len({str([e['bowl_xy'],e['cup_xy'],e['apple_xy']]) for e in entries})==50
(out/'plan.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(out);print(result['balance'])
