from pathlib import Path
import json,sys,copy,random,hashlib
from collections import Counter
import numpy as np
r=Path('/data0/kangning/workspace/franka_validation_kn/ICL036_organize_table');sys.path[:0]=[str(r.parent),str(r.parent/'native_tasks/icl010')]
from franka_config import load_config,camera_scene_config,sorting_table_config
from prepare_icl010_layout50 import visible_box
src=r.parent/'native_tasks/out/ICL053_20261102_151216_remaining5/ICL053_episode_039';raw=src/'layout.json';cfg=json.loads(raw.read_text())['scene_config'];pool={o['name']:copy.deepcopy(o) for o in cfg['hard_randomization']['objects'] if o.get('role')=='distractor'}
for o in pool.values():
 path=Path(o['usd']);assert path.is_file();assert hashlib.sha256(path.read_bytes()).hexdigest()==o['asset_sha256'],o['name']
common=load_config();top=sorting_table_config(common)['surface_z_m'];dest=r/'out/episode039_clutter_proposal_20261102';dest.mkdir(exist_ok=True);(dest/'franka_frozen.yml').write_text(common['_input_yaml'])
catalog={'exclusive_source':str(src),'source_layout_sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),'assets':list(pool.values()),'excluded_source_targets':['yellow_button'],'count_per_hard':3,'policy':'Exact source USD, scale, dimensions and authored rest orientation; relocate only for ICL036 safe work lanes.'}
(r/'configs/clutter_inventory_episode039.json').write_text(json.dumps(catalog,indent=2)+'\n');(r/'configs/clutter_policy.json').write_text(json.dumps({'active_inventory':'clutter_inventory_episode039.json','proposal':str(dest/'plan.json'),'supersedes':'19-category rich_v3 candidate pool','count_per_hard':3},indent=2)+'\n')
counts=Counter();entries=[];groups=[['xylophone','potato','green_button'],['mango','peach','brown_block'],['small_pumpkin','tomato','strawberry']]
for i in range(1,26):
 rr=random.Random(39036+i);old=r/'out/richer_clutter_proposal_20261102'/f'hard_{i:03d}.json';sc=json.loads(old.read_text());names=groups[i-1] if i<=3 else sorted(pool,key=lambda n:(counts[n],rr.random()))[:3];clutter=[]
 for name in sorted(names,key=lambda n:max(pool[n]['extents_m'][:2]),reverse=True):
  o=copy.deepcopy(pool[name]);dims=np.array(o['extents_m']);half=dims[:2]/2
  for attempt in range(10000):
   xy=np.array([rr.uniform(-.60+half[0],.60-half[0]),rr.uniform(.15+half[1],.39-half[1])])
   if not visible_box({'cameras':camera_scene_config(common)},[*xy,top+dims[2]/2+.003],(dims+.006).tolist()):continue
   if any(np.linalg.norm(np.maximum(np.abs(xy-np.array(p['pos_xy_m']))-half-np.array(p['extents_m'][:2])/2,0))<.05 for p in clutter):continue
   break
  else:raise RuntimeError('Cannot safely place '+name)
  o.update(pos_xy_m=xy.tolist(),initial_z_m=float(o['initial_z_m'])+top-.765,planner_box={'center_m':[*xy,top+dims[2]/2],'dims_m':(dims+.02).tolist()});clutter.append(o);counts[name]+=1
 sc['distractors']=clutter;sc['instruction']='Place only the designated bowl, cup and apple into their category regions. Leave every distractor, including other produce, untouched. Return both arms home.'
 sc['collection_plan'].update(episode_id=i,proposal_only=True,clutter_revision='exact_ICL053_episode039',clutter_source=str(src));path=dest/f'hard_{i:03d}.json';path.write_text(json.dumps(sc,indent=2)+'\n');entries.append({'episode_id':i,'clutter':names,'config':str(path)})
result={'source':str(src),'inventory_size':len(pool),'frequencies':counts,'episodes':entries,'status':'proposal_pending_native_physics_validation','checks':['all exact source asset SHA256 matched','no asset resizing','head-frustum and initial gap checks passed'],'count_per_hard':3};(dest/'plan.json').write_text(json.dumps(result,indent=2)+'\n');print('PASS',len(pool),'source distractors; 25 replacement proposals.');print('first groups:',groups);print('frequency:',dict(counts))
