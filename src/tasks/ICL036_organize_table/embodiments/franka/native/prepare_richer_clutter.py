from pathlib import Path
import json,sys,copy,random,math,hashlib
import numpy as np
from collections import Counter
r=Path('/data0/kangning/icl036_pilot196_20261115/runtime/workspace/franka_validation_kn/ICL036_organize_table');sys.path[:0]=[str(r.parent),str(r.parent/'native_tasks/icl010')]
from franka_config import load_config,camera_scene_config,sorting_table_config
from prepare_icl010_layout50 import visible_box
c=load_config();top=sorting_table_config(c)['surface_z_m'];source=r.parent/'native_tasks/out/ICL053_coffee_near_cabinet_plan/plan.json';pool={}
for e in json.loads(source.read_text()):
 for o in e['objects']:
  if o.get('category','').startswith('icl053_clutter_') and o['name']!='cup':pool[o['name']]=dict(o,provenance='ICL053 collection plan')
assets=Path('/data0/ouziyi/workspace/RoboDojo/Assets/Object/RoboDojo/Rigid')
models={'car':'00000','music_player':'00000','toy':'00000','alarm':'00000','camera':'00002','mouse':'00004','cassette':'00000','juice_carton':'00000','chocolate_bag':'00000','glasses':'00000','origami_crane':'00000','game_machine':'00000','bell':'00000','correction_tape':'00000'}
for name,variant in models.items():
 folder=assets/name/variant;m=json.loads((folder/'metadata.json').read_text());usd=folder/'object.usdz';assert usd.is_file()
 ext=np.array(m['geometry']['aligned_bbox']['extents']);scale=min(.105/max(ext),.125/ext[2]);dims=ext*scale
 pool[name]={'name':name,'category':'icl036_clutter_'+name,'usd':str(usd),'scale':[float(scale)]*3,'extents_m':dims.tolist(),'radius_xy_m':float(np.linalg.norm(dims[:2])/2),'mass_kg':float(np.clip(m.get('physics',{}).get('mass') or .1,.03,.4)),'initial_z_m':top+.002,'provenance':'RoboDojo asset added for reference-video category diversity','source_category':name,'source_variant':variant,'source_metadata_sha256':hashlib.sha256((folder/'metadata.json').read_bytes()).hexdigest()}
(r/'configs/clutter_inventory_v2.json').write_text(json.dumps({'assets':list(pool.values()),'excluded':['bowl','cup','fruit'],'reference_video':'session_000.mp4','selection':'Three distinct categories per hard; frequency balanced across 25; first three previews have no repeated category.'},indent=2)+'\n')
out=r/'out/richer_clutter_proposal_20261102';out.mkdir(exist_ok=True);(out/'franka_frozen.yml').write_text(c['_input_yaml']);counts=Counter();entries=[]
first_groups=[['car','camera','chocolate_bar'],['mouse','juice_carton','donut'],['origami_crane','music_player','correction_tape']]
for i in range(1,26):
 rr=random.Random(7136+i);old=r/'out/layout50_proposal_20261101/configs'/f'episode_{i+25:03d}.json';sc=json.loads(old.read_text());sc['table']=sorting_table_config(c)
 if i<=3:
  newer=json.loads((r/'out/layout_review_v2_20261102'/f'hard_{i:03d}.json').read_text());sc['objects']=newer['objects']
 names=first_groups[i-1] if i<=3 else sorted(pool,key=lambda n:(counts[n],rr.random()))[:3]
 clutter=[]
 for name in sorted(names,key=lambda n:pool[n]['extents_m'][2],reverse=True):
  o=copy.deepcopy(pool[name]);rad=o['radius_xy_m'];h=o['extents_m'][2]
  for trial in range(6000):
   x=rr.uniform(-.62+rad,.62-rad);y=rr.uniform(.15+rad,.30-rad)
   if not visible_box({'cameras':camera_scene_config(c)},[x,y,top+h/2+.004],[2*rad,2*rad,h+.008]):continue
   if any(np.linalg.norm(np.array([x,y])-np.array(d['pos_xy_m']))<rad+d['radius_xy_m']+.05 for d in clutter):continue
   break
  else:raise RuntimeError('Cannot place '+name)
  o.update(pos_xy_m=[round(x,4),round(y,4)],yaw_deg=rr.uniform(-180,180),planner_box={'center_m':[x,y,top+h/2],'dims_m':[2*rad+.02,2*rad+.02,h+.03]});clutter.append(o);counts[name]+=1
 sc['distractors']=clutter;sc['collection_plan'].update(episode_id=i,source_episode_id=i+25,clutter_revision='rich_v2',proposal_only=True)
 p=out/f'hard_{i:03d}.json';p.write_text(json.dumps(sc,indent=2)+'\n');entries.append({'episode_id':i,'clutter':names,'config':str(p),'validation':'asset files, metadata, head visibility and initial spacing only; native physics pending'})
(out/'plan.json').write_text(json.dumps({'episodes':entries,'inventory_size':len(pool),'frequencies':counts,'status':'proposal_pending_physical_validation'},indent=2)+'\n')
print('Inventory:',len(pool));print('First three:',first_groups);print('Frequency:',dict(counts))
