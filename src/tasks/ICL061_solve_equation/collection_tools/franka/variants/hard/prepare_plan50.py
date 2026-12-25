"""Prepare paired 25 clean / 25 hard solve_equation layouts; never launch collection."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from collections import Counter,defaultdict

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent)]
from icl061_demo import solve,REPO
from icl061_scene import tabletop_layout,validate_token_support
from icl061_grasp import world_bbox
from icl061_clutter import add_clutter
from franka_config import load_config,save_snapshot
import yaml

STYLES=['red_white_diamond','sage_white_woven','yellow_white_woven','beige','purple','blue']
OPS={'plus':'+','minus':'−','multiplication':'×','division':'÷'}

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
 p=argparse.ArgumentParser(__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);(out/'layouts').mkdir()
 common=load_config();save_snapshot(out,common)
 grasp=yaml.safe_load((HERE/'configs/franka_grasp.yml').read_text())
 if grasp['time_scale']!=2.:raise ValueError('Expected the approved time_scale 2.0')
 (out/'franka_grasp_snapshot.yml').write_text(yaml.safe_dump(grasp,sort_keys=False))
 source_root=REPO/'Assets/Eval_Layout/RoboDojo/arx_x5/0'
 bins=defaultdict(list)
 for file in sorted(source_root.glob('solve_equation_*.json'),key=lambda x:int(x.stem.rsplit('_',1)[1])):
  raw=json.loads(file.read_text());_,answer=solve(raw);bins[answer['missing_mat']].append(file)
 from shared_runtime.asset_paths import official_object_paths
 metadata_cache={};rows=[];counter=0
 shifts=[(-.02,-.01),(-.01,.01),(0.,0.),(.01,-.01),(.02,.01)]
 for missing in ('mat0','mat1','mat2','mat4','mat5'):
  for variant in range(5):
   source=bins[missing][variant%len(bins[missing])]
   layout=tabletop_layout(json.loads(source.read_text()),common)
   # Derived positions are explicit and reproducible; no object state teleport during rollout.
   dx,dy=shifts[variant] if len(bins[missing])<5 else (0.,0.)
   for section in ('Rigid','Geometry'):
    for group in layout.get(section,{}).values():
     for obj in group:
      if obj.get('relative_plane')!='Ground':
       obj['default_pos'][0]+=dx;obj['default_pos'][1]+=dy
   _,answer=solve(layout);bounds={}
   for group in layout.get('Rigid',{}).values():
    for obj in group:
     key=(obj['category'],obj['category_idx'])
     if key not in metadata_cache:
      asset=official_object_paths(REPO,*key);metadata_cache[key]=json.loads(asset['metadata'].read_text())['geometry']['aligned_bbox']['vertices']
     bounds[obj['label']]=world_bbox(metadata_cache[key],obj.get('scale',[1,1,1]),obj['default_pos'],obj['default_ori'])
   validate_token_support(layout,bounds)
   counter+=1;file=out/'layouts'/f'layout_{counter:03d}.json';file.write_text(json.dumps(layout,indent=2)+'\n')
   v=answer['values'];tokens=[str(v.get(i,'□')) for i in (0,1,2)];tokens[1]=OPS.get(v.get(1),'□')
   rhs=str(v.get(4,'□'))+(str(v.get(5,'□')) if 'mat5' in [o.get('label') for group in layout['Geometry'].values() for o in group] else '')
   equation=' '.join(tokens)+' = '+rhs
   base={'pair_id':counter,'layout':str(file),'layout_sha256':digest(file),'source_layout':str(source),
     'source_sha256':digest(source),'derived_translation_xy_m':[dx,dy], 'equation':equation,**answer,
     'franka_config_sha256':common['_sha256'],'robots':['left','right'], 'fps':common['cameras']['fps'],
     'physics_dt_s':common['physics']['dt_s'],'time_scale':2.,'status':'planned','gpu_validated':False}
   for split in ('clean','hard'):
    index=counter-1
    table={'style':'clean'};light={'color_name':'neutral','color_rgb':[1.,1.,1.],'intensity':1000.,'texture':'Background/brown_photostudio_02_4k.hdr'}
    if split=='hard':
     table={'style':STYLES[(counter-1)%6],'seed':61000+counter}
     names=['red','green','blue'];colors=[[1.,.45,.45],[.45,1.,.45],[.45,.45,1.]];j=((counter-1)//6+(counter-1)%3)%3
     light.update(color_name=names[j],color_rgb=colors[j])
    base_task_hash=base['layout_sha256']; extra={}
    if split=='hard':
     hard_layout,clutter=add_clutter(layout,REPO,61000+counter)
     hard_path=out/'layouts'/f'hard_{counter:03d}.json'
     hard_path.write_text(json.dumps(hard_layout,indent=2)+'\n')
     extra={'layout':str(hard_path),'layout_sha256':digest(hard_path),'clutter':clutter,'clutter_count':len(clutter)}
    else:extra={'clutter':[],'clutter_count':0}
    rows.append({**base,**extra,'base_task_layout_sha256':base_task_hash,'episode_id':index,'episode_name':f'ICL061_episode_{index:03d}','split':split,'output_relpath':f'{split}/ICL061_episode_{index:03d}','table':table,'lighting':light})
 rows.sort(key=lambda x:(x['split'],x['episode_id']))
 (out/'plan.json').write_text(json.dumps(rows,indent=2,ensure_ascii=False)+'\n')
 fields=['episode_name','output_relpath','split','pair_id','equation','missing_mat','selected_label','acceptable_labels','table_style','light_color','layout','source_layout','dx_m','dy_m','status']
 with (out/'plan.csv').open('w',newline='',encoding='utf-8-sig') as stream:
  writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
  for r in rows:writer.writerow({k:r[k] for k in fields if k in r}|{'acceptable_labels':'|'.join(r['missing_list']),
   'table_style':r['table']['style'],'light_color':r['lighting']['color_name'],
   'dx_m':r['derived_translation_xy_m'][0],'dy_m':r['derived_translation_xy_m'][1]})
 assert len(rows)==50 and Counter(r['split'] for r in rows)=={'clean':25,'hard':25}
 for pair in range(1,26):
  c,h=[r for r in rows if r['pair_id']==pair]
  assert c['base_task_layout_sha256']==h['base_task_layout_sha256']
 manifest={'task':'ICL061','total':50,'splits':dict(Counter(r['split'] for r in rows)),
  'blank_counts_per_split':dict(Counter(r['missing_mat'] for r in rows if r['split']=='clean')),
  'hard_styles':dict(Counter(r['table']['style'] for r in rows if r['split']=='hard')),
  'hard_lights':dict(Counter(r['lighting']['color_name'] for r in rows if r['split']=='hard')),
  'plan_sha256':digest(out/'plan.json'),'common_config_sha256':common['_sha256'],
  'grasp_config_sha256':digest(out/'franka_grasp_snapshot.yml'),
  'validation':'offline equation/assets/support/pair checks passed; GPU validation pending',
  'collection_started':False,
  'execution_note':'Current demo runs clean layouts; plan-driven hard appearance and batch export need integration before collection.'}
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n')
 print(json.dumps(manifest,indent=2,ensure_ascii=False))

if __name__=='__main__':main()
