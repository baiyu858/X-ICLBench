"""Reference-video clutter using native RoboDojo assets and ICL053 categories."""
import copy,json,math,random
from functools import lru_cache
from pathlib import Path
import numpy as np
from shared_runtime.asset_paths import official_object_paths
from icl061_grasp import world_bbox

# name, native type/category/index, longest edge in metres, optional visual color
CORE=[('xylophone','Geometry','xylophone',0,.24,None),
 ('plate','Rigid','plate',2,.13,None),('pepper_red','Rigid','pepper',0,.08,None),
 ('pepper_green','Rigid','pepper',1,.08,None),('button_like_bell','Rigid','bell',0,.07,None),
 ('block_green','Rigid','small_cube',0,.04,[.2,.7,.2]),
 ('block_red','Rigid','small_cube',0,.04,[.8,.1,.2]),
 ('bread','Rigid','bread',0,.09,None),('yellow_fruit_mango','Rigid','ego2sim_fruit_mango',0,.085,None)]
EXTRA=[('can','Rigid','can',0,.1152,None),('bottle','Rigid','bottle',0,.14,None),
 ('cup','Rigid','cup',1,.075,None),('donut','Rigid','donut',0,.085,None),
 ('chocolate_bar','Rigid','chocolate_bar',0,.105,None)]

@lru_cache(maxsize=None)
def _asset(repo,category,index,section):
 paths=official_object_paths(repo,category,index,object_type=section)
 return paths,json.loads(paths['metadata'].read_text())

def add_clutter(layout,repo,seed,_attempt=0,size_multiplier=1.0):
 if size_multiplier<=0:raise ValueError('Clutter size multiplier must be positive')
 result=copy.deepcopy(layout);rng=random.Random(seed+7919*_attempt);occupied=[]
 for section in ('Rigid','Geometry'):
  for group in result.get(section,{}).values():
   for obj in group:
    paths,metadata=_asset(repo,obj['category'],obj['category_idx'],section)
    vertices=metadata['geometry']['aligned_bbox']['vertices']
    low,high=world_bbox(vertices,obj.get('scale',[1,1,1]),obj['default_pos'],obj['default_ori'])
    occupied.append(((low[:2]+high[:2])/2,np.linalg.norm((high-low)[:2])/2))
 table=result['Table'];top=table['default_pos'][2]+table['scale'][2]/2
 prototype=copy.deepcopy(next(iter(result['Rigid'].values()))[0]);specs=list(CORE)+[EXTRA[seed%5]]
 catalog=[]
 for name,kind,cat,index,longest,color in specs:
  paths,metadata=_asset(repo,cat,index,kind)
  v=np.asarray(metadata['geometry']['aligned_bbox']['vertices'])
  scale=size_multiplier*longest/float(np.ptp(v,axis=0).max());yaw=rng.uniform(-math.pi/4,math.pi/4)
  quat=[math.cos(yaw/2),0,0,math.sin(yaw/2)]
  lo,hi=world_bbox(v,[scale]*3,[0,0,0],quat);radius=float(np.linalg.norm((hi-lo)[:2])/2)
  for _ in range(2000 if size_multiplier>1.0 else 20000):
   if size_multiplier==1.0:
    xlo,xhi=-.80+radius,.80-radius
    ylo,yhi=.12+radius,.52-radius
   else:
    edge=.025
    xlo=table['default_pos'][0]-table['scale'][0]/2+radius+edge
    xhi=table['default_pos'][0]+table['scale'][0]/2-radius-edge
    ylo=table['default_pos'][1]-table['scale'][1]/2+radius+edge
    yhi=table['default_pos'][1]+table['scale'][1]/2-radius-edge
   if xlo>=xhi or ylo>=yhi:break
   center=np.array([rng.uniform(xlo,xhi),rng.uniform(ylo,yhi)])
   if all(np.linalg.norm(center-other)>=radius+r+.025 for other,r in occupied):break
  else:
   if _attempt<20:return add_clutter(layout,repo,seed,_attempt+1,size_multiplier=size_multiplier)
   raise ValueError('Cannot place reference clutter '+name)
  if xlo>=xhi or ylo>=yhi:
   if _attempt<20:return add_clutter(layout,repo,seed,_attempt+1,size_multiplier=size_multiplier)
   raise ValueError('Clutter exceeds table bounds: '+name)
  obj=copy.deepcopy(prototype)
  obj.update(category=cat,category_idx=index,label='clutter_'+name,group=None,
   relative_plane='Table',default_pos=[float(center[0]-(lo[0]+hi[0])/2),float(center[1]-(lo[1]+hi[1])/2),float(top-lo[2]+.002)],
   default_ori=quat,scale=[scale]*3,rotate_rand=False,rotate_deg=0,need_check_stable=True)
  obj['physics']=copy.deepcopy(metadata.get('physics',{}));obj['physics']['type']='geometry' if kind=='Geometry' else 'rigid'
  obj['physics'].setdefault('mass',.08);obj['visual']={'color':color} if color else {}
  result.setdefault(kind,{}).setdefault(cat,[]).append(obj);occupied.append((center,radius))
  catalog.append({'name':name,'category':cat,'model_index':index,'usd':str(paths['usd']),
                  'object_type':kind,'scale':scale,'label':obj['label'],'position':obj['default_pos']})
 return result,catalog
