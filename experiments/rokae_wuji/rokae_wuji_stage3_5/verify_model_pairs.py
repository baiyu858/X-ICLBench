"""Full deterministic mask equivalence of process-local pair enumeration."""
import json,sys
from pathlib import Path
import yaml,numpy as np
ROOT=Path(__file__).resolve().parent
out={}
for side in ('left','right'):
 k=yaml.safe_load((ROOT/f'models/{side}/robot.yml').read_text())['robot_cfg']['kinematics'];names=k['collision_link_names'];n=sum(len(k['collision_spheres'][l]) for l in names);idx=np.concatenate([np.full(len(k['collision_spheres'][l]),i) for i,l in enumerate(names)])
 # The installed routine symmetrizes with minimum, so an ignore in either
 # direction excludes the pair; preserve exact ordering i then j.
 enabled=np.ones((len(names),len(names)),bool);np.fill_diagonal(enabled,False)
 for a,bs in k['self_collision_ignore'].items():
  for b in bs:enabled[names.index(a),names.index(b)]=False
 enabled=enabled & enabled.T
 vectorized=np.transpose(np.nonzero(np.triu(enabled[idx[:,None],idx[None,:]],1)))
 # Independently build link block pairs, then lexical sort to installed order.
 blocks=[]
 for i in range(len(names)):
  for j in range(i+1,len(names)):
   if enabled[i,j]:
    x,y=np.meshgrid(np.flatnonzero(idx==i),np.flatnonzero(idx==j),indexing='ij');blocks.append(np.c_[x.ravel(),y.ravel()])
 independent=np.concatenate(blocks);independent=independent[np.lexsort((independent[:,1],independent[:,0]))]
 out[side]={'total_spheres':n,'pairs':len(vectorized),'exact_ordered_pair_list_equal':bool(np.array_equal(vectorized,independent)),'reenabled_link_pairs':len(json.loads((ROOT/f'models/{side}/model_report.json').read_text()).get('stage3_5_reenabled_pairs',[]))}
(ROOT/'pair_enumeration_equivalence.json').write_text(json.dumps(out,indent=2));print(out)
