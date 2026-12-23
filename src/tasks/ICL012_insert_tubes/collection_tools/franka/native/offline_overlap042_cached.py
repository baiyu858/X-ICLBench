import json,types
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd
from pickup_clearance import PickupRackClearance
root=Path(__file__).resolve().parent.parent
data=json.loads((root/'inputs/franka/clean/episode_042/effective_scene.json').read_text());objects={x['label']:x for x in data['runtime_layout']['Rigid']['test_tube']};stage=Usd.Stage.CreateInMemory();rigid={}
for label in ('tube0','tube2'):
 prim=stage.DefinePrim('/'+label,'Xform');prim.GetReferences().AddReference(str(root/'assets/shared/native/Object/RoboDojo/Rigid/test_tube/00002/object.usdz'));rigid[label]=types.SimpleNamespace(prim_path='/'+label)
checker=PickupRackClearance.__new__(PickupRackClearance);checker.c=types.SimpleNamespace(stage=stage,rigid=rigid);checker._load_tube_meshes()
def world_parts(label,delta):
 obj=objects[label];rotation=Rotation.from_quat(np.asarray(obj['default_ori'])[[1,2,3,0]]).as_matrix();position=np.asarray(obj['default_pos'])+delta
 return [(path,vertices@rotation.T+position,normals@rotation.T,edges@rotation.T) for path,vertices,normals,edges in checker.tube_meshes[label]]
def overlap(parts0,parts2):
 for path0,a,an,ae in parts0:
  for path2,b,bn,be in parts2:
   if np.any(a.max(axis=0)+.001<b.min(axis=0)) or np.any(b.max(axis=0)+.001<a.min(axis=0)):continue
   faces=np.vstack([an,bn]);aa=a@faces.T;bb=b@faces.T
   if np.any((aa.max(axis=0)+.001<bb.min(axis=0))|(bb.max(axis=0)+.001<aa.min(axis=0))):continue
   axes=np.cross(ae[:,None,:],be[None,:,:]).reshape(-1,3);axes=axes[np.linalg.norm(axes,axis=1)>1e-8];axes/=np.linalg.norm(axes,axis=1)[:,None];aa=a@axes.T;bb=b@axes.T
   if not np.any((aa.max(axis=0)+.001<bb.min(axis=0))|(bb.max(axis=0)+.001<aa.min(axis=0))):return {'tube0_collider':path0,'tube2_collider':path2}
 return None

candidates=[]
for distance in np.arange(.005,.0701,.005):
 for angle in range(0,360,15):
  delta=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle)),0])*distance
  candidates.append({'relative_distance_m':float(distance),'angle_deg':angle,'relative_delta_m':delta.tolist()})
deltas=np.asarray([x['relative_delta_m'] for x in candidates]);blocked=np.zeros(len(candidates),dtype=bool)
for path0,a,an,ae in world_parts('tube0',np.zeros(3)):
 for path2,b,bn,be in world_parts('tube2',np.zeros(3)):
  axes=np.cross(ae[:,None,:],be[None,:,:]).reshape(-1,3);axes=axes[np.linalg.norm(axes,axis=1)>1e-8];axes/=np.linalg.norm(axes,axis=1)[:,None]
  axes=np.unique(np.round(np.vstack([an,bn,axes]),7),axis=0)
  separated=np.zeros(len(candidates),dtype=bool)
  for start in range(0,len(axes),2048):
   chunk=axes[start:start+2048];aa=a@chunk.T;bb=b@chunk.T;shift=deltas@chunk.T
   separated|=np.any((aa.max(axis=0)[None,:]+shift+.001<bb.min(axis=0)[None,:])|(bb.max(axis=0)[None,:]+.001<aa.min(axis=0)[None,:]+shift),axis=1)
  blocked|=~separated
  print('PAIR_DONE',path0,path2,int((~blocked).sum()),flush=True)
clear=[candidate for i,candidate in enumerate(candidates) if not blocked[i]]
report={'source':'clean/episode_042','method':'Native body/cap convex SAT, cached fixed axes and projected translation intervals, 1mm margin','clear':clear,'tested':len(candidates)}
(root/'reports/layout042_planar_adjustment_scan.json').write_text(json.dumps(report,indent=2));print(json.dumps({'clear':clear[:16],'tested':len(candidates)}))
