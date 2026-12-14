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
checks=[]
for distance in (.005,.01,.015,.02,.025,.03,.035):
 for angle in range(0,360,30):
  delta=np.array([np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle)),0])*distance
  collision=overlap(world_parts('tube0',delta),world_parts('tube2',np.zeros(3)))
  checks.append({'distance_m':distance,'angle_deg':angle,'delta_m':delta.tolist(),'overlap':collision})
 clear=[x for x in checks if x['overlap'] is None]
 if clear:break
report={'source':'clean/episode_042','method':'Native convex body and cap meshes SAT with 1mm margin, planar directions','clear':clear,'checks':checks}
(root/'reports/layout042_planar_adjustment_scan.json').write_text(json.dumps(report,indent=2));print(json.dumps({'clear':clear,'tested':len(checks)}))
