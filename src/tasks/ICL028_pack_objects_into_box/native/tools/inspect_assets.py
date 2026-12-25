"""Read local asset candidates and plot mesh geometry without launching Isaac."""
from pathlib import Path
import hashlib,json
import numpy as np
import trimesh
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT=Path(__file__).resolve().parents[1]
SOURCE=Path('/data0/ouziyi/assets_external/robotwin_od/2.0-2025-10-13/raw/objects')

def main():
    candidates=[]
    for category in ('004_fluted-block','042_wooden_box','086_woodenblock','108_block'):
        candidates.extend(sorted((SOURCE/category/'visual').glob('*.glb')))
    records=[]
    fig=plt.figure(figsize=(16,4*((len(candidates)+3)//4)))
    for n,p in enumerate(candidates):
        scene=trimesh.load(str(p),force='scene')
        mesh=scene.dump(concatenate=True)
        # GLTF Y-up -> scene Z-up; translation removed for comparison only.
        xyz=np.asarray(mesh.vertices)[:,[0,2,1]]*np.array([1,-1,1])
        center=(xyz.max(0)+xyz.min(0))/2;xyz-=center
        extent=np.ptp(xyz,axis=0)
        faces=np.asarray(mesh.faces);stride=1
        ax=fig.add_subplot((len(candidates)+3)//4,4,n+1,projection='3d')
        norm=np.cross(xyz[faces[:,1]]-xyz[faces[:,0]],xyz[faces[:,2]]-xyz[faces[:,0]]);norm/=np.maximum(np.linalg.norm(norm,axis=1,keepdims=True),1e-12)
        shade=.45+.5*np.abs(norm@np.array([.3,-.4,.86]));colors=np.array([.32,.65,.82])[None,:]*shade[:,None]
        ax.add_collection3d(Poly3DCollection(xyz[faces],facecolor=colors,edgecolor='none',alpha=1.))
        size=max(extent)*.55
        ax.set(xlim=(-size,size),ylim=(-size,size),zlim=(-size,size))
        ax.set_box_aspect([1,1,1]);ax.view_init(elev=50,azim=-65)
        ax.set_title(p.parent.parent.name+'/'+p.stem+'\n'+str(np.round(extent,3)),fontsize=9)
        ax.set_axis_off()
        record={'source':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
                'gltf_zup_extent_raw':extent.tolist(),'vertices':len(xyz),'faces':len(faces),
                'inspection':'mesh geometry only; material/scale not yet validated'}
        records.append(record);print(json.dumps(record),flush=True)
    fig.tight_layout()
    fig.savefig(ROOT/'reports/asset_candidates_geometry.png',dpi=120)
    (ROOT/'reports/asset_candidates_geometry.json').write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':main()
