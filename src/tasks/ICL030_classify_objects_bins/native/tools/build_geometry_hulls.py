"""Extract exact support hulls of official task geometry in canonical USD space.

The hull preserves all directional extrema of the real mesh. Unlike rotating
its bounding box, it does not invent empty corners for dolls and wristbands.
"""
from pathlib import Path
import hashlib,json
import numpy as np
from scipy.spatial import ConvexHull
from pxr import Usd,UsdGeom

ROOT=Path(__file__).resolve().parents[1]

def main():
    manifest=json.loads((ROOT/'assets/asset_manifest.json').read_text());records={}
    for asset in manifest['assets']:
        if asset['kind']!='Rigid':continue
        file=ROOT/asset['usd'];stage=Usd.Stage.Open(str(file));points=[]
        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.Mesh):continue
            vertices=np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(),dtype=float)
            if vertices.size==0:continue
            xf=np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
            points.append((xf@np.column_stack([vertices,np.ones(len(vertices))]).T).T[:,:3])
        if not points:raise RuntimeError('No mesh support geometry in '+str(file))
        all_points=np.unique(np.round(np.concatenate(points),9),axis=0)
        hull=ConvexHull(all_points);vertices=all_points[hull.vertices]
        key=f'{asset["kind"]}/{asset["category"]}/{asset["index"]}'
        records[key]={'source_usd_sha256':hashlib.sha256(file.read_bytes()).hexdigest(),
            'method':'convex hull of authored visual and collision mesh vertices; exact directional extrema',
            'input_vertex_count':len(all_points),'support_vertices_m':vertices.tolist()}
        print(key,len(all_points),'->',len(vertices),flush=True)
    (ROOT/'assets/geometry_hulls.json').write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':main()
