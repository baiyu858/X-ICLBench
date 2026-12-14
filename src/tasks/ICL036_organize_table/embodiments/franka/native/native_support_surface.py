"""Find the actual top support surface, including recessed trays and rims."""
import numpy as np


def mesh_triangles(stage,root,root_coordinates=False):
    from pxr import Usd,UsdGeom,UsdPhysics
    cache=UsdGeom.XformCache()
    inverse=np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(root))) if root_coordinates else np.eye(4)
    all_meshes=[];colliders=[]
    for prim in Usd.PrimRange(root,Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):continue
        all_meshes.append(prim)
        if prim.HasAPI(UsdPhysics.CollisionAPI) or '/collision' in str(prim.GetPath()):colliders.append(prim)
    triangles=[]
    for prim in colliders or all_meshes:
        mesh=UsdGeom.Mesh(prim);points=np.asarray(mesh.GetPointsAttr().Get(),dtype=float)
        if not len(points):continue
        points=(np.c_[points,np.ones(len(points))]@np.asarray(cache.GetLocalToWorldTransform(prim))@inverse)[:,:3]
        indices=mesh.GetFaceVertexIndicesAttr().Get();offset=0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            face=list(indices[offset:offset+count]);offset+=count
            for i in range(1,count-1):triangles.append(points[[face[0],face[i],face[i+1]]])
    if not triangles:raise ValueError('Support has no mesh triangles: '+str(root.GetPath()))
    return np.asarray(triangles)


def surface_height(triangles,xy):
    """Highest upward vertical-ray intersection at XY; ignore vertical faces."""
    triangles=np.asarray(triangles,dtype=float)
    a=triangles[:,0];e0=triangles[:,1]-a;e1=triangles[:,2]-a
    d=np.asarray(xy,dtype=float)-a[:,:2]
    determinant=e0[:,0]*e1[:,1]-e0[:,1]*e1[:,0]
    valid=np.abs(determinant)>1e-12
    u=np.zeros(len(a));v=np.zeros(len(a))
    u[valid]=(d[valid,0]*e1[valid,1]-d[valid,1]*e1[valid,0])/determinant[valid]
    v[valid]=(e0[valid,0]*d[valid,1]-e0[valid,1]*d[valid,0])/determinant[valid]
    hit=valid&(u>=-1e-6)&(v>=-1e-6)&(u+v<=1+1e-6)
    if not hit.any():raise ValueError('No support under XY '+str(list(xy)))
    heights=a[:,2]+u*e0[:,2]+v*e1[:,2]
    return float(heights[hit].max())
