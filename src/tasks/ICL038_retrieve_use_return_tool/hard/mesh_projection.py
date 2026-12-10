"""CPU silhouette guide from complete source triangles; RTX admission stays mandatory."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from functools import lru_cache
import numpy as np
from scipy.spatial.transform import Rotation

@lru_cache(maxsize=128)
def triangles(path):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(path)
    cache = UsdGeom.XformCache()
    result = []
    for prim in Usd.PrimRange(stage.GetDefaultPrim(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or 'collision' in str(prim.GetPath()).lower():
            continue
        image = UsdGeom.Imageable(prim)
        if image.ComputeVisibility() == 'invisible' or image.ComputePurpose() not in ('default', 'render'):
            continue
        mesh = UsdGeom.Mesh(prim)
        v = np.asarray(mesh.GetPointsAttr().Get(), float)
        m = np.asarray(cache.GetLocalToWorldTransform(prim))
        v = v @ m[:3, :3] + m[3, :3]
        inds = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), int)
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), int)
        faces = []
        offset = 0
        for n in counts:
            if n >= 3:
                face = inds[offset:offset + n]
                faces.extend(((face[0], face[i], face[i + 1]) for i in range(1, n - 1)))
            offset += n
        if faces:
            result.append(v[np.asarray(faces)])
    if not result:
        raise ValueError('Missing visible source mesh triangles ' + path)
    return np.concatenate(result)

def silhouette_pixels(items, camera):
    import cv2
    mask = np.zeros((480, 640), np.uint8)
    rc = Rotation.from_quat(np.roll(np.asarray(camera.quaternion_wxyz), -1)).as_matrix()
    for item in items:
        points = triangles(item['asset']['resolved_path']) * item['scale']
        r = Rotation.from_euler('z', item['yaw_deg'], degrees=True).as_matrix()
        world = points @ r.T + np.asarray(item['position_xyz_m'])
        local = (world - np.asarray(camera.position)) @ rc
        depth = -local[:, :, 2]
        if np.any(depth <= camera.clipping_range_m[0]):
            raise ValueError('Guide triangles cross camera near plane')
        pixels = np.stack((320 + 640 * local[:, :, 0] / depth * camera.focal_length_mm / camera.horizontal_aperture_mm, 240 - 480 * local[:, :, 1] / depth * camera.focal_length_mm / camera.vertical_aperture_mm), axis=-1)
        for face in np.rint(pixels).astype(np.int32):
            cv2.fillConvexPoly(mask, face, 1)
    return int(mask.sum())
