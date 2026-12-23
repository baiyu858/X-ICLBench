"""Measured visual-mesh intersections; bounding volumes never prove collision.

Uses FCL triangle BVHs without convexification or safety-margin inflation.
Closed connected components additionally detect containment without intersecting
surfaces. Open surfaces are not treated as enclosing an invented solid volume.
"""
import numpy as np

POLICY = 't11_measured_visual_mesh_v1'


class MeshGeometry:
    def __init__(self, vertices, faces):
        import fcl
        import trimesh
        self.mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        if not len(self.mesh.faces) or not np.isfinite(self.mesh.vertices).all():
            raise ValueError('Missing or invalid visual mesh geometry')
        self.bounds = self.mesh.bounds.copy()
        self.model = fcl.BVHModel()
        self.model.beginModel(len(self.mesh.vertices), len(self.mesh.faces))
        self.model.addSubModel(np.asarray(self.mesh.vertices), np.asarray(self.mesh.faces, dtype=np.int32))
        self.model.endModel()
        # Match only identical vertices for topology. Never weld nearby vertices
        # or let trimesh's default split(repair=True) fill a real hole.
        unique, inverse = np.unique(self.mesh.vertices, axis=0, return_inverse=True)
        topology = trimesh.Trimesh(unique, inverse[self.mesh.faces], process=False)
        components = topology.split(only_watertight=False, repair=False)
        self.closed = [part for part in components if part.is_watertight]
        # Query closed shells together: nested shells describe a cavity. Testing
        # each shell independently would incorrectly fill that cavity again.
        self.closed_surface = trimesh.util.concatenate(self.closed) if self.closed else None
        # A representative vertex from EVERY component, including open ones,
        # detects one entire mesh component contained in another closed shell.
        self.probes = np.array([part.vertices[0] for part in components])
        self.open_components = sum(not part.is_watertight for part in components)

    def at(self, matrix):
        """USD row-vector transform. Scale is baked when reading the mesh."""
        import fcl
        matrix = np.asarray(matrix)
        rotation = matrix[:3, :3].T
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6):
            raise ValueError('Visual body transform changed scale/shear after mesh extraction')
        return fcl.CollisionObject(self.model, fcl.Transform(rotation, matrix[3, :3]))


def mesh_intersection(first, first_matrix, second, second_matrix):
    """Return evidence only for measured surface intersection or closed containment."""
    import fcl
    a, b = first.at(first_matrix), second.at(second_matrix)
    result = fcl.CollisionResult()
    if fcl.collide(a, b, fcl.CollisionRequest(), result):
        return 'triangle_surface_intersection'
    for inner, im, outer, om in ((first, first_matrix, second, second_matrix),
                                  (second, second_matrix, first, first_matrix)):
        if not outer.closed:
            continue
        # Transform probes directly into the enclosing mesh's own coordinates.
        probes = (np.c_[inner.probes, np.ones(len(inner.probes))] @ im @ np.linalg.inv(om))[:, :3]
        shell = outer.closed_surface
        inside_bounds = np.all((probes > shell.bounds[0]) & (probes < shell.bounds[1]), axis=1)
        if inside_bounds.any() and shell.contains(probes[inside_bounds]).any():
            return 'closed_mesh_containment'
    return None



def triangulate_render_faces(points, counts, indices, holes=(), flip=False):
    """Match OpenUSD HdMeshUtil::ComputeTriangleIndices, without editing source USD.

    Render topology uses a vertex-zero fan, skips whole hole faces and reverses
    left-handed winding. This intentionally matches rendered nonplanar/concave
    source faces rather than inventing a convex hull or alternative tessellation.
    Reference: https://github.com/PixarAnimationStudios/OpenUSD/blob/release/pxr/imaging/hd/meshUtil.cpp
    """
    counts=np.asarray(counts,dtype=int);indices=np.asarray(indices,dtype=int)
    if counts.sum()!=len(indices) or np.any(counts<0):raise ValueError('Invalid visual face topology')
    if len(indices) and (indices.min()<0 or indices.max()>=len(points)):raise ValueError('Invalid visual vertex index')
    holes=set(holes)
    if any(i<0 or i>=len(counts) for i in holes):raise ValueError('Invalid visual hole face index')
    triangles=[];offset=0
    for number,count in enumerate(counts):
        face=indices[offset:offset+count];offset+=count
        if number in holes or count<3:continue
        for j in range(1,count-1):
            triangles.append((int(face[0]),int(face[j+1] if flip else face[j]),int(face[j] if flip else face[j+1])))
    return np.asarray(triangles,dtype=np.int32).reshape(-1,3)


def visual_mesh(stage, path, *, excluded_roots=()):
    """Bake visible triangle meshes/cubes into a rigid body's local coordinates.

    Exclude invisible/proxy/collision geometry and nested bodies, so a parent
    link cannot accidentally include a separately moving child link. Unsupported
    visible geometry is an explicit geometry error, never a collision verdict.
    """
    from pxr import Usd, UsdGeom
    import trimesh
    root = stage.GetPrimAtPath(path)
    cache = UsdGeom.XformCache()
    root_world = np.asarray(cache.GetLocalToWorldTransform(root))
    # USD root scale is baked into vertices, leaving a rigid runtime transform.
    linear = root_world[:3, :3]
    u, _, vt = np.linalg.svd(linear)
    rigid = root_world.copy()
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    rigid[:3, :3] = u @ vt
    vertices, faces, offset = [], [], 0
    excluded = set(excluded_roots) - {path}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        name = str(prim.GetPath())
        if any(name == other or name.startswith(other + '/') for other in excluded):
            continue
        if not prim.IsA(UsdGeom.Gprim):
            continue
        image = UsdGeom.Imageable(prim)
        if image.ComputeVisibility() == 'invisible' or image.ComputePurpose() not in ('default', 'render'):
            continue
        if 'collision' in name.lower():
            continue
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
            counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
            indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
            holes=set(mesh.GetHoleIndicesAttr().Get() or [])
            if np.all(counts==3):
                triangles=indices.reshape(-1,3)
                if holes:triangles=triangles[[i not in holes for i in range(len(triangles))]]
                if mesh.GetOrientationAttr().Get()=='leftHanded':triangles=triangles[:,[0,2,1]]
            else:
                try:triangles=triangulate_render_faces(points,counts,indices,holes,mesh.GetOrientationAttr().Get()=='leftHanded')
                except ValueError as error:raise ValueError(f'{error}: {name}') from error
        elif prim.IsA(UsdGeom.Cube):
            cube = trimesh.creation.box(extents=[UsdGeom.Cube(prim).GetSizeAttr().Get()] * 3)
            points, triangles = cube.vertices, cube.faces
        else:
            raise ValueError(f'Unsupported visual geometry for mesh verification: {name} ({prim.GetTypeName()})')
        if not len(triangles):
            continue
        matrix = np.asarray(cache.GetLocalToWorldTransform(prim)) @ np.linalg.inv(rigid)
        vertices.append((np.c_[points, np.ones(len(points))] @ matrix)[:, :3])
        faces.append(triangles + offset)
        offset += len(points)
    if not vertices:
        raise ValueError(f'No visible mesh geometry for motion validation: {path}')
    return MeshGeometry(np.concatenate(vertices), np.concatenate(faces)), rigid


def rigid_matrix(stage, path, cache):
    matrix = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(path)))
    u, _, vt = np.linalg.svd(matrix[:3, :3])
    rigid = matrix.copy()
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    rigid[:3, :3] = u @ vt
    return rigid


def world_bounds(geometry, matrix):
    from itertools import product
    points = np.array(list(product(*zip(*geometry.bounds))))
    world = (np.c_[points, np.ones(len(points))] @ matrix)[:, :3]
    return np.array([world.min(0), world.max(0)])
