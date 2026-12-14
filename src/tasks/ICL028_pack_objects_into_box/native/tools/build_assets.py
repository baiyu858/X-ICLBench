"""Task-local USD assets from inspected mesh and human geometric reconstruction."""
from xiclbench.paths import expand_path
from pathlib import Path
import hashlib, itertools, json, uuid
import numpy as np
import trimesh
from shapely.geometry import Polygon
from shapely.ops import triangulate
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Sdf, Gf
ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path(expand_path('${ROBODOJO_EXTERNAL_ASSETS}/robotwin_od/2.0-2025-10-13/raw/objects'))

def srgb_linear(v):
    v = np.asarray(v)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)

def material(stage, color):
    mat = UsdShade.Material.Define(stage, '/Object/Looks/Paint')
    shader = UsdShade.Shader.Define(stage, '/Object/Looks/Paint/Shader')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*srgb_linear(color)))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.63)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    UsdShade.MaterialBindingAPI.Apply(stage.GetDefaultPrim()).Bind(mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants)

def mesh_prim(stage, path, vertices, faces, collision=None, hidden=False):
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*v) for v in vertices])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateDoubleSidedAttr(True)
    if collision:
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(collision)
        collision_offsets(mesh.GetPrim())
    if hidden:
        mesh.CreateVisibilityAttr('invisible')
    return mesh

def collision_offsets(prim):
    prim.AddAppliedSchema('PhysxCollisionAPI')
    prim.CreateAttribute('physxCollision:restOffset', Sdf.ValueTypeNames.Float, custom=False).Set(0.0)
    prim.CreateAttribute('physxCollision:contactOffset', Sdf.ValueTypeNames.Float, custom=False).Set(0.0005)

def box_part(stage, path, center, dims):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1)
    cube.AddTranslateOp().Set(Gf.Vec3d(*center))
    cube.AddScaleOp().Set(Gf.Vec3f(*dims))
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    collision_offsets(cube.GetPrim())
    return cube

def arch_geometry(ext):
    w, l, h = ext
    radius = l * 0.34
    outside = w * 0.16
    ys = np.linspace(-radius, radius, 33)
    edge = [[-w / 2 - outside + np.sqrt(max(0, radius ** 2 - y * y)), float(y)] for y in ys]
    extent = np.sqrt(radius ** 2 - outside ** 2)
    ys = np.linspace(-extent, extent, 33)
    edge = [[-w / 2 - outside + np.sqrt(max(0, radius ** 2 - y * y)), float(y)] for y in ys]
    outline = [[-w / 2, -l / 2], [w / 2, -l / 2], [w / 2, l / 2], [-w / 2, l / 2], [-w / 2, extent]] + list(reversed(edge))[1:] + [[-w / 2, -extent]]
    poly = Polygon(outline)
    if not poly.is_valid:
        poly = poly.buffer(0)
    coords = np.asarray(poly.exterior.coords[:-1])
    n = len(coords)
    vertices = np.vstack([np.column_stack([coords, np.full(n, -h / 2)]), np.column_stack([coords, np.full(n, h / 2)])])
    lookup = {tuple(np.round(v, 10)): i for i, v in enumerate(coords)}
    faces = []
    pieces = []
    for triangle in triangulate(poly):
        if not poly.covers(triangle.representative_point()):
            continue
        points = np.asarray(triangle.exterior.coords[:-1])
        ids = [lookup[tuple(np.round(v, 10))] for v in points]
        faces.extend([list(reversed(ids)), [i + n for i in ids]])
        prisms = np.vstack([np.column_stack([points, np.full(3, -h / 2)]), np.column_stack([points, np.full(3, h / 2)])])
        pieces.append(prisms)
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, j + n, i + n])
    return (vertices, faces, pieces)

def main():
    spec = json.loads((ROOT / 'configs/task_spec.json').read_text())
    records = []
    cube_source = SOURCE / '086_woodenblock/visual/base0.glb'
    cube = trimesh.load(str(cube_source), force='scene').to_geometry()
    source_vertices = np.asarray(cube.vertices)[:, [0, 2, 1]] * np.array([1, -1, 1])
    source_vertices -= (source_vertices.min(0) + source_vertices.max(0)) / 2
    source_vertices /= np.ptp(source_vertices, axis=0)
    definitions = [dict(label='pack_box', shape='human_shallow_box', mass_kg=spec['box']['mass_kg'], color_srgb=spec['box']['color_srgb'])] + spec['objects']
    for index, definition in enumerate(definitions):
        label = definition['label']
        folder = ROOT / 'assets/Object/RoboDojo/Rigid/icl028' / f'{index:05d}'
        folder.mkdir(parents=True, exist_ok=True)
        file = folder / 'object.usd'
        stage = Usd.Stage.CreateNew(str(file))
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        UsdGeom.SetStageUpAxis(stage, 'Z')
        root = UsdGeom.Xform.Define(stage, '/Object')
        stage.SetDefaultPrim(root.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
        UsdPhysics.MassAPI.Apply(root.GetPrim()).CreateMassAttr(definition['mass_kg'])
        source_record = {}
        extra = {}
        if label == 'pack_box':
            b = spec['box']
            ix, iy = b['inner_xy_m']
            t = b['wall_m']
            bottom = b['bottom_m']
            depth = b['inner_depth_m']
            outer = [ix + 2 * t, iy + 2 * t, depth + bottom]
            h = outer[2]
            parts = [('bottom', [0, 0, -h / 2 + bottom / 2], [outer[0], outer[1], bottom]), ('left', [-ix / 2 - t / 2, 0, bottom / 2], [t, outer[1], depth]), ('right', [ix / 2 + t / 2, 0, bottom / 2], [t, outer[1], depth]), ('front', [0, -iy / 2 - t / 2, bottom / 2], [ix, t, depth]), ('back', [0, iy / 2 + t / 2, bottom / 2], [ix, t, depth])]
            for tag, p, d in parts:
                box_part(stage, '/Object/' + tag, p, d)
            vertices = np.array(list(itertools.product(*[[-v / 2, v / 2] for v in outer])))
            extra = {'wall_parts': [{'name': n, 'center_m': p, 'extents_m': d} for n, p, d in parts], 'inner_xy_m': [ix, iy], 'floor_z_m': -h / 2 + bottom, 'rim_z_m': h / 2}
            source_record = {'method': 'dimensioned thin-wall reconstruction from human shallow cardboard tray; inspected RoboTwin wooden_box used as geometric reference, not copied mesh', 'reference': str(SOURCE / '042_wooden_box/visual/base0.glb'), 'reference_sha256': hashlib.sha256((SOURCE / '042_wooden_box/visual/base0.glb').read_bytes()).hexdigest()}
        elif definition['shape'] == 'side_notched_extruded_arch':
            vertices, faces, pieces = arch_geometry(definition['extents_m'])
            mesh_prim(stage, '/Object/Visual', vertices, faces)
            prism_faces = [[0, 2, 1], [3, 4, 5], [0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]]
            for j, points in enumerate(pieces):
                mesh_prim(stage, f'/Object/Collision/piece{j}', points, prism_faces, 'convexHull', True)
            source_record = {'method': 'original parametric reconstruction of side-facing curved notch from user human video 015', 'reference': 'humun_example/ICL028_spatial_session_015_head.mp4', 'third_party_geometry': False}
            extra['convex_collision_piece_count'] = len(pieces)
            extra['collision_pieces_local_m'] = [p.tolist() for p in pieces]
            extra['footprint_local_xy'] = Polygon(vertices[:len(vertices) // 2, :2]).exterior.coords[:-1]
            extra['footprint_local_xy'] = [list(p) for p in extra['footprint_local_xy']]
        else:
            vertices = source_vertices * np.asarray(definition['extents_m'])
            mesh_prim(stage, '/Object/Visual', vertices, np.asarray(cube.faces))
            collider = box_part(stage, '/Object/Collision', [0, 0, 0], definition['extents_m'])
            collider.CreateVisibilityAttr('invisible')
            source_record = {'method': 'RoboTwin wooden cube GLB converted to Z-up USD, resized and painted to human reference', 'source': str(cube_source), 'source_sha256': hashlib.sha256(cube_source.read_bytes()).hexdigest(), 'license': 'inherited RoboTwin-OD source distribution; see assets/source_notes.json; not published externally'}
        material(stage, definition.get('material_color_srgb', definition['color_srgb']))
        stage.GetRootLayer().Save()
        low, high = (vertices.min(0), vertices.max(0))
        extent = high - low
        points = vertices
        from scipy.spatial import ConvexHull
        support = points[ConvexHull(points).vertices]
        record = {'label': label, 'kind': 'Rigid', 'category': 'icl028', 'index': index, 'usd': str(file.relative_to(ROOT)), 'low_m': low.tolist(), 'high_m': high.tolist(), 'extents_m': extent.tolist(), 'support_vertices_m': support.tolist(), 'mass_kg': definition['mass_kg'], 'color_srgb': definition['color_srgb'], 'material_color_srgb': definition.get('material_color_srgb', definition['color_srgb']), 'source': source_record, 'sha256': hashlib.sha256(file.read_bytes()).hexdigest(), 'status': 'authored_pending_PhysX', **extra}
        corners = list(itertools.product(*zip(low.tolist(), high.tolist())))
        bbox = {'vertices': [list(v) for v in corners], 'extents': extent.tolist()}
        metadata = {'uuid': str(uuid.uuid5(uuid.NAMESPACE_URL, 'ICL028/' + label)), 'physics': {'mass': definition['mass_kg'], 'friction': 0.7}, 'geometry': {'aligned_bbox': bbox, 'oriented_bbox': bbox, 'radius': float(np.linalg.norm(extent[:2]) / 2)}, 'active': {'functional': {}}, 'passive': {'functional': {}, 'support': {}}, 'icl028_asset': record}
        if label == 'pack_box':
            ix, iy = extra['inner_xy_m']
            z = extra['floor_z_m']
            metadata['passive']['functional']['box_bottom'] = {'frame': [[x, y, z, 1, 0, 0, 0] for x, y in [(-ix / 2, -iy / 2), (ix / 2, -iy / 2), (ix / 2, iy / 2), (-ix / 2, iy / 2)]]}
        (folder / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        (folder / 'description.json').write_text(json.dumps({'caption': {'name': [label]}, 'description': [definition['shape']]}, indent=2) + '\n')
        records.append(record)
        print(label, extent.tolist(), flush=True)
    (ROOT / 'assets/asset_manifest.json').write_text(json.dumps({'task_id': 'ICL028', 'profile': spec['asset_profile'], 'assets': records}, indent=2) + '\n')
    (ROOT / 'assets/source_notes.json').write_text(json.dumps({'inspected_candidates': 'reports/asset_candidates_geometry.json', 'external_search': {'query': 'wooden building blocks blue concave bridge half cylinder 3d model CC0', 'references': ['https://polyhaven.com/models', 'https://3dwarehouse.sketchup.com/model/592b48560b29b049e0ee9bcb419a922d/Wooden-Blocks'], 'decision': 'no verified geometry matching human blue block was located; reconstruct explicit simple geometry from user reference; no web asset downloaded'}, 'source_library': 'RoboTwin-OD 2.0-2025-10-13 local distribution', 'publication': 'none; task-local use only', 'color_space': 'human approximate sRGB converted to linear USD diffuse; all colors fixed across Clean'}, indent=2) + '\n')
if __name__ == '__main__':
    main()
