"""Conservative source-vs-import material fidelity gate. USD is imported lazily.

Identical signatures are necessary, not sufficient: native RTX visual acceptance
is still required. Different shader conversions need a separately reviewed proof;
this gate never declares a guessed single-color/PBR approximation equivalent.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import collections
import hashlib
import io
import json
from pathlib import Path
import zipfile
POLICY = 'source_material_graph_fidelity_v1'

def asset_bytes(name):
    """Read a resolved file or nested USDZ asset without re-encoding it."""
    from pxr import Ar
    if not Ar.IsPackageRelativePath(str(name)):
        return Path(name).read_bytes()
    (outer, member) = Ar.SplitPackageRelativePathOuter(str(name))
    archive = zipfile.ZipFile(outer)
    while Ar.IsPackageRelativePath(member):
        (nested, member) = Ar.SplitPackageRelativePathOuter(member)
        archive = zipfile.ZipFile(io.BytesIO(archive.read(nested)))
    with archive:
        return archive.read(member)

def _asset(value, modules):
    path = value.resolvedPath or value.path
    try:
        return {'sha256': hashlib.sha256(asset_bytes(path)).hexdigest()}
    except (OSError, KeyError, zipfile.BadZipFile):
        module = modules.get(value.path)
        if module:
            actual = hashlib.sha256(Path(module['path']).read_bytes()).hexdigest()
            if actual == module['sha256']:
                return {'sha256': actual}
        raise ValueError('Unresolved material dependency: ' + value.path)

def _value(value, modules):
    from pxr import Sdf
    if isinstance(value, Sdf.AssetPath):
        return _asset(value, modules) if value.path else None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    try:
        return [_value(v, modules) for v in value]
    except TypeError:
        return str(value)

def material_signature(path, *, shader_modules=None):
    """Record source shader inputs/edges, face assignments, UVs and display colors.

    Absolute prim names and asset locations may change. Shader values, dependency
    bytes and the relationship between faces and their bound shader graphs may not.
    """
    from pxr import Usd, UsdGeom, UsdShade
    modules = shader_modules or {}
    stage = Usd.Stage.Open(str(path))
    if stage is None:
        raise ValueError('Cannot open USD: ' + str(path))

    def shader_record(shader):
        inputs = {}
        for inp in shader.GetInputs():
            value = inp.Get()
            record = {'type': str(inp.GetTypeName()), 'value': _value(value, modules)}
            connected = inp.GetConnectedSource()
            if connected:
                (src, name, kind) = connected
                src_shader = UsdShade.Shader(src.GetPrim())
                record['connection'] = dict(shader_id=str(src_shader.GetIdAttr().Get()), output=str(name), kind=str(kind))
            inputs[str(inp.GetBaseName())] = record
        return dict(id=str(shader.GetIdAttr().Get()), inputs=inputs)
    shaders = []
    material_graphs = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdShade.Shader):
            shaders.append(shader_record(UsdShade.Shader(prim)))
        if prim.IsA(UsdShade.Material):
            graph = [shader_record(UsdShade.Shader(p)) for p in Usd.PrimRange(prim) if p.IsA(UsdShade.Shader)]
            material_graphs[str(prim.GetPath())] = sorted(graph, key=lambda x: json.dumps(x, sort_keys=True))
    meshes = []
    for prim in stage.Traverse(Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Gprim) or 'collision' in str(prim.GetPath()).lower() or UsdGeom.Imageable(prim).ComputeVisibility() == 'invisible':
            continue
        bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        record = dict(type=str(prim.GetTypeName()), bound_graph=material_graphs.get(str(bound.GetPath())) if bound else None, display_color=_value(UsdGeom.Gprim(prim).GetDisplayColorAttr().Get(), modules), display_opacity=_value(UsdGeom.Gprim(prim).GetDisplayOpacityAttr().Get(), modules), face_materials=[], uv_sets=[])
        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            record['normals'] = _value(mesh.GetNormalsAttr().Get(), modules)
            record['normals_interpolation'] = str(mesh.GetNormalsInterpolation())
            record['orientation'] = str(mesh.GetOrientationAttr().Get())
            record['double_sided'] = mesh.GetDoubleSidedAttr().Get()
            record['subdivision_scheme'] = str(mesh.GetSubdivisionSchemeAttr().Get())
            for subset in UsdGeom.Subset.GetAllGeomSubsets(mesh):
                material = UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0]
                record['face_materials'].append(dict(indices=list(subset.GetIndicesAttr().Get() or []), family=str(subset.GetFamilyNameAttr().Get()), graph=material_graphs.get(str(material.GetPath())) if material else None))
            for pv in UsdGeom.PrimvarsAPI(prim).GetPrimvars():
                if 'texCoord' in str(pv.GetTypeName()) or pv.GetPrimvarName() in ('st', 'uv'):
                    record['uv_sets'].append(dict(name=str(pv.GetPrimvarName()), type=str(pv.GetTypeName()), interpolation=str(pv.GetInterpolation()), values=_value(pv.Get(), modules), indices=list(pv.GetIndices() or [])))
        meshes.append(record)
    encode = lambda x: json.dumps(x, sort_keys=True, separators=(',', ':'))
    return dict(shaders=sorted(map(encode, shaders)), visible_geometry=sorted(map(encode, meshes)))

def assert_material_fidelity(source, candidate, *, source_modules=None, candidate_modules=None):
    before = material_signature(source, shader_modules=source_modules)
    after = material_signature(candidate, shader_modules=candidate_modules)
    if before != after:
        lost_shaders = list((collections.Counter(before['shaders']) - collections.Counter(after['shaders'])).values())
        raise ValueError(f'Material fidelity gate rejected import: shader graph, texture bytes, face material bindings, UV or source colors changed (missing shader records: {sum(lost_shaders)}).')
    digest = hashlib.sha256(json.dumps(before, sort_keys=True).encode()).hexdigest()
    return dict(policy=POLICY, passed=True, source_signature_sha256=digest, source_shader_graphs_preserved=True, real_render_approved=False)
