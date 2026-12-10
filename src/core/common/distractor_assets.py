"""One local catalog for every task's visual Hard distractors. No task imports."""
from collection_pipeline.resource_paths import within_resource_root as _within_resource_root
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import hashlib
import json
import os
from pathlib import Path
import re
import numpy as np
DEFAULT_CATALOG = Path(os.environ['XICLBENCH_SHARED_ASSETS']) / 'distractors/catalog.json'

def asset_allowed_in_split(asset, split):
    """train tags identify shared assets; eval tags identify evaluation-only additions."""
    if split not in ('train', 'eval'):
        raise ValueError('Asset split must be train or eval')
    tags = asset.get('tags', [])
    return 'train' in tags or (split == 'eval' and 'eval' in tags)

def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda : stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def load_distractor_catalog(path=DEFAULT_CATALOG, *, allow_candidates=False):
    """Validate catalog and resolve local assets; no downloads or silent fallback."""
    path = Path(path).resolve()
    raw = _public_loads(path.read_text())
    if raw.get('schema_version') != 1 or not isinstance(raw.get('assets'), list):
        raise ValueError('Expected distractor catalog schema_version=1 and assets list')
    if raw.get('production_approved') is False and (not allow_candidates):
        raise ValueError('Candidate library is not admitted: physical and real-render acceptance required; inspection must explicitly allow_candidates=True')
    (entries, ids) = ([], set())
    for item in raw['assets']:
        if not isinstance(item, dict):
            raise ValueError('Asset must be an object')
        item = dict(item)
        name = item.get('id', '')
        if not isinstance(name, str) or not re.fullmatch('[a-z][a-z0-9_]*', name) or name in ids:
            raise ValueError(f'Invalid or duplicate distractor id: {name}')
        ids.add(name)
        kind = item.get('kind')
        if kind not in ('cube', 'cylinder', 'sphere', 'usd'):
            raise ValueError(f'{name}: unsupported kind')
        size = np.asarray(item.get('size_m'), dtype=float)
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError(f'{name}: size_m must contain three positive finite dimensions')
        if kind in ('sphere', 'cylinder') and (not np.isclose(size[0], size[1])):
            raise ValueError(f'{name}: round geometry requires matching X/Y diameters')
        if kind == 'sphere' and (not np.allclose(size, size[0])):
            raise ValueError(f'{name}: sphere requires equal dimensions')
        tags = item.get('tags', [])
        if not isinstance(tags, list) or any((not isinstance(t, str) or not t for t in tags)):
            raise ValueError(f'{name}: tags must be strings')
        item['size_m'] = size.tolist()
        if kind == 'usd':
            relative = Path(item.get('path', ''))
            asset_path = (path.parent / relative).resolve()
            if relative.is_absolute() or not _within_resource_root(asset_path, path.parent):
                raise ValueError(f'{name}: USD path must stay inside catalog directory')
            if asset_path.suffix.lower() not in ('.usd', '.usda', '.usdc') or not asset_path.is_file():
                raise ValueError(f'{name}: missing USD file')
            if item.get('pivot') != 'bottom_center' or item.get('up_axis') != 'Z' or item.get('meters_per_unit') != 1:
                raise ValueError(f'{name}: normalize asset to metre units, Z up, bottom-center origin')
            if item.get('sha256') != file_sha256(asset_path):
                raise ValueError(f'{name}: USD checksum mismatch')
            dependencies = item.get('dependencies', {})
            if not isinstance(dependencies, dict):
                raise ValueError(f'{name}: dependencies must map relative paths to SHA256')
            for (dependency, expected) in dependencies.items():
                dep_path = (path.parent / dependency).resolve()
                if not _within_resource_root(dep_path, path.parent) or not dep_path.is_file() or file_sha256(dep_path) != expected:
                    raise ValueError(f'{name}: missing or changed dependency {dependency}')
            if (raw.get('quality_policy') == 'unified_corrected_clutter_release_v1' or item.get('provenance', {}).get('import_method') == 'source_shader_graph_and_face_material_preserved_v1') and (not allow_candidates):
                from core.common.hard_quality import require_asset_quality
                require_asset_quality(item.get('quality_certificate', {}), current_sha256=item['sha256'])
            item['resolved_path'] = str(asset_path)
            item['catalog_directory'] = str(path.parent)
        else:
            color = np.asarray(item.get('color_rgb'), dtype=float)
            if color.shape != (3,) or not np.isfinite(color).all() or np.any((color < 0) | (color > 1)):
                raise ValueError(f'{name}: color_rgb must be in [0,1]')
        entries.append(item)
    if not entries:
        raise ValueError('Distractor catalog is empty')
    return dict(path=str(path), sha256=file_sha256(path), schema_version=1, assets=sorted(entries, key=lambda item: item['id']), aliases=raw.get('aliases', {}), release_id=raw.get('release_id'))

def resolve_catalog_asset(catalog, asset_id, *, variant_id=None):
    """Resolve historical names and an explicitly selected certified resting pose."""
    asset_id = catalog.get('aliases', {}).get(asset_id, asset_id)
    asset = next((a for a in catalog['assets'] if a['id'] == asset_id), None)
    if asset is None:
        raise KeyError(asset_id)
    if variant_id is None:
        return dict(asset)
    variant = next((v for v in asset.get('variants', []) if v['id'] == variant_id), None)
    if variant is None:
        raise KeyError((asset_id, variant_id))
    root = Path(catalog['path']).parent
    path = (root / variant['path']).resolve()
    if not _within_resource_root(path, root) or file_sha256(path) != variant['sha256']:
        raise ValueError('Variant checksum/path mismatch')
    from core.common.hard_quality import require_asset_quality
    require_asset_quality(variant.get('quality_certificate', {}), current_sha256=variant['sha256'])
    for (rel, digest) in variant.get('dependencies', {}).items():
        p = (root / rel).resolve()
        if not _within_resource_root(p, root) or file_sha256(p) != digest:
            raise ValueError('Variant dependency mismatch: ' + rel)
    return {**asset, **variant, 'id': asset_id, 'variant_id': variant_id, 'resolved_path': str(path), 'catalog_directory': str(root)}
