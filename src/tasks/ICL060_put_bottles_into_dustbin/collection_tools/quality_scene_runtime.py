"""Use the exact 50 reference + 25 generated scenes accepted by real head RGB.
Does not release QUALITY_HOLD or claim expert motion success.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from .hard_reference_runtime import ROOT, digest, PRIM_ROOT, _compose, _check_actual_camera
INDEX = ROOT / 'assets/hard_current/manifest.json'
if os.environ.get('ICL060_QUALITY_CANDIDATE_INDEX'):
    if not (ROOT.parents[1] / 'QUALITY_HOLD.json').exists() and (not any((flag in sys.argv for flag in ('--quality-validation', '--control-check')))):
        raise ValueError('Candidate scene index requires an active quality hold')
    INDEX = Path(os.environ['ICL060_QUALITY_CANDIDATE_INDEX'])
POLICY = 'icl060_source_fidelity_visible_clutter_v1'

def load_verified(index, batch_seed):
    if type(index) is not int or not 0 <= index < 75:
        raise ValueError('Quality slot must be 0..74')
    manifest = _public_loads(INDEX.read_text())
    online = manifest.get('admission_mode') == 'native_initial_gate_before_recording_v1'
    if not manifest.get('static_layouts_approved') and (not online) or manifest['batch_seed'] != batch_seed:
        raise ValueError('No quality approval or native admission gate for this batch seed')
    from collection_pipeline.resource_paths import x5_config_digest
    for config_path, expected in manifest.get('generated_config_sha256', {}).items():
        if x5_config_digest(config_path) != expected:
            raise ValueError('Planner configuration changed: ' + config_path)
    for (code_path, expected) in manifest.get('code_sha256', {}).items():
        if digest(code_path) != expected:
            raise ValueError('Scene construction code changed; repeat acceptance: ' + code_path)
    catalog_path = Path(manifest['unified_catalog'])
    if digest(catalog_path) != manifest['unified_catalog_sha256']:
        raise ValueError('Unified asset catalog changed; repeat acceptance')
    catalog = _public_loads(catalog_path.read_text())
    if not catalog.get('production_approved'):
        raise ValueError('Unified library is not published')
    variants = {(a['id'], v['id']): v for a in catalog['assets'] for v in a['variants']}
    entry = manifest['entries'][index]
    path = Path(entry['layout'])
    if entry['slot'] != index or not (entry.get('geometry_acceptance', {}).get('passed') if online else entry['acceptance']['passed']) or digest(path) != entry['layout_sha256']:
        raise ValueError('Approved scene changed or failed')
    layout = _public_loads(path.read_text())
    e = layout['ReferenceClutter']
    from .clean_task_geometry import check_layout
    check_layout(layout)
    if (index < 50) != bool(e['source'].get('video')):
        raise ValueError('Human/generated provenance mismatch')
    for a in e['task_objects'] + e['objects'] + e.get('supplemental_objects', []):
        if a['asset_id'] == 'padlock' or digest(a['usd_path']) != a['asset_sha256']:
            raise ValueError('Changed or quarantined asset: ' + a['asset_id'])
    from core.common.hard_quality import require_asset_quality
    for a in e['objects'] + e.get('supplemental_objects', []):
        v = variants[a['asset_id'], a['variant_id']]
        if a['asset_sha256'] != v['sha256'] or Path(a['usd_path']).resolve() != (catalog_path.parent / v['path']).resolve():
            raise ValueError('Asset differs from unified release')
        for (relative, expected) in v.get('dependencies', {}).items():
            dependency = catalog_path.parent / relative
            if digest(dependency) != expected:
                raise ValueError('Runtime asset dependency changed: ' + str(dependency))
        require_asset_quality(v['quality_certificate'], current_sha256=v['sha256'])
    for (dependency, expected) in entry.get('dependency_sha256', {}).items():
        if digest(dependency) != expected:
            raise ValueError('Material dependency changed: ' + dependency)
    return (layout, manifest, entry)

def prepare_episode(index, batch_seed, attempt_seed, output, layout_file=None):
    (layout, manifest, entry) = load_verified(index, batch_seed)
    e = layout['ReferenceClutter']
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if layout_file is not None:
        original = ROOT / 'layouts/hard_reference/layouts' / f'session_{index:03d}.json'
        if index >= 50 or Path(layout_file).resolve() not in (original.resolve(), Path(entry['layout']).resolve()):
            raise ValueError('Layout override differs from approved human reference')
    from .hard_collection_policy import assignment, batch_plan
    assigned = assignment(index, batch_seed)
    metadata = dict(hard=True, hard_partition=entry['partition'], hard_scene_mode='reference_layout' if index < 50 else 'shared_generated', hard_policy=POLICY, hard_assignment=assigned, layout_session=index, seed=attempt_seed, attempt_seed=attempt_seed, source_layout=entry['layout'] if index < 50 else None, verified_layout=entry['layout'], layout_policy='verified_human_reference' if index < 50 else 'verified_independent_generated', human_reference=index < 50, generated_scene_seed=e['source'].get('generated_scene_seed'), assets={a['name']: a['usd_path'] for a in e['task_objects']}, asset_sha256={a['name']: a['asset_sha256'] for a in e['task_objects']}, clutter_count=entry['clutter_count'], table_style=assigned['table_style'], clutter_physics_mode=manifest.get('clutter_physics_mode', 'visual_only_noncolliding'), quality_index=str(INDEX), quality_index_sha256=digest(INDEX), static_scene_acceptance=entry['acceptance'], task_motion_approved=False)
    metadata['task_metric_size_policy'] = e['task_metric_size_policy']
    metadata['native_initial_admission_required'] = manifest.get('admission_mode') == 'native_initial_gate_before_recording_v1'
    for (name, data) in [('layout.json', layout), ('scene_metadata.json', metadata), ('hard_batch_plan.json', batch_plan(batch_seed))]:
        (output / name).write_text(json.dumps(data, indent=2) + '\n')
    return (layout, metadata)

@contextmanager
def _native_dynamic_setup(layout, manifest, prepared):
    if manifest.get('clutter_physics_mode') != 'dynamic_rigid_body':
        yield
        return
    from env.scene_manager.scene_manager import SceneManager
    from types import SimpleNamespace
    from .expert.dynamic_clutter import attach
    original = SceneManager.initialize

    def initialize(manager, sim):
        original(manager, sim)
        e = layout['ReferenceClutter']
        prepared['records'] = _compose(manager.stage, PRIM_ROOT, e['objects'] + e.get('supplemental_objects', []), e['tabletop_z_m'])
        temporary = SimpleNamespace(scene_manager=manager)
        prepared['contacts'] = attach(temporary, e['objects'] + e.get('supplemental_objects', []), PRIM_ROOT, manifest['dynamic_asset_certificates'], initialize=False)
        prepared['handles'] = temporary.quality_dynamic_clutter
    SceneManager.initialize = initialize
    from .hard_physics import dynamic_substeps
    try:
        with dynamic_substeps():
            yield
    finally:
        SceneManager.initialize = original

def apply_direct_table_color(env, assigned):
    """Reuse native shared-runtime color binding; no generated texture or UV map."""
    import numpy as np
    from pxr import Usd, UsdGeom, UsdShade
    from core.common.table_appearance import STYLES
    from core.common.official_environment import apply_table_color
    table_object = env.scene_manager._tables[0]
    stage = env.scene_manager.stage
    path = str(table_object.prim_path)
    legacy = stage.GetPrimAtPath(path + '/Ego2SimTableAppearance')
    if legacy:
        stage.RemovePrim(legacy.GetPath())
    srgb = np.asarray(STYLES[assigned['table_style']][1], float)
    rgb = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    audit = apply_table_color(stage, path, tuple(rgb.tolist()), table_object=table_object)
    materials = set()
    meshes = 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(path)):
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputeVisibility() == 'invisible':
            continue
        (material, _) = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if not material:
            raise RuntimeError('Direct table color material missing')
        source = material.ComputeSurfaceSource()
        if not source:
            raise RuntimeError('Direct table color shader missing')
        shader = source[0]
        color = shader.GetInput('diffuseColor')
        if shader.GetIdAttr().Get() != 'UsdPreviewSurface' or not color or color.HasConnectedSource():
            raise RuntimeError('Table must use a constant native color without texture connections')
        if not np.allclose(np.asarray(color.Get(), float), rgb, rtol=0, atol=1e-06):
            raise RuntimeError('Bound table color differs from shared palette')
        materials.add(str(material.GetPath()))
        meshes += 1
    if not meshes:
        raise RuntimeError('No native tabletop mesh accepted the direct color')
    return {**audit, 'policy': 'shared_native_direct_table_color_v1', 'kind': 'solid', 'palette_key': assigned['table_style'], 'palette_srgb': srgb.tolist(), 'application_api': 'shared_runtime.official_environment.apply_table_color', 'texture_file': None, 'texture_connections': False, 'native_materials': sorted(materials), 'verified_visible_meshes': meshes, 'physics_modified': False}

def create_scene(repo, task_name, gpu, seed, app, layout, *, appearance_output_dir, hard_index, hard_batch_seed, scene_seed, **kwargs):
    (expected, manifest, entry) = load_verified(hard_index, hard_batch_seed)
    if layout != expected:
        raise ValueError('Runtime differs from accepted scene')
    from core.common.official_scene import create_official_scene
    from core.common.hard_lighting import apply_colored_fill_light
    from .hard_collection_policy import assignment
    from .expert.scene import local_asset_loading
    from .hard_initial_clearance import hard_initial_contact_margin, audit_environment
    e = layout['ReferenceClutter']
    assets = {a['name']: a['usd_path'] for a in e['task_objects']}
    native = {k: v for (k, v) in layout.items() if k != 'ReferenceClutter'}
    prepared = {}
    with _native_dynamic_setup(layout, manifest, prepared), hard_initial_contact_margin(), local_asset_loading(assets):
        (env, cfg, visuals) = create_official_scene(repo, task_name, gpu, seed, app, native, **kwargs)
    try:
        _check_actual_camera(env)
        stage = env.scene_manager.stage
        if manifest.get('clutter_physics_mode') == 'dynamic_rigid_body':
            records = prepared['records']
            from .hard_physics import audit_integration
            visuals['physics_integration'] = audit_integration(env, float(cfg.sim.dt))
            env.quality_dynamic_tabletop_z = e['tabletop_z_m']
            env.quality_dynamic_clutter = prepared['handles']
            from pxr import UsdPhysics
            for record in env.quality_dynamic_clutter:
                UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(record['path'])).CreateKinematicEnabledAttr(False)
            for _ in range(2):
                env.sim_step(render=False)
            for record in env.quality_dynamic_clutter:
                record['body'].initialize()
            visuals['dynamic_clutter_contacts'] = prepared['contacts']
        else:
            records = _compose(stage, PRIM_ROOT, e['objects'] + e.get('supplemental_objects', []), e['tabletop_z_m'])
        assigned = assignment(hard_index, hard_batch_seed)
        table = apply_direct_table_color(env, assigned)
        light = apply_colored_fill_light(stage, assigned['lighting'])
        clutter = dict(applied=True, object_count=len(records), objects=records, metric_calibrated=False)
        visuals['color_rgb'] = table['color_rgb']
        visuals['table_color_source'] = table['application_api']
        visuals.update(reference_clutter=clutter, reference_table=table, hard_lighting=light, hard_collection_scene=dict(policy=POLICY, partition=entry['partition'], assignment=assigned, clutter=clutter, table=table, lighting=light, clutter_physics_mode=manifest.get('clutter_physics_mode', 'visual_only_noncolliding'), static_scene_acceptance=entry['acceptance']), initial_clearance=audit_environment(env), quality_index_sha256=digest(INDEX), task_motion_approved=False)
        return (env, cfg, visuals)
    except BaseException:
        env.close()
        raise
