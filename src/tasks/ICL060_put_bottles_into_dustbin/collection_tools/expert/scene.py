"""Preserve the original two-bottle layouts with corrected shared scene and cameras."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
BOTTLES = ('bottle0', 'bottle1')
READY_HOME = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def validate_collection_layout(repo, source):
    layout = _public_loads(Path(source).read_text())
    if set(o["label"] for o in layout["Rigid"]["bottle"]) != set(BOTTLES):
        raise ValueError("Expected the two task bottles")
    return Path(source), layout


def scene_profile_for_layout(layout):
    """Use exactly the shared camera profile recorded by ICL059; no recentering."""
    from core.common.official_scene import DEFAULT_SCENE_PROFILE
    if 'ReferenceClutter' in layout:
        extension = layout['ReferenceClutter']
        if extension.get('quality_policy') == 'source_identity_preserved_exact_support_baked_assets_1cm_pair_6cm_bottle_halo_density_candidate_v1':
            from ..quality_scene_runtime import load_verified
            (approved, _, _) = load_verified(extension.get('source_slot') if extension.get('source_slot') is not None else int(extension['source']['session'][-3:]), 42)
            if layout != approved:
                raise ValueError('Scene profile differs from exact approved quality layout')
            from dataclasses import asdict
            if extension['camera_profile'] != _public_loads(json.dumps(asdict(DEFAULT_SCENE_PROFILE.camera))):
                raise ValueError('Approved layout camera differs from shared profile')
            return DEFAULT_SCENE_PROFILE
        from ..hard_reference_runtime import validate_layout
        validate_layout(layout)
        return DEFAULT_SCENE_PROFILE
    return DEFAULT_SCENE_PROFILE

def prepare_episode(repo, seed, output, layout_file=None, *, bottle_bin_clearance_m=0.0, bin_scale=None, bin_shift_xy=None, max_bottle_shift_m=0.04, bottle_shifts=None):
    source = Path(layout_file) if layout_file is not None else None
    if source is None:
        from ..hard_collection_policy import eval_layout
        source_layout = eval_layout(seed)
    else:
        _, source_layout = validate_collection_layout(repo, source)
    layout = copy.deepcopy(source_layout)
    bin_adjustment = None
    if bin_scale is not None:
        import numpy as np
        factors = np.asarray(bin_scale, float)
        if factors.shape != (3,) or not np.isfinite(factors).all() or np.any(factors <= 0):
            raise ValueError('Bin scale must contain three finite positive factors')
        item = layout['Geometry']['dustbin'][0]
        old_scale = np.asarray(item.get('scale', [1.0, 1.0, 1.0]), float)
        before = copy.deepcopy(item)
        bottom = item['default_pos'][2] - 0.11 * old_scale[2]
        item['scale'] = (old_scale * factors).tolist()
        item['default_pos'][2] = float(bottom + 0.11 * item['scale'][2])
        if item.get('zlim') is not None:
            item['zlim'] = [item['default_pos'][2]] * 2
        bin_adjustment = dict(before=before, after=copy.deepcopy(item), nominal_outer_dimensions_m=(np.array([0.25, 0.25, 0.22]) * item['scale']).tolist(), nominal_inner_opening_m=(np.array([0.21, 0.21]) * np.asarray(item['scale'])[:2]).tolist(), bottom_z_m=bottom)
    if bin_shift_xy is not None:
        import numpy as np
        shift = np.asarray(bin_shift_xy, float)
        if shift.shape != (2,) or not np.isfinite(shift).all() or np.linalg.norm(shift) > 0.10000001:
            raise ValueError('Bin XY translation must be finite and at most 10 cm')
        item = layout['Geometry']['dustbin'][0]
        item['default_pos'][:2] = (np.asarray(item['default_pos'][:2]) + shift).tolist()
        for (axis, key) in enumerate(('xlim', 'ylim')):
            if item.get(key) is not None:
                item[key] = (np.asarray(item[key]) + shift[axis]).tolist()
        if bin_adjustment is not None:
            bin_adjustment['after'] = copy.deepcopy(item)
    adjustments = []
    if bottle_shifts:
        import numpy as np
        from .layout_adjustment import safe_bottle_shift
        if not isinstance(bottle_shifts, dict) or set(bottle_shifts) - set(BOTTLES):
            raise ValueError('Workspace corrections require original bottle labels')
        for (label, delta) in sorted(bottle_shifts.items()):
            delta = np.asarray(delta, float)
            if not np.isfinite(delta).all() or not safe_bottle_shift(layout, label, delta, max_shift=max_bottle_shift_m):
                raise ValueError('Unsafe recorded workspace correction: ' + label)
            item = next((item for item in layout['Rigid']['bottle'] if item['label'] == label))
            before = np.asarray(item['default_pos'], float)
            item['default_pos'] = (before + np.r_[delta, 0.0]).tolist()
            for (axis, key) in enumerate(('xlim', 'ylim')):
                if item.get(key) is not None:
                    item[key] = (np.asarray(item[key]) + delta[axis]).tolist()
            adjustments.append(dict(label=label, before_m=before.tolist(), after_m=item['default_pos'], shift_xy_m=delta.tolist(), reason='bounded_reachable_workspace_correction'))
    if bottle_bin_clearance_m > 0:
        from .layout_adjustment import move_close_bottles
        (layout, outward_adjustments) = move_close_bottles(layout, bottle_bin_clearance_m, max_bottle_shift_m)
        adjustments.extend(outward_adjustments)
    if bottle_shifts:
        for item in layout['Rigid']['bottle']:
            initial = next((b for b in source_layout['Rigid']['bottle'] if b['label'] == item['label']))
            if np.linalg.norm(np.asarray(item['default_pos'])[:2] - np.asarray(initial['default_pos'])[:2]) > max_bottle_shift_m + 1e-08:
                raise ValueError('Combined bottle corrections exceed recorded translation limit')
    if sorted((item['label'] for item in layout['Rigid']['bottle'])) != list(BOTTLES):
        raise ValueError('Expected exactly bottle0 and bottle1')
    if [item['label'] for item in layout['Geometry']['dustbin']] != ['dustbin']:
        raise ValueError('Expected one tabletop dustbin')
    if layout['Geometry']['dustbin'][0]['relative_plane'] != 'Table':
        raise ValueError('Original ICL060 dustbin must remain on the table')
    assets = {label: str((ROOT / 'assets/usd' / filename).resolve(strict=True)) for (label, filename) in [('bottle0', 'bottle_left.usda'), ('bottle1', 'bottle_right.usda'), ('dustbin', 'dustbin_cream.usda')]}
    metadata = dict(source_task='RoboDojo/put_bottles_into_dustbin',
                    source_layout=str(source) if source else None,
                    source_layout_sha256=hashlib.sha256(json.dumps(source_layout, sort_keys=True).encode()).hexdigest(),
                    generated_seed=seed if source is None else None, layout_policy='seeded_two_bottle_scene',
                    assets=assets, asset_sha256={k: _digest(v) for k, v in assets.items()},
                    scene_profile=scene_profile_for_layout(layout).metadata(seed),
                    robot_initial_arm_joints_rad=list(READY_HOME),
                    robot_initial_pose_policy='native_x5_default_unmodified_v1')
    metadata.update(layout_adjustments=adjustments, applied_layout_unchanged=not bool(adjustments or bin_adjustment), bin_resize=bin_adjustment, bin_translation_xy_m=list(bin_shift_xy) if bin_shift_xy is not None else None, requested_bottle_bin_clearance_m=bottle_bin_clearance_m, maximum_bottle_shift_m=max_bottle_shift_m)
    if bottle_shifts:
        metadata['requested_workspace_shifts_xy_m'] = copy.deepcopy(bottle_shifts)
    if adjustments:
        metadata['layout_policy'] = 'bounded_outward_bottle_shift_v2'
    if bin_adjustment:
        metadata['layout_policy'] = 'resized_bin_with_recorded_bottle_clearance_v1'
    for (name, value) in [('source_layout.json', source_layout), ('layout.json', layout), ('scene_metadata.json', metadata)]:
        (Path(output) / name).write_text(json.dumps(value, indent=2) + '\n')
    return (layout, metadata)

def validate_recorded_layout(directory, metadata):
    """Replay only the recorded authorized resize and bounded bottle shifts."""
    import numpy as np
    from tempfile import TemporaryDirectory
    directory = Path(directory)
    validate_collection_layout(None, directory / 'source_layout.json')
    resize = metadata.get('bin_resize')
    factors = None
    if resize:
        before = np.asarray(resize['before'].get('scale', [1.0, 1.0, 1.0]), float)
        factors = np.asarray(resize['after']['scale'], float) / before
        if not np.allclose(factors, [0.88, 0.88, 0.75], rtol=0.0, atol=1e-09):
            raise ValueError('Unapproved bin resize factors')
    clearance = metadata.get('requested_bottle_bin_clearance_m', 0.0)
    if not 0 <= clearance <= 0.1:
        raise ValueError('Invalid recorded bottle/bin clearance')
    maximum_shift = metadata.get('maximum_bottle_shift_m', 0.04)
    if not 0 <= maximum_shift <= 0.10000001:
        raise ValueError('Invalid recorded bottle shift limit')
    with TemporaryDirectory(prefix='icl060-layout-validation-') as output:
        (expected, expected_meta) = prepare_episode(None, 0, output, layout_file=directory / 'source_layout.json', bottle_bin_clearance_m=clearance, bin_scale=factors, bin_shift_xy=metadata.get('bin_translation_xy_m'), max_bottle_shift_m=maximum_shift, bottle_shifts=metadata.get('requested_workspace_shifts_xy_m'))
    actual = _public_loads((directory / 'layout.json').read_text())
    if actual != expected:
        raise ValueError('Recorded layout differs from reproducible source adjustments')
    for key in ('layout_adjustments', 'bin_resize', 'bin_translation_xy_m'):
        if metadata.get(key) != expected_meta.get(key):
            raise ValueError('Layout adjustment metadata does not match source: ' + key)
    return True

@contextmanager
def local_asset_loading(assets):
    """Restore the original task assets without changing native robot configuration."""
    from env.scene_manager.scene_manager import SceneManager
    original = SceneManager.create_scene_object
    loaded = []

    def create(manager, env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale):
        label = inst_cfg.get('label')
        if label in assets:
            asset_to_spawn = assets[label]
            inst_cfg['usd_path'] = asset_to_spawn
            loaded.append(dict(label=label, path=asset_to_spawn, prim_path=prim_path))
        return original(manager, env_id, asset_to_spawn, prim_path, inst_cfg, default_pos, default_ori, scale)
    SceneManager.create_scene_object = create
    try:
        yield loaded
    finally:
        SceneManager.create_scene_object = original
