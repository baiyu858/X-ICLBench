"""Read a measured real-episode layout without sampling or recentering."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import json
import math
import hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def load_layout(episode_id=0, *, layout_file=None, require_calibrated=False, allow_review=False):
    if isinstance(episode_id, bool) or not isinstance(episode_id, int) or (not 0 <= episode_id < 75):
        raise ValueError('episode_id must be an integer in 0..74')
    path = Path(layout_file).resolve() if layout_file is not None else ROOT / f'layout/clean/ep_{episode_id:03d}.json'
    raw = _public_loads(path.read_text())
    metadata = copy.deepcopy(raw['_icl062'])
    registration = ROOT / metadata['registration']
    registration_bytes = registration.read_bytes()
    if hashlib.sha256(registration_bytes).hexdigest() != metadata['registration_sha256']:
        raise ValueError('Registration changed; rebuild all real layouts instead of mixing coordinate frames')
    mapping = _public_loads(registration_bytes)
    if mapping.get('method') == 'shared_head_view_pixel_registration_v2':
        from core.common.official_scene import DEFAULT_SCENE_PROFILE
        profile = DEFAULT_SCENE_PROFILE.camera
        expected = (tuple(mapping['sim_head_camera_position_m']), tuple(mapping['sim_head_camera_quaternion_wxyz']), tuple(mapping['sim_head_resolution_px']), mapping['sim_head_focal_length_mm'], mapping['sim_head_horizontal_aperture_mm'], mapping['sim_head_vertical_aperture_mm'])
        current = (profile.position, profile.quaternion_wxyz, profile.resolution, profile.focal_length_mm, profile.horizontal_aperture_mm, profile.vertical_aperture_mm)
        if expected != current:
            raise ValueError('Sim head camera profile changed; rebuild head-view layouts')
    if require_calibrated and (not metadata.get('metric_calibrated')):
        raise ValueError('This layout uses estimated table registration, not external calibration')
    if metadata.get('review_flags') and (not allow_review):
        raise ValueError(f"Layout requires review: {metadata['review_flags']}; inspect its observation before allow_review=True")
    layout = {key: copy.deepcopy(value) for (key, value) in raw.items() if not key.startswith('_')}
    bowls = layout['Rigid']['bowl']
    if len(bowls) != 3 or {b['label'] for b in bowls} != {'bowl0', 'bowl1', 'bowl2'}:
        raise ValueError('Layout must contain exactly three distinctly labelled bowls')
    roles = metadata['task_roles']
    if len(roles['moved_labels']) != 2 or len(set(roles['moved_labels'])) != 2 or set(roles['moved_labels']) | {roles['receiver_label']} != {'bowl0', 'bowl1', 'bowl2'}:
        raise ValueError('Invalid receiver/moved-bowl roles')
    assets = {}
    for bowl in bowls:
        if len(bowl['default_pos']) != 3 or not all((math.isfinite(v) for v in bowl['default_pos'])):
            raise ValueError('Invalid real bowl position')
        asset = (ROOT / bowl['asset_override']).resolve(strict=True)
        if not asset.is_relative_to((ROOT / 'assets').resolve()):
            raise ValueError('Expected an asset inside the task package')
        if bowl.get('rotate_rand') or bowl['xlim'] != [bowl['default_pos'][0]] * 2 or bowl['ylim'] != [bowl['default_pos'][1]] * 2:
            raise ValueError('Real layouts must not resample object positions')
        assets[bowl['label']] = str(asset)
    metadata.update(source_layout=str(path), assets=assets)
    return (layout, assets, metadata)

