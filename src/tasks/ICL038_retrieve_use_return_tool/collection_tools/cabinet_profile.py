"""ICL053 cabinet appearance with ICL038-owned placement and drawer landmarks."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from pathlib import Path
import hashlib
import numpy as np
from .icl053_scene_config import resolve_cabinet
ROOT = Path(__file__).resolve().parents[1]
REFERENCE_SCALE = np.array([0.22, 0.22, 0.16])
SCALE = 1.5 * REFERENCE_SCALE
BOARD_SHIFT_X = 0.08 * (SCALE[1] / REFERENCE_SCALE[1] - 1.0)
STYLE = 'coffee_white_contrast'
ERASER_SCALE = 0.68
ERASER_QUATERNION_WXYZ = np.array([1.0, 0.0, 0.0, 0.0])
OVERLAY = ROOT / 'assets/usd/three_drawer_cabinet_coffee_white_contrast.usda'
TABLE_TOP = 0.765
SOURCE_BOTTOM_Z = -0.80325905
SOURCE_TOP_Z = 0.8112360581426208

def appearance():
    return resolve_cabinet({}, STYLE)

def placement(expert=False):
    ratio = SCALE / REFERENCE_SCALE
    if expert and np.allclose(ratio, 0.7):
        xy = [-0.13, 0.06]
    elif expert:
        xy = [-0.13 - 0.42832105114650654 * (SCALE[1] - REFERENCE_SCALE[1]) + BOARD_SHIFT_X + 0.04 * (ratio[1] - 1.0), 0.06 + 0.16 * (ratio[0] - 1.0)]
    else:
        xy = [-0.29, 0.2]
    from .layout_variation import plan, point
    value = np.array([*xy, TABLE_TOP - SOURCE_BOTTOM_Z * SCALE[2] + 0.001])
    if expert:
        value[:2] += plan()['cabinet_delta_xy_m']
        value = point(value)
    return value

def landmarks():
    """Rescale cabinet landmarks; keep tool scale separate from cabinet scale."""
    from .layout_variation import point, plan
    position = point(placement(True))
    ratio = SCALE / REFERENCE_SCALE
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    legacy_position = np.array([-0.13, 0.06, TABLE_TOP - SOURCE_BOTTOM_Z * 0.27 + 0.001])

    def mapped(point):
        local = rotation.T @ (np.asarray(point) - legacy_position) / 0.27
        return position + rotation @ (SCALE * local)
    floor_z = float(mapped([-0.13031, 0.051, 0.92951])[2])
    tool = mapped([-0.13031, 0.051, 0.92951])
    tool[0] -= 0.01 * (SCALE[1] / REFERENCE_SCALE[1] - 1.0)
    tool[1] = 0.0594 + (position[1] - 0.06)
    tool[2] = floor_z + 0.004
    tool[:2] += plan()['eraser_delta_xy_m']
    return dict(expert_cabinet_xy_m=point(position)[:2].tolist(), eraser_initial_position_m=point(tool).tolist(), eraser_initial_quaternion_wxyz=ERASER_QUATERNION_WXYZ.tolist(), eraser_initial_working_normal_world=[0.0, 0.0, -1.0], eraser_working_normal_local=[0.0, 0.0, -1.0], eraser_working_face='black source +Y face; canonical runtime -Z', middle_drawer_floor_z_m=floor_z, cabinet_top_z_m=float(position[2] + SOURCE_TOP_Z * SCALE[2]), cabinet_scale_relative_to_reference=(SCALE / REFERENCE_SCALE).tolist(), drawer_handle_closed_m=point(mapped([-0.13031, -0.0635, 1.03785])).tolist(), drawer_open_target_m=float(min(0.288, 0.177 * SCALE[0] / 0.27 + 0.06 * max(ratio[0] - 1.0, 0.0))), middle_drawer_joint='joint_2')

def asset_hashes():
    files = sorted((ROOT / 'assets/t04_solid_v1').rglob('*')) + [OVERLAY]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}

def require_current_pilot(result):
    """A legacy larger-cabinet pilot cannot authorize the changed scene."""
    layout = result.get('layout', {})
    if layout.get('cabinet_scale_xyz') != SCALE.tolist():
        raise ValueError('Pilot cabinet scale differs from current requested size')
    if layout.get('cabinet_asset_sha256') != asset_hashes():
        raise ValueError('Pilot cabinet differs from current ICL053 cabinet; revalidate the complete task')
    current = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT / 'collection_tools').glob('*.py')}
    if result.get('source_sha256') != current:
        raise ValueError('Pilot source differs from current tools; revalidate before collection')
    if result.get('layout', {}).get('eraser_uniform_scale') != ERASER_SCALE:
        raise ValueError('Pilot eraser scale differs from current task assets')
    if result.get('layout', {}).get('eraser_asset_sha256') != eraser_asset_hashes():
        raise ValueError('Pilot eraser geometry/material/working face differs from current task assets')

def eraser_asset_hashes():
    files = [ROOT / 'assets/usd/whiteboard_eraser.usda', ROOT / 'assets/usd/build_report.json']
    files += sorted((ROOT / 'assets/usd').glob('eraser_base_color_*.png'))
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
