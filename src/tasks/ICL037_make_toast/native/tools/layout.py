"""Deterministic, materially distinct Clean tabletop layouts."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
BREAD = tuple(f'bread_{index}' for index in range(4))
RACK_OFFSETS_XY_M = ((0., 0.), (.017, .021), (-.010, .022), (.032, -.006),
                     (-.015, .013), (-.029, .026))
PLATE_SCALE_XY = 1.42
INSTRUCTION = 'Put two slices in the toaster, start it, then take both slices out and place them on the plate.'
# World x, y, yaw degrees for the rack, toaster and serving plate.
# Each family is independently qualified before use in collection.
FAMILIES = (
    ((-.253, -.090, 1), (-.048, -.220, -118), (.228, -.133, 3)),
    ((-.31, -.16, 24), (-.055, -.210, -118), (-.065, .030, 0)),
    ((-.164, -.088, -18), (-.073, -.215, -122), (-.27, .060, 0)),
    ((-.30, -.065, 10), (-.057, -.216, -123), (.165, .049, 0)),
    ((-.28, -.095, 38), (-.060, -.215, -125), (.142, -.015, 0)),
)


def digest(layout):
    return hashlib.sha256(json.dumps(layout, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def orientation(wxyz):
    return Rotation.from_quat(np.roll(wxyz, -1))


def wxyz(rotation):
    return np.roll(rotation.as_quat(), 1).tolist()


def set_pose(record, position, rotation):
    record.update(default_pos=np.asarray(position).tolist(), default_ori=wxyz(rotation))


def sample(seed, family, *, nominal=False, toaster_variant=2):
    default = json.loads((ROOT / 'configs/official_seed0.json').read_text())
    rng = np.random.default_rng(seed)
    if not 0 <= family < len(FAMILIES):
        raise ValueError(f'Unknown layout family {family}')
    points = np.array(FAMILIES[family], dtype=float)
    if not nominal:
        radii = np.array([[.024, .018, 7], [.008, .009, 3.5], [.030, .021, 22]])
        if family == 0:
            radii[0, :2] = [.023, .018]
            radii[2, :2] = [.016, .018]
        if family == 2:
            radii[0] = [.014, .011, 5]
            radii[2, :2] = [.018, .016]
        points += rng.uniform(-radii, radii)
    rack_xy, oven_xy, dish_xy = points
    return assemble(default, rack_xy, oven_xy, dish_xy, toaster_variant)


def assemble(layout, rack_xy, oven_xy, dish_xy, toaster_variant):
    rack, = layout['Geometry']['bread_shelf']
    old_rack_position = np.asarray(rack['default_pos'])
    new_rack_position = np.r_[rack_xy[:2], old_rack_position[2]]
    new_rack_rotation = Rotation.from_euler('z', rack_xy[2], degrees=True)
    relative = new_rack_rotation * orientation(rack['default_ori']).inv()
    for bread in layout['Rigid']['bread']:
        offset = np.asarray(bread['default_pos']) - old_rack_position
        set_pose(bread, new_rack_position + relative.apply(offset), relative * orientation(bread['default_ori']))
    set_pose(rack, new_rack_position, new_rack_rotation)
    oven, = layout['Articulation']['toaster']
    oven['category_idx'] = toaster_variant
    oven_z = (.845, .841, .841)[toaster_variant]
    set_pose(oven, [*oven_xy[:2], oven_z], Rotation.from_euler('z', oven_xy[2], degrees=True))
    plate = {'category': 'plate', 'category_idx': 2, 'label': 'plate', 'scale': [PLATE_SCALE_XY, PLATE_SCALE_XY, 1.],
             'relative_plane': 'Table', 'physics': {'type': 'rigid', 'mass': .5}}
    set_pose(plate, [*dish_xy[:2], .779], Rotation.from_euler('z', dish_xy[2], degrees=True))
    layout['Rigid']['plate'] = [plate]
    return layout


def slot_probe(layout):
    """Diagnostic fixture with bread initialized above the slots so gravity seats it."""
    oven, = layout['Articulation']['toaster']
    origin = np.array(oven['default_pos'])
    frame = orientation(oven['default_ori'])
    long, normal, up = frame.as_matrix().T
    attitude = Rotation.from_matrix(np.column_stack((-up, np.cross(normal, -up), normal)))
    path = ROOT / f"runtime/Assets/Object/RoboDojo/Articulation/toaster/{oven['category_idx']:05d}/metadata.json"
    slots = json.loads(path.read_text())['passive']['functional']
    for index, tag in ((0, 'toast_slot2'), (3, 'toast_slot1')):
        local = np.array(slots[tag]['frame'])[:, :3].mean(axis=0)
        center = origin + frame.apply(local + [0., -.005, .22])
        set_pose(layout['Rigid']['bread'][index], center, attitude)
    return layout
