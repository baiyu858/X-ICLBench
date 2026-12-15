"""Keep task objects out of the two robot-occluded lower side regions."""

REGIONS = (
    {'name': 'left_lower_occluded', 'bounds_xy_m': [-.52, -.43, -.16, -.16]},
    {'name': 'right_lower_occluded', 'bounds_xy_m': [.16, -.43, .52, -.16]},
)


def bbox_overlaps_region(low, high, region, margin=0.):
    xmin, ymin, xmax, ymax = region['bounds_xy_m']
    return (low[0] < xmax + margin and high[0] > xmin - margin
            and low[1] < ymax + margin and high[1] > ymin - margin)


def circle_overlaps_region(x, y, radius, region, margin=0.):
    xmin, ymin, xmax, ymax = region['bounds_xy_m']
    near_x = max(xmin, min(x, xmax))
    near_y = max(ymin, min(y, ymax))
    return (x - near_x) ** 2 + (y - near_y) ** 2 < (radius + margin) ** 2


def validate_layout(bounds_by_label, regions=REGIONS):
    for label, (low, high) in bounds_by_label.items():
        for region in regions:
            if bbox_overlaps_region(low, high, region, margin=.005):
                raise ValueError(f'{label} overlaps forbidden {region["name"]}')


def validate_hard_scene(plan, regions=REGIONS):
    for obj in plan['distractors']:
        x, y = obj['position_xyz_m'][:2]
        radius = obj['footprint_radius_m']
        for region in regions:
            if circle_overlaps_region(x, y, radius, region, margin=.005):
                raise ValueError(f'{obj["asset"]["id"]} overlaps forbidden {region["name"]}')


def validate_visible_candidates(layout, selected_label=None):
    """Loose tokens must stay in the two upper rows visible to ICL010 head."""
    loose = [obj for group in layout['Rigid'].values() for obj in group
             if not obj['label'].startswith('t')]
    if len(loose) not in (10, 11):
        raise ValueError('Unexpected loose candidate count')
    for obj in loose:
        x, y = obj['default_pos'][:2]
        if abs(x) > .45 or not any(abs(y - row_y) < 1e-8 for row_y in (.11, .25)):
            raise ValueError(f'{obj["label"]} is outside the visible upper candidate rows')
    if selected_label is not None:
        chosen = next(obj for obj in loose if obj['label'] == selected_label)
        if abs(chosen['default_pos'][1] - .11) > 1e-8:
            raise ValueError('Correct candidate must be in the nearer upper row')


def validate_head_projection(layout, bounds_by_label, head, margin_px=20):
    """Project each loose token's 3D bounding box through the frozen head camera."""
    import numpy as np

    w, h = head['resolution']
    fx = w * head['focal_length_mm'] / head['horizontal_aperture_mm']
    fy = h * head['focal_length_mm'] / head['vertical_aperture_mm']
    qw, qx, qy, qz = head['quat_wxyz']
    rotation = np.array([
        [1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw), 2*(qx*qz+qy*qw)],
        [2*(qx*qy+qz*qw), 1-2*(qx*qx+qz*qz), 2*(qy*qz-qx*qw)],
        [2*(qx*qz-qy*qw), 2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy)],
    ])
    origin = np.asarray(head['pos'], dtype=float)
    projected = {}
    for group in layout['Rigid'].values():
        for obj in group:
            label = obj['label']
            if label.startswith('t'):
                continue
            low, high = bounds_by_label[label]
            corners = np.array([[x, y, z] for x in (low[0], high[0])
                                for y in (low[1], high[1]) for z in (low[2], high[2])])
            camera = (corners - origin) @ rotation
            depth = -camera[:, 2]
            if np.any(depth <= 0):
                raise ValueError(f'{label} is behind the head camera')
            u = w/2 + fx*camera[:, 0]/depth
            v = h/2 - fy*camera[:, 1]/depth
            box = [float(u.min()), float(v.min()), float(u.max()), float(v.max())]
            if box[0] < margin_px or box[1] < margin_px or box[2] > w-margin_px or box[3] > h-margin_px:
                raise ValueError(f'{label} is cropped by the head camera: {box}')
            projected[label] = box
    return {'passed': True, 'margin_px': margin_px, 'pixel_bounds_by_label': projected}
