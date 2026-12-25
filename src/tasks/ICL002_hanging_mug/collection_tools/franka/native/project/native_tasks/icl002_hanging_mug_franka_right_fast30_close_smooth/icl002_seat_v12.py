"""Estimate a near-support seat from the actual handle-section polygon."""
import numpy as np
from shapely.geometry import LineString, Polygon


def seat_profile(geometry, peg_radius_m, clearance_m=.0015):
    hole = np.asarray(geometry['hole_center_local_m'], dtype=float)
    shape = Polygon(geometry['hole_polygon_xz_m'])
    if not shape.is_valid or shape.is_empty:
        raise RuntimeError('Invalid actual handle section')
    # At release, local +X is the gravity-opposing direction. Approach the
    # upper inner wall without commanding mesh penetration or changing physics.
    ray = LineString([(float(hole[0]), float(hole[2])),
                      (float(shape.bounds[2]) + .01, float(hole[2]))])
    intersection = shape.intersection(ray)
    if intersection.is_empty:
        raise RuntimeError('Handle centre has no upper support section')
    upper_clearance = float(intersection.bounds[2] - hole[0])
    drop = upper_clearance - float(peg_radius_m) - float(clearance_m)
    if not .004 < drop < .012:
        raise RuntimeError('Measured support seat outside the bounded contact approach')
    return dict(drop_below_hook_m=drop,
                upper_inner_wall_from_hole_center_m=upper_clearance,
                nominal_surface_clearance_m=float(clearance_m),
                peg_radius_m=float(peg_radius_m),
                method='actual_handle_section_near_support',
                physical_support_verified=False)
