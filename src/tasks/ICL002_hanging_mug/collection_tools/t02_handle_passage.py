"""Finite peg passage through the complete handle thickness, in cup-local coordinates."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from shapely.geometry import Polygon, Point

def handle_passage(position, orientation, geometry, hook, half_thickness=None):
    axis = np.asarray(orientation).T @ np.asarray(hook['axis'], float)
    origin = np.asarray(orientation).T @ (np.asarray(hook['position_m']) - position)
    cosine = abs(float(axis[1]))
    half = float(geometry.get('handle_half_thickness_y_m', 0.0) if half_thickness is None else half_thickness)
    report = dict(passed=False, cosine=cosine, handle_half_thickness_y_m=half)
    if cosine < 0.15:
        return dict(report, reason='peg is nearly parallel to handle plane')
    parameter = (geometry['hole_center_local_m'][1] - origin[1]) / axis[1]
    point = origin + parameter * axis
    radius = float(hook['peg_radius_m'])
    clearance = radius / cosine + 0.0005
    aperture = Polygon(geometry['hole_polygon_xz_m']).buffer(-clearance)
    inside = not aperture.is_empty and aperture.contains(Point(point[0], point[2]))
    required_half = (half + radius * np.sqrt(max(0.0, 1.0 - cosine * cosine))) / cosine
    (near, far) = (parameter - required_half, parameter + required_half)
    tip_margin = float(hook['tip_projection_m'] - far)
    passed = inside and near > 0.001 and (tip_margin > 0.003)
    return dict(report, passed=bool(passed), inside_aperture=bool(inside), peg_plane_parameter_m=float(parameter), required_half_length_m=float(required_half), near_face_parameter_m=float(near), far_face_parameter_m=float(far), tip_beyond_far_face_m=tip_margin, peg_tip_remaining_m=float(hook['tip_projection_m'] - parameter), intersection_local_m=point.tolist())
