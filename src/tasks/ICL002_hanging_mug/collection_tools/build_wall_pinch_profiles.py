"""Fit inside/outside grasps using real X5 STL fingers and copied mug collision meshes.

Static contact uses sampled horizontal slabs; entry uses conservative swept
finger projections. This is a geometric check, not a force/contact simulation.
"""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np
import trimesh
from scipy.spatial import ConvexHull
from shapely.geometry import Polygon
from shapely.affinity import translate
from build_geometry_catalog import collision_mesh
from t02_wall_pinch import ROOT, PROFILE_PATH
TCP = np.array([0.151, 0.0, -0.000244])

def section_solid(mesh, z):
    section = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
    if section is None:
        return Polygon()
    polygons = []
    for loop in section.discrete:
        if np.linalg.norm(loop[0] - loop[-1]) > 1e-06:
            raise ValueError('Open mug cross section; cannot validate wall insertion')
        polygon = Polygon(loop[:, :2])
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        if not polygon.is_empty:
            polygons.append(polygon)
    region = Polygon()
    for polygon in sorted(polygons, key=lambda p: p.area, reverse=True):
        region = region.symmetric_difference(polygon)
    return region

def projected_hull(vertices, edges, low, high):
    mask = vertices[:, 2] <= high
    if np.isfinite(low):
        mask &= vertices[:, 2] >= low
    points = [vertices[mask]]
    (a, b) = (vertices[edges[:, 0]], vertices[edges[:, 1]])
    for plane in (low, high):
        if not np.isfinite(plane):
            continue
        crossed = (a[:, 2] - plane) * (b[:, 2] - plane) < 0
        (aa, bb) = (a[crossed], b[crossed])
        if len(aa):
            points.append(aa + (bb - aa) * ((plane - aa[:, 2]) / (bb[:, 2] - aa[:, 2]))[:, None])
    points = np.concatenate(points)[:, :2]
    if len(points) < 3 or np.linalg.matrix_rank(points - points[0]) < 2:
        return Polygon()
    return Polygon(points[ConvexHull(points).vertices])

def checked_profile(cup, geom, source, sign, fingers, sections):
    angle = source['angle_rad']
    radial = np.array([np.cos(angle), np.sin(angle), 0.0])
    down = np.array([0.0, 0.0, -1.0])
    tool = np.column_stack([down, radial * sign, np.cross(down, radial * sign)])
    grasp = np.asarray(source['grasp_local_m'])
    prepared = []
    for (index, (mesh, origin, axis)) in enumerate(fingers):
        vertices = (mesh.vertices + origin - TCP) @ tool.T + grasp
        direction = tool @ axis
        (slabs, sweeps) = ([], [])
        for (z, material) in sections:
            if z < vertices[:, 2].min() - 0.0004:
                continue
            slab = projected_hull(vertices, mesh.edges_unique, z - 0.0004, z + 0.0004)
            swept = projected_hull(vertices, mesh.edges_unique, z - 0.1, z + 0.0004)
            if not slab.is_empty:
                slabs.append((material, slab))
            if not swept.is_empty:
                sweeps.append((material, swept))

        def intersects(q, pairs, shift=0.0, margin=0.0, direction=direction):
            displacement = direction * q + radial * shift
            for (material, shape) in pairs:
                moved = translate(shape, xoff=displacement[0], yoff=displacement[1])
                if margin:
                    moved = moved.buffer(margin)
                if material.intersection(moved).area > 1e-10:
                    return True
            return False
        if not slabs or intersects(0.032, slabs):
            raise ValueError('Finger cannot fit inside/outside cup at bounded jaw opening')
        (low, high) = (0.0, 0.032)
        if not intersects(low, slabs):
            threshold = 0.0
        else:
            for _ in range(14):
                middle = (low + high) / 2
                if intersects(middle, slabs):
                    low = middle
                else:
                    high = middle
            threshold = high
        prepared.append((threshold, intersects, slabs, sweeps, float(direction @ radial)))
    inner = next((item for item in prepared if item[-1] < 0))
    outer = next((item for item in prepared if item[-1] > 0))
    shift = (outer[0] - inner[0]) / 2
    contact = (outer[0] + inner[0]) / 2
    if not 0.0002 < contact < 0.025 or abs(shift) > 0.018:
        raise ValueError('Finite-pad contact requires an excessive gap/centre correction')
    if any((hit(contact + 0.0001, slabs, shift) for (_, hit, slabs, _, _) in prepared)) or not all((hit(contact - 0.0001, slabs, shift) for (_, hit, slabs, _, _) in prepared)):
        raise ValueError('The two finite pads do not bracket bilateral wall contact')
    selected_opening = None
    for clearance in (0.002, 0.003, 0.004, 0.006, 0.008, 0.01):
        opening = contact + clearance
        if opening > 0.032:
            continue
        if not any((hit(opening, sweeps, shift, 0.0005) for (_, hit, _, sweeps, _) in prepared)):
            selected_opening = opening
            break
    if selected_opening is None:
        raise ValueError('No collision-clear sampled vertical insertion with one inner finger')
    if any((hit(0.044, sweeps, shift, 0.0005) for (_, hit, _, sweeps, _) in prepared)):
        raise ValueError('Fully open descent would intersect the cup; reject rather than close above rim')
    inner_radius = np.linalg.norm(grasp[:2] - geom['body_center_xy_m']) - source['wall_thickness_m'] / 2
    outer_radius = inner_radius + source['wall_thickness_m']
    result = dict(source)
    result.update(grasp_local_m=(grasp + radial * shift).tolist(), source_wall_midpoint_local_m=grasp.tolist(), contact_joint_position_m=contact, pregrasp_command_m=0.044, release_command_m=selected_opening, fully_open_descent_checked=True, minimum_sampled_opening_m=selected_opening, finger_sign=sign, body_center_xy_m=geom['body_center_xy_m'], inner_wall_radius_m=float(inner_radius), outer_wall_radius_m=float(outer_radius), centre_shift_radial_m=float(shift), minimum_entry_clearance_m=0.0005, bilateral_contact_bracket_m=0.0001, check='sampled finite STL finger slabs plus conservative vertical sweep projections', slice_spacing_m=0.00075, grasp_mode='single_wall_open_descent_v7')
    return result

def main():
    from core.common.asset_paths import asset_root
    parser = argparse.ArgumentParser(description=__doc__)
    workspace = _PublicPath(_public_path('${ROBODOJO_ROOT}')).parent
    parser.add_argument('--robodojo-root', type=Path, default=workspace / 'RoboDojo')
    parser.add_argument('--output', type=Path, default=PROFILE_PATH)
    args = parser.parse_args()
    fingers = []
    for (link, origin, axis) in [('link7', [0.08657, 0.024896, -0.0002436], [0, 1, 0]), ('link8', [0.08657, -0.0249, -0.00024366], [0, -1, 0])]:
        mesh = trimesh.load(asset_root(args.robodojo_root) / f'Robots/x5/meshes/{link}.STL', process=True)
        fingers.append((mesh, np.asarray(origin), np.asarray(axis)))
    catalog = _public_loads((ROOT / 'assets/t02_usd_bundle/geometry_catalog.json').read_text())
    report = {'version': 2, 'mode': 'single_wall_open_descent_v7', 'physical_execution': 'not_run', 'scope': 'sampled geometry only; closing force, lift retention and hook execution need PhysX', 'mugs': {}}
    for (index, geom) in catalog['mugs'].items():
        cup = collision_mesh(ROOT / f'assets/t02_usd_bundle/assets/mug/{int(index):05d}/object.usdz')
        zvalues = np.arange(geom['rim_z_m'] - 0.038, geom['rim_z_m'] - 5e-05, 0.00075)
        sections = [(z, section_solid(cup, z)) for z in zvalues]
        sections = [(z, p) for (z, p) in sections if not p.is_empty]
        (accepted, rejected) = ([], [])
        for source in geom['rim_grasps']:
            if abs(source['angle_rad'] - np.pi) > 1e-06 or not any((abs(source['depth_below_rim_m'] - d) < 1e-06 for d in (0.02, 0.015, 0.01))):
                continue
            for sign in (1, -1):
                try:
                    accepted.append(checked_profile(cup, geom, source, sign, fingers, sections))
                except ValueError as exc:
                    rejected.append({'depth_m': source['depth_below_rim_m'], 'sign': sign, 'reason': str(exc)})
        report['mugs'][index] = {'profiles': accepted, 'rejected': rejected}
        print(f'mug {index}: {len(accepted)} accepted; {len(rejected)} rejected', flush=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    if any((not item['profiles'] for item in report['mugs'].values())):
        raise SystemExit('Some mug types have no geometric single-wall pinch profile')
if __name__ == '__main__':
    main()
