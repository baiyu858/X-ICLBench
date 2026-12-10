"""Both target pens must remain inside the dynamic official holder after release."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

def evaluate(window, pens, holder, dt, expected_count=2):
    failures = []
    if len(pens) != expected_count:
        failures.append(f'Exactly {expected_count} target pens are required')
    if len(window) * dt < 0.5 - 1e-08:
        failures.append('Less than half a second of released object samples')
    hull = ConvexHull(np.asarray(holder['inner_ring_xy_m']))
    metrics = {}
    for (label, spec) in pens.items():
        (positions, depths, penetrations, speeds) = ([], [], [], [])
        for row in window:
            p = np.asarray(row[label]['tip_m'])
            cup = row['pen_holder']
            r = Rotation.from_quat(np.roll(cup['quaternion_wxyz'], -1)).as_matrix()
            local = r.T @ (p - np.asarray(cup['position_m']))
            if not np.isfinite(local).all():
                failures.append(label + ': nonfinite pose')
                continue
            depth = holder['rim_z_m'] - local[2]
            depths.append(float(depth))
            positions.append(p)
            speeds.append(float(np.linalg.norm(row[label]['linear_velocity_m_s'])))
            if depth < 0.035 or local[2] < holder['floor_z_m'] - 0.002:
                failures.append(label + ': insufficient insertion or floor penetration')
            if np.any(hull.equations[:, :2] @ local[:2] + hull.equations[:, 2] > 0.002):
                failures.append(label + ': lower end outside the holder cavity')
            pen_r = Rotation.from_quat(np.roll(row[label]['quaternion_wxyz'], -1)).as_matrix()
            surface = np.asarray(spec['hull_points_local_m'])
            surface = (surface @ pen_r.T + np.asarray(row[label]['position_m']) - np.asarray(cup['position_m'])) @ r
            (a, b) = surface[np.asarray(spec['hull_edges'])].transpose(1, 0, 2)
            clipped = [surface[(surface[:, 2] >= holder['floor_z_m']) & (surface[:, 2] <= holder['rim_z_m'])]]
            for plane in (holder['floor_z_m'], holder['rim_z_m']):
                crosses = (a[:, 2] < plane) & (b[:, 2] > plane) | (b[:, 2] < plane) & (a[:, 2] > plane)
                (aa, bb) = (a[crosses], b[crosses])
                if len(aa):
                    clipped.append(aa + (bb - aa) * ((plane - aa[:, 2]) / (bb[:, 2] - aa[:, 2]))[:, None])
            clipped = np.concatenate(clipped)
            penetration = max(0.0, float(np.max(clipped[:, :2] @ hull.equations[:, :2].T + hull.equations[:, 2]))) if len(clipped) else 0.0
            penetrations.append(penetration)
            if penetration > 0.002:
                failures.append(label + ': pen envelope crosses holder wall by more than 2 mm')
            if r[2, 2] < np.cos(np.deg2rad(45)):
                failures.append('Holder tipped over')
        span = float(np.linalg.norm(np.ptp(positions, axis=0))) if positions else float('inf')
        if span > 0.015:
            failures.append(label + ': not settled after release')
        if not speeds or not np.isfinite(speeds).all() or np.median(speeds) > 0.05:
            failures.append(label + ': excessive or invalid final velocity')
        metrics[label] = {'minimum_depth_m': min(depths) if depths else None, 'position_span_m': span, 'maximum_wall_penetration_m': max(penetrations) if penetrations else None}
    if window:
        cup_positions = np.asarray([row['pen_holder']['position_m'] for row in window])
        if np.linalg.norm(np.ptp(cup_positions, axis=0)) > 0.015:
            failures.append('Holder not settled after release')
        cup_speeds = [np.linalg.norm(row['pen_holder']['linear_velocity_m_s']) for row in window]
        if not np.isfinite(cup_speeds).all() or np.median(cup_speeds) > 0.05:
            failures.append('Holder has excessive or invalid final velocity')
    reasons = sorted(set(failures))
    return {'success': not reasons, 'target_count': expected_count, 'failure_reasons': reasons, 'metrics': metrics, 'stable_window_s': len(window) * dt, 'version': 't15_spatial_single_pen_cup_A_v1' if expected_count == 1 else 't15_official_two_pen_v1'}
