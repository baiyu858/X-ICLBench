"""Normalize filtered contact signals and expose unverified zero readings."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import numpy as np

def summarize_contacts(matrix, net=None, detail=None):
    values = np.asarray(matrix, float)
    if values.ndim != 3 or values.shape[0] != 2 or values.shape[1] < 1 or (values.shape[2] != 3):
        raise ValueError(f'Expected two finger sensors and matched filters, got {values.shape}')
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite filtered contact matrix')
    vectors = values.sum(axis=1)
    loads = np.linalg.norm(values, axis=2).sum(axis=1)
    source = 'filtered_force_matrix'
    counts = None
    if detail is not None:
        (forces, counts, starts) = detail
        forces = np.asarray(forces, float).reshape(-1)
        counts = np.asarray(counts, int)
        starts = np.asarray(starts, int)
        if counts.shape != values.shape[:2] or starts.shape != counts.shape:
            raise ValueError('Detailed contact sensor/filter counts mismatch')
        normal = np.zeros(2)
        for finger in range(2):
            for (n, start) in zip(counts[finger], starts[finger]):
                if n < 0 or start < 0 or start + n > len(forces):
                    raise ValueError('Detailed contact buffer bounds invalid')
                normal[finger] += np.abs(forces[start:start + n]).sum()
        if not np.isfinite(normal).all():
            raise ValueError('Nonfinite normal contact forces')
        if np.any(normal > loads):
            loads = normal
            source = 'per_contact_normal_forces'
    net_norms = None
    if net is not None:
        net = np.asarray(net, float)
        if net.shape != (2, 3) or not np.isfinite(net).all():
            raise ValueError('Invalid independent net force signal')
        net_norms = np.linalg.norm(net, axis=1).tolist()
    usable = bool(np.all(loads > 0.0001))
    status = 'bilateral_target_signal' if usable else 'net_contact_present_but_target_filter_empty' if net_norms and max(net_norms) > 0.0001 else 'zero_or_unilateral_target_signal_unverified'
    return dict(available=True, force_signal_usable=usable, signal_status=status, source=source, matrix_shape=list(values.shape), finger_mug_force_vectors_n=vectors.tolist(), finger_mug_force_norms_n=loads.tolist(), net_contact_force_norms_n=net_norms, contact_counts=counts.tolist() if counts is not None else None)
