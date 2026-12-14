"""CPU-only geometry shared by T05 planning and pair-contact evaluation."""
import hashlib
import json
from pathlib import Path
import numpy as np
from icl005_assets import HAMMER_VARIANT_DIR, HAMMER_FACE_FILE

ASSETS = Path(__file__).resolve().parents[1] / 'assets'
CALIBRATION = json.loads(HAMMER_FACE_FILE.read_text())
FACE_CENTER = np.array(CALIBRATION['center_m'])
FACE_POLYGON = np.array(CALIBRATION['polygon_m'])
BLOCK_HALF_HEIGHT = .007
BLOCK_HALF_SIZE = np.array([.0966, .0504]) / 2


def verify_face_asset():
    asset = HAMMER_VARIANT_DIR / 'object.usdz'
    if hashlib.sha256(asset.read_bytes()).hexdigest() != CALIBRATION['asset_sha256']:
        raise RuntimeError('Hammer asset changed: recalibrate the working face before collecting')


def desired_hammer_rotation(block_rotation):
    # Hammer +X points down, +Y along block +X, +Z along block -Y.
    return np.asarray(block_rotation) @ np.array([[0., 1., 0.], [0., 0., -1.], [-1., 0., 0.]])


def _cross(a, b):
    return a[0]*b[1] - a[1]*b[0]


def _area(p):
    p = np.asarray(p)
    return 0. if len(p) < 3 else float(abs(np.sum(p[:,0]*np.roll(p[:,1], -1)-p[:,1]*np.roll(p[:,0], -1)))*.5)


def _clip(poly, a, b):
    result = []
    for p, q in zip(poly, poly[1:] + poly[:1]):
        dp, dq = _cross(b-a, p-a), _cross(b-a, q-a)
        if (dp >= 0) != (dq >= 0):
            result.append(p + dp/(dp-dq)*(q-p))
        if dq >= 0:
            result.append(q)
    return result


def strike_contact_metrics(hammer_position, hammer_rotation, block_position,
                           block_rotation=None, *, contact_force_n=0.,
                           contact_impulse_ns=0., contact_points=(), incoming_speed_m_s=0.):
    hp, hr, bp = map(lambda x: np.asarray(x, float), (hammer_position, hammer_rotation, block_position))
    br = np.eye(3) if block_rotation is None else np.asarray(block_rotation, float)
    pts = np.asarray(contact_points, float).reshape(-1, 3)
    if not all(np.all(np.isfinite(v)) for v in (hp, hr, bp, br, pts, contact_force_n, contact_impulse_ns, incoming_speed_m_s)):
        return {'passed': False, 'reason': 'nonfinite contact sample'}
    for rot in (hr, br):
        if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(rot), 1., atol=1e-4):
            return {'passed': False, 'reason': 'invalid rotation'}
    polygon = (hp + FACE_POLYGON @ hr.T - bp) @ br
    half = BLOCK_HALF_SIZE
    corners = [np.array(p) for p in [(-half[0],-half[1]), (half[0],-half[1]), (half[0],half[1]), (-half[0],half[1])]]
    overlap = list(polygon[:,:2])
    for a,b in zip(corners,corners[1:]+corners[:1]):
        overlap = _clip(overlap,a,b)
    coverage = float(np.clip(_area(overlap)/max(_area(polygon[:,:2]), 1e-15), 0., 1.))
    alignment = float(-hr[:,0] @ br[:,2])
    gap = float(np.mean(polygon[:,2]) - BLOCK_HALF_HEIGHT)
    # A pair contact must lie on this head end AND on the wooden top.
    local_h = (pts-hp) @ hr
    local_b = (pts-bp) @ br
    face_min, face_max = FACE_POLYGON[:,1:].min(0), FACE_POLYGON[:,1:].max(0)
    valid = ((abs(local_h[:,0]-FACE_CENTER[0]) <= .009)
             & np.all((local_h[:,1:] >= face_min-.003) & (local_h[:,1:] <= face_max+.003), axis=1)
             & (abs(local_b[:,2]-BLOCK_HALF_HEIGHT) <= .009)
             & np.all(abs(local_b[:,:2]) <= half+.003, axis=1))
    passed = (coverage >= .9 and alignment >= np.cos(np.deg2rad(30))
              # Speed is diagnostic: real working-face contact plus force/impulse
              # defines the user's accurate, adequately loaded hit requirement.
              and abs(gap) <= .009 and bool(np.any(valid))
              and (contact_force_n >= 1. or contact_impulse_ns >= .002))
    return dict(area_coverage=coverage, normal_alignment_cos=alignment,
                face_gap_m=gap, incoming_speed_m_s=float(incoming_speed_m_s), functional_contact_count=int(valid.sum()),
                contact_force_n=float(contact_force_n), contact_impulse_ns=float(contact_impulse_ns),
                passed=bool(passed))
