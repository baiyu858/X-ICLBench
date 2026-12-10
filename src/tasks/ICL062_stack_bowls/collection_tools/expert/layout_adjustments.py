"""Explicit, audited XY micro-adjustments to otherwise frozen hard layouts."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
DEFAULT_DISPLACEMENT_M = 0.03
MAX_DISPLACEMENT_M = 0.12

def apply_adjustments(layout, metadata, index, source, output):
    if source is None:
        return (layout, metadata)
    source = Path(source).resolve(strict=True)
    raw = source.read_bytes()
    document = _public_loads(raw)
    if document.get('schema_version') != 1 or document.get('units') != 'm':
        raise ValueError('Layout adjustments require schema_version=1 and units=m')
    try:
        maximum = float(document.get('maximum_displacement_m', DEFAULT_DISPLACEMENT_M))
    except (TypeError, ValueError) as exc:
        raise ValueError('Invalid layout displacement limit') from exc
    if not np.isfinite(maximum) or not 0 < maximum <= MAX_DISPLACEMENT_M:
        raise ValueError('Explicit layout displacement limit must be positive and at most 120 mm')
    entry = document.get('slots', {}).get(str(index))
    if entry is None:
        return (layout, metadata)
    if not isinstance(entry.get('reason'), str) or not entry['reason'].strip():
        raise ValueError('Every adjusted slot requires a reason')
    adjusted = copy.deepcopy(layout)
    bowls = {b['label']: b for b in adjusted['Rigid']['bowl']}
    changes = []
    for (label, delta) in entry['offsets_m'].items():
        if label not in bowls:
            raise ValueError(f'Unknown bowl label: {label}')
        offset = np.asarray(delta, float)
        if offset.shape != (3,) or not np.isfinite(offset).all() or offset[2] != 0 or (np.linalg.norm(offset) > maximum + 1e-09):
            raise ValueError(f'Adjustments must be finite XY-only offsets within the {maximum * 1000:g} mm limit')
        bowl = bowls[label]
        before = np.asarray(bowl['default_pos'], float)
        after = before + offset
        from tasks.ICL062_stack_bowls.collection_tools.head_view_registration import fit_complete_bowl
        (fitted, _) = fit_complete_bowl(after, np.array([0.075, 0.075, 0.03]) * bowl['scale'])
        if not np.allclose(fitted, after, atol=1e-08, rtol=0):
            raise ValueError(f'{label}: adjustment would clip the bowl in the head camera')
        if not (-0.625 <= after[0] <= 0.625 and -0.525 <= after[1] <= 0.425):
            raise ValueError(f'{label}: adjustment leaves tabletop bounds')
        bowl['default_pos'] = after.tolist()
        bowl['xlim'] = [float(after[0])] * 2
        bowl['ylim'] = [float(after[1])] * 2
        changes.append(dict(label=label, offset_m=offset.tolist(), before_m=before.tolist(), after_m=after.tolist(), displacement_m=float(np.linalg.norm(offset))))
    positions = [np.asarray(b['default_pos']) for b in bowls.values()]
    for (i, first) in enumerate(positions):
        for second in positions[i + 1:]:
            if np.linalg.norm(first[:2] - second[:2]) < 0.155 - 1e-08:
                raise ValueError('Micro-adjustment would violate the initial 5 mm bowl clearance')
    metadata = copy.deepcopy(metadata)
    metadata['layout_micro_adjustment'] = dict(policy='user_authorized_bounded_xy_v2', source=str(source), maximum_displacement_m=maximum, sha256=hashlib.sha256(raw).hexdigest(), reason=entry['reason'], changes=changes, source_layout_preserved=True)
    for row in metadata.get('initial_bowl_spacing', {}).get('objects', []):
        change = next((c for c in changes if c['label'] == row['label']), None)
        if change is not None:
            row['translation_m'] = (np.asarray(row['translation_m']) + change['offset_m']).tolist()
            row['position_m'] = change['after_m']
    output = Path(output)
    (output / 'layout_before_adjustment.json').write_text(json.dumps(layout, indent=2) + '\n')
    (output / 'layout_adjustments.json').write_bytes(raw)
    return (adjusted, metadata)
