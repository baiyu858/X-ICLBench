"""Measure vulnerable source pairs every fifteen degrees before tilt grows."""
from pathlib import Path
import ast
import hashlib
import json
import numpy as np
import hotload

base = hotload.load('fine_contact_registered_base_v54', Path(__file__).resolve().parent / 'registered_source_segment_feedback_v34.py')
SOURCES = {
    'd0dcf6d11ddb14cd18b559e07d15b453006178733154402ad66157b0b9d2c566': ('clean/episode013', 2),
    '3d97b09ae2bbb74c6b1b65a7b34ec92da51c206ae9158b276f35dcd20b4f8694': ('clean/episode043', 0),
    'd93b1fae190d51b03ec60ffe5b3049ee8973e42c702edf4d29655e4752307a5c': ('clean/episode050', 1),
}


def build_finish(feedback):
    path = Path(feedback.__file__)
    root = ast.parse(path.read_bytes(), filename=str(path))
    node = next(n for n in root.body if isinstance(n, ast.FunctionDef) and n.name == '_segment_finish')
    loops = [n for n in ast.walk(node) if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == 'segment']
    assert len(loops) == 1 and ast.unparse(loops[0].iter) == 'range(6)'
    loops[0].iter.args[0] = ast.Constant(value=12)
    namespace = dict(feedback.__dict__)

    def limit(metric, achieved_stroke):
        remaining = max(0., 180. - float(np.degrees(achieved_stroke)))
        return min(remaining, 15.), False

    namespace['_forward_limit_degrees'] = limit
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    exec(compile(module, str(path), 'exec'), namespace)
    return namespace['_segment_finish']


def run(c, start_index=0):
    source, pair = SOURCES[c.report['source_layout_sha256']]
    feedback = base.feedback
    original = feedback._segment_finish
    fine = build_finish(feedback)

    def finish(control, i, tool):
        return (fine if i == pair else original)(control, i, tool)

    sentinel = object()
    prior_cap = c.__dict__.get('qualification_frame_cap', sentinel)
    c.qualification_frame_cap = 3600
    feedback._segment_finish = finish
    c.report['scoped_fine_contact_feedback_v54'] = {
        'source_layout': source, 'pair_index': pair,
        'feedback_maximum_angle_deg': 15, 'maximum_segments_per_stroke': 12,
        'retained_maximum_stroke_angle_deg': 180,
        'retained_feedback_wait_frames': 2,
        'base_segment_source_sha256': hashlib.sha256(Path(feedback.__file__).read_bytes()).hexdigest(),
        'reason': 'Prior thirty-degree contact segment accumulated tilt before the next measurement or open reset',
        'other_pair_policies_unchanged': True, 'source_initial_state_and_physics_unchanged': True,
        'final_depth_requirement_m': .008, 'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        feedback._segment_finish = original
        if prior_cap is sentinel:
            c.__dict__.pop('qualification_frame_cap', None)
        else:
            c.qualification_frame_cap = prior_cap
