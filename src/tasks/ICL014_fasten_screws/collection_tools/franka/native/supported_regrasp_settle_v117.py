"""clean043: measure open-hand convergence before the existing regrasp gate."""
from pathlib import Path
import types
import numpy as np
import hotload


def run(c, start_index=0, base_policy='supported_entry_envelope_v116.py'):
    assert c.effective['delivery_relative'] == 'clean/episode043'
    assert base_policy in ('supported_entry_envelope_v116.py', 'frozen_supported_route_v118.py')
    policy = hotload.load('supported_regrasp_settle_base_v117', Path(c.TASK) / 'code' / base_policy)
    original = c.line_hand
    sentinel = object()
    previous = c.__dict__.get('line_hand', sentinel)

    def line_hand(self, side, goal, rotation, phase, speed=.15):
        result = original(side, goal, rotation, phase, speed=speed)
        if phase != 'nut0_v74_supported_regrasp_height':
            return result
        before = float(np.linalg.norm(self.hand(side)[0] - np.asarray(goal)))
        waited = 0
        for _ in range(12):
            if np.linalg.norm(self.hand(side)[0] - np.asarray(goal)) <= .006:
                break
            metric = self.metric(0)
            if metric['depth_m'] < .0025 or metric['xy_m'] >= .003 or metric['axis_deg'] >= 15:
                raise RuntimeError('Thread contact lost during supported open regrasp convergence: ' + str(metric))
            self.tick('nut0_v74_supported_regrasp_height_converge')
            waited += 1
        self.report.setdefault('supported_regrasp_settle_v117', []).append({
            'frame': self.frames, 'waited_frames': waited,
            'before_hand_error_m': before,
            'after_hand_error_m': float(np.linalg.norm(self.hand(side)[0] - np.asarray(goal))),
            'existing_regrasp_and_final_checks_retained': True,
        })
        self.save()
        return result

    try:
        c.line_hand = types.MethodType(line_hand, c)
        return policy.run(c, start_index=start_index)
    finally:
        if previous is sentinel:
            c.__dict__.pop('line_hand', None)
        else:
            c.line_hand = previous
