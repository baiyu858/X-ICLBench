"""clean043: end intermediate home waits at the proven .05 rad tolerance."""
from pathlib import Path
import types
import numpy as np
import hotload

base = hotload.load('supported_home_base_v89', Path(__file__).resolve().parent / 'supported_bolt_pose_v88.py')


def run(c, start_index=0):
    assert c.effective['delivery_relative'] == 'clean/episode043'
    original = c.run_path
    sentinel = object()
    previous = c.__dict__.get('run_path', sentinel)

    def run_path(self, side, path, phase, duration=None, settle=True):
        if not settle or phase not in ('nut0_home', 'nut1_home', 'nut2_home'):
            return original(side, path, phase, duration, settle=settle)
        original(side, path, phase, duration, settle=False)
        goal = np.asarray(path['position'])[-1]
        waited = 0
        for _ in range(18):
            self.tick(phase + '_settle')
            waited += 1
            if np.max(np.abs(np.asarray(self.rm.get_joint(self.robots[side])[0]) - goal)) < .05:
                break
        self.report.setdefault('supported_home_waits_v89', []).append({
            'phase': phase, 'waited_frames': waited, 'joint_tolerance_rad': .05,
        })
        self.save()

    c.run_path = types.MethodType(run_path, c)
    c.report['supported_home_wait_v89'] = {
        'prior_frames': 3600, 'prior_final_stable_frames': 34,
        'required_final_stable_frames': 60,
        'prior_intermediate_home_wait_frames': [17, 18, 17],
        'prior_home_tolerance_rad': .025, 'intermediate_home_tolerance_rad': .05,
        'basis': 'Same bounded intermediate home tolerance used by v41; all contact timing and paths retained',
        'final_home_and_stability_checks_unchanged': True,
        'qualification_frame_cap': 3600, 'formal_frame_cap': 2400,
        'maximum_causal_attempts': 1,
    }
    try:
        return base.run(c, start_index=start_index)
    finally:
        if previous is sentinel:
            c.__dict__.pop('run_path', None)
        else:
            c.run_path = previous
