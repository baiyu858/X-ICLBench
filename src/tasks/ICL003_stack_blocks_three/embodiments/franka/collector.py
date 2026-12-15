"""Three-block stacking scene, source expert and lift acceptance."""

import importlib
import time

from core.common.franka.collection_tools.collector import FrankaCollector


class StackBlocksCollector(FrankaCollector):
    """Three-block stacking scene, source expert and lift acceptance."""

    def collision_scene(self, base):
        scene = super().collision_scene(base)
        scene['cuboid']['completed_stack'] = {
            'dims': [0.01, 0.01, 0.01],
            'pose': [0, 0, -5, 1, 0, 0, 0],
        }
        return scene

    def after_capture(self, phase):
        self.object_trace(phase)

    def after_frame(self):
        if self.frames % 30 == 0:
            from resource_gate import runtime_guard

            proof = runtime_guard()
            self.report['resources_latest'] = proof
            while not proof['passed']:
                self.report['resource_wait'] = dict(
                    reasons=proof['errors'], time=time.time()
                )
                self.save()
                time.sleep(30)
                proof = runtime_guard()
            self.report.pop('resource_wait', None)
        super().after_frame()

    def run_expert(self):
        import return_collision

        importlib.reload(return_collision)
        return super().run_expert()

    def after_expert(self):
        importlib.invalidate_caches()
        import return_collision

        importlib.reload(return_collision)
        from return_collision import protect_stack

        self.report['home_collision_scene'] = protect_stack(self)
        self.save()

    def check_success(self, checks, home_error):
        self.report['contact_passed'] = all(
            self.report['contacts']['robot_blocks'].get(label, 0) > 0
            for label in ('block_1', 'block_2')
        )
        return super().check_success(checks, home_error) and all(
            self.report['lift_evidence'].get(label, 0) > 0.035
            for label in ('block_1', 'block_2')
        )
