"""Three-block stacking scene, source expert and lift acceptance."""

import importlib
import copy
from pathlib import Path
import os
import tempfile
import time

from core.common.franka.collection_tools.collector import FrankaCollector


class StackBlocksCollector(FrankaCollector):
    """Three-block stacking scene, source expert and lift acceptance."""

    supported_splits = ('clean', 'hard')

    def collision_scene(self, base):
        scene = super().collision_scene(base)
        scene['cuboid']['completed_stack'] = {
            'dims': [0.01, 0.01, 0.01],
            'pose': [0, 0, -5, 1, 0, 0, 0],
        }
        return scene

    def prepare_assets(self, asset_root):
        if self.row['split'] == 'clean':
            return super().prepare_assets(asset_root)
        from collection_pipeline.asset_overlay import reference_overlay

        assets = reference_overlay(asset_root, self.out / 'Assets')
        for section in ('Rigid', 'Geometry'):
            for category, objects in self.row['layout'].get(section, {}).items():
                selected = [obj for obj in objects if obj['label'] in self.row['assets']]
                if not selected:
                    continue
                target = assets / 'Object/RoboDojo' / section / category
                if target.is_symlink() or not target.resolve().is_relative_to(self.out):
                    raise ValueError('Asset category is outside the private overlay')
                target.mkdir(parents=True, exist_ok=True)
                for obj in selected:
                    model = Path(self.row['assets'][obj['label']]).parent
                    destination = target / f"{obj['category_idx']:05d}"
                    if destination.is_symlink():
                        destination.unlink()
                    elif destination.exists():
                        raise ValueError('Unexpected private model directory ' + str(destination))
                    destination.symlink_to(model, target_is_directory=True)
        os.environ['ROBODOJO_ASSET_ROOT'] = str(assets)

    def setup_scene(self):
        from source_scene import apply_clean_lighting, replay_hard, setup

        row = self.row
        if row['split'] == 'hard':
            row = copy.deepcopy(row)
            row['layout']['Table'] = self.layout['Table']
            self.report['hard_scene'] = replay_hard(self.env, row, self.out)
        else:
            self.report['lighting'] = apply_clean_lighting(self.env, row, self.out)
        self.contact_subscription = setup(
            self.env, row, self.out, self.report,
            expected_table=self.layout['Table'],
        )
        self.report['scene_readback']['source_table'] = self.row['layout']['Table']

    def after_capture(self, phase):
        self.object_trace(phase)

    def runtime_guard(self):
        if self.resident_app is not None:
            from resource_gate import runtime_guard

            return runtime_guard()

        # Standalone collection has no AutoDL reservation. Check the filesystems
        # where this worker writes its outputs and temporary files.
        resources = {}
        errors = []
        for path in (self.out, tempfile.gettempdir()):
            stats = os.statvfs(path)
            available = stats.f_bavail * stats.f_frsize
            resources[str(path)] = dict(
                available_bytes=available, free_inodes=stats.f_favail
            )
            if available < 5 * 2**30:
                errors.append(f'{path}: less than 5 GiB free')
            if stats.f_files and stats.f_favail < 5000:
                errors.append(f'{path}: fewer than 5000 free inodes')
        return dict(time=time.time(), passed=not errors, errors=errors, resources=resources)

    def after_frame(self):
        if self.frames % 30 == 0:
            proof = self.runtime_guard()
            self.report['resources_latest'] = proof
            while not proof['passed']:
                self.report['resource_wait'] = dict(
                    reasons=proof['errors'], time=time.time()
                )
                self.save()
                time.sleep(30)
                proof = self.runtime_guard()
            self.report.pop('resource_wait', None)
        super().after_frame()

    def motion_factor(self, phase):
        # Retiming the empty-gripper moves leaves manipulation and settling intact.
        if phase.startswith('approach_') or phase.endswith('_home'):
            return 1.5
        return super().motion_factor(phase)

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
