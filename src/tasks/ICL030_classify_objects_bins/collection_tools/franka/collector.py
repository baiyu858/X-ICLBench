"""Franka collection using the delivered ICL030 classification controller."""
import gzip
import json
import shutil
import numpy as np
from core.common.franka.collection_tools.delivered_project import DeliveredProjectCollector


class BinCollector(DeliveredProjectCollector):
    task_name = 'ICL030_classify_objects_bins'

    def prepare_task(self):
        shutil.copyfile(self.native/'configs/stand_asset_localization.json',
                        self.workspace/'reports/stand_asset_localization.json')

    def collect(self):
        self.execute('init_command.py')
        control = self.context['c']
        import batch_runtime
        import strategy
        import validate_sample
        plan = None
        if self.row['split'] == 'hard':
            directory = self.workspace/'inputs/franka'/self.case
            proof = json.loads((self.workspace/'reports/qualification'/self.case/'passed.json').read_text())
            batch_runtime.select_case(control, self.case, proof['adjustments'])
            plan = json.loads(gzip.decompress((directory/'qualified_actions.json.gz').read_bytes()))
        else:
            batch_runtime.reset(control)
            if self.args.case == 0:
                plan = json.loads(gzip.decompress(
                    (self.workspace/'configs/clean_000_actions.json.gz').read_bytes()))
        if plan is not None and plan['source_layout_sha256'] != control.effective['original_layout_sha256']:
            raise ValueError('Frozen action schedule refers to another source layout')
        control.begin(self.args.out)
        shutil.copyfile(self.runtime/'actual_scene.json', self.args.out/'actual_scene.json')
        error = None
        try:
            if plan is not None:
                for row in plan['rows']:
                    for side in control.robots:
                        control.targets[side] = np.asarray(row['targets'][side])
                        control.grips[side] = row['grips'][side]
                    held = row['held']
                    control.held = None if held is None else (held[0], held[1], np.asarray(held[2]))
                    control.tick(row['phase'])
                control.held = None
            else:
                strategy.run(control)
        except Exception as exc:
            error = {'message': repr(exc)}
            raise
        finally:
            control.finish(error)
        validate_sample.B = self.workspace
        proof = validate_sample.validate(self.args.out)
        if not proof['passed']:
            raise RuntimeError('Classification failed independent acceptance')
        self.accept(self.args.out)
