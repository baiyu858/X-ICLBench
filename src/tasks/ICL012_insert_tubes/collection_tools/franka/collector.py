"""Franka collection using the delivered ICL012 tube controller."""
import json
import os
from pathlib import Path
from core.common.franka.collection_tools.delivered_project import DeliveredProjectCollector, write_json


class TubeCollector(DeliveredProjectCollector):
    task_name = 'ICL012_insert_tubes'

    def prepare_task(self):
        write_json(self.runtime/'selected_case.json', {'case': self.case})
        robot = Path(os.environ['ROBODOJO_ASSET_ROOT'])/'Robots/franka'
        destination = self.workspace/'assets/shared/native/Robots/franka'
        destination.mkdir(parents=True, exist_ok=True)
        for source in robot.iterdir():
            target = destination/source.name
            if not target.exists() and not target.is_symlink():
                target.symlink_to(source, target_is_directory=source.is_dir())
        if not (destination/'panda.urdf').is_file():
            raise FileNotFoundError(destination/'panda.urdf')

    def collect(self):
        self.execute('run_case.py')
        control = self.context['c']
        import validate
        validate.R = self.workspace
        proof = validate.validate(control.out)
        if not proof['passed']:
            failed = [name for name, passed in proof['checks'].items() if not passed]
            raise RuntimeError(f'Tube collection failed independent checks: {failed}')
        path = control.out/'result.json'
        result = json.loads(path.read_text())
        result['robot_task_success'] = True
        write_json(path, result)
        self.accept(control.out)
