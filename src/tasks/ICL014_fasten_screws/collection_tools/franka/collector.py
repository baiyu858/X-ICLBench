"""Franka collection using the delivered ICL014 screw controller."""
from core.common.franka.collection_tools.delivered_project import DeliveredProjectCollector, write_json


class ScrewCollector(DeliveredProjectCollector):
    task_name = 'ICL014_fasten_screws'

    def prepare_task(self):
        write_json(self.runtime/'episode_request.json', {
            'delivery_relative': self.case, 'policy': 'exact_qualified_replay'})

    def collect(self):
        for name in ('init_command.py', 'switch_layout_command.py', 'capture_command.py'):
            self.execute(name)
        import validate_sample
        validate_sample.B = self.workspace
        control = self.context['c']
        proof = validate_sample.validate(control.out)
        if not proof['passed']:
            failed = [name for name, passed in proof['checks'].items() if not passed]
            raise RuntimeError(f'Screw collection failed independent checks: {failed}')
        self.accept(control.out)
