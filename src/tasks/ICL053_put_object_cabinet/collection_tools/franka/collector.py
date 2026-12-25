"""Franka collection using the delivered ICL053 cabinet controller."""
from core.common.franka.collection_tools.delivered_project import DeliveredProjectCollector


class CabinetCollector(DeliveredProjectCollector):
    task_name = 'ICL053_put_object_cabinet'

    def collect(self):
        self.execute('initialize_pilot.py')
        import batch_runtime
        import pilot_control
        import planner_boundary
        control = pilot_control.PilotControl(self.context)
        self.context['c'] = control
        planner_boundary.install(control)
        control.out = self.runtime/'collector_preparation'
        control.out.mkdir(exist_ok=True)
        control.report = {}
        control.timing = {}
        filename = 'hard_strategy.py' if self.row['split'] == 'hard' else 'task_strategy.py'
        strategy = batch_runtime.load_module(self.workspace/'code'/filename, 'icl053_strategy')
        batch_runtime.run_case(control, self.case, self.args.out.parent.name, strategy)
        import finalize_delivery
        finalize_delivery.HERE = self.workspace/'code'
        finalize_delivery.main(control.out)
        self.accept(control.out)
