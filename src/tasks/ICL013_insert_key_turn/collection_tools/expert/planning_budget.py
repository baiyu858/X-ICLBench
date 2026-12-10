"""Typed bounded-search deadlines; local exhaustion is not infeasibility."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
import time

class PlanningBudgetExceeded(TimeoutError):

    def __init__(self, scope, phase, remaining):
        (self.scope, self.phase, self.global_remaining_s) = (scope, phase, max(0.0, remaining))
        super().__init__(f'T13 {scope} planning time slice exhausted at {phase}; global remaining {self.global_remaining_s:.3f}s')

def check_budget(env, phase):
    deadline = getattr(env, 'planning_deadline', None)
    now = time.monotonic()
    output = getattr(getattr(env, 'args', None), 'output_dir', None)
    if output is not None and now - getattr(env, '_planning_progress_time', -float('inf')) >= 5.0:
        from pathlib import Path
        from .runtime_health import atomic_json
        global_deadline = getattr(env, 'planning_global_deadline', None)
        atomic_json(Path(output) / 'planning_progress.json', dict(phase=phase, scope=getattr(env, 'planning_budget_scope', None), failure_stage=env.result.get('failure_stage'), step=getattr(env, 'step_count', None), global_remaining_s=None if deadline is None or global_deadline is None else max(0.0, global_deadline - now), native_path_checks=len(env.result.get('physical_path_checks', [])), presentation_coverage=env.result.get('presentation_coverage', [])[-8:], turn_preflight_segments=len(env.result.get('turn_preflight_segments', [])), grasp_pair_failures=env.result.get('grasp_pair_failures', [])[-4:]))
        env._planning_progress_time = now
    if deadline is None or now < deadline:
        return
    remaining = max(0.0, getattr(env, 'planning_global_deadline', deadline) - now)
    scope = 'global' if remaining <= 0 else getattr(env, 'planning_budget_scope', 'local')
    record = dict(scope=scope, phase=phase, global_remaining_s=remaining)
    env.result.setdefault('planning_budget_events', []).append(record)
    env.result.update(planning_timeout_phase=phase, planning_timeout_global_remaining_s=remaining, planning_timeout_scope=scope, failure_stage=getattr(env, 'planning_stage', 'pickup_preflight') + '_budget')
    raise PlanningBudgetExceeded(scope, phase, remaining)
