"""Task-local padlock success: ordered insertion, clockwise core turn, shackle opening."""
from collection_pipeline.resource_paths import expand_path as _public_path, load as _public_load, loads as _public_loads
from pathlib import Path as _PublicPath
from .mechanism import VERSION, PadlockState
from .bimanual import CHECKS, BimanualState
REQUIRED_CHECKS = frozenset(('inserted_before_turn', 'clockwise_turn', 'core_unlocked', 'shackle_open', 'lock_on_table', 'grippers_open', 'arms_parked')) | CHECKS

def evaluate(env):
    state = getattr(env, 'padlock_state', None)
    if not isinstance(state, PadlockState):
        raise RuntimeError('insert_key_turn requires a live measured padlock state; final-pose reward is unsupported')
    result = state.report()
    bimanual = getattr(env, 'bimanual_state', None)
    if not isinstance(bimanual, BimanualState):
        result['success_checks'].update({name: False for name in CHECKS})
        result['bimanual'] = dict(error='Missing measured bimanual grasp/lift evidence')
    else:
        result['bimanual'] = bimanual.report()
        result['success_checks'].update(result['bimanual']['success_checks'])
    cleanup = getattr(env, 'result', {}).get('post_unlock_cleanup', {})
    result['success_checks'].update({name: bool(cleanup.get(name, False)) for name in ('lock_on_table', 'grippers_open', 'arms_parked')})
    result['success'] = all(result['success_checks'].values())
    return result
