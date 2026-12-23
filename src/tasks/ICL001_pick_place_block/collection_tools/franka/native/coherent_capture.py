"""Read all five views after one explicit render at a frozen physics tick."""
def capture_group(env, recorders):
    assert len(recorders) == 5
    assert all(recorder._task_env is env for recorder in recorders)
    step = int(env.sim.sim.current_time_step_index)
    had_override = 'render' in env.__dict__
    old_override = env.__dict__.get('render')
    env.render()
    # Each shared recorder otherwise rerenders the entire five-camera scene.
    # Reads below use the same freshly rendered state; no physics is advanced.
    env.render = lambda: None
    try:
        for recorder in recorders:
            recorder.capture(force=True)
    finally:
        if had_override:
            env.render = old_override
        else:
            del env.__dict__['render']
    assert int(env.sim.sim.current_time_step_index) == step
