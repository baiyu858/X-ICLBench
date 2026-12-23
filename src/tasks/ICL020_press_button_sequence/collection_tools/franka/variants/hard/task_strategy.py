"""Execute the exact source color order using measured button articulation states."""
import numpy as np


def run_task(c):
    from icl061_motion import plan_joint_with_graph
    expected = c.row['sequence_labels']
    colors = c.row['sequence_colors']
    buttons = {str(o.instance_config['label']): o for o in
               c.env.scene_manager.get_objects(env_ids=[0], object_type='articulation').values()}
    assert set(buttons) == set(expected), {'actual': list(buttons), 'expected': expected}
    completed, events = [], []
    state = {'pending': None}

    def sample():
        for label, obj in buttons.items():
            joints = list(obj.get_all_joints_info().values())
            assert len(joints) == 1
            joint = joints[0]
            span = joint['upper'] - joint['lower']
            assert span > 0
            ratio = float((joint['position'] - joint['lower']) / span)
            step = int(c.env.sim.sim.current_time_step_index) - c.report['timeline_origin_sim_step']
            if ratio < .5:
                if state['pending'] is None:
                    assert len(completed) < len(expected), 'Unexpected additional press'
                    if label != expected[len(completed)]:
                        raise RuntimeError('Out-of-order physical button press: ' + label)
                    state['pending'] = label
                    events.append(dict(label=label, color=colors[len(completed)], event='pressed',
                                       step=step, ratio=ratio))
                elif state['pending'] != label:
                    raise RuntimeError('Simultaneous physical button presses')
            elif label == state['pending'] and ratio > .9:
                events.append(dict(label=label, color=colors[len(completed)], event='released',
                                   step=step, ratio=ratio))
                completed.append(label)
                state['pending'] = None

    c.callbacks.append(sample)
    c.report['button_events'] = events
    for _ in range(6): c.tick('initial')
    tool = np.diag([1., -1., -1.])
    previous = None
    items = {x['label']: x for x in c.row['layout']['Articulation']['SpringButton']}
    for index, label in enumerate(expected):
        item = items[label]
        assert int(item['category_idx']) == c.row['sequence_model_indices'][index]
        position = np.asarray(item['default_pos'])
        side = min(c.arm_sides, key=lambda s: np.linalg.norm(
            position[:2] - np.asarray(c.r['arms'][s]['base_pos'][:2])))
        if previous is not None and previous != side:
            c.grips[previous] = c.r['gripper_open_m']
            path = plan_joint_with_graph(c.rm.planner[c.robots[previous].robot_name],
                                        c.rm.get_joint(c.robots[previous])[0], c.home[previous])
            c.run_path(previous, path, 'home_before_' + label)
        c.grips[side] = c.r['gripper_close_m']
        surface = position + [0., 0., .03068531]
        approach = surface + [0., 0., .055]
        press = surface - [0., 0., .006]
        c.move(side, approach, tool, label + '_approach', tcp=True)
        press_path=c.move(side, press, tool, label + '_press', tcp=True)
        for _ in range(6): c.tick(label + '_hold')
        if state['pending'] != label:
            raise RuntimeError('Button did not physically depress below 50%: ' + label)
        # Retrace the verified approach-to-contact route; collision planners may
        # reject their current state while a button is physically compressed.
        retreat=dict(status='Success',position=np.asarray(press_path['position'])[::-1].copy())
        c.move(side, approach, tool, label + '_retreat', tcp=True,preplanned=retreat)
        for _ in range(5): c.tick(label + '_release')
        assert completed == expected[:index + 1], 'Button did not release above 90%'
        previous = side
        c.save()
    return dict(passed=completed == expected and state['pending'] is None,
                sequence=completed, sequence_colors=colors, events=events,
                all_released=state['pending'] is None, instruction=c.row['instruction'],
                source_success_contract=c.row['success_contract'])
