assert not c.capture
# Same frozen source layout: reuse existing physical actors and camera products.
apply_native_home(env,common,['left','right'])
for obj in rigid.values():obj.apply_saved_pose()
for obj in geometry.values():obj.apply_saved_pose()
for table in env.scene_manager._tables:
 if table is not None:table.apply_saved_pose()
rigid={o.instance_config['label']:o for o in env.scene_manager.get_objects(env_ids=[0],object_type='rigid').values()}
geometry={o.instance_config.get('label'):o for o in env.scene_manager.get_objects(env_ids=[0],object_type='geometry').values()}
robots=dict(zip(('left','right'),rm.robot_list));targets=copy.deepcopy(home);grips={s:.04 for s in robots}
env.sim_step(render=False);env.sim.sim.forward();torch.cuda.synchronize()
import hotload
hotload.load('contact_kinematics',TASK/'code/contact_kinematics.py')
c=hotload.load('controls',TASK/'code/controls.py').Control(globals())
planner_boundary=hotload.load('planner_boundary',TASK/'code/planner_boundary.py');planner_boundary.install(c)
exec(compile((TASK/'code/inspect_scene_command.py').read_text(),str(TASK/'code/inspect_scene_command.py'),'exec'),globals())
print('SOURCE_RESET_COMPLETE',flush=True)
