planner=c.rm.planner[c.robots['right'].robot_name]
kcfg=planner.ik_solver.kinematics.config.kinematics_config
print('KIN_CONFIG_FIELDS',vars(kcfg).keys(),flush=True)
for name in vars(kcfg):
 if 'link' in name or 'sphere' in name:
  value=getattr(kcfg,name);print('KIN_CONFIG',name,str(value)[:3000],flush=True)
