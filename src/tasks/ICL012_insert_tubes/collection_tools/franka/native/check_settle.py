import numpy as np,json
before={s:float(np.max(np.abs(c.rm.get_joint(c.robots[s])[0]-c.targets[s]))) for s in c.robots};c.tick('diagnostic_joint_settle',30);after={s:float(np.max(np.abs(c.rm.get_joint(c.robots[s])[0]-c.targets[s]))) for s in c.robots};print('SETTLE_CHECK',json.dumps({'before':before,'after':after,'tubes':{k:c.state(k) for k in c.rigid}}),flush=True)
