"""Task-local A/B verification before enabling held-target cache optimization."""
assert not c.capture
from isaaclab.actuators import ImplicitActuator
from icl061_control import ICL061MetaControl
from icl061_synchronization import capture_step
from batch_runtime import reset
import torch,time,numpy as np,json
assert env.sim.cfg.decimation==1 and not env.sim.scene.sensors
assert not env.sim.cfg.events or 'interval' not in env.sim.event_manager.available_modes
assert all(isinstance(a,ImplicitActuator) for asset in rm.robot_key for a in asset.actuators.values())
results={}
for mode in ['native','held']:
 c.fast_substeps=False;reset(c);q_history=[];step=0;torch.cuda.synchronize();began=time.perf_counter()
 for frame in range(30):
  info={}
  for side,ro in robots.items():
   q=home[side].copy();q[0]+=.05*np.sin(frame/29*2*np.pi)
   info[rm.process_name(ro.arm_name)]={'position':q.tolist(),'velocity':[0.]*7};info[rm.process_name(ro.gripper_name)]={'position':[.04]*2,'velocity':[0.,0.]}
  env.step([ICL061MetaControl(info)]);target=capture_step(frame,.004,30);n=target-step
  if mode=='native':
   for _ in range(n):env.sim_step(render=False)
  else:
   sim=env.sim.unwrapped;sim.scene.write_data_to_sim()
   for _ in range(n):sim.sim.step(render=False);sim._sim_step_counter+=1
   sim.scene.update(dt=n*.004);sim.episode_length_buf+=n;sim.common_step_counter+=n
  step=target;q_history.append(np.concatenate([np.asarray(rm.get_joint(ro)[0]) for ro in robots.values()]).tolist())
 torch.cuda.synchronize();results[mode]={'wall_s':time.perf_counter()-began,'q':q_history}
c.fast_substeps=False;reset(c);env.sim.sim.forward();torch.cuda.synchronize()
error=float(np.max(np.abs(np.asarray(results['native']['q'])-results['held']['q'])))
passed=error<1e-6 and results['held']['wall_s']<results['native']['wall_s']*.9
report={'passed':passed,'max_joint_difference_rad':error,'native_wall_s':results['native']['wall_s'],'held_target_wall_s':results['held']['wall_s'],'physics_dt_s':.004,'implicit_native_PD_unchanged':True,'all_native_physics_steps_retained':True,'no_sensors_or_interval_events':True,'trajectories':results}
(TASK/'reports/held_target_probe.json').write_text(json.dumps(report,indent=2));c.fast_substeps=passed
print('HELD_TARGET_PROBE',passed,error,report['native_wall_s'],report['held_target_wall_s'],flush=True)
