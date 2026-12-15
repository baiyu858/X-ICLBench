"""Phase-specific native implicit actuator response; no state teleportation."""
class PhaseGains:
 def __init__(self,rm,robots,travel_gain,precision_gain):
  self.rm=rm;self.robots=robots;self.travel=travel_gain;self.precision=precision_gain;self.base={};self.last={}
  for i,(name,robot) in enumerate(robots.items()):
   a=rm.robot_key[i];ids=robot.arm_joint_indices
   self.base[name]=(a,ids,a.data.joint_stiffness[:,ids].clone(),a.data.joint_damping[:,ids].clone())
 def apply(self,side,phase):
  gain=self.precision if any(s in phase for s in ('approach','grasp','place','close','release')) else self.travel
  if self.last.get(side)==gain:return
  a,ids,k,d=self.base[side]
  a.write_joint_stiffness_to_sim(k*gain,joint_ids=ids)
  a.write_joint_damping_to_sim(d*gain**.5,joint_ids=ids)
  self.last[side]=gain
