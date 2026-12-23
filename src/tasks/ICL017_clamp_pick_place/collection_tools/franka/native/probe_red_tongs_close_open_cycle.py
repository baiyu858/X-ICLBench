"""Probe live hinge target 0->open on shared red tong with its hub fixed in air."""
import argparse, json, math, os, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
REPO=Path('/autodl-fs/data/ouziyi/workspace/RoboDojo')
sys.path[:0]=[str(HERE.parent/'icl010'),str(HERE.parent),str(REPO)]

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--out',type=Path,required=True)
 p.add_argument('--gpu',type=int,default=1)
 p.add_argument('--damping',type=float,default=.003)
 a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
 os.environ['TMPDIR']=str(a.out/'tmp');(a.out/'tmp').mkdir(exist_ok=True)
 from t04_launch import launch_app
 app=launch_app(REPO,a.gpu,a.out/'kit.log')
 try:
  import numpy as np,omni.usd,transforms3d as t3d
  import isaaclab.sim as sim_utils
  from isaacsim.core.prims import SingleRigidPrim
  from pxr import UsdPhysics
  sim=sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1/300,device='cuda:0'))
  stage=omni.usd.get_context().get_stage()
  table=sim_utils.CuboidCfg(size=(.6,.6,.04),collision_props=sim_utils.CollisionPropertiesCfg())
  table.func('/World/Table',table,translation=(0,0,-.02))
  source=HERE/'assets/red_food_tongs_articulated.usda'
  spawn=sim_utils.UsdFileCfg(usd_path=str(source));spawn.func('/World/Tongs',spawn,translation=(0,0,.1))
  UsdPhysics.RigidBodyAPI.Get(stage,'/World/Tongs/Hub').CreateKinematicEnabledAttr(True)
  drives={}
  for name in ('LeftRailHinge','RightRailHinge'):
   drive=UsdPhysics.DriveAPI.Get(stage.GetPrimAtPath('/World/Tongs/'+name),'angular')
   drive.GetTargetPositionAttr().Set(0.)
   drive.GetDampingAttr().Set(a.damping)
   drives[name]=drive
  bodies={name:SingleRigidPrim('/World/Tongs/'+name,name=name) for name in ('Hub','LeftRail','RightRail')}
  sim.reset()
  for body in bodies.values():body.initialize()
  tip_local={'LeftRail':np.array([-.01984,.1709,0.]),'RightRail':np.array([.01984,.1709,0.])}
  samples=[]
  def sample(step,label):
   tips={}
   for name in tip_local:
    pos,quat=bodies[name].get_world_pose()
    pos=pos.detach().cpu().numpy() if hasattr(pos,'detach') else np.asarray(pos)
    quat=quat.detach().cpu().numpy() if hasattr(quat,'detach') else np.asarray(quat)
    tips[name]=np.asarray(pos)+t3d.quaternions.quat2mat(np.asarray(quat))@tip_local[name]
   gap=float(np.linalg.norm(tips['LeftRail']-tips['RightRail']))
   samples.append({'step':step,'time_s':step/300,'phase':label,'gap_m':gap,'clear_aperture_m':gap-.011})
  sample(0,'closed_target')
  for i in range(1,601):
   sim.step(render=False)
   if i%15==0:sample(i,'closed_target')
  for name,target in (('LeftRailHinge',20.),('RightRailHinge',-20.)):
   drives[name].GetTargetPositionAttr().Set(target)
  for i in range(601,1201):
   sim.step(render=False)
   if i%15==0:sample(i,'opened_target')
  tail=[r['gap_m'] for r in samples if r['phase']=='opened_target' and r['time_s']>=3.5]
  result={'damping':a.damping,'asset':str(source),'closed_gap_m':samples[40]['gap_m'],
   'opened_tail_gap_range_m':[min(tail),max(tail)],'opened_tail_clear_aperture_min_m':min(tail)-.011,
   'samples':samples}
  (a.out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
  print('[CYCLE RESULT] '+json.dumps({k:v for k,v in result.items() if k!='samples'}),flush=True)
 except Exception:
  import traceback
  traceback.print_exc()
  raise
 finally:
  app.close()
if __name__=='__main__':main()
