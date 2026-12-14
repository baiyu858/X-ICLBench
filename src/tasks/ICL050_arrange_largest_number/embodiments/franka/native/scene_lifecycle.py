"""Release one completed scene while retaining the owned Isaac application."""
import gc,json,time
from pathlib import Path
T=Path(__file__).resolve().parents[1]
def release():
 import run_franka,torch,omni.usd,omni.timeline
 env=getattr(run_franka,'LAST_ENV',None)
 active=getattr(run_franka,'ACTIVE_CONTEXT',None)
 out=getattr(run_franka,'ACTIVE_OUT',None)
 if active:
  assert json.loads((active.out/'writers_closed.json').read_text())['all_managed_writers_closed']
 run_franka.CONTACT_SUBSCRIPTION=None
 omni.timeline.get_timeline_interface().stop();torch.cuda.synchronize()
 # The process is task-exclusive and no collection writer remains active.
 # Native subscriptions retain closed environments; release their planners too.
 obsolete=[o for o in gc.get_objects() if type(o).__name__=='CuroboPlanner' and type(o).__module__=='env.planner_manager.curobo_planner']
 retired=len(obsolete)
 for planner in obsolete:
  for name in ['ik_solver','motion_planner','motion_planner_batch']:
   component=getattr(planner,name,None)
   if component is not None:
    component.destroy();delattr(planner,name)
  planner.__dict__.clear()
 obsolete.clear();planner=None;component=None
 if env:
  getattr(env.robot_manager,'planner',{}).clear()
  env.close()
 run_franka.LAST_ENV=None;run_franka.ACTIVE_CONTEXT=None
 active=None;env=None
 # Interactive diagnostics execute in the resident module. Drop their known
 # closed-scene references as well, so planners from a rejected scene can die.
 import __main__
 for name in ['c','rob','robot','plan','positions','trace','tcp','obj']:
  __main__.__dict__.pop(name,None)
 gc.collect();torch.cuda.empty_cache()
 import importlib
 importlib.invalidate_caches()
 from idle_memory_maintenance import trim
 heap_trim=trim()
 for _ in range(3):run_franka.RESIDENT_APP.update()
 stage=omni.usd.get_context().get_stage()
 assert stage and not stage.GetPrimAtPath('/World/envs/env_0') and not stage.GetPrimAtPath('/World/ReferenceVisualTable')
 layers=[str(l.realPath) for l in stage.GetUsedLayers() if l.realPath]
 assert not out or all(not str(p).startswith(str(out)) for p in layers)
 proof=dict(retired_planners=retired,torch_allocated_bytes=torch.cuda.memory_allocated(),torch_reserved_bytes=torch.cuda.memory_reserved(),scene_released=True,app_retained=True,time=time.time(),stage_layers=layers,active_out=str(out) if out else None)
 proof['idle_heap_trim']=heap_trim
 if out:(Path(out)/'scene_released.json').write_text(json.dumps(proof,indent=2))
 (T/'runtime/active_scene.json').write_text(json.dumps(proof,indent=2));return proof
