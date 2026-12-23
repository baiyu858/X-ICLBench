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
 if env:
  omni.timeline.get_timeline_interface().stop();torch.cuda.synchronize()
  env.close()
 run_franka.LAST_ENV=None;run_franka.ACTIVE_CONTEXT=None
 active=None;env=None;gc.collect();torch.cuda.empty_cache()
 for _ in range(3):run_franka.RESIDENT_APP.update()
 stage=omni.usd.get_context().get_stage()
 assert stage and not stage.GetPrimAtPath('/World/envs/env_0') and not stage.GetPrimAtPath('/World/ReferenceVisualTable')
 layers=[str(l.realPath) for l in stage.GetUsedLayers() if l.realPath]
 assert not out or all(not str(p).startswith(str(out)) for p in layers)
 proof=dict(scene_released=True,app_retained=True,time=time.time(),stage_layers=layers,active_out=str(out) if out else None)
 if out:(Path(out)/'scene_released.json').write_text(json.dumps(proof,indent=2))
 (T/'runtime/active_scene.json').write_text(json.dumps(proof,indent=2));return proof
