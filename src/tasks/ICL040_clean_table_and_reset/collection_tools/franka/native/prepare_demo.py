"""Prepare a reviewable plan, without claiming native execution."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from franka_config import load_config,save_snapshot,table_top_z,physics_dt
from task_spec import make_scene,action_plan
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
c=load_config();a.out.mkdir(parents=True,exist_ok=False);save_snapshot(a.out,c)
s=make_scene();s['actions']=action_plan(s,table_top_z(c));s['observation_fps']=c['cameras']['fps'];s['physics_dt_s']=physics_dt(c)
s['status']='plan_only_native_execution_not_implemented';s['success']=False
(a.out/'scene_plan.json').write_text(json.dumps(s,indent=2)+'\n')
print(a.out/'scene_plan.json')
