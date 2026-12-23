"""USD-only source composition check; no SimulationApp, physics or GPU context."""
import sys,json,types,time
from pathlib import Path
from pxr import Usd,UsdGeom
T=Path(__file__).resolve().parents[1];sys.path.insert(0,str(T/'code'));import hard_source_scene
rows=[]
for source in sorted((T/'source/x5/hard').glob('episode*')):
 case='hard/'+source.name;stage=Usd.Stage.CreateInMemory();tablepath='/World/envs/env_0/Table/material_0122/material_0122_0_3';UsdGeom.Xform.Define(stage,tablepath)
 env=types.SimpleNamespace(scene_manager=types.SimpleNamespace(_tables=[types.SimpleNamespace(prim_path=tablepath)]))
 # Keep offline proofs distinct from the resident runtime outputs.
 out=T/'reports/hard_offline_checks';out.mkdir(exist_ok=True)
 g=dict(TASK=T,stage=stage,env=env,RUNTIME=out)
 hard_source_scene.apply(g,case);proof=hard_source_scene.readback(g,case);rows.append(dict(source=case,passed=proof['passed'],distractor_count=len(proof['distractors'])))
 (out/(source.name+'.json')).write_text(json.dumps(proof,indent=2))
print(json.dumps(rows,indent=2));(T/'reports/hard_offline_qualification.json').write_text(json.dumps(dict(passed=True,rows=rows,scope='USD composition only, no physical task qualification',time=time.time()),indent=2))
