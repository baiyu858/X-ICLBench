from pathlib import Path
import json,time,sys,os,fcntl
B=Path(__file__).resolve().parents[1];sys.path.insert(0,str(B/'code'))
from client import execute,live
started=time.monotonic()
while not (B/'runtime/worker.json').exists():
 r=json.loads((B/'reports/resource_reservation.json').read_text());assert r['status']=='active',r['status']
 if time.monotonic()-started>600:raise TimeoutError('Fresh resident not ready in600s')
 time.sleep(5)
assert live()!=950077
for name in ['init_command.py']:
 r=execute((B/'code'/name).read_text(),timeout=900);print(name,r,flush=True);assert r['status']=='ok',r
# Apply the already measured unused-viewport optimization to this new process.
r=execute("import omni.kit.viewport.utility as vu\nvp=vu.get_active_viewport()\nif vp is not None:vp.updates_enabled=False\nassert len(env.capture_manager.tiled_cameras)==5",timeout=60);assert r['status']=='ok',r
(B/'runtime/episode_request.json').write_text(json.dumps({'delivery_relative':'clean/episode003','policy':'replay_policy.py'}))
r=execute((B/'code/switch_layout_command.py').read_text(),timeout=180);print('switch',r,flush=True);assert r['status']=='ok',r
r=execute((B/'code/qualify_layout_command.py').read_text(),timeout=1200);print('qualification',r,flush=True)
