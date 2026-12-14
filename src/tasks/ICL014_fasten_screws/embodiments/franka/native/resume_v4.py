from pathlib import Path
import sys,json,time
B=Path(__file__).resolve().parents[1];sys.path.insert(0,str(B/'code'))
from client import live,execute
from defer_motion import defer
print('worker',live(),flush=True)
r=execute("assert not c.capture\nassert len(env.capture_manager.tiled_cameras)==5",timeout=60)
assert r['status']=='ok',r
q=B/'runtime/qualification/clean/episode003/result.json'
r=json.loads(q.read_text());assert not r.get('accepted')
defer('clean/episode003',r['error'])
p=B/'runtime/qualification_policy_overrides.json';d=json.loads(p.read_text()) if p.exists() else {};d['clean/episode003']='wrist_range_strategy_v4.py';p.write_text(json.dumps(d,indent=2))
(B/'runtime/episode_request.json').write_text(json.dumps({'delivery_relative':'clean/episode003','policy':'replay_policy.py'}))
for name,timeout in [('switch_layout_command.py',240),('qualify_layout_command.py',1800)]:
 r=execute((B/'code'/name).read_text(),timeout=timeout);print(name,r,flush=True)
 assert r['status']=='ok',r
