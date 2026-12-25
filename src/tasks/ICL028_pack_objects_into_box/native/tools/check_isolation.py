"""Verify mount flags from inside the same read-only filesystem sandbox."""
import json,os,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
probe="""import os,json
paths=['/data0/ouziyi','/nas/ouziyi/RoboDojo','/data0/huangyulin/workspace',ROOT,'/tmp']
print(json.dumps({p:bool(os.statvfs(p).f_flag & os.ST_RDONLY) for p in paths}))
""".replace('ROOT',repr(str(ROOT)))
command=['bwrap','--ro-bind','/','/','--bind',str(ROOT),str(ROOT),'--bind',str(ROOT/'cache/tmp'),'/tmp','--proc','/proc','--dev-bind','/dev','/dev','--','python3','-B','-c',probe]
report=json.loads(subprocess.check_output(command,text=True))
expected={'/data0/ouziyi':True,'/nas/ouziyi/RoboDojo':True,'/data0/huangyulin/workspace':True,str(ROOT):False,'/tmp':False}
if report!=expected:raise RuntimeError('Unexpected write mounts: '+str(report))
(ROOT/'reports/filesystem_isolation.json').write_text(json.dumps({'passed':True,'read_only_mounts':report},indent=2)+'\n')
print(json.dumps(report,indent=2))
