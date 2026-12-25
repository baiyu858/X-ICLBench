"""Verify mount flags from inside the same read-only filesystem sandbox."""
from xiclbench.paths import expand_path
import json, os, subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
probe = expand_path("import os,json\npaths=[expand_path('${ROBODOJO_SOURCE_ROOT}'),'${ROBODOJO_ROOT}',expand_path('${XICLBENCH_WORKSPACE}'),ROOT,'/tmp']\nprint(json.dumps({p:bool(os.statvfs(p).f_flag & os.ST_RDONLY) for p in paths}))\n").replace('ROOT', repr(str(ROOT)))
command = ['bwrap', '--ro-bind', '/', '/', '--bind', str(ROOT), str(ROOT), '--bind', str(ROOT / 'cache/tmp'), '/tmp', '--proc', '/proc', '--dev-bind', '/dev', '/dev', '--', 'python3', '-B', '-c', probe]
report = json.loads(subprocess.check_output(command, text=True))
expected = {expand_path('${ROBODOJO_SOURCE_ROOT}'): True, expand_path('${ROBODOJO_ROOT}'): True, expand_path('${XICLBENCH_WORKSPACE}'): True, str(ROOT): False, '/tmp': False}
if report != expected:
    raise RuntimeError('Unexpected write mounts: ' + str(report))
(ROOT / 'reports/filesystem_isolation.json').write_text(json.dumps({'passed': True, 'read_only_mounts': report}, indent=2) + '\n')
print(json.dumps(report, indent=2))
