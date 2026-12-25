#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ "${1:-}" == worker ]]; then
    shift
    exec </dev/null >>reports/background_hard.log 2>&1
    python -B -u tools/collect_hard.py --gpus "$@"
    PYTHONPATH="$PWD/src:${XICLBENCH_SHARED_ROOT}" \
        ${ROBODOJO_PYTHON} -B -u tools/audit_hard.py
    exit
fi
if [[ "${1:-}" == status ]]; then
    python -B - <<'PY'
from pathlib import Path
import json
for n in ('collection','audit_progress','final_audit'):
 p=Path('reports')/(n+'.json')
 if p.exists():
  row=json.loads(p.read_text())
  row.pop('episodes',None)
  print(n,row)
PY
    exit
fi
python -B - "$@" <<'PY'
from pathlib import Path
import fcntl
import json
import os
import subprocess
import sys
root=Path.cwd()
cards=[int(x) for x in sys.argv[1:]]
if not 1 <= len(set(cards)) == len(cards) <= 4 or any(not 0 <= x <= 7 for x in cards):
 raise SystemExit('Pass up to four physical GPUs')
assert json.loads((root/'reports/stability_gate.json').read_text())['passed']
with (root/'cache/launcher.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 state=root/'reports/background_launcher.json'
 if state.exists():
  old=json.loads(state.read_text())['pid']
  try:
   if str(root/'tools/background_hard.sh').encode() in Path(f'/proc/{old}/cmdline').read_bytes():
    raise SystemExit('Hard collection is already running')
  except FileNotFoundError:
   pass
 with (root/'reports/background_launch.log').open('ab') as log:
  process=subprocess.Popen(['bash',str(root/'tools/background_hard.sh'),'worker',*map(str,cards)],cwd=root,
   stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
 state.write_text(json.dumps({'pid':process.pid,'session_id':os.getsid(process.pid),'gpus':cards})+'\n')
 print('Detached Hard collector:',process.pid)
PY
