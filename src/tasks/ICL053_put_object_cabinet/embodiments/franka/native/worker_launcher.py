"""Retain a parent wait handle so abrupt resident exits have an actual return code."""
import json,os,subprocess,sys,time
from pathlib import Path
RUNTIME=Path('/root/autodl-tmp/ljx-f/icl053_pilot_runtime')
started=time.time()
child=subprocess.Popen(['/bin/bash',str(RUNTIME/'start.sh')],stdin=subprocess.DEVNULL)
returncode=child.wait()
event={'time':time.time(),'started':started,'launcher_pid':os.getpid(),'worker_pid':child.pid,'returncode':returncode,'signal':-returncode if returncode<0 else None,'elapsed_s':time.time()-started}
with (RUNTIME/'worker_native_exit.jsonl').open('a') as stream:
 stream.write(json.dumps(event)+'\n');stream.flush();os.fsync(stream.fileno())
raise SystemExit(returncode if returncode>=0 else 128-returncode)
