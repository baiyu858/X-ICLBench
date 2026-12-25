"""Run the read-only final NAS audit with recoverable streamed evidence."""
import hashlib
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

import nas_publish_render_repair
import nas_publish
from guard import atomic

TASK = Path(__file__).resolve().parent.parent
REPORTS = TASK / 'reports/render_repair'
audit_path = REPORTS / 'final_delivery_audit.json'
audit_bytes = audit_path.read_bytes()
audit = json.loads(audit_bytes)
assert audit['delivered_count'] == 150
audit['audit_sha256'] = hashlib.sha256(audit_bytes).hexdigest()
config = nas_publish.sink_config()
ssh = ['ssh', '-F', '/dev/null', '-T', '-p', str(config['port']), '-i', config['identity_file'],
       '-o', 'BatchMode=yes', '-o', 'IdentitiesOnly=yes', '-o', 'StrictHostKeyChecking=yes',
       '-o', 'HostKeyAlias=' + config['host_key_alias'], '-o', 'ServerAliveInterval=15',
       '-o', 'ServerAliveCountMax=3'] + nas_publish.multiplex_options()
script = (TASK / 'code/render_repair_final_remote.py').read_text()
env = os.environ.copy()
env.pop('LD_LIBRARY_PATH', None)
started = time.time()
with (TASK / 'logs/render_repair_final_nas_stderr.log').open('w') as errors:
    process = subprocess.Popen(ssh + [config['host'], 'python3 -c ' + shlex.quote(script)],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                               text=True, env=env)
    process.stdin.write(json.dumps(audit))
    process.stdin.close()
    final = None
    with (REPORTS / 'final_nas_recheck.jsonl').open('w') as log:
        for line in process.stdout:
            row = json.loads(line)
            row.update(local_observed_unix=time.time())
            log.write(json.dumps(row) + '\n')
            log.flush()
            atomic(REPORTS / 'final_nas_recheck_progress.json', row)
            print(json.dumps(row), flush=True)
            if row.get('status') == 'all_150_NAS_manifests_reverified':
                final = row
    rc = process.wait()
assert rc == 0 and final is not None, 'NAS recheck incomplete; inspect log and retain evidence'
final.update(remote_script_sha256=hashlib.sha256(script.encode()).hexdigest(),
             runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), started_unix=started)
atomic(REPORTS / 'final_nas_recheck.json', final)
