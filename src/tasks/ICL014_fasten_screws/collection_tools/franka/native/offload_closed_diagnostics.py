"""Move explicit closed diagnostics to NAS only after two complete SHA walks."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time
from publish_episode import SSH, HOST, ROOT, run_transport

B = Path(__file__).resolve().parents[1]

REMOTE = r'''
import hashlib,json,os,pathlib,sys
x=json.load(sys.stdin);root=pathlib.Path('/nas/ouziyi/datasets/sim_franka/ICL014_fasten_screws/.reproduction_evidence')
root.mkdir(exist_ok=True);assert not root.is_symlink()
assert len(x['id'])==64 and set(x['id'])<=set('0123456789abcdef')
stage=root/('.incoming_'+x['id']);final=root/x['id']
def verify(base):
 for rel,meta in x['files'].items():
  path=base/rel;assert path.is_relative_to(base) and not path.is_symlink() and path.is_file()
  h=hashlib.sha256()
  with path.open('rb') as f:
   for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
   os.fsync(f.fileno())
  assert path.stat().st_size==meta['bytes'] and h.hexdigest()==meta['sha256'],rel
if x['mode']=='prepare':
 assert not final.exists();stage.mkdir(exist_ok=True)
 print(json.dumps({'stage':str(stage),'final':str(final)}))
else:
 assert x['mode']=='verify_publish_reverify' and not final.exists()
 verify(stage);os.rename(stage,final);verify(final)
 fd=os.open(root,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
 print(json.dumps({'final':str(final),'full_sha256_before_and_after_publish':True,'files':len(x['files'])}))
'''


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(chunk)
    return h.hexdigest()


def offload(spec_path):
    spec_path = Path(spec_path).resolve()
    assert spec_path.is_relative_to(B / 'reports')
    spec = json.loads(spec_path.read_text())
    assert spec['purpose'] == 'closed_diagnostics_only'
    progress = json.loads((B / 'reports/batch_progress.json').read_text())
    assert not progress.get('active_attempt')
    files = {}
    for relative in spec['files']:
        path = B / relative
        assert path.is_relative_to(B / 'reports') and path.is_file() and not path.is_symlink()
        assert path.resolve().is_relative_to(B / 'reports') and path.stat().st_nlink == 1
        assert relative.startswith(('reports/deferred_evidence/', 'reports/archived_attempts/',
                                    'reports/qualified_reference_revisions/', 'reports/recovery/',
                                    'reports/deferred_recovery_snapshots/'))
        files[relative] = {'bytes': path.stat().st_size, 'sha256': digest(path)}
    identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    root = B / 'runtime/tmp'
    root.mkdir(exist_ok=True)
    listing = root / ('offload_' + identity + '.files')
    listing.write_text('\n'.join(files) + '\n')
    def remote(mode):
        result = run_transport(SSH + [HOST, 'python3 -c ' + shlex.quote(REMOTE)],
                               input=json.dumps({'id': identity, 'mode': mode, 'files': files}), timeout=600)
        if result.returncode:
            raise RuntimeError(result.stderr[-2000:])
        return json.loads(result.stdout)
    prepared = remote('prepare')
    result = run_transport(['rsync', '-rt', '--append-verify', '--partial', '--protect-args',
                            '--files-from=' + str(listing), '--timeout=90', '-e', shlex.join(SSH),
                            str(B) + '/', HOST + ':' + prepared['stage'] + '/'], timeout=1200)
    assert not result.returncode, result.stderr[-2000:]
    proof = remote('verify_publish_reverify')
    assert proof['full_sha256_before_and_after_publish']
    for relative, meta in files.items():
        path = B / relative
        assert path.stat().st_size == meta['bytes'] and digest(path) == meta['sha256']
    receipt = {'time': time.time(), 'purpose': spec['purpose'], 'files': files, 'proof': proof,
               'nas_root': proof['final'], 'local_cleanup_completed': False,
               'specification': str(spec_path), 'removed_bytes': 0}
    receipt_path = B / 'reports' / ('closed_diagnostics_offload_' + identity + '.json')
    receipt_path.write_text(json.dumps(receipt, indent=2))
    for relative in files:
        (B / relative).unlink()
    receipt.update(local_cleanup_completed=True, removed_bytes=sum(x['bytes'] for x in files.values()))
    receipt_path.write_text(json.dumps(receipt, indent=2))
    listing.unlink()
    print(json.dumps({'receipt': str(receipt_path), 'removed_MiB': receipt['removed_bytes'] / 2**20,
                      'NAS_full_SHA256_verified_twice': True}))


def restore(path):
    path = Path(path).resolve()
    if path.is_file():
        return path
    assert path.is_relative_to(B / 'reports')
    relative = str(path.relative_to(B))
    candidates = []
    for receipt_path in (B / 'reports').glob('closed_diagnostics_offload_*.json'):
        receipt = json.loads(receipt_path.read_text())
        if receipt.get('local_cleanup_completed') and relative in receipt['files']:
            candidates.append(receipt)
    assert len(candidates) == 1, 'Missing unambiguous NAS diagnostic backup'
    receipt = candidates[0]
    meta = receipt['files'][relative]
    stat = os.statvfs(B)
    assert stat.f_bavail * stat.f_frsize - meta['bytes'] >= 5 * 2**30
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.restore.tmp')
    result = run_transport(['rsync', '-rt', '--protect-args', '--timeout=90', '-e', shlex.join(SSH),
                            HOST + ':' + receipt['nas_root'] + '/' + relative, str(temporary)], timeout=600)
    assert not result.returncode, result.stderr[-2000:]
    assert temporary.stat().st_size == meta['bytes'] and digest(temporary) == meta['sha256']
    os.replace(temporary, path)
    return path


if __name__ == '__main__':
    with (B / 'runtime/closed_diagnostics_offload.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if sys.argv[1] == '--restore':
            print(restore(sys.argv[2]))
        else:
            offload(sys.argv[1])
