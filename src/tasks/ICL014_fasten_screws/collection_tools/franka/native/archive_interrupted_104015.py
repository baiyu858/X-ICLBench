"""Archive the one closed worker104015 attempt in full before local reclamation."""
from pathlib import Path
import json, shlex, hashlib, time, shutil, os
import publish_episode as pub

B = Path(__file__).resolve().parents[1]
SRC = B / 'reports/recovery_epochs/scene_isolation_v2/clean_episode003_20261119T172115_worker104015_interrupted'
RECEIPT = SRC.parent / 'worker104015_interrupted_nas_archive.json'

def main():
    assert not Path('/proc/104015').exists()
    assert json.loads((SRC / 'result.json').read_text())['accepted'] is False
    files = pub.ns['inventory'](SRC)
    members = [p for p in SRC.rglob('*') if p.is_file()]
    assert all(p.stat().st_nlink == 1 for p in members)
    inodes = {(p.stat().st_dev, p.stat().st_ino) for p in members}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            for fd in (proc / 'fd').iterdir():
                try:
                    info = fd.stat()
                except OSError:
                    continue
                assert (info.st_dev, info.st_ino) not in inodes, str(fd)
            assert str(SRC) not in (proc / 'maps').read_text(), str(proc)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            pass
    for plan in (B / 'inputs/franka').glob('*/*/replay_plan.json'):
        assert not Path(json.loads(plan.read_text())['baseline']).resolve().is_relative_to(SRC)
    manifest_id = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    dest = pub.ROOT + '/_recovery_evidence/scene_isolation_v2/' + SRC.name
    stage = dest + '.incoming_' + manifest_id
    remote_code = '''import pathlib,sys,json,os,ctypes,stat,hashlib
x=json.load(sys.stdin);dest=pathlib.Path(x['dest']);stage=pathlib.Path(x['stage'])
assert str(dest).startswith('/nas/ouziyi/datasets/sim_franka/ICL014_fasten_screws/_recovery_evidence/scene_isolation_v2/')
assert not any(p.is_symlink() for p in [dest,stage,dest.parent]);dest.parent.mkdir(parents=True,exist_ok=True)
''' + pub.REMOTE[pub.REMOTE.index('def tree('):pub.REMOTE.index("if x['mode']=='prepare':")] + '''
if x['mode']=='prepare':
 if dest.exists():assert tree(dest)==x['files']
 else:stage.mkdir(exist_ok=True)
 print(json.dumps({'exists':dest.exists(),'stage':str(stage)}))
else:
 if not dest.exists():
  assert tree(stage,sync=True)==x['files']
  lib=ctypes.CDLL(None,use_errno=True);rc=lib.renameat2(-100,os.fsencode(stage),-100,os.fsencode(dest),1)
  if rc:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
  fd=os.open(dest.parent,os.O_DIRECTORY)
  try:os.fsync(fd)
  finally:os.close(fd)
 assert tree(dest)==x['files'];print(json.dumps({'verified':True,'destination':str(dest),'files':len(x['files'])}))
'''
    def remote(mode):
        result = pub.run_transport(pub.SSH + [pub.HOST, 'python3 -c ' + shlex.quote(remote_code)],
            input=json.dumps(dict(dest=dest, stage=stage, files=files, mode=mode)), timeout=180)
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    prepared = remote('prepare')
    if not prepared['exists']:
        result = pub.run_transport(['rsync', '-rt', '--append-verify', '--partial', '--protect-args',
            '--timeout=90', '-e', shlex.join(pub.SSH), str(SRC) + '/', pub.HOST + ':' + stage + '/'], timeout=300)
        assert result.returncode == 0, result.stderr
    proof = remote('verify')
    assert pub.ns['inventory'](SRC) == files
    record = dict(time=time.time(), source=str(SRC), destination=dest, manifest=files,
        manifest_id=manifest_id, full_sha256_verified=True, old_worker_pid=104015,
        active_fd_or_mmap_references=0, proof=proof, local_removed=False)
    RECEIPT.write_text(json.dumps(record, indent=2))
    allocated = sum(p.stat().st_blocks * 512 for p in members)
    shutil.rmtree(SRC)
    record.update(local_removed=True, released_allocated_bytes=allocated)
    RECEIPT.write_text(json.dumps(record, indent=2))
    print(json.dumps(dict(verified=True, files=len(files), released_allocated_bytes=allocated, destination=dest)))

if __name__ == '__main__':
    main()
