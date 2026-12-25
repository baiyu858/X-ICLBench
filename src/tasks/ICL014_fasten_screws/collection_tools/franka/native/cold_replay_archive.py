"""Archive completed replay references, preserving every pending dependency."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import json
import os
import shlex
import subprocess
import tarfile
import time
from publish_episode import SSH, HOST, ROOT, run_transport
from layout_identity import plan_matches
from publish_reproduction_bundle import reproduction_dependencies

B = Path(__file__).resolve().parents[1]
RECEIPT = B / 'reports/cold_replay_archive.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def candidates():
    delivered = set()
    for path in (B / 'reports/nas_uploads').glob('*.json'):
        receipt = json.loads(path.read_text())
        if receipt.get('status') == 'verified' and receipt.get('post_publish_full_sha256') and receipt.get('local_cleanup', {}).get('completed'):
            delivered.add(receipt['split'] + '/' + receipt['episode'])
    pending = [json.loads(path.read_text()) for path in (B / 'inputs/franka').glob('*/*/effective_scene.json')
               if str(path.parent.relative_to(B / 'inputs/franka')) not in delivered]
    progress = json.loads((B / 'reports/batch_progress.json').read_text())
    assert not progress.get('active_attempt') and progress['stage'] == 'waiting_shared_resource_admission'
    plans = {path: json.loads(path.read_text()) for path in (B / 'inputs/franka').glob('*/*/replay_plan.json')}
    keep = {path for path, plan in plans.items()
            if str(path.parent.relative_to(B / 'inputs/franka')) not in delivered or any(plan_matches(plan, effective) for effective in pending)}
    retained_baselines = {Path(plans[path]['baseline']) for path in keep}
    selected = set(plans) - keep
    archived_dependencies, _ = reproduction_dependencies()
    closed_baselines = {Path(plans[path]['baseline']) for path in selected} - retained_baselines
    for baseline in closed_baselines:
        assert baseline.is_relative_to(B / 'runtime/qualification') or baseline.is_relative_to(B / 'runtime/accepted_capture_references') or baseline.is_relative_to(B / 'runtime/qualification_frozen') or baseline.is_relative_to(B / 'attempts')
        selected.update(path for path in archived_dependencies if path.is_relative_to(baseline))
    files = {}
    for path in sorted(selected):
        stat = path.stat()
        assert not path.is_symlink() and stat.st_nlink == 1
        files[str(path.relative_to(B))] = {'bytes': stat.st_size, 'sha256': sha(path),
                                          'device': stat.st_dev, 'inode': stat.st_ino,
                                          'allocated_bytes': stat.st_blocks * 512}
    # No writer, reader or working directory may still refer to the files.
    identities = {(meta['device'], meta['inode']) for meta in files.values()}
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        for path in [proc / 'cwd', *list((proc / 'fd').glob('*'))]:
            try:
                stat = path.stat()
            except OSError:
                continue
            assert (stat.st_dev, stat.st_ino) not in identities, str(path)
    return files, sorted(str(path.relative_to(B)) for path in keep)


def archive():
    assert not RECEIPT.exists(), 'Cold archive already recorded; use --restore when appropriate'
    files, retained = candidates()
    checkpoint = json.loads((B / 'reports/reproduction_checkpoint_receipt.json').read_text())
    assert checkpoint['full_member_SHA256_verified'] and checkpoint['post_publish_full_sha256']
    remote = r'''
import hashlib,json,pathlib,sys,tarfile
x=json.load(sys.stdin);p=pathlib.Path(x['archive']);assert p.parent==pathlib.Path(x['root'])
h=hashlib.sha256()
with p.open('rb') as f:
 for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
assert h.hexdigest()==x['sha256'];remaining=set(x['files'])
with tarfile.open(p,mode='r|gz') as archive:
 for member in archive:
  if member.name not in remaining:continue
  meta=x['files'][member.name];assert member.isfile() and member.size==meta['bytes']
  h=hashlib.sha256()
  f=archive.extractfile(member)
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
  assert h.hexdigest()==meta['sha256'];remaining.remove(member.name)
assert not remaining,sorted(remaining)
print(json.dumps({'archive_full_sha256_reverified':True,'selected_member_SHA256_reverified':True,'selected_files':len(x['files'])}))
'''
    response = run_transport(SSH + [HOST, 'python3 -c ' + shlex.quote(remote)],
                             input=json.dumps({'archive': checkpoint['nas_path'], 'root': ROOT,
                                               'sha256': checkpoint['sha256'], 'files': files}), timeout=1200)
    assert not response.returncode, response.stderr[-3000:]
    proof = json.loads(response.stdout)
    current, current_retained = candidates()
    assert current == files and current_retained == retained
    receipt = {'time': time.time(), 'checkpoint': checkpoint, 'files': files,
               'retained_plans': retained, 'proof': proof, 'cleanup_completed': False,
               'pending_dependency_protection_verified': True}
    RECEIPT.write_text(json.dumps(receipt, indent=2))
    for relative, meta in files.items():
        path = B / relative
        assert path.stat().st_ino == meta['inode'] and sha(path) == meta['sha256']
        path.unlink()
    receipt.update(cleanup_completed=True, released_unique_allocated_bytes=sum(meta['allocated_bytes'] for meta in files.values()))
    RECEIPT.write_text(json.dumps(receipt, indent=2))
    print(json.dumps({'files': len(files), 'released_MiB': receipt['released_unique_allocated_bytes'] / 2**20,
                      'retained_plans': retained, 'archive': checkpoint['nas_path']}))


def restore():
    receipt = json.loads(RECEIPT.read_text())
    assert receipt['cleanup_completed']
    missing = {rel: meta for rel, meta in receipt['files'].items() if not (B / rel).exists()}
    required = sum(meta['allocated_bytes'] + 4096 for meta in missing.values())
    stat = os.statvfs(B)
    assert stat.f_bavail * stat.f_frsize - required >= 5 * 2**30, 'Restore must retain5GiB'
    if missing:
        remote = r'''
import hashlib,io,json,sys,tarfile
x=json.load(sys.stdin);remaining=set(x['files'])
with tarfile.open(x['archive'],mode='r|gz') as source,tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as output:
 for member in source:
  if member.name not in remaining:continue
  raw=source.extractfile(member).read();meta=x['files'][member.name]
  assert len(raw)==meta['bytes'] and hashlib.sha256(raw).hexdigest()==meta['sha256']
  output.addfile(member,io.BytesIO(raw));remaining.remove(member.name)
assert not remaining
'''
        with (B / 'runtime/tmp/cold_restore_stderr.txt').open('wb') as error:
            process = subprocess.Popen(SSH + [HOST, 'python3 -c ' + shlex.quote(remote)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=error)
            process.stdin.write(json.dumps({'archive': receipt['checkpoint']['nas_path'], 'files': missing}).encode())
            process.stdin.close()
            found = set()
            with tarfile.open(fileobj=process.stdout, mode='r|') as archive:
                for member in archive:
                    assert member.isfile() and member.name in missing and member.name not in found
                    path = B / member.name
                    assert path.is_relative_to(B) and '..' not in member.name.split('/') and not path.exists()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_suffix(path.suffix + '.restore.tmp')
                    with temporary.open('xb') as output:
                        source = archive.extractfile(member)
                        for block in iter(lambda: source.read(8 * 1024**2), b''):
                            output.write(block)
                        output.flush(); os.fsync(output.fileno())
                    assert temporary.stat().st_size == missing[member.name]['bytes'] and sha(temporary) == missing[member.name]['sha256']
                    os.replace(temporary, path); found.add(member.name)
            assert process.wait(timeout=1200) == 0 and found == set(missing)
    for relative, meta in receipt['files'].items():
        assert sha(B / relative) == meta['sha256']
    receipt.update(restored=True, restored_at=time.time(), restored_files=len(missing))
    RECEIPT.write_text(json.dumps(receipt, indent=2))
    print(json.dumps({'restored_files': len(missing), 'all_original_content_SHA256_verified': True}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--restore', action='store_true')
    parser.add_argument('--inventory-only', action='store_true')
    args = parser.parse_args()
    with (B / 'runtime/cold_replay_archive.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.restore:
            restore()
        elif args.inventory_only:
            files, retained = candidates()
            print(json.dumps({'files': len(files), 'releasable_MiB': sum(meta['allocated_bytes'] for meta in files.values()) / 2**20, 'retained_plans': retained}))
        else:
            archive()
