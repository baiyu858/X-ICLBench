"""Stream an explicit current checkpoint or completed reproduction bundle."""
from pathlib import Path
import argparse
import gzip
import hashlib
import io
import json
import os
import shlex
import subprocess
import tarfile
import time
from publish_episode import SSH, HOST, ROOT, run_transport
from publish_shared_asset_bundle import HashWriter

B = Path(__file__).resolve().parents[1]


def reproduction_dependencies():
    """Include the evidence files read by replay, without live process state."""
    files = set()
    references = []
    for plan_path in sorted((B / 'inputs/franka').glob('*/*/replay_plan.json')):
        plan = json.loads(plan_path.read_text())
        baseline = Path(plan['baseline'])
        assert baseline.is_relative_to(B) and baseline.is_dir(), str(baseline)
        result_path = baseline / 'result.json'
        result = json.loads(result_path.read_text())
        if plan.get('reference_kind') == 'diagnostic':
            assert result.get('accepted'), str(baseline)
            trace = baseline / 'trajectory.jsonl'
            if trace.exists():
                raw = trace.read_bytes()
            else:
                trace = trace.with_suffix('.jsonl.gz')
                raw = gzip.decompress(trace.read_bytes())
            assert hashlib.sha256(raw).hexdigest() == plan['source_trace_sha256'], str(trace)
            required = [result_path, trace, baseline / 'scene_isolation_audit.json']
        else:
            required = [result_path, baseline / 'action.parquet',
                        baseline / 'task_trace.jsonl', baseline / 'validation.json']
            for name, key in (('action.parquet', 'source_action_sha256'),
                              ('task_trace.jsonl', 'source_trace_sha256')):
                assert hashlib.sha256((baseline / name).read_bytes()).hexdigest() == plan[key]
            if plan.get('reference_kind') == 'accepted_capture':
                assert result.get('accepted'), str(baseline)
                required.extend(baseline / name for name in
                                ('nas_receipt.json', 'joint.parquet',
                                 'effective_scene.json', 'scene_isolation_audit.json'))
            else:
                # Historical inputs may retain the replaced pilot reference.
                # Preserve its original status, without treating it as current
                # qualification or changing the already verified delivery.
                assert json.loads((baseline / 'validation.json').read_text())['passed']
        assert all(path.is_file() and not path.is_symlink() for path in required)
        for path in baseline.rglob('*'):
            # Baseline directories are immutable after qualification. Only
            # include replay evidence and frozen configuration, never videos,
            # depth payload, caches or ready/heartbeat/command state.
            if path.is_file() and '__pycache__' not in path.parts:
                if path.suffix in ('.json', '.jsonl', '.gz', '.yml', '.yaml', '.py') or path.name in ('action.parquet', 'joint.parquet'):
                    assert not path.is_symlink()
                    files.add(path)
        files.update(required)
        references.append({'plan': str(plan_path.relative_to(B)),
                           'baseline': str(baseline.relative_to(B)),
                           'source_trace_sha256': plan['source_trace_sha256'],
                           'reference_result_status': result.get('status'),
                           'reference_currently_accepted': bool(result.get('accepted')),
                           'reference_kind': plan.get('reference_kind', 'legacy_capture')})
    runtime_configs = ('qualification_policy_overrides.json', 'capture_policy_overrides.json',
                       'capture_frame_caps.json', 'capture_budget_overrides.json',
                       'prefer_exact_qualified_capture.json', 'batch_priority.json',
                       'legacy_replacement_queue.json', 'scoped_deeper_entry_sources_v50.json')
    for name in runtime_configs:
        path = B / 'runtime' / name
        if path.exists():
            assert not path.is_symlink()
            json.loads(path.read_text())
            files.add(path)
    return files, references


def main(checkpoint):
    cold_receipt = B / 'reports/cold_replay_archive.json'
    if cold_receipt.exists():
        cold = json.loads(cold_receipt.read_text())
        assert not cold.get('cleanup_completed') or cold.get('restored'), 'Restore archived replay dependencies with cold_replay_archive.py --restore before bundling'
    audit_path = B / 'reports' / ('current_delivery_audit.json' if checkpoint else 'final_delivery_audit.json')
    audit = json.loads(audit_path.read_text())
    assert audit['NAS_current_manifest_and_critical_JSON_hashes_verified']
    if not checkpoint:
        assert audit['complete'] and audit['delivered'] == 150
        assert json.loads((B / 'reports/batch_progress.json').read_text())['stage'] == 'all_150_delivered'
    assets = json.loads((B / 'reports/shared_asset_archive.json').read_text())
    assert assets['post_publish_full_sha256']
    count = audit['delivered']
    stamp = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())
    filename = f'task_reproduction_checkpoint_{count}_{stamp}.tar.gz' if checkpoint else 'task_reproduction.tar.gz'
    stage = ROOT + '/.' + filename + '.incoming'
    dependencies, replay_references = reproduction_dependencies()
    listing = set(dependencies)
    for root in ('code', 'configs', 'inputs', 'source', 'reports', 'docs'):
        for path in (B / root).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and not path.name.endswith('.tmp'):
                assert not path.is_symlink()
                listing.add(path)
    listing.add(B / 'README.md')
    manifest = {}
    receiver = '''import pathlib,sys,hashlib,os,json
p=pathlib.Path(sys.argv[1]);assert p.parent==pathlib.Path(sys.argv[2]) and not p.exists()
h=hashlib.sha256();n=0
with p.open('xb') as f:
 while True:
  b=sys.stdin.buffer.read(8*1024**2)
  if not b:break
  f.write(b);h.update(b);n+=len(b)
 f.flush();os.fsync(f.fileno())
print(json.dumps({'bytes':n,'sha256':h.hexdigest()}))
'''
    output = B / 'runtime/tmp/reproduction_stream_stdout.json'
    error = B / 'runtime/tmp/reproduction_stream_stderr.txt'
    with output.open('wb') as stdout, error.open('wb') as stderr:
        env = os.environ.copy()
        env.pop('LD_LIBRARY_PATH', None)
        command = SSH + [HOST, 'python3 -c ' + shlex.quote(receiver) + ' ' + shlex.quote(stage) + ' ' + shlex.quote(ROOT)]
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr, env=env)
        writer = HashWriter(process.stdin)
        try:
            with gzip.GzipFile(fileobj=writer, mode='wb', compresslevel=3, mtime=0) as compressed:
                with tarfile.open(fileobj=compressed, mode='w|') as archive:
                    for path in sorted(listing):
                        # Freeze the bytes actually archived. Reports can advance while
                        # supervision remains active; this is an explicit point-in-time snapshot.
                        raw = path.read_bytes()
                        relative = str(path.relative_to(B))
                        manifest[relative] = {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}
                        info = tarfile.TarInfo(relative)
                        info.size, info.mode, info.mtime = len(raw), 0o644, int(path.stat().st_mtime)
                        archive.addfile(info, io.BytesIO(raw))
                    metadata = {'time': time.time(), 'task': 'ICL014_fasten_screws',
                                'checkpoint': checkpoint, 'complete': not checkpoint,
                                'verified_episode_count': count, 'target': 150, 'files': manifest,
                                'shared_asset_archive': assets,
                                'closed_diagnostics_NAS_locations_included_in_reports': True,
                                'frozen_replay_dependencies_included': True,
                                'replay_references': replay_references,
                                'task_root_at_capture': str(B),
                                'relocation_requires_task_path_remapping': True,
                                'runtime_installation_and_live_cache_not_bundled': True}
                    raw = json.dumps(metadata, sort_keys=True).encode()
                    info = tarfile.TarInfo('REPRODUCTION_MANIFEST.json')
                    info.size, info.mode = len(raw), 0o644
                    archive.addfile(info, io.BytesIO(raw))
            process.stdin.close()
            assert process.wait(timeout=1200) == 0, error.read_text()[-1000:]
        except BaseException:
            process.terminate()
            raise
    expected = {'bytes': writer.size, 'sha256': writer.sha.hexdigest()}
    assert json.loads(output.read_text()) == expected
    verifier = '''import pathlib,hashlib,json,sys,os,tarfile
x=json.load(sys.stdin);root=pathlib.Path(x['root']);stage=root/x['stage'];final=root/x['final']
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
assert stage.stat().st_size==x['bytes'] and sha(stage)==x['sha256']
actual={};manifest=None
with tarfile.open(stage,mode='r|gz') as t:
 for m in t:
  assert m.isfile() and not m.name.startswith('/') and '..' not in m.name.split('/')
  if m.name=='REPRODUCTION_MANIFEST.json':manifest=json.load(t.extractfile(m));continue
  h=hashlib.sha256();n=0;f=t.extractfile(m)
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b);n+=len(b)
  actual[m.name]={'bytes':n,'sha256':h.hexdigest()}
assert manifest and actual==manifest['files']
assert manifest['checkpoint']==x['checkpoint'] and manifest['verified_episode_count']==x['count']
assert not final.exists();os.link(stage,final);stage.unlink();assert sha(final)==x['sha256']
fd=os.open(root,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
print(json.dumps({'nas_path':str(final),'bytes':x['bytes'],'sha256':x['sha256'],'files':len(actual),'checkpoint':x['checkpoint'],'verified_episode_count':x['count'],'full_member_SHA256_verified':True,'post_publish_full_sha256':True}))
'''
    response = run_transport(SSH + [HOST, 'python3 -c ' + shlex.quote(verifier)],
                             input=json.dumps(dict(root=ROOT, stage=Path(stage).name, final=filename,
                                                   checkpoint=checkpoint, count=count, **expected)), timeout=1200)
    assert response.returncode == 0, response.stderr[-2000:]
    receipt = json.loads(response.stdout)
    receipt.update(time=time.time(), no_local_archive_staged=True)
    receipt_name = 'reproduction_checkpoint_receipt.json' if checkpoint else 'reproduction_archive.json'
    (B / 'reports' / receipt_name).write_text(json.dumps(receipt, indent=2))
    output.unlink()
    error.unlink()
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', action='store_true')
    parser.add_argument('--inventory-only', action='store_true')
    args = parser.parse_args()
    if args.inventory_only:
        files, references = reproduction_dependencies()
        print(json.dumps({'replay_plans': len(references),
                          'unique_baselines': len({r['baseline'] for r in references}),
                          'dependency_files': len(files),
                          'dependency_bytes': sum(p.stat().st_size for p in files),
                          'all_reference_content_SHA256_verified': True}))
    else:
        main(args.checkpoint)
