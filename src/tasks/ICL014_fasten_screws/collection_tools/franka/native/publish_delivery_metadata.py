"""Publish the completed150episode index and mark completion last."""
from pathlib import Path
import argparse
import base64
import hashlib
import json
import shlex
import time
from publish_episode import SSH, HOST, ROOT, run_transport

B = Path(__file__).resolve().parents[1]


def payloads():
    progress = json.loads((B / 'reports/batch_progress.json').read_text())
    audit_path = B / 'reports/final_delivery_audit.json'
    audit = json.loads(audit_path.read_text())
    assert progress['stage'] == 'all_150_delivered' and audit['complete'] and audit['delivered'] == 150
    assert audit['split_counts'] == {'clean': 75, 'hard': 75} and not audit['remaining']
    assert audit['NAS_current_manifest_and_critical_JSON_hashes_verified']
    for rel, expected in audit['receipt_sha256'].items():
        path = B / 'reports/nas_uploads' / (rel.replace('/', '_') + '.json')
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
        receipt = json.loads(path.read_text())
        assert receipt['status'] == 'verified' and receipt['post_publish_full_sha256'] and receipt['local_cleanup']['completed']
    assets = json.loads((B / 'reports/shared_asset_archive.json').read_text())
    reproduction = json.loads((B / 'reports/reproduction_archive.json').read_text())
    assert assets['post_publish_full_sha256'] and reproduction['post_publish_full_sha256']
    assert reproduction['full_member_SHA256_verified'] and reproduction['verified_episode_count'] == 150 and not reproduction['checkpoint']
    retrospective = B / 'docs/ICL014_delivery_retrospective.txt'
    assert retrospective.is_file() and retrospective.stat().st_size > 100
    readme = (B / 'README.md').read_text()
    assert '任务仍在连续执行' not in readme and '150/150' in readme, 'Write the final README before completing publication'
    files = {
        'source_output_mapping.json': (B / 'reports/source_delivery_mapping.json').read_bytes(),
        'final_delivery_audit.json': audit_path.read_bytes(),
        'README.md': readme.encode(),
        'ICL014_delivery_retrospective.txt': retrospective.read_bytes(),
    }
    checksums = {name: {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()} for name, raw in files.items()}
    checksums['shared_assets.tar.gz'] = {key: assets[key] for key in ('bytes', 'sha256')}
    checksums['task_reproduction.tar.gz'] = {key: reproduction[key] for key in ('bytes', 'sha256')}
    files['SHA256SUMS.json'] = json.dumps(checksums, indent=2).encode()
    completion = {
        'task': 'ICL014_fasten_screws', 'complete': True, 'delivered': 150,
        'split_counts': audit['split_counts'], 'duration_s': audit['duration_s'],
        'source_output_mapping': 'source_output_mapping.json',
        'final_audit': 'final_delivery_audit.json', 'checksums': 'SHA256SUMS.json',
        'all_episodes_independently_validated': True,
        'all_episodes_full_NAS_SHA256_verified_before_local_cleanup': True,
        'asset_and_reproduction_archives_post_publish_SHA256_verified': True,
        'SHA256SUMS_sha256': hashlib.sha256(files['SHA256SUMS.json']).hexdigest(),
        'time': audit['time'],
    }
    files['DELIVERY.json'] = json.dumps(completion, indent=2).encode()
    return files, checksums


REMOTE = r'''
import base64,concurrent.futures,hashlib,json,os,pathlib,sys
x=json.load(sys.stdin);root=pathlib.Path(x['root']);assert root==pathlib.Path('/nas/ouziyi/datasets/sim_franka/ICL014_fasten_screws')
def digest(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def verify_archive(item):
 name,meta=item;p=root/name;assert not p.is_symlink() and p.stat().st_size==meta['bytes'] and digest(p)==meta['sha256'],name
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as e:list(e.map(verify_archive,[(n,m) for n,m in x['checksums'].items() if n.endswith('.tar.gz')]))
assert len(list((root/'clean').glob('episode[0-9][0-9][0-9]')))==75
assert len(list((root/'hard').glob('episode[0-9][0-9][0-9]')))==75
published={}
for name in [n for n in x['files'] if n!='DELIVERY.json']+['DELIVERY.json']:
 assert '/' not in name and name not in ('.','..')
 raw=base64.b64decode(x['files'][name]);expected=hashlib.sha256(raw).hexdigest();p=root/name
 if p.exists():assert not p.is_symlink() and p.read_bytes()==raw
 else:
  temporary=root/('.'+name+'.incoming')
  if temporary.exists():assert not temporary.is_symlink() and temporary.read_bytes()==raw
  else:
   with temporary.open('xb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
  assert digest(temporary)==expected;os.link(temporary,p);temporary.unlink()
 assert p.stat().st_size==len(raw) and digest(p)==expected
 fd=os.open(root,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
 published[name]={'bytes':len(raw),'sha256':expected}
print(json.dumps({'root':str(root),'metadata_files':published,'archive_full_SHA256_reverified':True,'all_metadata_post_publish_SHA256_verified':True,'completion_marker_published_last':True,'complete':True,'delivered':150}))
'''


def main(inventory_only):
    files, checksums = payloads()
    if inventory_only:
        print(json.dumps({'files': list(files), 'bytes': sum(map(len, files.values())), 'complete_gate_passed': True}))
        return
    response = run_transport(SSH + [HOST, 'python3 -c ' + shlex.quote(REMOTE)],
                             input=json.dumps({'root': ROOT, 'files': {name: base64.b64encode(raw).decode() for name, raw in files.items()},
                                               'checksums': checksums}), timeout=1200)
    assert response.returncode == 0, response.stderr[-3000:]
    receipt = json.loads(response.stdout)
    assert receipt['complete'] and receipt['delivered'] == 150 and receipt['completion_marker_published_last']
    receipt['verified_at'] = time.time()
    (B / 'reports/final_metadata_publication.json').write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--inventory-only', action='store_true')
    main(parser.parse_args().inventory_only)
