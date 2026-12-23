"""Preserve a legacy NAS episode before publishing its independently accepted replacement.

CIFS lacks RENAME_EXCHANGE. Each directory move uses atomic NOREPLACE, under
the ordinary publication lock, with an on-NAS recovery journal and rollback.
The original full tree and receipt remain in _superseded after success.
"""
from pathlib import Path
import json, hashlib, time, os, fcntl, shlex, sys
import publish_episode as publisher

B = Path(__file__).resolve().parents[1]
ALLOWED = {'clean/episode000', 'hard/episode000', 'clean/episode001', 'hard/episode001'}

def remote_program(ordinary_remote, expected_root=publisher.ROOT):
    tree = ordinary_remote[ordinary_remote.index('def tree('):ordinary_remote.index("if x['mode']=='prepare':")]
    header = "import ctypes,fcntl,hashlib,json,os,pathlib,re,stat,sys,time\n"
    header += 'EXPECTED_ROOT=' + repr(expected_root) + '\n'
    return header + tree + '''
x=json.load(sys.stdin);root=pathlib.Path(x['root']);assert str(root)==EXPECTED_ROOT
assert x['split']+'/'+x['name'] in ('clean/episode000','hard/episode000','clean/episode001','hard/episode001')
assert re.fullmatch('[0-9a-f]{64}',x['manifest_id']) and re.fullmatch('[0-9a-f]{64}',x['old_manifest_id'])
assert hashlib.sha256(json.dumps(x['old_files'],sort_keys=True).encode()).hexdigest()==x['old_manifest_id']
assert x['old_files']!=x['files']
split=root/x['split'];final=split/x['name'];incoming=root/'.incoming_direct'
stage=incoming/x['split']/x['name']/x['manifest_id']
archive_parent=root/'_superseded'/x['split']/x['name'];old=archive_parent/x['old_manifest_id']
journal_dir=root/'.replacement_journals';journal=journal_dir/(x['split']+'_'+x['name']+'_'+x['manifest_id']+'.json')
for p in (root,split,incoming,stage.parent,stage,archive_parent.parent.parent,archive_parent.parent,archive_parent,old,journal_dir):
 assert not p.is_symlink(),str(p)
def sync_dir(p):
 fd=os.open(p,os.O_DIRECTORY)
 try:os.fsync(fd)
 finally:os.close(fd)
def write_journal(status,**extra):
 journal_dir.mkdir(exist_ok=True)
 record=dict(time=time.time(),status=status,final=str(final),stage=str(stage),superseded=str(old),old_manifest_id=x['old_manifest_id'],new_manifest_id=x['manifest_id'],**extra)
 temp=journal.with_suffix('.tmp')
 with temp.open('w') as stream:json.dump(record,stream,indent=2);stream.flush();os.fsync(stream.fileno())
 os.replace(temp,journal);sync_dir(journal_dir)
def rename_noreplace(a,b):
 lib=ctypes.CDLL(None,use_errno=True);rc=lib.renameat2(-100,os.fsencode(a),-100,os.fsencode(b),1)
 if rc:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
def old_matches():
 assert old.is_dir() and tree(old)==x['old_files'],'Superseded original does not match frozen legacy manifest'
def proof():
 old_matches();assert tree(final)==x['files'],'Official replacement manifest mismatch'
 write_journal('completed_full_sha256_verified')
 return dict(already_published=True,destination=str(final),superseded=str(old),sha256_verified=True,old_sha256_verified=True,file_count=len(x['files']),total_bytes=sum(v['size'] for v in x['files'].values()))
if x['mode']=='preflight':
 assert root.is_dir() and os.access(root,os.W_OK)
 st=os.statvfs(root);print(json.dumps(dict(root=str(root),writable=True,free_bytes=st.f_bavail*st.f_frsize)));sys.exit()
with (root/'.direct_publish.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 if final.exists():
  actual=tree(final)
  if actual==x['files']:print(json.dumps(proof()));sys.exit()
  assert actual==x['old_files'],'Unrecognized existing official result; refusing replacement'
  assert not old.exists(),'Both official and superseded old trees exist; retain both for review'
 else:old_matches()
 if x['mode']=='prepare':
  stage.mkdir(parents=True,exist_ok=True)
  print(json.dumps(dict(stage=str(stage),destination=str(final),replacement=True)));sys.exit()
 assert x['mode']=='verify'
 assert tree(stage,sync=True)==x['files'],'Staged replacement mismatch; retain local and remote data'
 result=json.loads((stage/'result.json').read_text());validation=json.loads((stage/'validation.json').read_text());isolation=json.loads((stage/'scene_isolation_audit.json').read_text())
 assert result.get('accepted') and result.get('status')=='completed' and validation.get('passed')
 assert isolation.get('passed') and isolation.get('version')==2 and isolation['delivery']==x['split']+'/'+x['name']
 for directory,_,_ in os.walk(stage):sync_dir(directory)
 archive_parent.mkdir(parents=True,exist_ok=True)
 receipt_path=archive_parent/(x['old_manifest_id']+'.receipt.json')
 if receipt_path.exists():assert json.loads(receipt_path.read_text())==x['old_receipt']
 else:
  with receipt_path.open('x') as stream:json.dump(x['old_receipt'],stream,indent=2);stream.flush();os.fsync(stream.fileno())
 sync_dir(archive_parent);write_journal('new_stage_verified_preserving_original')
 if final.exists():
  assert tree(final)==x['old_files'];rename_noreplace(final,old);sync_dir(split);sync_dir(archive_parent)
  write_journal('original_preserved_new_publication_pending')
 old_matches()
 try:
  rename_noreplace(stage,final);sync_dir(split)
 except BaseException:
  if not final.exists() and old.exists():
   rename_noreplace(old,final);sync_dir(split);write_journal('publication_failed_original_restored')
  raise
 print(json.dumps(proof()))
'''

def publish(attempt, cleanup=False):
    attempt = Path(attempt).resolve()
    assert attempt.parent == B / 'attempts'
    result = json.loads((attempt / 'result.json').read_text())
    rel = result['delivery_relative']
    assert rel in ALLOWED
    isolation = json.loads((attempt / 'scene_isolation_audit.json').read_text())
    assert isolation['passed'] and isolation['version'] == 2 and isolation['delivery'] == rel
    assert result['accepted'] and json.loads((attempt / 'validation.json').read_text())['passed']
    split, name = rel.split('/')
    original_receipt_path = B / 'reports/nas_uploads' / (split + '_' + name + '.json')
    previous = json.loads(original_receipt_path.read_text())
    archive_dir = B / 'reports/nas_uploads_superseded'
    archive_dir.mkdir(exist_ok=True)
    provenance_path = attempt / 'legacy_replacement_provenance.json'
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
        preserved = Path(provenance['original_receipt'])
        assert preserved.parent == archive_dir
        old_receipt = json.loads(preserved.read_text())
    elif previous.get('legacy_replacement'):
        old_receipt = json.loads(Path(previous['legacy_replacement']['local_original_receipt']).read_text())
    else:
        old_receipt = previous
    old_manifest_id = hashlib.sha256(json.dumps(old_receipt['manifest'], sort_keys=True).encode()).hexdigest()
    assert old_manifest_id == old_receipt['manifest_id']
    preserved = archive_dir / (split + '_' + name + '_' + old_manifest_id + '.json')
    if preserved.exists():
        assert json.loads(preserved.read_text()) == old_receipt
    else:
        preserved.write_text(json.dumps(old_receipt, indent=2))
    proposed_provenance = dict(original_manifest_id=old_manifest_id, original_receipt=str(preserved),
        reason='Legacy scene isolation requires corrected isolated recollection',
        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        atomic_directory_moves=True, exchange_supported=False, recoverable_journal=True)
    if provenance_path.exists():
        assert provenance['original_manifest_id'] == old_manifest_id
    else:
        provenance = proposed_provenance
        provenance_path.write_text(json.dumps(provenance, indent=2))
    program = remote_program(publisher.REMOTE)
    def replacement_remote(payload):
        payload = dict(root=publisher.ROOT, old_files=old_receipt['manifest'], old_manifest_id=old_manifest_id,
            old_receipt=old_receipt, **payload)
        response = publisher.run_transport(publisher.SSH + [publisher.HOST, 'python3 -c ' + shlex.quote(program)],
            input=json.dumps(payload), timeout=1200)
        if response.returncode:
            raise RuntimeError(response.stderr[-5000:])
        return json.loads(response.stdout)
    publisher.remote = replacement_remote
    publisher.publish(attempt, cleanup=cleanup)
    receipt = json.loads(original_receipt_path.read_text())
    receipt['legacy_replacement'] = dict(local_original_receipt=str(preserved),
        nas_original_path=publisher.ROOT + '/_superseded/' + rel + '/' + old_manifest_id,
        original_full_sha256_verified=True, original_retained=True,
        implementation_sha256=provenance['implementation_sha256'])
    original_receipt_path.write_text(json.dumps(receipt, indent=2))

if __name__ == '__main__':
    with (B / 'runtime/publish.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish(sys.argv[1], cleanup='--cleanup-local' in sys.argv)
