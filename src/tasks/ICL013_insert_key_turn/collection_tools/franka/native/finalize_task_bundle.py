"""Finalize only a fully delivered ICL013 scope; immutable NAS archives and audit."""
import fcntl,hashlib,json,os,shlex,stat,subprocess,sys,tarfile,time,uuid
from pathlib import Path
T=Path(__file__).resolve().parents[1];sys.path.insert(0,str(T/'code'))
from publish_nas import sink_config

def atomic(path,value):
 q=path.with_suffix('.tmp');q.write_text(json.dumps(value,indent=2,ensure_ascii=False));q.replace(path)
def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
 return dict(size=path.stat().st_size,sha256=h.hexdigest())
def ssh_args():
 c=sink_config();return ['ssh','-F','/dev/null','-T','-p',str(c['port']),'-i',c['identity_file'],'-o','BatchMode=yes','-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=8','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','-o','HostKeyAlias='+c['host_key_alias'],'-o','ControlMaster=auto','-o','ControlPersist=3600','-o','ControlPath='+str(T/'runtime/n.sock')],c

def remote(program,payload,timeout=1800):
 args,c=ssh_args();env=os.environ.copy();env.pop('LD_LIBRARY_PATH',None)
 p=subprocess.run(args+[c['host'],'python3 -c '+shlex.quote(program)],input=json.dumps(payload),text=True,capture_output=True,timeout=timeout,env=env)
 assert p.returncode==0,p.stderr[-4000:];return json.loads(p.stdout)

AUDIT_REMOTE=r'''
import pathlib,json,hashlib,os
x=json.load(__import__('sys').stdin);root=pathlib.Path('/nas/ouziyi/datasets/sim_franka/ICL013_insert_key_turn');rows=[]
for e in x['entries']:
 p=root/e['source_episode'];assert p.is_dir() and not p.is_symlink(),str(p)
 actual={str(q.relative_to(p)):q for q in p.rglob('*') if q.is_file()};assert set(actual)==set(e['manifest'])
 hashed=[]
 for name,m in e['manifest'].items():
  q=actual[name];assert not q.is_symlink() and q.stat().st_size==m['size'],str(q)
  if name in ['result.json','validation.json','storage_validation.json','layout.json','franka_config_used.yml','source_code_sha256.json','source_table_readback.json']:
   assert hashlib.sha256(q.read_bytes()).hexdigest()==m['sha256'],str(q);hashed.append(name)
 result=json.loads((p/'result.json').read_text());assert result['accepted'] and result['status']=='completed' and result['robot_task_success']
 assert result['source_episode']==e['source_episode'] and result['video_duration_s']<=80
 assert json.loads((p/'validation.json').read_text())['passed']
 rows.append(dict(source_episode=e['source_episode'],file_count=len(actual),bytes=sum(m['size'] for m in e['manifest'].values()),video_duration_s=result['video_duration_s'],metadata_sha256_reverified=hashed,all_media_sha256_prior_closed_loop=e['manifest_id']))
assert len(rows)==99
print(json.dumps(dict(passed=True,count=99,clean=sum(r['source_episode'].startswith('clean/') for r in rows),hard=sum(r['source_episode'].startswith('hard/') for r in rows),rows=rows,scope='All final file sets/sizes and acceptance/layout/hardware/code metadata SHA rechecked. Full per-file media SHA already reverified at each atomic publication; receipts retained.')))
'''

PUBLISH_REMOTE=r'''
import pathlib,json,hashlib,tarfile,os,fcntl
x=json.load(__import__('sys').stdin);root=pathlib.Path('/nas/ouziyi/datasets/sim_franka/ICL013_insert_key_turn');stage=root/'.incoming_completion'/x['id'];assert stage.is_dir() and not stage.is_symlink()
def dig(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return dict(size=p.stat().st_size,sha256=h.hexdigest())
for name,m in x['files'].items():
 assert '/' not in name and not (stage/name).is_symlink();assert dig(stage/name)==m,name
 if name.endswith('.tar.gz'):
  with tarfile.open(stage/name,'r:gz') as tar:
   first=tar.next();assert first.name=='ARCHIVE_MANIFEST.json';manifest=json.load(tar.extractfile(first));seen=set()
   for item in tar:
    if item.name=='ARCHIVE_MANIFEST.json':continue
    assert item.isfile() and not item.name.startswith('/') and '..' not in pathlib.PurePosixPath(item.name).parts
    assert item.name in manifest and item.name not in seen;seen.add(item.name)
    h=hashlib.sha256();f=tar.extractfile(item)
    for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    assert dict(size=item.size,sha256=h.hexdigest())==manifest[item.name]
   assert seen==set(manifest)
with (root/'.direct_publish.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 for name,m in x['files'].items():
  p=stage/name;final=root/name
  if final.exists():assert dig(final)==m
  else:
   with p.open('rb') as f:os.fsync(f.fileno())
   os.link(p,final)
  assert dig(final)==m
 marker=dict(task='ICL013_insert_key_turn',status='complete',source_counts=dict(clean=75,hard=24,total=99),files=x['files'],archive_member_sha256_verified=True,published_reverified=True,created_unix=__import__('time').time())
 q=root/'DELIVERY.json.tmp';q.write_text(json.dumps(marker,indent=2));os.replace(q,root/'DELIVERY.json')
 fd=os.open(root,os.O_DIRECTORY);os.fsync(fd);os.close(fd)
 assert json.loads((root/'DELIVERY.json').read_text())==marker
 for p in stage.iterdir():p.unlink()
 stage.rmdir()
print(json.dumps(marker))
'''

def archive(destination,entries,manifest_path):
 import io
 manifest={name:digest(path) for name,path in entries};atomic(manifest_path,manifest)
 raw=json.dumps(manifest,sort_keys=True).encode()
 with tarfile.open(destination,'w:gz',compresslevel=1,dereference=True) as tar:
  info=tarfile.TarInfo('ARCHIVE_MANIFEST.json');info.size=len(raw);tar.addfile(info,io.BytesIO(raw))
  for name,path in entries:
   before=path.stat();tar.add(path,arcname=name,recursive=False);after=path.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),str(path)
 return digest(destination)

def main():
 started=time.monotonic();progress=json.loads((T/'reports/batch_progress.json').read_text());assert progress['stage']=='complete' and progress['qualified_deliveries']==99
 assert not json.loads((T/'reports/deferred_sources.json').read_text()) and not json.loads((T/'reports/delivery_quality_holds.json').read_text())
 from batch_common import C,resources
 from resource_policy import ADMISSION_RECHECK_SECONDS
 shutdown=json.loads((T/'reports/completed_resident_shutdown.json').read_text());assert shutdown['process_exit_verified']
 proc=Path('/proc')/str(shutdown['worker']['pid'])/'stat'
 if proc.exists():
  st=proc.read_text().split();assert st[2] in ['Z','X'] or st[21]!=shutdown['worker']['start_ticks']
 me=dict(pid=os.getpid(),start_ticks=Path('/proc/self/stat').read_text().split()[21],launched_at=time.time(),mode='final_delivery_bundle');atomic(T/'runtime/controller.json',me)
 receipts=[]
 for p in sorted((T/'reports/nas_uploads').glob('*.json')):
  e=json.loads(p.read_text());assert e['status']=='verified' and e['published_reverified'] and e['local_cleanup']['completed'];receipts.append(e)
 expected={str(p.parent.relative_to(T/'inputs/franka')) for p in (T/'inputs/franka').glob('*/episode*/effective_scene.json')};assert {e['source_episode'] for e in receipts}==expected and len(receipts)==99
 stage=T/'runtime/final_delivery_staging'
 resume='--resume' in sys.argv
 assert not stage.exists() or resume,'Use --resume after inspecting retained final bundle staging; no payload will be discarded'
 # Actual archive upper bound is measured from files, then reserved atomically.
 assets=[]
 for root in [T/'assets/shared/Assets',T/'assets/shared/hard',T/'assets/shared/episode_assets']:
  for base,dirs,files in os.walk(root,followlinks=True):
   for name in sorted(files):
    p=Path(base)/name;assert p.is_file();assets.append((p.relative_to(T).as_posix(),p))
 planned=sum(p.stat().st_size for _,p in assets)+sum(p.stat().st_size for p in (T/'reports').rglob('*') if p.is_file())+256*1024**2
 while True:
  with (C/'resources/admission.lock').open('a') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX)
   from reservation_accounting import unmaterialized
   from resource_policy import data_admission_failures
   others=sum(unmaterialized(json.loads(p.read_text()),os.stat(T).st_dev)[0] for p in (C/'resources/reservations').glob('*.json') if json.loads(p.read_text()).get('task_id')!='ICL013' and json.loads(p.read_text()).get('status') not in ['released','completed'])
   actual=resources();peak_errors=data_admission_failures(actual['data']['available_bytes'],others,planned)
   if actual['system']['available_bytes']<4*2**30:peak_errors.append('system <4 GiB')
   if actual['fs']['free_inodes']<5000:peak_errors.append('FS free inodes <5000')
   if peak_errors:
    print(json.dumps(dict(stage='waiting_final_archive_measured_peak',errors=peak_errors,pending_bytes=planned)),flush=True)
   else:
    row=json.loads((T/'reports/resource_reservation.json').read_text());row['storage'][0].update(path=str(stage),reserved_bytes=planned,remaining_bytes=planned);row.setdefault('initial_created_at',row.get('created_at'));row['created_at']=time.time();row.update(status='final_cpu_archiving',updated_at=time.time(),gpu_memory_mib={},physical_gpu_uuids=[],processes=[dict(role='controller',pid=me['pid'],start_ticks=me['start_ticks'])]);atomic(C/'resources/reservations'/(row['reservation_id']+'.json'),row);atomic(T/'reports/resource_reservation.json',row)
  if not peak_errors:break
  time.sleep(ADMISSION_RECHECK_SECONDS)
 stage.mkdir(exist_ok=resume)
 print(json.dumps(dict(stage='final_nas_metadata_audit',count=99,archive_peak_reserved_bytes=planned)),flush=True)
 audit_path=T/'reports/final_delivery_audit.json'
 if resume and audit_path.exists():
  audit=json.loads(audit_path.read_text());assert audit['passed'] and {r['source_episode'] for r in audit['rows']}==expected
 else:
  audit=remote(AUDIT_REMOTE,dict(entries=receipts));audit.update(time=time.time());atomic(audit_path,audit)
 mapping=dict(task=T.name,scope=dict(clean=75,hard=24,total=99),entries=[dict(source=e['source_episode'],output=e['nas_path'],manifest_id=e['manifest_id']) for e in receipts]);atomic(T/'reports/source_output_mapping.json',mapping)
 import shutil
 for name in ['final_delivery_audit.json','source_output_mapping.json','delivered_index.json']:
  shutil.copyfile(T/'reports'/name,stage/name)
 shutil.copyfile(T/'docs/ICL013_delivery_retrospective.txt',stage/'ICL013_delivery_retrospective.txt')
 shutil.copyfile(T/'README.md',stage/'README.md')
 print(json.dumps(dict(stage='archive_shared_assets',files=len(assets))),flush=True)
 asset_archive=stage/'shared_assets.tar.gz';asset_manifest=T/'reports/shared_asset_archive_manifest.json'
 if resume and asset_archive.exists() and asset_manifest.exists():
  with tarfile.open(asset_archive,'r:gz') as tar:
   first=tar.next();assert first.name=='ARCHIVE_MANIFEST.json' and json.load(tar.extractfile(first))==json.loads(asset_manifest.read_text())
  print(json.dumps(dict(stage='reused_completed_local_asset_archive',bytes=asset_archive.stat().st_size)),flush=True)
 else:archive(asset_archive,assets,asset_manifest)
 excluded={'monitor_history.jsonl','monitor_latest.json','final_bundle_receipt.json','shared_asset_archive_manifest.json','task_reproduction_archive_manifest.json','resource_reservation.json','last_resource_snapshot.json','pilot_admission.json'}
 entries=[]
 for rootname in ['code','configs','inputs','source','reports','docs']:
  for base,dirs,files in os.walk(T/rootname):
   dirs[:]=[d for d in dirs if d!='__pycache__']
   for name in sorted(files):
    p=Path(base)/name
    if rootname=='reports' and name in excluded:continue
    if p.is_symlink():
     assert p==T/'configs/franka.yml' and p.resolve()==Path('/autodl-fs/data/kangning/franka_config/franka.yml') and p.is_file(),'Unexpected reproduction symlink: '+str(p)
    entries.append((p.relative_to(T).as_posix(),p))
 entries.append(('README.md',T/'README.md'))
 print(json.dumps(dict(stage='archive_reproduction',files=len(entries))),flush=True)
 archive(stage/'task_reproduction.tar.gz',entries,T/'reports/task_reproduction_archive_manifest.json')
 files={p.name:digest(p) for p in stage.iterdir() if p.is_file()};atomic(stage/'SHA256SUMS.json',files);files['SHA256SUMS.json']=digest(stage/'SHA256SUMS.json')
 args,c=ssh_args();mid=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest();remote_stage='/nas/ouziyi/datasets/sim_franka/ICL013_insert_key_turn/.incoming_completion/'+mid
 remote("import pathlib,json,sys;x=json.load(sys.stdin);p=pathlib.Path('/nas/ouziyi/datasets/sim_franka/ICL013_insert_key_turn/.incoming_completion')/x['id'];p.mkdir(parents=True,exist_ok=True);print(json.dumps(dict(stage=str(p))))",dict(id=mid))
 env=os.environ.copy();env.pop('LD_LIBRARY_PATH',None);print(json.dumps(dict(stage='upload_final_bundle',bytes=sum(v['size'] for v in files.values()))),flush=True)
 p=subprocess.run(['rsync','-rt','--partial','--protect-args','--timeout=90','-e',shlex.join(args),str(stage)+'/',c['host']+':'+remote_stage+'/'],capture_output=True,text=True,timeout=3600,env=env);assert p.returncode==0,p.stderr
 proof=remote(PUBLISH_REMOTE,dict(id=mid,files=files),timeout=1800);assert proof['published_reverified'] and proof['archive_member_sha256_verified']
 report=dict(time=time.time(),status='verified',nas=proof,elapsed_s=time.monotonic()-started,local_cleanup_completed=False);atomic(T/'reports/final_bundle_receipt.json',report)
 from output_cleanup_guard import exclusive_output_leases
 with exclusive_output_leases([stage],files,stage) as guard:shutil.rmtree(stage)
 report.update(local_cleanup_completed=True,cleanup_guard=guard);atomic(T/'reports/final_bundle_receipt.json',report)
 print(json.dumps(dict(stage='final_bundle_complete',elapsed_s=report['elapsed_s'],count=99,local_cleanup_completed=True)),flush=True)
if __name__=='__main__':main()
