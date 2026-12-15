"""Promote only a completed, unchanged motor qualification to a source policy."""
import ast,fcntl,hashlib,json,os,sys,time
from pathlib import Path
root=Path(__file__).resolve().parent.parent
proof=Path(sys.argv[1]).resolve();assert proof.is_relative_to(root/'reports/repair_probes')
data=json.loads(proof.read_text());assert data['passed'] and data['error'] is None and 0<data['duration_s']<40 and all(data['checks'].values())
with (root/'runtime/client.lock').open('a') as client_lock:
 fcntl.flock(client_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 worker=json.loads((root/'runtime/batch_worker.json').read_text())
 try:
  stat=Path('/proc',str(worker['pid']),'stat').read_text().split()
  assert stat[2] in ('Z','X') or stat[21]!=str(worker['start_ticks']),'Active batch must finish first'
 except FileNotFoundError:pass
 for name,digest in data['code_sha256'].items():assert hashlib.sha256((root/'code'/name).read_bytes()).hexdigest()==digest,('Probe code changed',name)
 path=root/'code/strategy.py';source=path.read_text();lines=source.splitlines(keepends=True)
 node=next(item for item in ast.parse(source).body if isinstance(item,ast.Assign) and any(isinstance(target,ast.Name) and target.id=='SOURCE_REPAIRS' for target in item.targets))
 policies=ast.literal_eval(node.value);policies[data['source']]=data['policy'];lines[node.lineno-1:node.end_lineno]=['SOURCE_REPAIRS = '+repr(policies)+'\n']
 pending=path.with_suffix('.py.tmp');pending.write_text(''.join(lines));os.replace(pending,path)
 holds_path=root/'runtime/source_holds.json';holds=json.loads(holds_path.read_text());assert data['source'] in holds;holds.pop(data['source']);pending=holds_path.with_suffix('.tmp');pending.write_text(json.dumps(holds,indent=2));os.replace(pending,holds_path)
 audit={'time':time.time(),'passed':True,'evidence':str(proof),'policy':data['policy'],'qualified_code_sha256':data['code_sha256'],'formal_strategy_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'duration_s':data['duration_s']}
 (proof.parent/'formal_qualification.json').write_text(json.dumps(audit,indent=2));print(json.dumps({'promoted':data['source'],'duration_s':data['duration_s'],'policy':data['policy']}))
