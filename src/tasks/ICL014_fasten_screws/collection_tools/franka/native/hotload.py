"""Load the exact on-disk task source, bypassing Kit's source/module cache."""
import types,sys,hashlib,os
from pathlib import Path
def load(name,path):
 path=Path(path);raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
 archive=Path('@TASK_ROOT@/reports/policy_routing_implementations')
 archive.mkdir(exist_ok=True);record=archive/(path.stem+'_'+digest+'.py')
 if record.exists():assert hashlib.sha256(record.read_bytes()).hexdigest()==digest
 else:
  temporary=record.with_suffix('.'+str(os.getpid())+'.tmp');temporary.write_bytes(raw);os.replace(temporary,record)
 module=types.ModuleType(name);module.__file__=str(path);module.__source_sha256__=digest;sys.modules[name]=module;exec(compile(raw,str(path),'exec'),module.__dict__);return module
