"""Load the exact on-disk task source, bypassing Kit's source/module cache."""
import types,sys,hashlib
from pathlib import Path
def load(name,path):
 path=Path(path);raw=path.read_bytes();module=types.ModuleType(name);module.__file__=str(path);module.__source_sha256__=hashlib.sha256(raw).hexdigest();sys.modules[name]=module;exec(compile(raw,str(path),'exec'),module.__dict__);return module
