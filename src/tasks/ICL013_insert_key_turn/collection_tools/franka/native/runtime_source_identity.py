"""Load task motion dependencies from exact source bytes between episodes."""
import hashlib,importlib,types
from pathlib import Path

def canonical(code):
 def val(item):
  if isinstance(item,types.CodeType):return canonical(item)
  if isinstance(item,(tuple,list)):return [val(x) for x in item]
  if isinstance(item,bytes):return {'bytes':item.hex()}
  if isinstance(item,(str,int,float,bool,type(None))):return item
  return repr(item)
 return dict(bytecode=code.co_code.hex(),constants=val(code.co_consts),names=list(code.co_names),variables=list(code.co_varnames),freevars=list(code.co_freevars),cellvars=list(code.co_cellvars),flags=code.co_flags,args=[code.co_argcount,code.co_posonlyargcount,code.co_kwonlyargcount],exception_table=getattr(code,'co_exceptiontable',b'').hex())

def load(task,name):
 path=Path(task)/'code'/(name+'.py');source=path.read_bytes();module=importlib.import_module(name)
 assert Path(module.__file__).resolve()==path.resolve()
 compiled=compile(source,str(path),'exec',dont_inherit=True)
 # Compile/execute the exact bytes directly; do not trust a timestamp-based pyc.
 exec(compiled,module.__dict__)
 def collect(code,result):
  for child in code.co_consts:
   if isinstance(child,types.CodeType):
    result[child.co_qualname]=child;collect(child,result)
 expected={};collect(compiled,expected);checked=[]
 for attr in module.__dict__.values():
  if isinstance(attr,types.FunctionType) and attr.__module__==name:
   assert canonical(attr.__code__)==canonical(expected[attr.__qualname__]);checked.append(attr.__qualname__)
  elif isinstance(attr,type) and attr.__module__==name:
   for method in attr.__dict__.values():
    if isinstance(method,types.FunctionType):
     assert canonical(method.__code__)==canonical(expected[method.__qualname__]);checked.append(method.__qualname__)
 assert checked
 identity=dict(source_sha256=hashlib.sha256(source).hexdigest(),functions_bytecode_verified=len(checked),source_path=str(path),method='compile exact source bytes with pyc bypass, then verify all module-owned function/method bytecode')
 module.__runtime_source_identity__=identity
 return module,identity
