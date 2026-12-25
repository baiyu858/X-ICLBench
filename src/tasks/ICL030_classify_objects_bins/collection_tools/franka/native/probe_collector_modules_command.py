import sys,json,hashlib,inspect
names=['icl061_modalities','icl061_storage_schema','controls','strategy','icl061_synchronization'];out={}
for name in names:
 m=sys.modules.get(name)
 if m is not None:
  p=__import__('pathlib').Path(m.__file__);out[name]={'file':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
  if name in ('icl061_modalities','icl061_storage_schema'):(c.out/'source'/('executed_'+name+'.py')).write_bytes(p.read_bytes())
out['sys_path']=sys.path;out['collector_class']=str(type(c.modalities))
(c.TASK/'reports/executed_collector_modules.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2),flush=True)
