import dis,json,marshal,hashlib
klass=type(c.modalities);report={}
for name in ['configure_camera_mounts','_append_complete_frame','flush','close']:
 fn=getattr(klass,name);code=fn.__code__;raw=marshal.dumps(code);report[name]={'code_filename':code.co_filename,'code_firstlineno':code.co_firstlineno,'code_sha256':hashlib.sha256(raw).hexdigest(),'names':code.co_names,'constants':str(code.co_consts)[:8000]}
 (c.out/'source'/('loaded_collector_'+name+'.marshal')).write_bytes(raw)
 (c.out/'source'/('loaded_collector_'+name+'.dis.txt')).write_text(dis.Bytecode(fn).dis())
report['module_class_identity']=klass is __import__('icl061_modalities').ICL061Modalities
(c.TASK/'reports/loaded_collector_bytecode.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:{a:v for a,v in d.items() if a in ('names','code_firstlineno')} for k,d in report.items() if isinstance(d,dict)},indent=2),flush=True)
