def configure(root):
 import sys
 import env.global_configs as paths
 values={'ASSETS_PATH':str(root),'OBJECTS_PATH':str(root/'Object'/paths.BENCHMARK),'ROBOTS_PATH':str(root/'Robots')}
 for name,module in list(sys.modules.items()):
  if module and (name.startswith('env.') or name.startswith('utils.')):
   for key,value in values.items():
    if hasattr(module,key):setattr(module,key,value)
 return values
