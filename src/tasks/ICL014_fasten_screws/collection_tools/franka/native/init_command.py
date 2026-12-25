exec(compile((TASK/'code/initialize_scene.py').read_text(),str(TASK/'code/initialize_scene.py'),'exec'),globals())
import logging
for _handler in logging.getLogger().handlers:
 if isinstance(_handler,logging.FileHandler):
  _logpath=Path(_handler.baseFilename).resolve()
  if _logpath.is_relative_to(RUNTIME.resolve()):_handler.setLevel(logging.INFO)
import hotload
hotload.load('contact_kinematics',TASK/'code/contact_kinematics.py')
c=hotload.load('controls',TASK/'code/controls.py').Control(globals())
import planner_boundary
planner_boundary.install(c)
(RUNTIME/'initialized.json').write_text(json.dumps({'pid':os.getpid(),'time':time.time(),'nuts':list(rigid),'bolts':list(geometry),'table':layout['Table'],'bounds':{k:[v.tolist() for v in b] for k,b in c.bounds.items()}},indent=2))
