exec(compile((TASK/'code/initialize_scene.py').read_text(),str(TASK/'code/initialize_scene.py'),'exec'),globals())
import controls
c=controls.Control(globals())
from planner_boundary import install
install(c)
from batch_runtime import reset
reset(c)
from pxr import UsdGeom,UsdLux,UsdPhysics
lights=[]
for prim in stage.Traverse():
 if prim.IsA(UsdLux.DomeLight) or prim.IsA(UsdLux.RectLight):
  lights.append({'path':str(prim.GetPath()),'type':prim.GetTypeName(),'attributes':{a.GetName():str(a.Get()) for a in prim.GetAttributes() if a.GetName().startswith('inputs:')}})
source_pose_errors=[]
for section in ['Rigid','Geometry']:
 for instances in layout.get(section,{}).values():
  for inst in instances:
   label=inst['label'];p,rot=c.pose(label);error=float(np.linalg.norm(p-np.asarray(inst['default_pos'])));source_pose_errors.append({'label':label,'position_error_m':error,'source':inst['default_pos'],'actual':p.tolist()})
actual={'time':time.time(),'source_episode':effective['source_episode'],'franka_config_sha256':common['_sha256'],'dt_s':env.dt,'lights':lights,'initial_objects':c.state(),'source_pose_errors':source_pose_errors,'source_layout':layout,'camera_names':list(env.camera_manager.camera_names),'scene_count':1,'object_contacts':'source analytic basket walls, convex pen hull and 32/8 solver iterations'}
(RUNTIME/'actual_scene.json').write_text(json.dumps(actual,indent=2,default=str))
assert max(r['position_error_m'] for r in source_pose_errors)<.025,source_pose_errors
assert abs(env.dt-.004)<1e-10
print('ICL030_SCENE_PREFLIGHT_PASS',flush=True)

from planner_clearance import install as install_clearance
install_clearance(c)
