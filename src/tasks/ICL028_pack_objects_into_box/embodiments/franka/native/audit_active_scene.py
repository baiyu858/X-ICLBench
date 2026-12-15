"""Read back actual hardware and dependencies from the retained sample scene."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from pxr import Usd,UsdGeom,UsdShade,Sdf,Ar

def audit(c):
 stage=c.env.scene_manager.stage;common=c.common;names=list(c.env.camera_manager.camera_names[0]);cameras={};checks=[]
 def matrix(prim):return np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
 for name in ['cam_head','cam_left_wrist','cam_right_wrist','cam_left_front','cam_right_front']:
  obj=c.env.camera_manager.cameras[0][names.index(name)];prim=stage.GetPrimAtPath(obj.prim_path);cam=UsdGeom.Camera(prim)
  profile=common['cameras']['wrist'] if 'wrist' in name else (common['cameras']['head'] if name=='cam_head' else common['cameras']['front'][name])
  actual={'path':str(prim.GetPath()),'focal_length_mm':cam.GetFocalLengthAttr().Get(),'horizontal_aperture_mm':cam.GetHorizontalApertureAttr().Get(),'vertical_aperture_mm':cam.GetVerticalApertureAttr().Get(),'clipping_range_m':list(cam.GetClippingRangeAttr().Get()),'world_matrix':matrix(prim).tolist()}
  for key in ['focal_length_mm','horizontal_aperture_mm','vertical_aperture_mm','clipping_range_m']:assert np.allclose(actual[key],profile[key],atol=2e-5),(name,key,actual[key],profile[key])
  measured=matrix(prim)
  if 'wrist' in name:
   anchor=prim.GetParent()
   while anchor and anchor.GetName()!=common['robot']['tcp_parent_link']:anchor=anchor.GetParent()
   assert anchor;measured=np.linalg.inv(matrix(anchor))@measured;actual['hand_to_camera']=measured.tolist()
  expected=np.eye(4);expected[:3,:3]=Rotation.from_quat(np.roll(profile['quat_wxyz'],-1)).as_matrix();expected[:3,3]=profile['pos']
  assert np.allclose(measured,expected,atol=2e-5),(name,measured,expected)
  cameras[name]=actual
 robots={}
 for side,asset in zip(['left','right'],c.env.robot_manager.robot_key):
  actual={'position':asset.data.root_pos_w[0].cpu().tolist(),'quaternion_wxyz':asset.data.root_quat_w[0].cpu().tolist(),'joint_names':list(asset.joint_names)}
  expected=common['robot']['arms'][side];assert np.allclose(actual['position'],expected['base_pos'],atol=1e-5);assert abs(np.dot(actual['quaternion_wxyz'],expected['base_quat_wxyz']))>1-1e-5
  robots[side]=actual
 used_files=set();unresolved=[];materials=set()
 for layer in stage.GetUsedLayers():
  if layer.realPath and Path(layer.realPath).is_file():used_files.add(str(Path(layer.realPath).resolve()))
 # Inspect actual bound materials; do not confuse unused material-library entries with scene requirements.
 for prim in stage.Traverse():
  if not prim.IsA(UsdGeom.Gprim):continue
  material,_=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
  if material:materials.add(str(material.GetPath()))
 for name in materials:
  # Shader children can remain after switching to a solid table. Inspect only
  # nodes reachable from the material's connected outputs, not orphan nodes.
  pending=[stage.GetPrimAtPath(name)];visited=set();connected=[]
  while pending:
   prim=pending.pop();path=str(prim.GetPath())
   if path in visited:continue
   visited.add(path);connected.append(prim)
   for attr in prim.GetAttributes():
    for target in attr.GetConnections():
     source=stage.GetPrimAtPath(target.GetPrimPath())
     if source:pending.append(source)
  for prim in connected:
   for attr in prim.GetAttributes():
    if attr.GetTypeName()!=Sdf.ValueTypeNames.Asset:continue
    value=attr.Get()
    if not value or not value.path:continue
    resolved=value.resolvedPath or value.path
    if Ar.IsPackageRelativePath(resolved):
     import zipfile,io
     outer,member=Ar.SplitPackageRelativePathOuter(resolved)
     with zipfile.ZipFile(outer) as archive:
      while Ar.IsPackageRelativePath(member):
       nested,member=Ar.SplitPackageRelativePathOuter(member)
       archive=zipfile.ZipFile(io.BytesIO(archive.read(nested)))
      archive.getinfo(member)
     used_files.add(str(Path(outer).resolve()))
    elif Path(resolved).is_file():used_files.add(str(Path(resolved).resolve()))
    elif '/' in value.path and not value.path.startswith(('omniverse:','http:','https:')):unresolved.append({'attribute':str(attr.GetPath()),'asset':value.path,'resolved':value.resolvedPath})
 records=[]
 for name in sorted(used_files):
  p=Path(name);h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
  records.append({'path':name,'bytes':p.stat().st_size,'sha256':h.hexdigest()})
 inherited=[v for v in unresolved if v['attribute'].startswith('/World/CameraStand/') and v['asset']=='/home/kaslensu/Desktop/textures/Image_0.png']
 unresolved=[v for v in unresolved if v not in inherited]
 report={'passed':not unresolved,'hardware_readback_passed':True,'cameras':cameras,'robots':robots,'physics_dt_s':c.env.dt,'active_layers_and_bound_material_assets':records,'bound_materials':sorted(materials),'unresolved_task_assets':unresolved,'inherited_common_hardware_unresolved_assets':inherited,'common_hardware_note':'The unmodified specified camera-stand USD contains an absent author-machine normal map; its original shader fallback is retained. This is not an absent NAS task asset.','scope':'Actual used USD layers and explicit assets in bound materials; runtime shader search paths are resolved by Isaac.'}
 assert not unresolved,unresolved
 assert abs(c.env.dt-.004)<1e-12
 (c.out/'hardware_dependency_readback.json').write_text(json.dumps(report,indent=2))
 return report
