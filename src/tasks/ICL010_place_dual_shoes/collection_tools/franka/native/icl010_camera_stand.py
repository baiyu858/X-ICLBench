"""RoboDojo camera stand asset, height fit and uncropped camera preview."""
import json
from pathlib import Path
import numpy as np

def spawn_camera_stand(stage,sim_utils,cfg,head):
 if cfg.get('mounting_style')=='level_table_native_flat_base':
  from franka_config.level_table_stand import spawn_level_stand
  return spawn_level_stand(stage,sim_utils,cfg,head,cfg['support_surface_z_m'])

 from pxr import UsdGeom,Gf
 anchor=cfg['anchor_pos_m'];top=head['pos'][2]+cfg['top_clearance_above_optical_center_m'];height=top-anchor[2]
 # Native local -Y becomes world +Z under the default RoboDojo -90 degree X rotation.
 scale=(1.,height/cfg['native_height_m'],1.)
 sp=sim_utils.UsdFileCfg(usd_path=cfg['usd'],scale=scale)
 sp.func('/World/CameraStand',sp,translation=tuple(anchor),orientation=tuple(cfg['quat_wxyz']))
 # Clamp bridges the rear of the native base to the table edge.
 clamp=sim_utils.CuboidCfg(size=(.12,.18,.025),visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.045,.045,.045),roughness=.6))
 clamp.func('/World/CameraStandClamp',clamp,translation=(0.,-.60,.7775))
 return {'usd':cfg['usd'],'source':cfg['source'],'anchor_pos_m':anchor,'quat_wxyz':cfg['quat_wxyz'],'scale':list(scale),'extension':'native vertical rail adjusted to camera height; no added top mount','rail_top_z_m':top,'collision':'visual-only, matching default RoboDojo GeometryObject collision=False'}

def preview_candidates(stage,sim,rep,captures,read_rgb,scene,common,out,arms=None,shoes=None):
 from pxr import UsdGeom,Gf
 import imageio.v2 as imageio
 from franka_config import look_at_quaternion
 annot=rep.AnnotatorRegistry.get_annotator('instance_id_segmentation');annot.attach(captures['cam_head']['product'])
 front_annots={}
 for name in ('cam_left_front','cam_right_front'):
  a=rep.AnnotatorRegistry.get_annotator('instance_id_segmentation');a.attach(captures[name]['product']);front_annots[name]=a
 sensor=UsdGeom.Camera(stage.GetPrimAtPath('/World/cam_head'));ops=UsdGeom.Xformable(sensor).GetOrderedXformOps();translate=next(o for o in ops if o.GetOpType()==UsdGeom.XformOp.TypeTranslate);orient=next(o for o in ops if o.GetOpType()==UsdGeom.XformOp.TypeOrient)
 results=[]
 for candidate in scene['camera_preview_candidates']:
  if arms and candidate.get('arm_joint_radians'):
   import torch
   for side,ar in arms.items():
    q=ar.data.default_joint_pos.clone()
    ai=[ar.joint_names.index(n) for n in common['robot']['arm_joint_names']]
    q[0,ai]=torch.as_tensor(candidate['arm_joint_radians'][side],device=q.device,dtype=q.dtype)
    ar.write_joint_state_to_sim(q,torch.zeros_like(q));ar.set_joint_position_target(q);ar.write_data_to_sim()
   for _ in range(30):
    for ar in arms.values():ar.write_data_to_sim()
    sim.step(render=False)
    for ar in arms.values():ar.update(common['physics']['dt_s'])
  translate.Set(Gf.Vec3d(*candidate['pos']));q=look_at_quaternion(candidate['pos'],candidate['look_at'],[0,0,1]);orient.Set(Gf.Quatf(q[0],Gf.Vec3f(*q[1:])));sensor.GetFocalLengthAttr().Set(candidate['focal_length_mm'])
  for _ in range(5):sim.render()
  readback={}
  if arms:
   for side,ar in arms.items():
    ai=[ar.joint_names.index(n) for n in common['robot']['arm_joint_names']]
    measured=ar.data.joint_pos[0,ai].detach().cpu().numpy()
    expected=np.asarray(candidate['arm_joint_radians'][side])
    elbow_i=ar.body_names.index('panda_link4')
    readback[side]={'max_joint_error_rad':float(np.max(np.abs(measured-expected))),'measured_joint_radians':measured.tolist(),'elbow_world_m':ar.data.body_link_pos_w[0,elbow_i].detach().cpu().numpy().tolist()}
    if readback[side]['max_joint_error_rad']>.01:raise RuntimeError('Preview joint readback mismatch: '+side+str(readback[side]))
  name=candidate['name'];imageio.imwrite(out/(name+'.png'),read_rgb('cam_head'))
  for captured_name in captures:imageio.imwrite(out/(name+'_'+captured_name+'.png'),read_rgb(captured_name))
  data=annot.get_data();ids=np.asarray(data['data']);info=data.get('info',{});labels=info.get('idToLabels',{})
  np.save(out/(name+'_instance_ids.npy'),ids);(out/(name+'_instance_labels.json')).write_text(json.dumps(info,indent=2,default=str))
  masks={}
  for key,label in labels.items():
   value=str(label);group='robot_left' if '/World/Robot_left' in value else 'robot_right' if '/World/Robot_right' in value else 'table' if '/World/Table' in value else 'box' if '/World/ShoeBox' in value else 'stand' if '/World/CameraStand' in value else 'room' if '/World/Room' in value else 'ground' if '/World/Ground' in value else 'other'
   masks[group]=masks.get(group,0)+int(np.count_nonzero(ids==int(key)))
  fractions={k:v/ids.size for k,v in masks.items()}
  fractions['robot']=fractions.get('robot_left',0.)+fractions.get('robot_right',0.)
  for front_name in ('cam_left_front','cam_right_front'):imageio.imwrite(out/(name+'_'+front_name+'.png'),read_rgb(front_name))
  result={**candidate,'pixel_fractions':fractions,'pose_readback':readback};results.append(result);print('[CAMERA PREVIEW] '+json.dumps(result),flush=True)
 if scene.get('front_preview_fit'):
  from icl010_front_fit import render_front_candidates
  render_front_candidates(stage,sim,rep,captures,read_rgb,scene,common,out,arms,shoes)
 for name in ('cam_left_front','cam_right_front'):imageio.imwrite(out/(name+'.png'),read_rgb(name))
 if shoes and scene.get('preview_box_fit'):
  # Static geometry/fit reference only: this is not a pick/place episode.
  import transforms3d as t3d
  import torch
  cpu=lambda v:v.detach().cpu().numpy() if hasattr(v,'detach') else np.asarray(v)
  for side,body in shoes.items():
   spec=scene['objects'][side];q=t3d.quaternions.axangle2quat([0,0,1],np.deg2rad(spec['target_yaw_deg']))
   body.set_world_pose(position=torch.as_tensor(spec['target_position'],device=sim.device,dtype=torch.float32),orientation=torch.as_tensor(q,device=sim.device,dtype=torch.float32))
   body.set_linear_velocity(torch.zeros(3,device=sim.device));body.set_angular_velocity(torch.zeros(3,device=sim.device))
  for _ in range(120):
   for ar in arms.values():ar.write_data_to_sim()
   sim.step(render=False)
   for ar in arms.values():ar.update(common['physics']['dt_s'])
  for _ in range(5):sim.render()
  imageio.imwrite(out/'box_fit_reference.png',read_rgb('cam_head'))
  for n in ('cam_left_front','cam_right_front'):imageio.imwrite(out/('box_fit_reference_'+n+'.png'),read_rgb(n))
  actual={}
  for side,body in shoes.items():
   pos,quat=body.get_world_pose();R=t3d.quaternions.quat2mat(cpu(quat));actual[side]={'position':cpu(pos).tolist(),'rotation':R.tolist()}
  from icl010_shoebox import containment
  top=scene['table']['center'][2]+scene['table']['size'][2]/2
  fit=containment(actual,scene['shoebox'],top,{side:[.04,.04] for side in shoes})
  fit.update(reference_type='static shoe-box dimension reference; objects placed directly for fit inspection, not a grasp execution',actual_poses=actual)
  (out/'box_fit_validation.json').write_text(json.dumps(fit,indent=2))
  if not fit['success']:raise RuntimeError('Compact box static whole-shoe containment failed')
 front_bounds={}
 for name,a in front_annots.items():
  data=a.get_data();ids=np.asarray(data['data']);labels=data['info']['idToLabels'];front_bounds[name]={}
  for side in ('left','right'):
   mask=np.zeros(ids.shape,dtype=bool)
   for key,value in labels.items():
    if '/World/Robot_'+side+'/' in str(value):mask|=(ids==int(key))
   yy,xx=np.where(mask)
   if not len(xx):raise RuntimeError('Missing robot in front view: '+name+side)
   bounds=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())]
   front_bounds[name][side]={'pixel_bounds_xyxy':bounds,'minimum_border_margin_px':min(bounds[0],bounds[1],639-bounds[2],479-bounds[3])}
 (out/'front_border_validation.json').write_text(json.dumps(front_bounds,indent=2))
 (out/'camera_preview_measurements.json').write_text(json.dumps(results,indent=2))
 return results
