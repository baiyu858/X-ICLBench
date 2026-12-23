"""Fit paired front views at the exact ICL053 positions to initialized native bounds."""
import json
from itertools import product
import numpy as np
import transforms3d as t3d

def render_front_candidates(stage,sim,rep,captures,read_rgb,scene,common,out,arms,shoes):
 from pxr import UsdGeom,Gf
 from scipy.optimize import differential_evolution
 import imageio.v2 as imageio
 from franka_config import look_at_quaternion
 cpu=lambda x:x.detach().cpu().numpy() if hasattr(x,'detach') else np.asarray(x)
 cache=UsdGeom.BBoxCache(0,[UsdGeom.Tokens.default_,UsdGeom.Tokens.render]);points=[];bounds=[]
 corners=lambda lo,hi:np.array(list(product(*zip(lo,hi))),dtype=float)
 for side,ar in arms.items():
  for i,link in enumerate(ar.body_names):
   prim=stage.GetPrimAtPath('/World/Robot_'+side+'/'+link)
   if not prim.IsValid():raise RuntimeError('Missing body for front framing: '+side+'/'+link)
   b=cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
   if b.IsEmpty():continue
   lo=np.array(b.GetMin());hi=np.array(b.GetMax())
   if not np.all(np.isfinite(np.r_[lo,hi])) or np.max(hi-lo)>2:raise RuntimeError('Invalid body geometry bound '+link)
   R=t3d.quaternions.quat2mat(cpu(ar.data.body_link_quat_w[0,i]));p=cpu(ar.data.body_link_pos_w[0,i]);world=corners(lo,hi)@R.T+p;points.extend(world)
   bounds.append({'side':side,'link':link,'local_min':lo.tolist(),'local_max':hi.tolist(),'world_min':world.min(0).tolist(),'world_max':world.max(0).tolist()})
 table=scene['table'];tc=np.array(table['center']);th=np.array(table['size'])/2
 points.extend(corners(tc-th,tc+th))
 from icl010_shoebox import geometry
 top=scene['table']['center'][2]+scene['table']['size'][2]/2
 for b in geometry(scene['shoebox'],top):
  center=np.array(b['center_m']);half=np.array(b['dims_m'])/2;points.extend(corners(center-half,center+half))
 for body in shoes.values():
  p,q=body.get_world_pose();R=t3d.quaternions.quat2mat(cpu(q));points.extend(corners([-.13,-.050537,0],[.13,.050537,.133633])@R.T+cpu(p))
 pts=np.array(points);settings=scene['front_preview_fit'];positions=settings['positions'];opt=common['cameras']['front']['cam_left_front'];w,h=opt['resolution'];ha=opt['horizontal_aperture_mm'];va=opt['vertical_aperture_mm']
 annots={}
 for name in positions:
  a=rep.AnnotatorRegistry.get_annotator('instance_id_segmentation');a.attach(captures[name]['product']);annots[name]=a
 def unit_projections(yz):
  target=[0.,float(yz[0]),float(yz[1])];result={}
  for name,pos in positions.items():
   R=t3d.quaternions.quat2mat(look_at_quaternion(pos,target,[0,0,1]));v=(pts-pos)@R;z=-v[:,2]
   if np.min(z)<.05:return None
   result[name]=np.column_stack([w/ha*v[:,0]/z,-h/va*v[:,1]/z])
  return result
 records=[]
 for margin in settings['margins_fraction']:
  def lens(yz):
   proj=unit_projections(yz)
   if proj is None:return 0.
   maxx=max(float(np.abs(v[:,0]).max()) for v in proj.values());maxy=max(float(np.abs(v[:,1]).max()) for v in proj.values())
   return min(26.,(w/2-w*margin)/maxx,(h/2-h*margin)/maxy)
  fit=differential_evolution(lambda yz:-lens(yz),[(-1.2,1.),(.3,1.45)],seed=0,popsize=12,maxiter=80,tol=1e-7,polish=True)
  target=[0.,float(fit.x[0]),float(fit.x[1])];focal=float(lens(fit.x))*.998;tag=f'frontfit_margin{round(margin*100):02d}';record={'name':tag,'margin_fraction':margin,'target_xyz_m':target,'focal_length_mm':focal,'positions':positions,'geometry_point_count':len(pts),'cameras':{}}
  for name,pos in positions.items():
   camera=UsdGeom.Camera(stage.GetPrimAtPath('/World/'+name));ops=UsdGeom.Xformable(camera).GetOrderedXformOps();next(x for x in ops if x.GetOpType()==UsdGeom.XformOp.TypeTranslate).Set(Gf.Vec3d(*pos));q=look_at_quaternion(pos,target,[0,0,1]);next(x for x in ops if x.GetOpType()==UsdGeom.XformOp.TypeOrient).Set(Gf.Quatf(q[0],Gf.Vec3f(*q[1:])));camera.GetFocalLengthAttr().Set(focal)
  for _ in range(6):sim.render()
  for name in positions:
   imageio.imwrite(out/(tag+'_'+name+'.png'),read_rgb(name));data=annots[name].get_data();ids=np.asarray(data['data']);labels=data['info']['idToLabels'];metrics={}
   for side in ('left','right'):
    mask=np.zeros(ids.shape,dtype=bool)
    for key,value in labels.items():
     if '/World/Robot_'+side+'/' in str(value):mask|=(ids==int(key))
    yy,xx=np.where(mask)
    if not len(xx):raise RuntimeError(name+' missing visible '+side+' robot')
    b=[int(xx.min()),int(yy.min()),int(xx.max()),int(yy.max())];metrics[side]={'pixel_bounds_xyxy':b,'visible_fraction':float(mask.mean()),'touches_image_border':b[0]<3 or b[1]<3 or b[2]>=w-3 or b[3]>=h-3}
   if any(v['touches_image_border'] for v in metrics.values()):raise RuntimeError('Front candidate crops a robot: '+name+str(metrics))
   record['cameras'][name]=metrics
  records.append(record);print('[FRONT FIT] '+json.dumps(record),flush=True)
 (out/'front_fit_candidates.json').write_text(json.dumps(records,indent=2));(out/'front_fit_robot_bounds.json').write_text(json.dumps(bounds,indent=2))
 return records
