"""Open shoebox collision geometry and independent containment checks."""
import numpy as np
from itertools import product
import transforms3d as t3d

def geometry(cfg,table_top):
 x,y=cfg['center_xy_m'];lx,ly=cfg['inner_size_xy_m'];t=cfg['wall_thickness_m'];h=cfg['wall_height_m'];f=cfg['floor_thickness_m']
 return [dict(name='floor',center_m=[x,y,table_top+f/2],dims_m=[lx+2*t,ly+2*t,f]),
 *[dict(name=name,center_m=[x+dx,y+dy,table_top+f+h/2],dims_m=dims) for name,dx,dy,dims in [
 ('left_wall',-(lx+t)/2,0,[t,ly+2*t,h]),('right_wall',(lx+t)/2,0,[t,ly+2*t,h]),
 ('front_wall',0,-(ly+t)/2,[lx,t,h]),('back_wall',0,(ly+t)/2,[lx,t,h])]]]

def spawn(stage,sim_utils,cfg,table_top):
 parts=geometry(cfg,table_top)
 for part in parts:
  rgb=cfg['inner_rgb'] if part['name']=='floor' else cfg['outer_rgb']
  spawn=sim_utils.CuboidCfg(size=tuple(part['dims_m']),collision_props=sim_utils.CollisionPropertiesCfg(),visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=tuple(rgb),roughness=.85))
  spawn.func('/World/ShoeBox/'+part['name'],spawn,translation=tuple(part['center_m']))
 return {'geometry':parts,'support_z_m':table_top+cfg['floor_thickness_m'],'static':True,'open_top':True,'original_robotwin_mesh':False}

def planner_obstacles(cfg,table_top):
 return [dict(name='shoebox_'+b['name'],planner_box=b) for b in geometry(cfg,table_top)]

def containment(actual,cfg,table_top,fingers):
 center=np.array(cfg['center_xy_m']);half=np.array(cfg['inner_size_xy_m'])/2;floor=table_top+cfg['floor_thickness_m'];objects={}
 corners=np.array(list(product([-.13,.13],[-.050537,.050537],[0.,.133633])))
 for side,p in actual.items():
  points=corners@np.array(p['rotation']).T+np.array(p['position'])
  margin=half-np.max(np.abs(points[:,:2]-center),axis=0)
  supported=abs(float(points[:,2].min())-floor)<.012
  open_=min(fingers[side])>.035
  objects[side]={'inner_wall_clearance_xy_m':margin.tolist(),'bottom_z_m':float(points[:,2].min()),'floor_z_m':floor,'contained_xy':bool(np.all(margin>=.003)),'supported':supported,'gripper_open':open_}
  objects[side]['success']=objects[side]['contained_xy'] and supported and open_
 return {'success':all(v['success'] for v in objects.values()),'objects':objects}
