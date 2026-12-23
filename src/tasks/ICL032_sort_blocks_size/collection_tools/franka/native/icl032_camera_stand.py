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
 # A short top mount reaches from the fixed post to above the optical center.
 y0=anchor[1];y1=head['pos'][1]
 boom=sim_utils.CuboidCfg(size=(.025,max(.025,abs(y1-y0)),.018),visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.045,.045,.045),roughness=.6))
 boom.func('/World/CameraStandTopMount',boom,translation=(head['pos'][0],(y0+y1)/2,top))
 # Clamp bridges the rear of the native base to the table edge.
 clamp=sim_utils.CuboidCfg(size=(.12,.18,.025),visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.045,.045,.045),roughness=.6))
 clamp.func('/World/CameraStandClamp',clamp,translation=(0.,-.60,.7775))
 return {'usd':cfg['usd'],'source':cfg['source'],'anchor_pos_m':anchor,'quat_wxyz':cfg['quat_wxyz'],'scale':list(scale),'extension':'native vertical rail adjusted to camera mount height; native horizontal sizes retained','top_mount_z_m':top,'collision':'visual-only, matching default RoboDojo GeometryObject collision=False'}
