"""Measured-world boxes, official full FK for the held opposite robot."""
import itertools
import json
import numpy as np
from .common import ROOT
from rokae_wuji_stage1.contract import source_fk
from rokae_wuji_stage2.kinematics import pose_matrix,matrix_pose,PalmKinematics

def other_robot_boxes(side,physical_names,actual_q,measured_base):
    report=json.loads((ROOT/f'models/{side}/model_report.json').read_text())
    transforms=source_fk(side,dict(zip(physical_names,actual_q)))
    nominal=PalmKinematics(report['source_mjcf'],side).default_base_pose
    correction=pose_matrix(measured_base)@np.linalg.inv(pose_matrix(nominal))
    bounds={}
    for g in report['geometry']:
        lo,hi=np.array(g['aabb_min']),np.array(g['aabb_max']);name=g['link']
        if name in bounds:lo,hi=np.minimum(lo,bounds[name][0]),np.maximum(hi,bounds[name][1])
        bounds[name]=(lo,hi)
    boxes=[]
    for name,(lo,hi) in bounds.items():
        t=correction@transforms[name];t[:3,3]+=t[:3,:3]@((lo+hi)/2)
        boxes.append({'name':'other_'+name,'pose_world':matrix_pose(t).tolist(),'dims':(hi-lo+.006).tolist(),
                      'source':'actual opposite-arm joints + measured root + official source mesh local AABBs; 3mm pad',
                      'held_side':side,'link':name})
    return boxes

def world(side,states,bases,physical_names,obstacle):
    other='right' if side=='left' else 'left'
    return [{'name':'ground','pose_world':[0.,0.,-.01,1.,0.,0.,0.],'dims':[20.,20.,.02],'source':'actual fixed ground spawn'}]+\
           other_robot_boxes(other,physical_names[other],states[other],bases[other])+[obstacle]
