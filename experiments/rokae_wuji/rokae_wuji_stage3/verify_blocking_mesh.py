#!/usr/bin/env python3
"""CPU source-mesh witness that the nominal hand route intersects each box.

This tests the official source surfaces, separately from conservative spheres
and from the physical imported collider/contact evidence.
"""
import argparse,json,sys
from pathlib import Path
import numpy as np
import trimesh
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent/'rokae_wuji_stage1/src'),str(ROOT.parent/'rokae_wuji_stage2/src')]
from rokae_wuji_stage1.contract import source_fk
from rokae_wuji_stage2.kinematics import PalmKinematics,pose_matrix

def main(path):
    path=path.resolve();records=[]
    for file in sorted(path.glob('*_obstacle_*_proof.json')):
        proof=json.loads(file.read_text());side=file.name.split('_')[0]
        report=json.loads((path/f'models/{side}/model_report.json').read_text())
        plan=np.load(path/proof['nominal_trajectory_file'])['execution_position']
        box=proof['actual_box_readback'];inv=np.linalg.inv(pose_matrix(box['pose_world']));half=np.array(box['dims'])/2
        hand={x['name']:x['angle_rad'] for x in report['fixed_hand_joints']}
        meshes=[]
        for g in report['geometry']:
            if 'palm' not in g['link'] and 'finger' not in g['link']:continue
            mesh=trimesh.load(g['mesh'],force='mesh',process=False)
            import xml.etree.ElementTree as ET
            t=PalmKinematics._local_transform(ET.Element('geom',g['source_geom_attributes']))
            v=np.array(mesh.vertices)*np.array(g['mesh_scale']);v=v@t[:3,:3].T+t[:3,3]
            meshes.append((g,v))
        best=None;best_supported=None
        for index in np.unique(np.linspace(0,len(plan)-1,65,dtype=int)):
            values={**hand,**dict(zip(report['curobo_joint_names'],plan[index]))}
            transforms=source_fk(side,values)
            for geom,verts in meshes:
                t=transforms[geom['link']];world=verts@t[:3,:3].T+t[:3,3]
                local=world@inv[:3,:3].T+inv[:3,3]
                inside=(half-np.abs(local)).min(1);j=int(inside.argmax())
                if best is None or inside[j]>best['interior_depth_to_box_surface_m']:
                    best={'interior_depth_to_box_surface_m':float(inside[j]),'nominal_index':int(index),
                          'source_link':geom['link'],'source_mesh':geom['mesh'],'source_vertex_index':j,
                          'mesh_surface_point_world_m':world[j].tolist(),'arm_q_rad':plan[index].tolist()}
                if not geom['link'].endswith('_link1') and (best_supported is None or inside[j]>best_supported['interior_depth_to_box_surface_m']):
                    best_supported={'interior_depth_to_box_surface_m':float(inside[j]),'nominal_index':int(index),
                          'source_link':geom['link'],'source_mesh':geom['mesh'],'source_vertex_index':j,
                          'mesh_surface_point_world_m':world[j].tolist(),'arm_q_rad':plan[index].tolist()}
        records.append({'proof':file.name,'passed':bool(best and best['interior_depth_to_box_surface_m']>.002),
                        'witness':best,'source_link_with_physx_collider_witness':best_supported,
                        'interpretation':'actual official source hand mesh surface inside box, not just a sphere-envelope overlap; not imported PhysX mesh distance'})
    result={'passed':len(records)==4 and all(r['passed'] for r in records),'records':records}
    (path/'blocking_source_mesh_witnesses.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result,indent=2));return 0 if result['passed'] else 1
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);raise SystemExit(main(p.parse_args().run))
