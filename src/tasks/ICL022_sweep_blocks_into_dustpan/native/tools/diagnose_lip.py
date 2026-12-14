"""Isolated PhysX contact fixture, without a robot demonstration or dataset output."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from build_scene import REPO, ROOT, TABLE_Z, local_assets
from shared_runtime.gpu_identity import resolve_gpu_selection
from shared_runtime.official_scene import create_official_scene, launch_official_app


def test(env, target):
    from pxr import PhysicsSchemaTools
    from omni.physx import get_physx_simulation_interface
    from shared_runtime.native_x5 import numpy_value
    objs = {o.instance_config['label']: o for o in
            env.scene_manager.get_objects(env_ids=[0],object_type='rigid').values()}
    pan, cube = objs['broom_shovel'], objs['cube_red']
    positions = []
    audit = {}

    def contact(headers, data):
        for header in headers:
            to_path = PhysicsSchemaTools.intToSdfPath
            actors = set(str(to_path(idx)) for idx in (header.actor0,header.actor1))
            if actors != {pan.prim_path,cube.prim_path} or not header.num_contact_data:
                continue
            key = '|'.join(sorted(str(to_path(i)).rsplit('/',1)[-1]
                                  for i in (header.collider0,header.collider1)))
            audit[key] = audit.get(key,0) + header.num_contact_data

    sub = get_physx_simulation_interface().subscribe_contact_report_events(contact)
    for _ in range(120):
        env.sim_step(render=False)
    for step in range(210):
        if step < 155:
            velocity = cube.get_linear_velocity().clone()
            velocity[0] = -.18
            cube.set_linear_velocity(velocity)
        env.sim_step(render=False)
        p = numpy_value(cube.get_world_pose()[0])
        holder = numpy_value(pan.get_world_pose()[0])
        positions.append(dict(step=step, cube=p.tolist(), pan=holder.tolist(),
                              relative=(p-holder).tolist()))
    sub = None
    target.write_text(json.dumps(dict(positions=positions,contacts=audit),indent=2)+'\n')
    print('final',positions[-1],'contacts',audit,flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu',type=int,required=True)
    parser.add_argument('--profile',choices=('baseline','beveled'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    layout=json.loads((ROOT/'layouts/official/045.json').read_text())
    xy={'broom_shovel':(-.07,-.12),'cube_red':(.063,-.12),'cube_yellow':(.33,.17),
        'cube_teal':(.29,.12),'broom':(-.36,-.13)}
    for kind in layout['Rigid'].values():
        for obj in kind:
            x,y=xy[obj['label']]
            obj.update(default_pos=[x,y,TABLE_Z+(.0127 if obj['label'].startswith('cube') else .0006)],
                       default_ori=[1,0,0,0],qpos=[1,0,0,0],xlim=[x,x],ylim=[y,y])
    selection=resolve_gpu_selection(a.gpu,graphics_order='kit_pci')
    app=launch_official_app(REPO,a.gpu,gpu_selection=selection,isolate_cuda=True,
                            extra_kit_args='--/app/settings/persistent=false --/app/extensions/registryEnabled=false')
    with local_assets(a.profile):
        env,_,_=create_official_scene(REPO,'sweep_blocks',selection['cuda_gpu'],22045,app,layout)
    from pxr import PhysxSchema
    for obj in env.scene_manager.get_objects(env_ids=[0],object_type='rigid').values():
        if obj.instance_config['label'] == 'cube_red':
            PhysxSchema.PhysxContactReportAPI.Apply(env.scene_manager.stage.GetPrimAtPath(
                obj.prim_path)).CreateThresholdAttr(.001)
    try:
        test(env,a.output)
    finally:
        env.close()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__=='__main__':
    main()
