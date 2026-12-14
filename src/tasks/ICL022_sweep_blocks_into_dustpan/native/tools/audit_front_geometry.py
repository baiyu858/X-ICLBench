"""Review bristle contact direction against the measured RGB-D capture poses."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[2]
CUBES = ('cube_red','cube_yellow','cube_teal')


def rotation(record):
    return Rotation.from_quat(np.roll(record['quaternion_wxyz'],-1)).as_matrix()


def measure(directory):
    report = json.loads((directory/'result.json').read_text())
    brush_arm = report['technique']['source_roles']['brush_arm']
    arm_events = [event for event in report['events'] if event['arm']==brush_arm]
    contact_ranges = [(a['step'],b['step']) for a,b in zip(arm_events,arm_events[1:])
                      if a['phase'].startswith('contact:')]
    previous = {}
    frontal = dict.fromkeys(CUBES,0)
    lateral = dict.fromkeys(CUBES,0)
    with (directory/'object_state_30hz.jsonl').open() as stream:
        for line in stream:
            frame = json.loads(line)
            objects = frame['objects']
            brush = np.array(objects['broom']['position'])
            orient = rotation(objects['broom'])
            sweeping = any(a<frame['step']<=b for a,b in contact_ranges)
            for name in CUBES:
                position = np.array(objects[name]['position'])
                if sweeping and name in previous:
                    cube = orient.T@(position-brush)
                    motion = orient.T@(position-previous[name])
                    distance = np.linalg.norm(motion)
                    extent = .012*np.abs(orient.T@rotation(objects[name])).sum(axis=1)
                    if distance>.00025 and cube[2]+extent[2]>-.004 and cube[2]-extent[2]<.025:
                        if (cube[0]>.067 and cube[0]-extent[0]<.078 and abs(cube[1])<.036
                                and motion[0]>.50*distance):
                            frontal[name] += 1
                        elif (.045<cube[0]<.070 and .042<abs(cube[1])<.062
                              and abs(motion[1])>.78*distance):
                            lateral[name] += 1
                previous[name] = position
    return dict(front_movement_frames=frontal,side_movement_frames=lateral)


def main():
    data = {}
    for path in sorted((ROOT/'datasets/clean').glob('episode_*/acceptance.json')):
        data[path.parent.name] = measure(path.parent)
        print(path.parent.name,data[path.parent.name],flush=True)
    report = ROOT/'reports/action_review/side_sweep_archive/retained_geometry_review.json'
    report.write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':
    main()
