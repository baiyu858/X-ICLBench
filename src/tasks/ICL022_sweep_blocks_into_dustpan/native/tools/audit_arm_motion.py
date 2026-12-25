"""Find measured winding and repeated parking without intervening pan work."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.spatial.transform import Rotation


ARM_COLUMNS = tuple(f'{side}_arm_joint_states_{i}' for side in ('left','right') for i in range(6))
WINDING_RAD = np.deg2rad(225)
EXCESS_RAD = np.deg2rad(175)


def winding(path):
    path = np.asarray(path)
    if len(path)<2:
        return None
    travel = np.abs(np.diff(path,axis=0)).sum(axis=0)
    direct = np.abs(path[-1]-path[0])
    bad = (travel>WINDING_RAD) | ((travel-direct)>EXCESS_RAD)
    if not bad.any():
        return None
    return [{ 'joint':int(i),'travel_deg':round(float(np.degrees(travel[i])),1),
              'endpoint_change_deg':round(float(np.degrees(direct[i])),1)}
            for i in np.flatnonzero(bad)]


def review(result, time, joints, steps=None):
    dt=result['physics_dt_s']
    step=np.rint(time/dt).astype(int) if steps is None else steps
    flags=[]
    brush=result.get('technique',{}).get('source_roles',{}).get('brush_arm')
    events=result['events']
    for arm in range(2):
        track=joints[:,arm,:6]
        motion=[entry for entry in events if entry['arm']==arm]
        for entry,end in zip(motion,motion[1:]+[{'step':int(step[-1])+1}]):
            start,stop=np.searchsorted(step,[entry['step'],end['step']])
            window=track[max(start-1,0):min(stop+1,len(track))]
            joints_flag=winding(window)
            if joints_flag:
                flags.append(dict(kind='joint_winding',arm=arm,phase=entry['phase'],
                                  at_s=round(entry['step']*dt,2),joints=joints_flag))
            next_phase = end.get('phase')
            if (arm!=brush or entry['phase']!='clear_brush_for_pan' or end['step']<=entry['step']
                    or next_phase not in ('approach_stroke','clear_brush_for_pan')):
                continue
            other_moves=any(event['arm']!=arm and entry['step']<=event['step']<end['step']
                for event in events)
            if not other_moves and len(window)>1 and np.max(np.ptp(window,axis=0))>np.deg2rad(25):
                kind = ('park_then_approach_without_pan_move' if next_phase=='approach_stroke'
                        else 'repeated_clearance_without_pan_move')
                flags.append(dict(kind=kind,arm=arm,at_s=round(entry['step']*dt,2)))
    return flags


def review_capture(directory):
    result=json.loads((directory/'result.json').read_text())
    table=pq.read_table(directory/'joint.parquet',columns=['timestamp',*ARM_COLUMNS])
    time=table['timestamp'].to_numpy()
    columns=np.column_stack([table[name].to_numpy() for name in ARM_COLUMNS])
    return review(result,time,columns.reshape(-1,2,6))


def recorded_clearance_joints(directory,result,arm):
    joint_file = directory/'joint.parquet'
    if not joint_file.is_file():
        return ()
    events = result['events']
    successors = [end for event,end in zip(events,events[1:])
                  if event['arm']==arm and event['phase']=='clear_brush_for_pan'
                  and end['arm']!=arm and end['step']>event['step']
                  and end['phase'] in ('grasp_pan','raise_pan_above_blocks','reposition_pan','place_near_block')]
    if not successors:
        return ()
    columns = ARM_COLUMNS[arm*6:(arm+1)*6]
    table = pq.read_table(joint_file,columns=['timestamp',*columns])
    time = table['timestamp'].to_numpy()
    track = np.column_stack([table[name].to_numpy() for name in columns])
    rows = np.searchsorted(time,[end['step']*result['physics_dt_s'] for end in successors])-1
    return tuple(track[index] for index in rows if index>=0)


def tcp_detour(points,rotation=None):
    if len(points)<3:
        return None
    distance = np.linalg.norm(np.diff(points,axis=0),axis=1).sum()
    direct = np.linalg.norm(points[-1]-points[0])
    degrees = direct_degrees = 0.
    if rotation is not None:
        degrees = np.degrees((rotation[1:]*rotation[:-1].inv()).magnitude().sum())
        direct_degrees = np.degrees((rotation[-1]*rotation[0].inv()).magnitude())
    if (degrees>240 and degrees-direct_degrees>150) or (distance>.9 and distance>3.2*direct):
        return dict(distance_m=round(float(distance),3),endpoint_distance_m=round(float(direct),3),
                    rotation_deg=round(float(degrees),1),endpoint_rotation_deg=round(float(direct_degrees),1))
    return None


def review_tcp_track(result,time,positions,quaternions=None):
    flags = []
    for arm in range(2):
        events = [event for event in result['events'] if event['arm']==arm]
        final = {'step':result['steps']+1}
        for event,end in zip(events,events[1:]+[final]):
            start,stop = np.searchsorted(time,np.array([event['step'],end['step']])*result['physics_dt_s'])
            if stop-start<3:
                continue
            rotation = (Rotation.from_quat(quaternions[start:stop,arm])
                        if quaternions is not None else None)
            evidence = tcp_detour(positions[start:stop,arm],rotation)
            if evidence:
                flags.append(dict(kind='long_tcp_detour',arm=arm,phase=event['phase'],
                                  at_s=round(float(time[start]),2),**evidence))
    return flags


def review_tcp(directory):
    result = json.loads((directory/'result.json').read_text())
    prefixes = [f'{side}_arm_joint_state_ee_pose_absolute_' for side in ('left','right')]
    names = [f'{prefix}{index}' for prefix in prefixes for index in range(7)]
    table = pq.read_table(directory/'ee_pose.parquet',columns=['timestamp',*names])
    track = np.column_stack([table[name].to_numpy() for name in names]).reshape(-1,2,7)
    return review_tcp_track(result,table['timestamp'].to_numpy(),track[:,:,:3],track[:,:,[4,5,6,3]])


def review_physics(directory):
    result=json.loads((directory/'result.json').read_text())
    with (directory/'control_250hz.jsonl').open() as stream:
        rows=[json.loads(line) for line in stream]
    steps=np.array([row['step'] for row in rows])
    joints=np.asarray([row['joints'] for row in rows])
    flags = review(result,steps*result['physics_dt_s'],joints,steps)
    trace = directory/'object_state_30hz.jsonl'
    if trace.is_file():
        with trace.open() as stream:
            states = [json.loads(line) for line in stream]
        if states and 'wrists' in states[0]:
            rotations = (np.asarray([row['wrist_quaternions_xyzw'] for row in states])
                         if 'wrist_quaternions_xyzw' in states[0] else None)
            flags.extend(review_tcp_track(result,np.asarray([row['timestamp'] for row in states]),
                np.asarray([row['wrists'] for row in states]),rotations))
    return flags


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--tcp',action='store_true')
    args=parser.parse_args()
    paths=sorted(args.root.glob('episode_[0-9][0-9][0-9]'))
    def inspect(path):
        try:
            flags=review_capture(path)
            if args.tcp:
                flags.extend(review_tcp(path))
            return dict(episode=path.name,flags=flags)
        except (OSError,ValueError,KeyError) as exc:
            return dict(episode=path.name,error=str(exc))
    with ThreadPoolExecutor(args.workers) as pool:
        rows=list(pool.map(inspect,paths))
    args.output.write_text(json.dumps(rows,indent=2)+'\n')
    print(len(rows),'episodes,',sum(bool(row.get('flags')) for row in rows),'flagged',
          sum('error' in row for row in rows),'errors',flush=True)


if __name__=='__main__':
    main()
