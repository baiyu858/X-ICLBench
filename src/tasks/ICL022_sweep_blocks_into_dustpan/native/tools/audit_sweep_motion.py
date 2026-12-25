"""Audit executed sweep and dustpan motions from the synchronized object timeline."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[2]
MOTION_PROTOCOL = 'screened_pan_placement_measured_bristle_final'
BRISTLE_BASE = np.array([[x,y,0.] for x in (.0535,.0705) for y in (-.042,.042)])
BRISTLE_FACE = np.array([.0705,0.,.008])
CUBE_HALF = .012


def pose_track(rows,name):
    states = [row['objects'][name] for row in rows]
    xyz = np.array([state['position'] for state in states])
    rotation = Rotation.from_quat(np.roll(
        np.array([state['quaternion_wxyz'] for state in states]),-1,axis=1)).as_matrix()
    return xyz,rotation


def audit(directory):
    result = json.loads((directory/'result.json').read_text())
    rows = [json.loads(line) for line in (directory/'object_state_30hz.jsonl').open()]
    steps = np.array([row['step'] for row in rows])
    brush_arm = result['technique']['source_roles']['brush_arm']
    pan_arm = result['technique']['source_roles']['pan_arm']
    brush,brush_r = pose_track(rows,'broom')
    pan,pan_r = pose_track(rows,'broom_shovel')
    brush_tip = brush+brush_r@BRISTLE_FACE
    bristle_bottom = (brush[:,None,2]+brush_r[:,2,:]@BRISTLE_BASE.T).min(axis=1)
    table_height = result['initial_state']['objects']['broom_shovel']['position'][2]
    brush_xy_step = np.r_[0.,np.linalg.norm(np.diff(brush_tip[:,:2],axis=0),axis=1)]
    arm_events = [event for event in result['events'] if event['arm']==brush_arm]
    groups = []
    segments = None
    for event,next_event in zip(arm_events,arm_events[1:]):
        phase = event['phase']
        start,end = event['step'],next_event['step']
        if phase=='approach_stroke':
            segments = []
            groups.append(segments)
        elif phase.startswith('contact:') and segments is not None and end>start:
            segments.append((start,end,phase.split(':',1)[1]))
        elif phase not in ('lower_brush','approach_stroke'):
            segments = None

    sweeps = []
    effective_sweep_steps = []
    for segments in groups:
        if not segments:
            continue
        chosen = []
        for start,end,name in segments:
            idx = np.flatnonzero((steps>=start)&(steps<end))
            if len(idx)<2:
                continue
            delta = brush_tip[idx[-1]]-brush_tip[idx[0]]
            if delta[2]>.016 and delta[2]>1.4*np.linalg.norm(delta[:2]):
                continue
            if np.linalg.norm(delta[:2])>.010:
                chosen.extend(idx)
        if len(chosen)<4:
            continue
        idx = np.unique(chosen)
        cube_name = segments[0][2]
        cube,cube_r = pose_track(rows,cube_name)
        local = np.einsum('nji,nj->ni',brush_r,cube-brush)
        in_lane = ((local[:,0]>.039)&(local[:,0]<.115)&(np.abs(local[:,1])<.064))
        top = cube[:,2]+CUBE_HALF*np.abs(cube_r[:,2,:]).sum(axis=1)
        above = bristle_bottom-top
        hover = int(np.count_nonzero(in_lane[idx]&(above[idx]>.003)))
        raised_lateral = int(np.count_nonzero(
            (bristle_bottom[idx]>table_height+.017)&(brush_xy_step[idx]>.0017)))
        travel = float(np.linalg.norm(cube[idx[-1],:2]-cube[idx[0],:2]))
        advance = float(np.linalg.norm(brush_tip[idx[-1],:2]-brush_tip[idx[0],:2]))
        sweeps.append(dict(cube=cube_name,at_s=round(float(rows[idx[0]]['timestamp']),2),
                           target_travel_m=round(travel,4),brush_travel_m=round(advance,4),
                           above_target_frames=hover,raised_lateral_frames=raised_lateral,
                           peak_bristle_height_m=round(float((bristle_bottom[idx]-table_height).max()),4),
                           dry_pass=bool(advance>.023 and travel<.006),
                           high_pass=bool((hover>=4 and travel<.017) or raised_lateral>=8
                                          or (raised_lateral>=4 and travel<.010))))
        if travel>=.006 and not sweeps[-1]['high_pass']:
            effective_sweep_steps.append(steps[idx[0]])

    pan_events = [e for e in result['events'] if e['arm']==pan_arm]
    starts = [index for index,e in enumerate(pan_events) if e['phase']=='reposition_pan']
    placements = [p['step'] for p in result.get('pan_follow',[])]
    extra = []
    for first,last in zip(starts,starts[1:]+[len(pan_events)]):
        start = pan_events[first]['step']
        end = pan_events[last]['step'] if last<len(pan_events) else result['steps']
        placement_events = [e for e in pan_events[first+1:last] if e['phase']=='place_near_block']
        if not placement_events:
            continue
        finish = placement_events[0]['step']
        committed = next((step for step in placements if start<=step<end),None)
        if committed is not None:
            next_move = next((e['step'] for e in pan_events[first+1:]
                              if e['step']>=committed and e['phase'] in
                              ('raise_pan_above_blocks','reposition_pan')),result['steps'])
            if any(committed<=step<next_move for step in effective_sweep_steps):
                continue
            finish = committed
        idx = np.flatnonzero((steps>=start)&(steps<=finish))
        if len(idx)<3:
            continue
        travel = float(np.max(np.linalg.norm(pan[idx,:2]-pan[idx[0],:2],axis=1)))
        turn = float(np.max(np.abs(np.unwrap(np.arctan2(pan_r[idx,1,0],pan_r[idx,0,0]))-
                                   np.arctan2(pan_r[idx[0],1,0],pan_r[idx[0],0,0]))))
        if travel>.028 or turn>.28:
            extra.append(dict(at_s=round(start*result['physics_dt_s'],2),
                              travel_m=round(travel,4),turn_deg=round(np.degrees(turn),1),
                              placement_step=committed,
                              reason='no sweep before moving again' if committed is not None
                              else 'placement did not complete'))
    dry = [s for s in sweeps if s['dry_pass'] or s['high_pass']]
    return dict(layout_id=result['layout_id'],seconds=result['steps']*result['physics_dt_s'],
                sweeps=sweeps,purposeless_pan_moves=extra,missed_sweeps=dry,
                clear_brush_moves=Counter(e['phase'] for e in arm_events)['clear_brush_for_pan'],
                requires_recollection=bool(dry or extra))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.resolve().relative_to(ROOT)
    output = []
    for evidence in sorted((ROOT/'datasets/clean').glob('episode_*/acceptance.json')):
        row = audit(evidence.parent)
        output.append(row)
        print(row['layout_id'],len(row['purposeless_pan_moves']),len(row['missed_sweeps']),flush=True)
    args.output.write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':
    main()
