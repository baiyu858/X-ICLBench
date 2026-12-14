"""Fail-closed, simulator-independent final classification contract."""
import numpy as np
from scipy.spatial.transform import Rotation
from geometry import world_vertices

VERSION='icl030_bins_v2_mesh_support'
TARGETS={**{f'cat0_{i}':'basket0' for i in range(3)},**{f'cat1_{i}':'basket1' for i in range(2)},**{f'cat2_{i}':'basket2' for i in range(2)}}

def box_corners(position, quaternion, extents):
    signs=np.array([[x,y,z] for x in (-1,1) for y in (-1,1) for z in (-1,1)])
    return signs*np.asarray(extents)/2 @ Rotation.from_quat(np.roll(quaternion,-1)).as_matrix().T+position

def evaluate(samples,manifest,*,hold_s=2.,fps=30,target_labels=None):
    required_targets=set(TARGETS) if target_labels is None else set(target_labels)
    if not required_targets or not required_targets.issubset(TARGETS):raise ValueError('Invalid classification target subset')
    failures=[];metrics={};required=int(round(hold_s*fps));window=list(samples)[-required:]
    if len(window)!=required:failures.append('insufficient_stability_window')
    if not window:return {'success':False,'failure_reasons':failures+['no_samples'],'version':VERSION}
    if window[-1]['timestamp']-window[0]['timestamp']<(required-1)/fps-.003:failures.append('insufficient_elapsed_time')
    models={o['label']:o for o in manifest['objects']}
    for flag in ('grippers_open','robot_back_to_origin','grippers_retreated'):
        if not all(f.get(flag) is True for f in window):failures.append(flag+'_not_verified')
    expected=set(TARGETS)|{'basket0','basket1','basket2'}|set(manifest['environment']['distractors'])
    for f in window:
        if set(f.get('objects',{}))!=expected:
            return {'success':False,'failure_reasons':failures+['inventory_mismatch'],'version':VERSION}
    for name in sorted(expected):
        states=[f['objects'][name] for f in window]
        try:
            ps=np.array([s['position_m'] for s in states],float)
            vs=np.array([s['linear_velocity_mps'] for s in states],float)
            ws=np.array([s['angular_velocity_radps'] for s in states],float)
            if any(a.shape!=(len(window),3) or not np.isfinite(a).all() for a in (ps,vs,ws)):raise ValueError('invalid vectors')
            drift=float(np.linalg.norm(np.ptp(ps,axis=0)))
            metrics[name]={'drift_m':drift,'max_speed_mps':float(np.linalg.norm(vs,axis=1).max()),'max_angular_speed_radps':float(np.linalg.norm(ws,axis=1).max())}
            if drift>.003 or metrics[name]['max_speed_mps']>.015 or metrics[name]['max_angular_speed_radps']>.2:failures.append('not_stable:'+name)
            if name.startswith('basket'):
                if np.linalg.norm(ps[-1]-models[name]['position_m'])>.01:failures.append('container_moved:'+name)
            if name in required_targets:
                for f,s in zip(window,states):
                    b=f['objects'][TARGETS[name]];bp=np.asarray(b['position_m']);br=Rotation.from_quat(np.roll(b['quaternion_wxyz'],-1)).as_matrix()
                    corners=world_vertices(s['position_m'],s['quaternion_wxyz'],models[name])
                    local=(corners-bp)@br
                    # Conservative measured inner region; bottom/final height tied to official basket.
                    if np.any(np.abs(local[:,:2])>np.array([.116,.074])) or local[:,2].min()<-.035 or local[:,2].max()>.039:
                        failures.append('outside_correct_container:'+name);break
                initial=manifest.get('settled_initial_state',{}).get(name,models[name])['position_m']
                if models[name]['role']=='already_sorted' and np.linalg.norm(ps[-1]-initial)>.015:failures.append('already_sorted_object_disturbed:'+name)
        except (KeyError,ValueError,TypeError):failures.append('missing_or_invalid_physics_state:'+name)
    return {'success':not failures,'failure_reasons':sorted(set(failures)),'metrics':metrics,'version':VERSION,'stable_frames':len(window)}
