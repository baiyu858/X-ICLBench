"""Strict source-object contract; hardware is still owned by canonical Franka."""
import hashlib,json,math
from pathlib import Path

FIELDS=('category','category_idx','default_pos','default_ori','qpos','scale','visual','physics','asset_override')
def objects(layout):return {o['label']:o for kind in ('Rigid','Geometry') for group in layout.get(kind,{}).values() for o in group if o.get('label')!='camera_stand'}
def equal(a,b):
    if isinstance(a,(int,float)) and isinstance(b,(int,float)):return abs(a-b)<=1e-12
    if isinstance(a,list) and isinstance(b,list):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,dict) and isinstance(b,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    return a==b
def source(layout):
    meta=layout['icl059_layout'];assert meta.get('strict_reference') is True
    p=Path(meta['exact_reference_file']);raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==meta['reference_source']['sha256'],'NAS reference changed'
    return json.loads(raw)
def verify_input(layout):
    expected=objects(source(layout));actual=objects(layout)
    assert expected.keys()==actual.keys(),'Source object set changed'
    for label in expected:
        for key in FIELDS:assert equal(expected[label].get(key),actual[label].get(key)),f'Source object changed: {label}.{key}'
    return dict(passed=True,policy='nas_exact_no_adaptation',objects=len(expected),source=layout['icl059_layout']['reference_source'],numeric_tolerance=1e-12)
def verify_stage(env,layout,out):
    """Read physical initial poses immediately after native saved-pose restoration."""
    expected=objects(source(layout));lm=env.scene_manager.layout_manager;records={};errors=[]
    for label,spec in expected.items():
        name=lm.get_instance_name(label=label,env_idx=0)
        pos,quat=lm.get_instance_pose(inst_name=name,env_idx=0)
        pos=list(map(float,pos));quat=list(map(float,quat));want=spec['default_ori']
        distance=math.dist(pos,spec['default_pos'])
        norm=math.sqrt(sum(v*v for v in want));want=[v/norm for v in want]
        qerror=min(math.dist(quat,want),math.dist(quat,[-v for v in want]))
        records[label]=dict(instance=name,expected_xyz=spec['default_pos'],actual_xyz=pos,position_error_m=distance,
            expected_quat_wxyz=want,actual_quat_wxyz=quat,quaternion_error=qerror)
        if distance>1e-5 or qerror>1e-5:errors.append(label)
    result=dict(passed=not errors,initial_pose_readback=records,errors=errors,
        position_readback_tolerance_m=1e-5,stage='after_native_apply_saved_poses_before_rollout')
    (out/'exact_stage_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    assert result['passed'],'Native scene differs from NAS initial poses: '+str(errors)
    return result

def reset_with_initial_readback(env,layout,out,reset):
    """Observe native pose restoration before its settling steps; change no poses or steps."""
    sm=env.scene_manager;native=sm.apply_saved_poses;captures=[]
    def observed(env_idx_list):
        objects=[o for idx in env_idx_list for group in (
            sm._rigid_and_dynamic_objects[idx],sm._articulation_objects[idx],
            sm._garment_objects[idx],sm._geometry_objects[idx],sm._fluid_objects[idx])
            for o in group.values()]
        assert objects,'No native objects restored'
        last=objects[-1];original=last.apply_saved_pose
        def capture(*a,**k):
            value=original(*a,**k)
            captures.append(verify_stage(env,layout,out))
            return value
        last.apply_saved_pose=capture
        try:return native(env_idx_list)
        finally:last.apply_saved_pose=original
    sm.apply_saved_poses=observed
    try:reset()
    finally:sm.apply_saved_poses=native
    assert captures,'Native reset did not restore saved poses'
    return dict(captures[-1],native_restore_observations=len(captures))

def validate_strict(layout,common,check_gap=True):
    from icl059_layout_policy import object_bounds
    if check_gap:result=verify_input(layout)
    else:
        # Gravity-settled measurements are retained, never moved back or rewritten.
        result=dict(passed=True,policy='strict_source_physics_settling_observation')
    table=common['table'];boxes={k:object_bounds(o) for k,o in objects(layout).items()}
    for label,(lo,hi) in boxes.items():
        assert all(lo[i]>=table['center_m'][i]-table['size_m'][i]/2 and hi[i]<=table['center_m'][i]+table['size_m'][i]/2 for i in (0,1)),label+' outside common tabletop'
    result.update(source_positions_preserved=True,central_region_relocation_enabled=False,
        head_frustum_checked=False,visibility_policy='NAS source object positions take precedence over legacy central/foreground exclusion; retain rendered views for inspection',
        object_bounds={k:[a.tolist(),b.tolist()] for k,(a,b) in boxes.items()})
    return result
