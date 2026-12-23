"""Independent hard-case validation using frozen real target hull, never proxy cube.

Not qualified for publication until the live hard adapter passes physical tests.
"""
import hashlib,json,subprocess
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

VIDEOS=('video.mp4','video_left_wrist.mp4','video_right_wrist.mp4','video_left_front.mp4','video_right_front.mp4')

def validate(out):
    out=Path(out);source=json.loads((out/'effective_scene.json').read_text())
    result=json.loads((out/'result.json').read_text());actual=json.loads((out/'actual_scene.json').read_text())
    geometry=json.loads((out/'target_geometry.json').read_text());switch=json.loads((out/'scene_switch.json').read_text())
    assert result['source_episode'].startswith('hard/')
    specs=source['runtime_source_scene_config']['hard_randomization']['objects']
    targets=[spec for spec in specs if spec['role']=='target'];assert len(targets)==1
    target=targets[0];frozen=geometry['source_target']
    adjustment=source.get('layout_adjustment')
    if adjustment:
        assert adjustment['object']=='target'
        delta=np.asarray(adjustment['pos_xy_delta_m'],dtype=float)
        assert delta.shape==(2,) and np.linalg.norm(delta)<=.040001
        original_target=source['original_target_spec']
        assert np.allclose(np.asarray(target['pos_xy_m'])-original_target['pos_xy_m'],delta)
        assert all(target[key]==original_target[key] for key in ('usd','asset_sha256','scale','name','role','yaw_deg','initial_z_m'))
    assert geometry['format']=='body_local_convex_hull_vertices_v1'
    assert all(frozen[key]==target[key] for key in ('usd','asset_sha256','scale','name','role'))
    vertices=np.asarray(geometry['vertices_m'],dtype=float)
    assert vertices.ndim==2 and vertices.shape[1]==3 and len(vertices)>=4 and np.isfinite(vertices).all()
    trace=[json.loads(line) for line in (out/'task_trace.jsonl').read_text().splitlines()]
    n=result['frames'];assert n>15 and len(trace)==n
    cab=source['cabinet'];yaw=Rotation.from_euler('z',cab['rotate_z_deg'],degrees=True).as_matrix()
    origin=np.r_[cab['pos_xy'],.767+.8032590483865325*cab['scale_z']]
    lower=np.array([-.367573*.22,-.363721*.22,-.197683*.16])
    # Drawer-2 sidewall is not its ceiling. The underside of drawer 3
    # (link_3/visuals/visual_7) bounds the actual closed cavity at 0.05305m.
    # Keep 2mm clearance from the offline measured overhead mesh.
    upper=np.array([.362173*.22,.366025*.22,.05305-.002])
    bounds=[]
    for frame in trace[-15:]:
        points=vertices@np.asarray(frame['cube_rotation']).T+frame['cube_world']
        local=(points-origin)@yaw+np.array([frame['drawer_joints_m'][1],0,0])
        bounds.append((local.min(0),local.max(0)))
    import importlib.util
    helper_path=Path(__file__).with_name('asset_provenance_final.py')
    if not helper_path.exists():helper_path=Path(__file__).with_name('asset_provenance.py')
    helper_spec=importlib.util.spec_from_file_location('icl053_asset_provenance_validation',helper_path)
    helper=importlib.util.module_from_spec(helper_spec);helper_spec.loader.exec_module(helper)
    asset_proof=helper.verify(target,result['source_episode'])
    (out/'target_asset_provenance.json').write_text(json.dumps(asset_proof,indent=2)+'\n')
    initial=np.asarray(actual['target_position_m'])
    initial_objects={row['name']:row for row in switch['initial_objects']}
    checks={
        'real_hard_target_config_frozen':True,
        'source_target_asset_hash':asset_proof['passed'],
        'trace_complete':len(trace)==n,
        'second_drawer_opened':max(frame['drawer_joints_m'][1] for frame in trace)>.095,
        'other_drawers_closed':max(abs(frame['drawer_joints_m'][i]) for frame in trace for i in (0,2))<.008,
        'target_lifted':max(frame['cube_world'][2] for frame in trace)-initial[2]>.05,
        'drawer_final_closed':all(abs(frame['drawer_joints_m'][1])<.008 for frame in trace[-15:]),
        'all_target_hull_vertices_inside_second_drawer':all(np.all(low[:2]>lower[:2]-.005) and np.all(high[:2]<upper[:2]+.005) and abs(low[2]-lower[2])<.015 and high[2]<upper[2]+.005 for low,high in bounds),
        'final_stable':max(np.linalg.norm(np.asarray(frame['cube_world'])-trace[-1]['cube_world']) for frame in trace[-15:])<.010,
        'source_target_initial_xy':np.linalg.norm(initial[:2]-target['pos_xy_m'])<.002,
        'source_all_objects_present':set(initial_objects)=={spec['name'] for spec in specs} and switch['object_count']==len(specs),
        'source_object_initial_xy':all(np.linalg.norm(np.asarray(initial_objects[spec['name']]['position'])[:2]-spec['pos_xy_m'])<.003 for spec in specs),
        'source_cabinet_pose':switch['errors']['cabinet_position_m']<.002 and switch['errors']['cabinet_rotation_rad']<.002,
        'source_case_identity':switch['case']==result['source_episode'],
        'franka_config_frozen':hashlib.sha256((out/'franka_config_input.yml').read_bytes()).hexdigest()==source['hardware_authority']['config_sha256'],
        'source_layout_hash':hashlib.sha256(Path(source['source_layout']).read_bytes()).hexdigest()==source['source_layout_sha256'],
        'duration_le_50s':n<=1500,
        'storage_validation':json.loads((out/'storage_validation.json').read_text())['passed'],
    }
    import pyarrow.parquet as pq
    pf=pq.ParquetFile(out/'joint.parquet');tail=pf.read_row_group(pf.num_row_groups-1).to_pylist()[-1]
    checks['both_arms_home_measured']=all(abs(tail[f'{side}_arm_joint_states_{i}']-result['home_joint_positions'][side][i])<.025 for side in ('left','right') for i in range(7))
    checks['both_grippers_open_measured']=all(abs(tail[f'{side}_ee_joint_states_{i}']-.04)<.005 for side in ('left','right') for i in range(2))
    videos={}
    for name in VIDEOS:
        stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames,r_frame_rate,codec_name','-of','json',str(out/name)]))['streams'][0]
        videos[name]=stream;checks[name]=stream['width']==640 and stream['height']==480 and int(stream['nb_read_frames'])==n and stream['r_frame_rate']=='30/1' and stream['codec_name']=='h264'
    checks={key:bool(value) for key,value in checks.items()}
    report={'passed':all(checks.values()),'checks':checks,'source_episode':result['source_episode'],'target_name':target['name'],
            'frames':n,'duration_s':n/30,'final_target_bounds_metric':{'low':bounds[-1][0].tolist(),'high':bounds[-1][1].tolist()},
            'target_asset_provenance':asset_proof,'target_geometry_sha256':hashlib.sha256((out/'target_geometry.json').read_bytes()).hexdigest(),
            'videos':videos,'validator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'validation.json').write_text(json.dumps(report,indent=2)+'\n');return report
