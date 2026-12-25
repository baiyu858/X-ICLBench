"""Record and bound real right-fingertip/button contact after each physics step."""
import json
import numpy as np
from scipy.spatial.transform import Rotation

def check_pending(episode):
    pending=getattr(episode,'_pending_button_force_contacts',[])
    if not pending:return
    episode._pending_button_force_contacts=[]
    profile=episode.result['single_arm_profile']
    state=episode.states()['toy_camera'];cp=np.asarray(state['position_m']);cr=Rotation.from_quat(np.roll(state['quaternion_wxyz'],-1)).as_matrix();button=cp+cr@np.asarray(profile['shutter_local_m']);normal=cr@np.asarray(profile['shutter_normal_local']);normal/=np.linalg.norm(normal)
    arm=episode.arms[1];ep,er=arm.pose()
    audit=episode.result.setdefault('right_button_contact_audit',dict(passed=True,force_points=0,press_force_points=0,violations=[],maximum_radius_m=0.,minimum_tip_local_x_m=None,minimum_separation_m=0.,raw_file='button_force_contacts.jsonl',limits=dict(radius_m=.008,tip_local_x_min_m=.153,separation_min_m=-.0005,normal_offset_min_m=-.0005)))
    output=[]
    for point in pending:
        world=np.asarray(point['position_world_m']);radius=float(np.linalg.norm(world-button));tip_x=float(((world-ep)@er)[0]);normal_offset=float((world-button)@normal);link=point['right_actor'].rsplit('/',1)[-1]
        passed=bool(link in ('link7','link8') and radius<=.008 and tip_x>=.153 and point['separation_m']>=-.0005 and normal_offset>=-.0005)
        item=dict(point,step=episode.step_count,camera_position_m=cp.tolist(),camera_quaternion_wxyz=state['quaternion_wxyz'],eef_position_m=ep.tolist(),eef_quaternion_wxyz=np.roll(Rotation.from_matrix(er).as_quat(),1).tolist(),radius_m=radius,tip_local_x_m=tip_x,normal_offset_m=normal_offset,passed=passed)
        output.append(item);audit['force_points']+=1
        if point['phase'].startswith('shutter_press'):audit['press_force_points']+=1
        audit['maximum_radius_m']=max(audit['maximum_radius_m'],radius);audit['minimum_tip_local_x_m']=tip_x if audit['minimum_tip_local_x_m'] is None else min(audit['minimum_tip_local_x_m'],tip_x);audit['minimum_separation_m']=min(audit['minimum_separation_m'],point['separation_m'])
        if not passed:audit['passed']=False;audit['violations'].append(item)
    with (episode.output_dir/audit['raw_file']).open('a') as stream:
        for item in output:stream.write(json.dumps(item)+'\n')
    if not audit['passed']:raise RuntimeError('Right-hand camera contact outside audited button/endpad region: '+str(audit['violations'][0]))
