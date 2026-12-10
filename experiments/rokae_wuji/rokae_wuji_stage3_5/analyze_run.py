#!/usr/bin/env python3
"""Independent saved-data acceptance, plots, per-joint/segment tables; no GPU."""
from pathlib import Path
import argparse,csv,json,math,sys
import numpy as np
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent

def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def table(p,rows):
    if not rows:return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def errors(actual,target):
    pos=np.linalg.norm(actual[...,:3]-target[...,:3],axis=-1)
    a=actual[...,3:];b=target[...,3:]
    a=a/np.linalg.norm(a,axis=-1,keepdims=True);b=b/np.linalg.norm(b,axis=-1,keepdims=True)
    # stable geodesic angle through quaternion relative vector
    qa=Rotation.from_quat(a.reshape(-1,4)[:,[1,2,3,0]])
    qb=Rotation.from_quat(b.reshape(-1,4)[:,[1,2,3,0]])
    ori=(qb*qa.inv()).magnitude().reshape(pos.shape)
    return np.stack([pos,ori],-1)

def main(path):
    path=path.resolve();result=json.loads((path/'result.json').read_text());cfg=result['limits']
    data=np.load(path/'trajectory_250hz.npz');mapping=json.loads((path/'joint_mapping.json').read_text())
    segments=json.loads((path/'segments.json').read_text());sides=('left','right');dt=cfg['dt']
    failures=[]
    def check(ok,label):
        if not ok:failures.append(label)
    check(result['success'],'run_result_success');check(len(data['time_s'])==result['physics_steps'],'physics_step_count')
    for k in data.files:check(np.isfinite(data[k]).all(),'finite_'+k)
    check(np.allclose(np.diff(data['time_s']),dt,atol=1e-4),'sample_period')
    err=errors(data['tcp_actual'],data['tcp_target'])
    check(np.max(np.abs(err[...,0]-data['tcp_error'][...,0]))<1e-6,'saved_position_error_agreement')
    check(np.max(np.abs(err[...,1]-data['tcp_error'][...,1]))<2e-5,'saved_orientation_error_agreement')
    joints=[];segment_rows=[];all_calls=[]
    for i,side in enumerate(sides):
        mp=mapping[side];home=np.array(mp['home_physics_order_rad']);lim=np.array(mp['position_limits_rad'])
        for j,name in enumerate(mp['physics_joint_names']):
            group='arm' if j in mp['arm_indices'] else 'hand';c=cfg[group]
            q=data['q_actual'][:,i,j];v=data['qd_actual'][:,i,j];a=data['qdd_actual'][:,i,j]
            target=data['q_target'][:,i,j];tv=data['qd_target_fd'][:,i,j];ta=data['qdd_target_fd'][:,i,j]
            check(np.min(q)>=lim[j,0]-cfg['acceptance']['joint_limit_violation_rad'] and np.max(q)<=lim[j,1]+cfg['acceptance']['joint_limit_violation_rad'],'position_'+name)
            check(np.max(np.abs(v))<=c['velocity_limit_rad_s']+1e-5,'velocity_'+name)
            check(np.max(np.abs(a))<=c['acceleration_limit_rad_s2']+1e-4,'acceleration_'+name)
            check(np.max(np.abs(tv))<=c['target_rate_limit_rad_s']+1e-5,'target_rate_'+name)
            check(np.max(np.abs(ta))<=c['acceleration_limit_rad_s2']+1e-4,'target_acceleration_'+name)
            if group=='hand':check(np.max(np.abs(target-home[j]))<1e-6,'hand_command_fixed_'+name)
            joints.append({'side':side,'group':group,'joint_name':name,'physx_index':j,'min_actual_rad':float(q.min()),'max_actual_rad':float(q.max()),
                           'max_velocity_rad_s':float(np.abs(v).max()),'max_acceleration_rad_s2':float(np.abs(a).max()),
                           'max_target_rate_rad_s':float(np.abs(tv).max()),'max_target_acceleration_rad_s2':float(np.abs(ta).max()),
                           'max_joint_tracking_error_rad':float(np.abs(q-target).max()),'final_home_error_rad':float(abs(q[-1]-home[j]))})
        calls=json.loads((path/f'{side}_planner_calls.json').read_text());all_calls+=calls
        for call in calls:
            if not call['success']:continue
            plan=np.load(path/call['trajectory_file']);q=plan['position'];ex=plan['execution_position'];scale=call['time_dilation_integer']
            check(q.shape[1]==7 and ex.shape[1]==7,'planner_7d_'+call['label'])
            check(np.max(np.abs(ex[::scale]-q))<1e-10,'preserved_optimized_waypoints_'+call['label'])
            check(np.max(np.abs(q[0]-call['start_joints']))<2e-4,'planner_measured_start_'+call['label'])
            check(np.max(np.abs(plan['velocity']))<=.1001,'raw_plan_velocity_'+call['label'])
            check(np.max(np.abs(plan['acceleration']))<=.2501,'raw_plan_acceleration_'+call['label'])
    for s in segments:
        i=sides.index(s['side']);indices=np.where(data['segment_id']==s['id'])[0]
        check(s['status']=='passed',s['name']+'_execution_passed')
        end=indices[-round(.25/dt):];maximum=err[end,i].max(0)
        check(maximum[0]<=cfg['acceptance']['tcp_position_error_m'],s['name']+'_tcp_position')
        check(maximum[1]<=cfg['acceptance']['tcp_orientation_error_rad'],s['name']+'_tcp_orientation')
        check(abs(maximum[0]-s['max_steady_position_error_m'])<1e-6,s['name']+'_recorded_position')
        begin=s['planned_path_start_step'];stop=s['planned_path_end_step'];mp=mapping[s['side']]
        actual=data['q_actual'][begin:stop,i][:,mp['arm_indices']]
        plan=np.load(path/s['trajectory_file']);target=plan['execution_position']
        check(len(actual)==len(target),s['name']+'_timestamp_alignment')
        segment_rows.append({'side':s['side'],'name':s['name'],'kind':s['kind'],'status':s['status'],
            'steady_position_error_mm':float(maximum[0]*1000),'steady_orientation_error_deg':float(np.degrees(maximum[1])),
            'max_trajectory_joint_tracking_error_rad':float(np.abs(actual-target).max()),'executed_waypoints':len(actual),
            'planned_scene_clearance_m':s['planned_collision']['minimum_scene_clearance_m'],
            'planned_self_clearance_m':s['planned_collision']['minimum_self_clearance_m'],
            'hand_home_error_rad':s['maximum_hand_home_error_rad']})
    collisions=json.loads((path/'actual_collision_validation_250hz.json').read_text())
    for c in collisions:
        check(c['minimum_scene_clearance_m']>=.005,c['segment']+'_actual_scene')
        check(c['minimum_self_clearance_m']>=.003,c['segment']+'_actual_self')
    check(result['execution_state_writes']==0,'no_execution_state_writes')
    check(result['initialization_joint_state_writes']==2,'two_initial_state_writes')
    check(result['contacts']['robot_contact_headers']==0,'no_real_robot_contacts')
    check(result['global_x5_registries_unchanged'],'x5_registries')
    proofs=[]
    for p in sorted(path.glob('*_obstacle_*_proof.json')):
        proof=json.loads(p.read_text());proof['file']=p.name;proofs.append(proof)
        check(proof['minimum_nominal_clearance_m']<-.008,p.name+'_genuinely_blocked')
        check(min(proof['start_clearance_m'],proof['goal_clearance_m'])>=.007,p.name+'_endpoints_clear')
        if 'actual_obstacle_displacement_m' in proof:check(proof['actual_obstacle_displacement_m']>=.012,p.name+'_moved')
    if result['suite'] in ('full','regression'):
        check(len(segments)==(22 if result['suite']=='full' else 8),'expected_segments')
        check(len(proofs)==4,'both_arms_blocking_and_updated_box_proofs')
        check(sum(s['kind'].startswith('obstacle') for s in segments)==4,'four_real_obstacle_executions')
    else:check(len(segments)==4,'smoke_expected_four_segments')
    summary={'passed':not failures,'failures':failures,'physics_steps':len(data['time_s']),'simulated_seconds':result['simulated_seconds'],
             'segments':len(segments),'planner_calls':len(all_calls),'planner_successes':sum(c['success'] for c in all_calls),
             'steady_position_error_max_mm':max(x['steady_position_error_mm'] for x in segment_rows),
             'steady_orientation_error_max_deg':max(x['steady_orientation_error_deg'] for x in segment_rows),
             'planned_vs_actual_max_joint_error_rad':max(x['max_trajectory_joint_tracking_error_rad'] for x in segment_rows),
             'minimum_actual_scene_proxy_clearance_m':min(x['minimum_scene_clearance_m'] for x in collisions),
             'minimum_actual_self_proxy_clearance_m':min(x['minimum_self_clearance_m'] for x in collisions),
             'obstacle_proofs':proofs,'physical_contact_headers':result['contacts']['robot_contact_headers'],
             'limitations':['Fixed Home hand only; positive margin scope limited to tested scenarios',
                            'collision distances are conservative source-mesh sphere / OBB proxy distances, not exact physical mesh distances']}
    write(path/'independent_analysis.json',summary);table(path/'per_joint_statistics.csv',joints);table(path/'per_segment_statistics.csv',segment_rows)
    t=data['time_s'];fig,ax=plt.subplots(2,1,figsize=(13,7),sharex=True)
    for i,s in enumerate(sides):ax[0].plot(t,err[:,i,0]*1000,label=s);ax[1].plot(t,np.degrees(err[:,i,1]),label=s)
    ax[0].set_ylabel('TCP error to final goal (mm)');ax[1].set_ylabel('orientation error (deg)');ax[1].set_xlabel('simulated seconds')
    for a in ax:a.legend();a.grid(alpha=.3)
    fig.tight_layout();fig.savefig(path/'tcp_error_curves.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,1,figsize=(13,7));x=np.arange(len(segment_rows))
    ax[0].bar(x,[r['steady_position_error_mm'] for r in segment_rows]);ax[1].bar(x,[r['steady_orientation_error_deg'] for r in segment_rows])
    ax[0].set_ylabel('steady TCP error (mm)');ax[1].set_ylabel('steady orientation error (deg)');ax[1].set_xlabel('segment index')
    fig.tight_layout();fig.savefig(path/'steady_tcp_errors.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,2,figsize=(13,8),sharex=True)
    for i,s in enumerate(sides):
        ids=mapping[s]['arm_indices'];ax[0,i].plot(t,data['q_actual'][:,i][:,ids]);ax[0,i].set_title(s+' arm actual joints')
        ax[1,i].plot(t,data['qd_actual'][:,i][:,ids]);ax[1,i].set_xlabel('simulated seconds');ax[1,i].set_ylabel('rad/s');ax[0,i].set_ylabel('rad')
    fig.tight_layout();fig.savefig(path/'arm_joint_trajectories.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(2,1,figsize=(13,7),sharex=True)
    for i,s in enumerate(sides):
        ids=mapping[s]['hand_indices'];home=np.array(mapping[s]['home_physics_order_rad'])[ids]
        ax[i].plot(t,data['q_actual'][:,i][:,ids]-home);ax[i].set_ylabel(s+' hand Home deviation (rad)')
    ax[-1].set_xlabel('simulated seconds');fig.tight_layout();fig.savefig(path/'hand_hold_errors.png',dpi=150);plt.close(fig)
    if proofs:
        fig=plt.figure(figsize=(13,6))
        for index,side in enumerate(('right','left')):
            ax=fig.add_subplot(1,2,index+1,projection='3d');i=sides.index(side)
            for segment in segments:
                if segment['side']!=side or not segment['kind'].startswith('obstacle'):continue
                mask=data['segment_id']==segment['id'];tcp=data['tcp_actual'][mask,i,:3]
                ax.plot(tcp[:,0],tcp[:,1],tcp[:,2],label=segment['name'])
                box=next(b for b in segment['world'] if b['name']=='test_obstacle');center=np.array(box['pose_world'][:3]);dim=np.array(box['dims'])
                verts=np.array([center+dim/2*np.array(sign) for sign in __import__('itertools').product((-1,1),repeat=3)])
                for a in range(8):
                    for b in range(a+1,8):
                        if sum(verts[a]!=verts[b])==1:ax.plot(*np.stack([verts[a],verts[b]]).T,color='orange',alpha=.6)
            ax.set_title(side+' actual TCP detours');ax.set_xlabel('world x');ax.set_ylabel('world y');ax.set_zlabel('world z');ax.legend(fontsize=7)
        fig.tight_layout();fig.savefig(path/'obstacle_actual_tcp_paths.png',dpi=150);plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('obstacle_proofs','limitations')},indent=2))
    return 0 if not failures else 1
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);raise SystemExit(main(p.parse_args().run))
