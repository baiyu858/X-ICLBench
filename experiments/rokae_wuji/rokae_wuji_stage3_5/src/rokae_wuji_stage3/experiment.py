"""cuRobo trajectory execution reusing the accepted Stage-2 PhysX tick verbatim."""
import json
import math
from pathlib import Path
import numpy as np
from .common import ROOT,save
from .world import world
from .planner import ROKAEPlanner
from rokae_wuji_stage2.experiment import Stage2Experiment
from rokae_wuji_stage2.control import MotionSafety,QuinticTrajectory
from rokae_wuji_stage2.kinematics import PalmKinematics,pose_error,shifted_pose,pose_matrix

class Stage3Experiment(Stage2Experiment):
    # actual_tcp, joint_state, tick, screenshot and actual safety checks are
    # inherited unchanged. Do NOT call Stage2Experiment.__init__ (creates DLS).
    def __init__(self,sim,scene,manager,contracts,config,output,result,obstacle):
        self.sim,self.scene,self.manager=sim,scene,manager
        self.cfg,self.out,self.result=config,Path(output),result
        self.dt,self.step,self.segment_id=config['dt'],0,-1
        self.obstacle=obstacle;self.planners={};self.obstacle_changes=[];self.actual_collision_checks=[]
        self.robots={s:scene[f'robot{i}'] for i,s in enumerate(self.sides)}
        self.arm={r.side:list(r.arm_joint_indices) for r in manager.robot_list}
        self.hand={r.side:list(r.gripper_joint_indices) for r in manager.robot_list}
        self.palm={s:r.find_bodies(f'{s}_palm_link')[0][0] for s,r in self.robots.items()}
        self.home=np.stack([r.data.default_joint_pos[0].cpu().numpy() for r in self.robots.values()]).astype(float)
        self.limits=np.stack([r.data.joint_pos_limits[0].cpu().numpy() for r in self.robots.values()]).astype(float)
        self.command=self.home.copy()
        self.root_initial={s:r.data.root_pose_w[0].cpu().numpy().copy() for s,r in self.robots.items()}
        self.home_tcp={s:self.actual_tcp(s) for s in self.sides}
        self.tcp_targets={s:p.copy() for s,p in self.home_tcp.items()}
        q,v=self.joint_state();self.safety=MotionSafety(config,self.limits,self.arm,self.hand,q,v)
        self.models={s:PalmKinematics(contracts[s]['source_mjcf'],s) for s in self.sides}
        self.segments,self.ik_attempts=[],[]
        self.history={k:[] for k in ('time_s','segment_id','q_actual','qd_actual','qdd_actual','q_target','qd_target_fd','qdd_target_fd','tcp_actual','tcp_target','tcp_error')}
        self.events=(self.out/'control_events.jsonl').open('w');self.states=(self.out/'states_25hz.jsonl').open('w')
        self.max_root_drift={s:0. for s in self.sides};self.min_link_height={s:float('inf') for s in self.sides};self.max_body_speed={s:0. for s in self.sides}
        self.latest_error=None
        self.result.update(segments=self.segments,limits=config,trajectory_sample_hz=250,policy_calls=0,dls_ik_calls=0,
                           direct_joint_state_writes_during_execution=0,hand_posture='official legal Home/Open fixed for all planning and execution',
                           velocity_feedforward='zero, matching accepted Stage2 position-drive controller; planned velocity saved separately')

    def tick(self,command):
        super().tick(command)
        if not hasattr(self,'body_history'):self.body_history=[]
        self.body_history.append(np.stack([r.data.body_link_pose_w[0].cpu().numpy().copy() for r in self.robots.values()]))

    def read_obstacle(self):
        from pxr import UsdGeom,Usd
        prim=self.obstacle
        m=np.array(UsdGeom.XformCache(Usd.TimeCode.Default()).GetLocalToWorldTransform(prim)).T
        scale=np.linalg.norm(m[:3,:3],axis=0);rotation=m[:3,:3]/scale
        from rokae_wuji_stage2.kinematics import matrix_pose
        t=np.eye(4);t[:3,:3]=rotation;t[:3,3]=m[:3,3]
        size=float(UsdGeom.Cube(prim).GetSizeAttr().Get())
        return {'name':'test_obstacle','pose_world':matrix_pose(t).tolist(),'dims':(size*scale).tolist(),
                'prim_path':str(prim.GetPath()),'source':'actual USD static Cube world transform and size read back'}

    def world(self,side):
        q,_=self.joint_state()
        return world(side,{s:q[i] for i,s in enumerate(self.sides)},
                     {s:r.data.root_pose_w[0].cpu().numpy() for s,r in self.robots.items()},
                     {s:list(r.joint_names) for s,r in self.robots.items()},self.read_obstacle())

    def setup_planners(self):
        from curobo.kinematics import Kinematics,KinematicsCfg
        from curobo.types import DeviceCfg
        from .fk_validation import validate
        models={s:Kinematics(KinematicsCfg.from_robot_yaml_file(str(ROOT/f'models/{s}/robot.yml'),device_cfg=DeviceCfg(device='cuda:0'))) for s in self.sides}
        self.result['fk_gate']=validate(models,self.out)
        # Current real PhysX pose checks supplement the immutable Stage-2 traces.
        frames={};q,_=self.joint_state()
        for i,s in enumerate(self.sides):
            p,_=self.models[s].evaluate(q[i,self.arm[s]],self.robots[s].data.root_pose_w[0].cpu().numpy())
            pe,re=pose_error(p,self.actual_tcp(s));frames[s]={'position_error_m':pe,'orientation_error_rad':re}
            if pe>2e-4 or re>2e-3:raise RuntimeError('Live PhysX/source FK disagreement before planning')
        save(self.out/'live_physx_fk_gate.json',frames)
        self.result['planner_registration']='per-instance Stage1 RobotManager dictionaries; one active side at a time; X5 global registries unchanged'

    def plan(self,side,label,goal_pose=None,goal_joints=None):
        i=self.sides.index(side);q,_=self.joint_state();p=self.planners[side]
        p.refresh(self.world(side),self.robots[side].data.root_pose_w[0].cpu().numpy())
        result=p.plan(q[i,self.arm[side]],goal_pose_world=goal_pose,goal_joints=goal_joints,label=label)
        if result['call'].get('ik') is not None:self.ik_attempts.append({'side':side,'name':label,**result['call']['ik']})
        if not result['success']:raise RuntimeError(f'{side}/{label}: {result["failure_reason"]}')
        return result

    def execute(self,side,label,plan,kind,goal_pose=None,midframe=False):
        i=self.sides.index(side);p=self.planners[side];self.segment_id+=1
        if goal_pose is None:goal_pose=plan['endpoint_pose_world']
        self.tcp_targets[side]=np.array(goal_pose)
        start_idx=len(self.history['time_s']);q_before,_=self.joint_state()
        segment={'id':self.segment_id,'name':label,'side':side,'kind':kind,'status':'running','start_step':self.step,
                 'history_start':start_idx,'target_palm_pose_w':np.asarray(goal_pose).tolist(),'planner_call_label':plan['call']['label'],
                 'trajectory_file':plan['call']['trajectory_file'],'world':self.world(side),'planned_collision':plan['call']['planned_collision'],
                 'actual_start_arm_rad':q_before[i,self.arm[side]].tolist()}
        self.segments.append(segment);save(self.out/'segments.json',self.segments)
        # Tiny PD setpoint alignment is explicitly separate from the planned
        # spatial route. It is collision checked, speed checked, and never used
        # to replace a failed plan. Every cuRobo waypoint is then sent unchanged.
        align_goal=self.command.copy();align_goal[i,self.arm[side]]=plan['position'][0]
        mismatch=float(np.max(np.abs(align_goal-self.command)))
        if mismatch>.001:raise RuntimeError('Planner/start-command alignment exceeds 1mrad budget')
        align=QuinticTrajectory(self.command,align_goal,self.safety.profile_v,self.safety.profile_a,self.dt,.40)
        align_samples=np.array([align.sample(n)[0][i,self.arm[side]] for n in range(align.steps+1)])
        ac=p.collision(align_samples[::max(1,len(align_samples)//32)])
        if min(ac['minimum_scene_clearance_m'],ac['minimum_self_clearance_m'])<-1e-5:raise RuntimeError('Small start alignment collision check failed')
        segment['setpoint_alignment']={'maximum_delta_rad':mismatch,'duration_s':align.duration,'collision':ac,'not_planner_fallback':True}
        for n in range(1,align.steps+1):self.tick(align.sample(n)[0])
        segment['planned_path_start_step']=self.step
        for k,joints in enumerate(plan['position']):
            expected=k*self.dt
            if abs(plan['time_s'][k]-expected)>1e-7:raise RuntimeError('Time resampling contract mismatch')
            target=self.command.copy();target[i,self.arm[side]]=joints
            self.tick(target)
            if midframe and k==len(plan['position'])//2:segment['midpoint_screenshot']=self.screenshot(label+'_midpoint')
        segment['planned_path_end_step']=self.step
        for _ in range(round(self.cfg['settle_seconds']/self.dt)):self.tick(self.command)
        q,_=self.joint_state();pose=self.actual_tcp(side)
        window=np.array(self.history['tcp_error'][-round(.25/self.dt):])[:,i]
        steady_pe=float(window[:,0].max());steady_re=float(window[:,1].max())
        segment.update(end_step=self.step,history_end=len(self.history['time_s']),actual_palm_pose_w=pose.tolist(),
             max_steady_position_error_m=steady_pe,max_steady_orientation_error_rad=steady_re,
             maximum_transient_position_error_m=float(np.max(np.array(self.history['tcp_error'][start_idx:])[:,i,0])),
             maximum_hand_home_error_rad=float(np.max(np.abs(q[i,self.hand[side]]-self.home[i,self.hand[side]]))),
             actual_endpoint_arm_q=q[i,self.arm[side]].tolist())
        if steady_pe>self.cfg['acceptance']['tcp_position_error_m'] or steady_re>self.cfg['acceptance']['tcp_orientation_error_rad']:
            segment['status']='failed_tracking';raise RuntimeError(f'{side}/{label}: steady TCP tracking {steady_pe}m/{steady_re}rad')
        if segment['maximum_hand_home_error_rad']>self.cfg['acceptance']['hand_joint_error_rad']:raise RuntimeError('Fixed hand failed to hold safe posture')
        segment['status']='passed';segment['screenshot']=self.screenshot(label)
        # Validate all actual 250Hz samples while this side's GPU planner is
        # alive, then release it before constructing the opposite planner.
        actual=np.array(self.history['q_actual'][start_idx:])[:,i][:,self.arm[side]]
        check=p.collision(actual);check.update(side=side,segment=label,sample_hz=250)
        check['positive_margin_passed']=check['minimum_scene_clearance_m']>=.005 and check['minimum_self_clearance_m']>=.003
        self.actual_collision_checks.append(check)
        save(self.out/'actual_collision_validation_250hz.json',self.actual_collision_checks)
        if not check['positive_margin_passed']:
            segment['status']='failed_actual_collision_validation';raise RuntimeError('Dense actual collision check failed')
        begin=segment['planned_path_start_step'];end=segment['planned_path_end_step']
        executed=np.array(self.history['q_actual'][begin:end])[:,i][:,self.arm[side]]
        segment['max_planned_actual_joint_error_rad']=float(np.max(np.abs(executed-plan['position'])))
        save(self.out/'segments.json',self.segments)
        print('STAGE3_EXECUTED '+json.dumps({k:segment[k] for k in ('side','name','status','max_steady_position_error_m','max_steady_orientation_error_rad')}),flush=True)

    @staticmethod
    def box_gaps(spheres,center,dims):
        d=np.abs(spheres[...,:3]-center)-np.array(dims)/2
        return (np.linalg.norm(np.maximum(d,0),axis=-1)+np.minimum(np.max(d,axis=-1),0)-spheres[...,3]).min(-1)

    def obstacle_candidate(self,side,nominal,previous=None):
        p=self.planners[side]
        indices=np.unique(np.linspace(0,len(nominal['position'])-1,65,dtype=int))
        samples=nominal['position'][indices];spheres=p.spheres(samples).detach().cpu().numpy()
        params=p.kin.config.kinematics_config
        link_names=params.all_link_names;idx=params.link_sphere_idx_map.detach().cpu().numpy()
        palm_mask=idx==link_names.index(p.palm)
        centers=spheres[:,palm_mask,:3].mean(1);options=[]
        # Fixed scenario priority established by the saved cuRobo-only
        # diagnostic. All candidates must still block the nominal hand sweep
        # by >=8mm and leave both endpoints >=7mm clear.
        for dims in ((.08,.035,.10),(.10,.04,.12),(.12,.05,.14)):
            for fraction in ((.50,.60,.40,.30,.70) if previous is not None else (.60,.50,.40,.30,.70)):
                center=centers[round(fraction*(len(centers)-1))].copy()
                if previous is not None and np.linalg.norm(center-np.array(previous['pose_world'][:3]))<.012:continue
                gaps=self.box_gaps(spheres,center,dims)
                if min(gaps[0],gaps[-1])<.007 or gaps.min()>-.008:continue
                candidate={'name':'test_obstacle','pose_world':center.tolist()+[1.,0.,0.,0.],'dims':list(dims)}
                options.append((float(-gaps.min()+np.prod(dims)),candidate,{'minimum_nominal_clearance_m':float(gaps.min()),
                    'start_clearance_m':float(gaps[0]),'goal_clearance_m':float(gaps[-1]),'colliding_nominal_samples':int(np.sum(gaps<0)),
                    'sample_count':len(gaps),'nominal_trajectory_file':nominal['call']['trajectory_file'],
                    'candidate_fraction':fraction,'candidate_is_on_nominal_hand_sweep':True}))
        if not options:raise RuntimeError('No genuinely blocking static obstacle with collision-free endpoints found; obstacle test not passed')
        _,box,proof=options[0];return box,proof

    def set_obstacle(self,box,label):
        from pxr import UsdGeom,Gf
        q,v=self.joint_state()
        if np.max(np.abs(v))>.01:raise RuntimeError('Obstacle scenario update requires robot stationary')
        before=self.read_obstacle();api=UsdGeom.XformCommonAPI(self.obstacle)
        api.SetTranslate(Gf.Vec3d(*box['pose_world'][:3]));api.SetScale(Gf.Vec3f(*(np.array(box['dims'])/2)))
        actual=self.read_obstacle()
        if not np.allclose(actual['pose_world'][:3],box['pose_world'][:3],atol=1e-6) or not np.allclose(actual['dims'],box['dims'],atol=1e-6):
            raise RuntimeError('Static obstacle USD readback differs from requested scenario')
        self.obstacle_changes.append({'label':label,'step':self.step,'before':before,'after':actual,
            'purpose':'explicit static test-scene setup/update while robots stopped; not a task-object manipulation or collision escape'})
        save(self.out/'obstacle_updates.json',self.obstacle_changes)
        for _ in range(30):self.tick(self.command)

    def counterfactual(self,side,label,goal_pose=None,goal_joints=None):
        """Diagnostic only: baseline planned without the box; never executed."""
        p=self.planners[side];q,_=self.joint_state();i=self.sides.index(side)
        measured=self.world(side);no_box=[b for b in measured if b['name']!='test_obstacle']
        p.refresh(no_box)
        try:r=p.plan(q[i,self.arm[side]],goal_pose_world=goal_pose,goal_joints=goal_joints,label=label)
        finally:p.refresh(measured)
        if not r['success']:raise RuntimeError('Counterfactual free-space cuRobo baseline failed: '+r['failure_reason'])
        r['call']['execution_policy']='diagnostic only; box excluded from counterfactual, measured scene restored before actual planning'
        return r

    def obstacle_suite(self,side):
        i=self.sides.index(side);q,_=self.joint_state();goalq=q[i,self.arm[side]].copy()
        goalq[2]+=-.90 if side=='left' else .90
        # Goal is constructed by source FK at an explicitly legal 7D state,
        # then solved and optimized by cuRobo, not by the Stage-2 DLS controller.
        goal,_=self.models[side].evaluate(goalq,self.robots[side].data.root_pose_w[0].cpu().numpy())
        nominal=self.counterfactual(side,'B_outward_nominal_diagnostic',goal_joints=goalq)
        box,proof=self.obstacle_candidate(side,nominal)
        self.set_obstacle(box,side+'_blocking_setup');p=self.planners[side]
        actual_box=self.read_obstacle();p.refresh(self.world(side))
        proof['actual_box_readback']=actual_box
        save(self.out/f'{side}_obstacle_forward_proof.json',proof)
        planned=self.plan(side,'B_outward_detour',goal_joints=goalq)
        planned['call']['blocking_proof']=proof
        save(self.out/f'{side}_obstacle_forward_proof.json',proof)
        self.screenshot(side+'_obstacle_before_detour')
        self.execute(side,'B_outward_detour',planned,'obstacle_detour',goal,midframe=True)
        # Reconfigure the real static obstacle at a distinct blocking position,
        # then update the cuRobo world from actual USD and plan the return.
        nominal_return=self.counterfactual(side,'B_return_nominal_diagnostic',goal_joints=self.home[i,self.arm[side]])
        moved,return_proof=self.obstacle_candidate(side,nominal_return,previous=actual_box)
        self.set_obstacle(moved,side+'_blocking_moved')
        return_proof['actual_box_readback']=self.read_obstacle()
        return_proof['actual_obstacle_displacement_m']=float(np.linalg.norm(np.array(moved['pose_world'][:3])-np.array(actual_box['pose_world'][:3])))
        save(self.out/f'{side}_obstacle_return_proof.json',return_proof)
        returned=self.plan(side,'B_return_after_obstacle_moved',goal_joints=self.home[i,self.arm[side]])
        returned['call']['blocking_proof']=return_proof
        return_proof['actual_box_readback']=self.read_obstacle()
        return_proof['actual_obstacle_displacement_m']=float(np.linalg.norm(np.array(moved['pose_world'][:3])-np.array(actual_box['pose_world'][:3])))
        save(self.out/f'{side}_obstacle_return_proof.json',return_proof)
        self.execute(side,'B_return_after_obstacle_moved',returned,'obstacle_detour_updated',self.home_tcp[side],midframe=True)
        self.set_obstacle({'pose_world':[3.,3.,.5,1.,0.,0.,0.],'dims':[.10,.04,.12]},side+'_obstacle_test_finished')

    def run(self,suite):
        for _ in range(250):self.tick(self.command)
        self.setup_planners();self.screenshot('initial_home')
        for side in ('right','left'):
            self.planners[side]=ROKAEPlanner(side,self.robots[side].data.root_pose_w[0].cpu().numpy(),self.world(side),self.out,self.cfg)
            name=next(r.robot_name for r in self.manager.robot_list if r.side==side)
            self.manager.planner[name]=self.planners[side]
            self.manager.ik_solver[name]=self.planners[side].impl.ik_solver
            i=self.sides.index(side);home=self.actual_tcp(side)
            cases=[('A_x_plus_2cm',shifted_pose(home,(.02,0,0)))]
            if suite=='full':
                cases += [('A_z_plus_5cm',shifted_pose(home,(0,0,.05))),
                          ('A_orientation_z_5deg',shifted_pose(home,rotation_vector=(0,0,math.radians(5))))]
            for label,goal in cases:
                path=self.plan(side,label,goal_pose=goal);self.execute(side,label,path,'empty_pose',goal)
                back=self.plan(side,label+'_home',goal_joints=self.home[i,self.arm[side]])
                self.execute(side,label+'_home',back,'empty_home',self.home_tcp[side])
            if suite in ('full','regression'):
                for label,goal in ([('A_chain_x',shifted_pose(home,(.02,0,0))),('A_chain_xz',shifted_pose(home,(.02,0,.02)))] if suite=='full' else []):
                    path=self.plan(side,label,goal_pose=goal);self.execute(side,label,path,'empty_multisegment',goal)
                if suite=='full':
                    back=self.plan(side,'A_chain_home',goal_joints=self.home[i,self.arm[side]])
                    self.execute(side,'A_chain_home',back,'empty_home',self.home_tcp[side])
                # Separate the obstacle scenario's solver history and graph
                # from the pose/cspace mode switches of suite A. No physical
                # state is reset; the new planner reads the measured state.
                self.manager.ik_solver[name]=None
                previous_calls=self.planners[side].calls
                self.planners[side].close()
                self.planners[side]=ROKAEPlanner(side,self.robots[side].data.root_pose_w[0].cpu().numpy(),self.world(side),self.out,self.cfg)
                self.planners[side].calls=previous_calls
                self.result.setdefault('planner_lifecycle',[]).append({'side':side,'step':self.step,'reason':'fresh obstacle scenario solver; physical state unchanged'})
                self.manager.planner[name]=self.planners[side]
                self.manager.ik_solver[name]=self.planners[side].impl.ik_solver
                self.obstacle_suite(side)
            self.manager.ik_solver[name]=None
            self.planners[side].close()
        self.screenshot('both_home_final')
        q,_=self.joint_state();homes={}
        for i,s in enumerate(self.sides):
            pe,re=pose_error(self.actual_tcp(s),self.home_tcp[s]);err=float(np.max(np.abs(q[i]-self.home[i])))
            homes[s]={'max_joint_error_rad':err,'tcp_position_error_m':pe,'tcp_orientation_error_rad':re}
            if err>self.cfg['acceptance']['home_joint_error_rad']:raise RuntimeError('Final Home not reached')
        self.result.update(final_home=homes,passed_segments=sum(x['status']=='passed' for x in self.segments),total_segments=len(self.segments),
                           actual_state_write_guard_present=True,obstacle_motion_tests=sum(x['kind'].startswith('obstacle') for x in self.segments))

    def finalize(self):
        super().finalize()
        if hasattr(self,'body_history'):
            np.savez_compressed(self.out/'body_poses_250hz.npz',poses=np.array(self.body_history),body_names=np.array([list(r.body_names) for r in self.robots.values()]))
        # Every saved 250Hz actual state, not just end poses, is checked against
        # the planning proxy geometry used for that segment. Contact reports
        # independently monitor the real PhysX colliders during execution.
        all_checks=self.actual_collision_checks
        for check in all_checks:
            if not check['positive_margin_passed']:
                self.result['success']=False;self.result['dense_actual_collision_validation_failed']=True
        save(self.out/'actual_collision_validation_250hz.json',all_checks)
        save(self.out/'segments.json',self.segments)
        self.result['dense_actual_collision_validation_passed']=bool(all_checks) and not self.result.get('dense_actual_collision_validation_failed',False)
        for p in self.planners.values():p.close()
