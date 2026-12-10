import os
"""Name-mapped seven-DoF cuRobo v2 planning, independent collision validation.

No X5 config, DLS, MotionGen, or interpolation-as-planner fallback. Spatial
waypoints from cuRobo are preserved by optional integer uniform time dilation.
"""
import json
import math
import time
from pathlib import Path
import numpy as np
import torch
import yaml
from .common import ROOT,save
from rokae_wuji_stage2.kinematics import pose_matrix,matrix_pose,pose_error

def array(x):
    if x is None:return None
    if hasattr(x,'detach'):x=x.detach().cpu().numpy()
    x=np.asarray(x)
    if x.size>64:return {'shape':list(x.shape),'min':float(x.min()),'max':float(x.max())}
    return x.tolist()

class ROKAEPlanner:
    def __init__(self,side,base_pose,world,output,settings):
        from curobo.motion_planner import MotionPlanner,MotionPlannerCfg
        from curobo.types import DeviceCfg
        self.side,self.base,self.out,self.settings=side,np.array(base_pose),Path(output),settings
        self.report=json.loads((ROOT/f'models/{side}/model_report.json').read_text())
        self.names=self.report['curobo_joint_names'];self.palm=self.report['palm_tcp'];self.calls=[]
        robot=yaml.safe_load((ROOT/f'models/{side}/robot.yml').read_text())
        self.device_cfg=DeviceCfg(device='cuda:0')
        self.scene=self.convert_world(world);self.world=world
        graph=yaml.safe_load((Path(os.environ['ROBODOJO_ROOT'])/'third_party/curobo/curobo/content/configs/task/graph_planner/exact_graph_planner.yml').read_text())
        graph['graph_planner'].update(max_nodes=1500,steer_buffer_size=512,feasibility_buffer_size=64,
             sampler_buffer_size=512,sample_rejection_ratio=4,max_path_finding_iterations=30)
        opt=yaml.safe_load((Path(os.environ['ROBODOJO_ROOT'])/'third_party/curobo/curobo/content/configs/task/trajopt/lbfgs_bspline_trajopt.yml').read_text())
        opt['rollout']['constraint_cfg']['self_collision_cfg']['weight']=1000000.
        opt['optimizer']['num_iters']=150
        cfg=MotionPlannerCfg.create(robot=robot,scene_model=self.scene,device_cfg=self.device_cfg,
             trajopt_optimizer_configs=[opt],
             num_ik_seeds=8,num_trajopt_seeds=2,self_collision_check=True,use_cuda_graph=True,
             position_tolerance=.001,orientation_tolerance=.01,optimizer_collision_activation_distance=.022,
             collision_cache={'primitive':64},graph_planner_config=graph,max_batch_size=1,multi_env=False,max_goalset=1,random_seed=731)
        cfg.trajopt_solver_config.interpolation_dt=settings['dt']
        cfg.trajopt_solver_config.interpolation_buffer_size=12000
        # Slow seven-DoF detours may need more time than the installed default
        # 0.2s knot interval permits at 0.10rad/s. Increase duration capacity,
        # never joint speed/acceleration or collision acceptance thresholds.
        cfg.trajopt_solver_config.maximum_trajectory_dt=.5
        self.impl=MotionPlanner(cfg)
        # Observe the installed v2 PRM calls without changing its search or
        # substituting a route when it fails.
        self.graph_calls=[]
        original_find_path=self.impl.graph_planner.find_path
        def observed_find_path(*args,**kwargs):
            result=original_find_path(*args,**kwargs)
            self.graph_calls.append({'success':array(result.success),'valid_query':array(result.valid_query),
                'solve_time':array(result.solve_time),'path_length':array(result.path_length)})
            return result
        self.impl.graph_planner.find_path=observed_find_path
        self.trajopt_passes=[]
        original_get_result=self.impl.trajopt_solver._get_result
        def observed_get_result(*args,**kwargs):
            result=original_get_result(*args,**kwargs)
            diagnostics={'success':array(result.success)}
            for field in ('metrics','interpolated_metrics'):
                metrics=getattr(result,field,None)
                if metrics is not None:
                    cc=metrics.costs_and_constraints
                    diagnostics[field]={group:{name:array(value) for name,value in zip(getattr(cc,group).names,getattr(cc,group).values)}
                        for group in ('constraints','hybrid_costs_constraints')}
            self.trajopt_passes.append(diagnostics)
            return result
        self.impl.trajopt_solver._get_result=observed_get_result
        self.kin=self.impl.kinematics
        if list(self.impl.joint_names)!=self.names or self.impl.action_dim!=7 or list(self.impl.tool_frames)!=[self.palm]:
            raise RuntimeError('cuRobo seven-DoF name/order/TCP contract mismatch')
        if self.impl.scene_collision_checker is None or self.impl.graph_planner is None:
            raise RuntimeError('Required world checker or graph planner missing')
        self.pairs=self.kin.config.self_collision_config.collision_pairs.long()
        if not len(self.pairs):raise RuntimeError('Self-collision pairs not enabled')
        self.limits=self.kin.get_joint_limits().position.detach().cpu().numpy().T
        save(self.out/f'{side}_planner_loaded.json',{'side':side,'joint_names':self.names,'dof':7,'tool_frames':[self.palm],
             'self_collision_check':cfg.ik_solver_config.self_collision_check,'nonexcluded_self_sphere_pairs':len(self.pairs),
             'world_checker':type(self.impl.scene_collision_checker).__name__,'graph_planner':type(self.impl.graph_planner).__name__,
             'interpolation_dt':cfg.trajopt_solver_config.interpolation_dt,'scene':self.scene,'base_pose':self.base.tolist(),
             'maximum_trajectory_dt':cfg.trajopt_solver_config.maximum_trajectory_dt,
             'trajopt_self_collision_weight':1000000.,'trajopt_iterations':150,
             'graph_settings':graph,'api':'curobo.motion_planner.MotionPlanner plan_pose/plan_cspace; internal v2 IKSolver.solve_pose'})

    def convert_world(self,world):
        inv=np.linalg.inv(pose_matrix(self.base));model={'cuboid':{}}
        for box in world:
            pose=matrix_pose(inv@pose_matrix(box['pose_world']))
            model['cuboid'][box['name']]={'dims':list(box['dims']),'pose':pose.tolist()}
        return model

    def refresh(self,world,base_pose=None):
        from curobo.scene import Scene
        if base_pose is not None:self.base=np.array(base_pose)
        self.world=world;self.scene=self.convert_world(world)
        self.impl.update_world(Scene.create(self.scene))

    def state(self,q):
        from curobo.types import JointState
        q=np.asarray(q,float)
        if q.ndim==1:q=q[None]
        if q.shape[-1]!=7 or not np.isfinite(q).all():raise ValueError('Expected finite seven-joint input')
        return JointState.from_position(torch.tensor(np.ascontiguousarray(q),dtype=torch.float32,device='cuda:0').contiguous(),joint_names=self.names)

    def fk(self,q,world=True):
        state=self.kin.compute_kinematics(self.state(q));p=state.tool_poses.get_link_pose(self.palm)
        poses=np.c_[p.position.detach().cpu().numpy().reshape(-1,3),p.quaternion.detach().cpu().numpy().reshape(-1,4)]
        return np.array([matrix_pose(pose_matrix(self.base)@pose_matrix(x)) for x in poses]) if world else poses

    def spheres(self,q,world=True):
        spheres=self.kin.compute_kinematics(self.state(q)).robot_spheres.reshape(-1,self.kin.total_spheres,4)
        if world:
            t=pose_matrix(self.base);r=torch.tensor(t[:3,:3],device=spheres.device,dtype=spheres.dtype);p=torch.tensor(t[:3,3],device=spheres.device,dtype=spheres.dtype)
            spheres=spheres.clone();spheres[...,:3]=spheres[...,:3]@r.T+p
        return spheres

    def collision(self,q,world=None,detail=False):
        """Signed sphere-vs-OBB and explicit nonexcluded sphere-pair gaps.

        This independent geometric check is additional to cuRobo solver costs;
        positive means separation. It is not a full triangle-mesh certificate.
        """
        boxes=self.scene['cuboid'] if world is None else self.convert_world(world)['cuboid']
        values=np.asarray(q,float).reshape(-1,7);scene_min=[];self_min=[];names=list(boxes);by_box=[]
        centers=torch.tensor([boxes[n]['pose'][:3] for n in names],device='cuda:0',dtype=torch.float32)
        rotations=torch.tensor(np.array([pose_matrix(boxes[n]['pose'])[:3,:3] for n in names]),device='cuda:0',dtype=torch.float32)
        half=torch.tensor(np.array([np.array(boxes[n]['dims'])/2 for n in names]),device='cuda:0',dtype=torch.float32)
        with torch.no_grad():
            for begin in range(0,len(values),1):
                s=self.spheres(values[begin:begin+1],world=False)
                local=torch.einsum('bnki,kij->bnkj',s[:,:,None,:3]-centers[None,None],rotations)
                d=local.abs()-half[None,None]
                gap=torch.linalg.vector_norm(d.clamp_min(0),dim=-1)+d.max(-1).values.clamp_max(0)-s[:,:,None,3]
                bb=gap.min(1).values;by_box.extend(bb.cpu().numpy());scene_min.extend(bb.min(-1).values.cpu().tolist())
                a,b=self.pairs[:,0],self.pairs[:,1]
                self_gap=torch.linalg.vector_norm(s[:,a,:3]-s[:,b,:3],dim=-1)-s[:,a,3]-s[:,b,3]
                self_min.extend(self_gap.min(-1).values.cpu().tolist())
        result={'minimum_scene_clearance_m':float(min(scene_min)),'minimum_self_clearance_m':float(min(self_min)),
                'sample_count':len(values),'by_box_minimum_m':{n:float(np.min(np.array(by_box)[:,i])) for i,n in enumerate(names)},
                'positive_is_separation':True}
        if detail:result.update(scene_clearance_per_sample=scene_min,self_clearance_per_sample=self_min)
        return result

    def solve_ik(self,current,goal_world):
        from curobo.types import GoalToolPose,Pose
        goal=matrix_pose(np.linalg.inv(pose_matrix(self.base))@pose_matrix(goal_world))
        obj=GoalToolPose.from_poses({self.palm:Pose(position=torch.tensor(goal[None,:3],dtype=torch.float32,device='cuda:0'),
              quaternion=torch.tensor(goal[None,3:],dtype=torch.float32,device='cuda:0'))},ordered_tool_frames=[self.palm],num_goalset=1)
        result=self.impl.ik_solver.solve_pose(obj,current_state=self.state(current),return_seeds=1)
        info={'success':bool(torch.any(result.success)),'position_error':array(result.position_error),'rotation_error':array(result.rotation_error),
              'solution_joint_names':list(result.js_solution.joint_names) if result.js_solution is not None else None}
        if info['success']:
            names=list(result.js_solution.joint_names);q=result.js_solution.position.detach().cpu().numpy().reshape(-1,len(names))[0]
            info['arm_solution_rad']=q[[names.index(n) for n in self.names]].tolist()
        return obj,info

    def plan(self,current,goal_pose_world=None,goal_joints=None,label='motion'):
        current=np.asarray(current,float)
        call={'label':label,'side':self.side,'success':False,'start_joints':current.tolist(),
              'goal_pose_world':np.asarray(goal_pose_world).tolist() if goal_pose_world is not None else None,
              'goal_joints':np.asarray(goal_joints).tolist() if goal_joints is not None else None,
              'scene':self.scene,'world_source':self.world,'base_pose_world':self.base.tolist()}
        started=time.perf_counter();self.calls.append(call)
        graph_begin=len(self.graph_calls)
        trajopt_begin=len(self.trajopt_passes)
        try:
            start_collision=self.collision(current)
            call['start_collision']=start_collision
            if min(start_collision['minimum_scene_clearance_m'],start_collision['minimum_self_clearance_m']) < -1e-5:
                raise RuntimeError('Measured start is in collision under conservative planning model')
            if goal_pose_world is not None:
                goal,ik=self.solve_ik(current,goal_pose_world);call['ik']=ik
                if not ik['success']:raise RuntimeError('cuRobo collision-aware IK failed')
                solve=lambda:self.impl.plan_pose(goal_tool_poses=goal,current_state=self.state(current),max_attempts=5,enable_graph_attempt=1)
            else:
                solve=lambda:self.impl.plan_cspace(goal_state=self.state(goal_joints),current_state=self.state(current),max_attempts=5,enable_graph_attempt=1)
            call['search_rounds']=[]
            for search_round in range(3):
                if search_round:self.impl.graph_planner.reset_buffer()
                result=solve()
                ok=result is not None and bool(torch.any(result.success))
                call['search_rounds'].append({'round':search_round,'success':ok,'fresh_prm_buffer':bool(search_round)})
                if ok:break
            call['solver']={k:array(getattr(result,k,None)) for k in ('success','feasible','position_error','rotation_error','cspace_error','solve_time','total_time')}
            if result is not None and result.metrics is not None:
                cc=result.metrics.costs_and_constraints
                call['solver_constraint_ranges']={group:{name:array(value) for name,value in zip(getattr(cc,group).names,getattr(cc,group).values)}
                    for group in ('constraints','hybrid_costs_constraints')}
            if result is None or not bool(torch.any(result.success)):raise RuntimeError('cuRobo trajectory optimization/graph planning failed')
            js=result.get_interpolated_plan();names=list(js.joint_names)
            if len(names)!=7 or set(names)!=set(self.names):raise RuntimeError('Planner returned unexpected joint names')
            order=[names.index(n) for n in self.names]
            q=js.position.detach().cpu().numpy().reshape(-1,len(names))[:,order].astype(float)
            v=js.velocity.detach().cpu().numpy().reshape(-1,len(names))[:,order].astype(float)
            a=js.acceleration.detach().cpu().numpy().reshape(-1,len(names))[:,order].astype(float)
            if len(q)<2 or not all(np.isfinite(x).all() for x in (q,v,a)):raise RuntimeError('Invalid/nonfinite planning trajectory')
            if np.max(np.abs(v))>.1001 or np.max(np.abs(a))>.2501:
                raise RuntimeError('cuRobo raw velocity/acceleration exceeds configured .10rad/s/.25rad/s2 limits')
            if np.max(np.abs(q[0]-current))>2e-4:raise RuntimeError('Planner start does not match measured joint state')
            if np.any(q<self.limits[:,0]-1e-5) or np.any(q>self.limits[:,1]+1e-5):raise RuntimeError('Planned position limits violated')
            dt=float(self.impl.config.trajopt_solver_config.interpolation_dt)
            t=np.arange(len(q))*dt
            endpoint=self.fk(q[-1])[0]
            if goal_pose_world is not None:
                pe,re=pose_error(endpoint,goal_pose_world)
                if pe>.002 or re>.02:raise RuntimeError(f'FK of planner endpoint misses goal: {pe}m {re}rad')
                call['planned_tcp_error']={'position_m':pe,'orientation_rad':re}
            elif np.max(np.abs(q[-1]-goal_joints))>.003:raise RuntimeError('Cspace endpoint misses joint goal')
            collision=self.collision(q)
            call['planned_collision']=collision
            if collision['minimum_scene_clearance_m'] < .010 or collision['minimum_self_clearance_m'] < .006:raise RuntimeError('Positive-margin gate rejected path: need world10mm/self6mm')
            # Preserve every original optimized waypoint. Uniform integer time
            # dilation only, resampled by time; never produce a new spatial route.
            fdv=np.diff(q,axis=0)/dt
            fda=np.diff(np.r_[np.zeros((1,7)),fdv,np.zeros((1,7))],axis=0)/dt
            scale=max(1,int(math.ceil(np.max(np.abs(v))/.04)),int(math.ceil(np.max(np.abs(fdv))/.04)),
                      int(math.ceil(np.sqrt(np.max(np.abs(a))/.20))),int(math.ceil(np.max(np.abs(fda))/1.0)))
            ticks=np.arange((len(q)-1)*scale+1)
            execute_q=np.column_stack([np.interp(ticks,np.arange(len(q))*scale,q[:,j]) for j in range(7)])
            execute_v=np.gradient(execute_q,dt,axis=0)
            ev=np.diff(execute_q,axis=0)/dt;ea=np.diff(np.r_[np.zeros((1,7)),ev,np.zeros((1,7))],axis=0)/dt
            if np.max(np.abs(ev))>.10001 or np.max(np.abs(ea))>1.00001:raise RuntimeError('Retimed setpoints fail stage2 command budgets')
            call.update(success=True,returned_joint_names=names,canonical_reorder=order,waypoints=len(q),raw_dt_s=dt,
                time_dilation_integer=scale,execution_waypoints=len(execute_q),duration_s=(len(execute_q)-1)*dt,
                raw_max_abs_velocity=float(np.max(np.abs(v))),raw_max_abs_acceleration=float(np.max(np.abs(a))),
                execution_max_target_rate=float(np.max(np.abs(ev))),execution_max_target_acceleration=float(np.max(np.abs(ea))))
            result_path=self.out/'plans'/f'{len(self.calls):03d}_{self.side}_{label}.npz';result_path.parent.mkdir(exist_ok=True)
            np.savez_compressed(result_path,time_s=t,position=q,velocity=v,acceleration=a,
                                execution_time_s=ticks*dt,execution_position=execute_q,execution_velocity=execute_v)
            call['trajectory_file']=str(result_path.relative_to(self.out))
            return {'success':True,'position':execute_q,'velocity':execute_v,'time_s':ticks*dt,'call':call,'raw_position':q,'endpoint_pose_world':endpoint}
        except Exception as e:
            call['failure_reason']=str(e);return {'success':False,'failure_reason':str(e),'call':call}
        finally:
            call['graph_calls']=self.graph_calls[graph_begin:]
            call['trajopt_passes']=self.trajopt_passes[trajopt_begin:]
            call['wall_seconds']=time.perf_counter()-started
            save(self.out/f'{self.side}_planner_calls.json',self.calls)
            print('STAGE3_PLAN '+json.dumps({k:call.get(k) for k in ('side','label','success','failure_reason','wall_seconds','duration_s')}),flush=True)

    def close(self):
        if self.impl is None:return
        import gc
        self.impl.destroy();self.impl=None;self.kin=None;self.pairs=None
        gc.collect();torch.cuda.synchronize();torch.cuda.empty_cache()
